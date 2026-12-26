# Copyright (c) 2026, DeepEP contributors
"""M4 EP4 validation: parallel metadata scatter, W4A8 provider and DSV4.1.

Uses one ACLSHMEM session with a larger B_cap so the fused kernel selects the
parallel (multi-chunk cumsum) metadata scatter path (B_cap*K >= 1024), runs
``prepare_weights_triton(format="fp4_expanded_fp8")`` to verify the W4A8
scheme-A provider through the full single-kernel pipeline, and covers the
DSV4.1 mixed routed-FP4/shared-FP8 weight layout plus both
``routed_scaling_factor=1.5`` placements (folded into ``topk_weights`` or
applied routed-only in finalize, with shared outputs left unscaled).

    ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 ASH_MASTER_PORT=29840 \
    PYTHONPATH=... torchrun --standalone --nproc_per_node=4 \
        experiments/megamoe/tests/test_megamoe_triton_m4.py
"""

from __future__ import annotations

import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
PY_PKG = ROOT / "experiments/megamoe/python"
if str(PY_PKG) not in sys.path:
    sys.path.insert(0, str(PY_PKG))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import torch_npu  # noqa: E402, F401

from deep_ep_experimental.megamoe.golden import compare  # noqa: E402
from deep_ep_experimental.megamoe.reference import (  # noqa: E402
    bf16,
    dequantize_input,
    error_metrics as golden_error_metrics,
    expert_forward,
    make_weights,
    quantize_input,
    unpack_weight,
)
from deep_ep_experimental.megamoe_triton import (  # noqa: E402
    STAGE_COMBINE,
    STAGE_DISPATCH,
    STAGE_METADATA,
    FusedMegaMoEPlan,
    PreparedWeights,
    TritonPlanConfig,
    TritonSymmBuffer,
    prepare_weights_triton,
)
from deep_ep_experimental.megamoe_triton.reference import shared_expert_forward  # noqa: E402

import test_megamoe_triton_comm as m2  # noqa: E402

HIDDEN = 1024
INTERMEDIATE = 256
TOPK = 6
BATCH_CAP = 512
LOCAL_EXPERTS = 2
ROUTED_SEED = 5101
SHARED_SEED = 150001


def _cases():
    return [
        dict(
            name="pc_fp8_b96_s1",
            batch=96,
            S=1,
            I_s=256,
            clamp=10.0,
            topk_type=0,
            routed_format="fp8",
            shared_format="fp8",
            seed=201,
            id_dtype=torch.int64,
        ),
        dict(
            name="pc_fp8_b17_s1_type1",
            batch=17,
            S=1,
            I_s=256,
            clamp=None,
            topk_type=1,
            routed_format="fp8",
            shared_format="fp8",
            seed=202,
            id_dtype=torch.int32,
        ),
        dict(
            name="pc_fp4exp_b17_s1",
            batch=17,
            S=1,
            I_s=256,
            clamp=10.0,
            topk_type=0,
            routed_format="fp4_expanded_fp8",
            shared_format="fp4_expanded_fp8",
            seed=203,
            id_dtype=torch.int64,
        ),
        dict(
            name="dsv41_mixed_fp4r_fp8s_folded",
            batch=17,
            S=1,
            I_s=256,
            clamp=10.0,
            topk_type=0,
            kind="fp8",
            routed_format="fp4_expanded_fp8",
            shared_format="fp8",
            route_weight_scale=1.5,
            routed_scaling_factor=1.0,
            seed=204,
            id_dtype=torch.int32,
        ),
        dict(
            name="dsv41_mixed_fp4r_fp8s_external",
            batch=17,
            S=1,
            I_s=256,
            clamp=10.0,
            topk_type=0,
            kind="fp8",
            routed_format="fp4_expanded_fp8",
            shared_format="fp8",
            route_weight_scale=1.0,
            routed_scaling_factor=1.5,
            seed=205,
            id_dtype=torch.int64,
        ),
        dict(
            name="dsv41_mixed_bf16_external",
            batch=17,
            S=1,
            I_s=256,
            clamp=10.0,
            topk_type=0,
            kind="bf16",
            routed_format="fp4_expanded_fp8",
            shared_format="fp8",
            route_weight_scale=1.0,
            routed_scaling_factor=1.5,
            seed=206,
            id_dtype=torch.int64,
        ),
        dict(
            name="native_w4_bf16_b17_s1",
            batch=17,
            S=1,
            I_s=256,
            clamp=10.0,
            topk_type=0,
            kind="bf16",
            routed_format="fp4_packed",
            shared_format="fp8",
            seed=207,
            id_dtype=torch.int64,
        ),
        dict(
            name="native_w4_fp8_b5_s0_type1",
            batch=5,
            S=0,
            I_s=None,
            clamp=None,
            topk_type=1,
            routed_format="fp4_packed",
            shared_format="fp8",
            seed=208,
            id_dtype=torch.int32,
        ),
    ]


def _routes(batch, world, local_experts, seed, rank):
    rng = np.random.default_rng(seed + rank)
    total_experts = world * local_experts
    return np.stack(
        [rng.choice(total_experts, TOPK, replace=False) for _ in range(batch)]
    ).astype(np.int64)


def _check_flags(buffer, epoch, rank, world):
    torch.npu.synchronize()
    for stage in (STAGE_METADATA, STAGE_DISPATCH, STAGE_COMBINE):
        for peer in range(world):
            value = int(buffer.flags[buffer.flag_offset(stage, peer)].item())
            if peer == rank:
                if value != 0:
                    raise AssertionError(
                        f"[rank {rank}] stage {stage} self flag unexpectedly {value}"
                    )
            elif value != epoch:
                raise AssertionError(
                    f"[rank {rank}] stage {stage} peer {peer} flag {value} != epoch {epoch}"
                )


def _prepare_weights(rank, world, S, I_s, routed_format, shared_format, device):
    raw1, raw2 = make_weights(
        LOCAL_EXPERTS,
        HIDDEN,
        INTERMEDIATE,
        ROUTED_SEED + rank,
        native_fp8=routed_format == "fp8",
    )
    kwargs = dict(
        l1_weights=(torch.from_numpy(raw1[0].copy()), torch.from_numpy(raw1[1].copy())),
        l2_weights=(torch.from_numpy(raw2[0].copy()), torch.from_numpy(raw2[1].copy())),
        routed_format=routed_format,
        shared_format=shared_format,
    )
    if S > 0:
        sraw1, sraw2 = make_weights(
            S, HIDDEN, I_s, SHARED_SEED + rank, native_fp8=shared_format == "fp8"
        )
        kwargs["shared_l1_weights"] = (
            torch.from_numpy(sraw1[0].copy()),
            torch.from_numpy(sraw1[1].copy()),
        )
        kwargs["shared_l2_weights"] = (
            torch.from_numpy(sraw2[0].copy()),
            torch.from_numpy(sraw2[1].copy()),
        )
    prepared = prepare_weights_triton(**kwargs)
    fields = {}
    for name in (
        "w1_data",
        "w1_scale",
        "w2_data",
        "w2_scale",
        "shared_w1_data",
        "shared_w1_scale",
        "shared_w2_data",
        "shared_w2_scale",
    ):
        value = getattr(prepared, name)
        fields[name] = None if value is None else value.to(device)
    return PreparedWeights(
        format=prepared.format,
        routed_format=prepared.routed_format,
        shared_format=prepared.shared_format,
        **fields,
    )


def _cpu_golden(
    x_deq,
    routes,
    route_w,
    rank,
    world,
    S,
    I_s,
    clamp,
    topk_type,
    routed_format,
    shared_format,
    routed_scaling_factor=1.0,
):
    routed_fp8 = routed_format == "fp8"
    shared_fp8 = shared_format == "fp8"
    batch, topk = routes.shape
    slot_values = np.zeros((batch, topk, HIDDEN), dtype=np.float32)
    for owner in range(world):
        raw1, raw2 = make_weights(
            LOCAL_EXPERTS, HIDDEN, INTERMEDIATE,
            ROUTED_SEED + owner, native_fp8=routed_fp8,
        )
        for le in range(LOCAL_EXPERTS):
            expert = owner * LOCAL_EXPERTS + le
            token_idx, k_idx = np.where(routes == expert)
            if token_idx.size == 0:
                continue
            w1 = unpack_weight((raw1[0][le], raw1[1][le]), fp8=routed_fp8)
            w2 = unpack_weight((raw2[0][le], raw2[1][le]), fp8=routed_fp8)
            route_arg = route_w[token_idx, k_idx] if topk_type == 1 else None
            result = expert_forward(x_deq[token_idx], w1, w2, clamp, route_arg)
            if topk_type == 0:
                result = result * route_w[token_idx, k_idx][:, None]
            slot_values[token_idx, k_idx] = result
            del w1, w2
        del raw1, raw2
    acc = slot_values.sum(axis=1)
    if routed_scaling_factor != 1.0:
        acc = acc * np.float32(routed_scaling_factor)
    if S > 0:
        sraw1, sraw2 = make_weights(
            S, HIDDEN, I_s, SHARED_SEED + rank, native_fp8=shared_fp8
        )
        sw1 = np.stack(
            [unpack_weight((sraw1[0][s], sraw1[1][s]), fp8=shared_fp8) for s in range(S)]
        )
        sw2 = np.stack(
            [unpack_weight((sraw2[0][s], sraw2[1][s]), fp8=shared_fp8) for s in range(S)]
        )
        shared = shared_expert_forward(x_deq, sw1, sw2, clamp)
        for s in range(S):
            acc += shared[s]
    return bf16(acc)


def run(rank, world, buffer):
    for case in _cases():
        if case["name"] not in {
            n for n in os.environ.get("TRITON_M4_CASES", "").split(",") if n
        } and os.environ.get("TRITON_M4_CASES"):
            continue
        routed_format = case["routed_format"]
        shared_format = case["shared_format"]
        routed_scaling_factor = case.get("routed_scaling_factor", 1.0)
        route_weight_scale = case.get("route_weight_scale", 1.0)
        cfg = TritonPlanConfig(
            P=world,
            L=LOCAL_EXPERTS,
            H=HIDDEN,
            I=INTERMEDIATE,
            K=TOPK,
            E=world * LOCAL_EXPERTS,
            S=case["S"],
            B_cap=BATCH_CAP,
            shared_intermediate_hidden=case["I_s"],
            activation_clamp=case["clamp"],
            topk_weights_type=case["topk_type"],
            routed_scaling_factor=routed_scaling_factor,
        )
        batch = case["batch"]
        routes = _routes(batch, world, LOCAL_EXPERTS, case["seed"], rank)
        all_routes = m2._gather(routes)
        rng = np.random.default_rng(case["seed"] + 800 + rank)
        x_bf = bf16(rng.normal(0, 0.2, (batch, HIDDEN)).astype(np.float32))
        x_codes, x_scale = quantize_input(x_bf)
        x_deq = dequantize_input(x_codes, x_scale)
        if case.get("kind", "fp8") == "bf16":
            x_dev = torch.from_numpy(np.ascontiguousarray(x_bf)).to(buffer.device).to(torch.bfloat16)
            x_sf_dev = None
        else:
            x_dev = (
                torch.from_numpy(np.ascontiguousarray(x_codes))
                .to(buffer.device)
                .view(torch.float8_e4m3fn)
            )
            x_sf_dev = torch.from_numpy(np.ascontiguousarray(x_scale)).to(buffer.device)
        route_w = rng.normal(0, 1, (batch, TOPK)).astype(np.float32)
        route_w[0, 0] = 0.0
        if route_weight_scale != 1.0:
            route_w = route_w * np.float32(route_weight_scale)
        route_w_dev = torch.from_numpy(np.ascontiguousarray(route_w)).to(buffer.device)
        topk_dev = m2._device_topk(routes, buffer.device, dtype=case["id_dtype"])
        prepared = _prepare_weights(
            rank,
            world,
            case["S"],
            case["I_s"],
            routed_format,
            shared_format,
            buffer.device,
        )
        plan = FusedMegaMoEPlan(cfg, prepared, buffer=buffer)
        if not plan.use_parallel_scatter:
            raise AssertionError("M4 test expects parallel metadata scatter path")
        expected_format = (
            "mixed"
            if case["S"] > 0 and routed_format != shared_format
            else routed_format
        )
        if prepared.format != expected_format:
            raise AssertionError(
                f"prepared format {prepared.format} != {expected_format}"
            )
        if (
            prepared.routed_format != routed_format
            or prepared.shared_format != shared_format
        ):
            raise AssertionError(
                "prepared routed/shared formats differ from case configuration"
            )
        out = plan.forward(
            x_dev, x_sf_dev, topk_idx=topk_dev, topk_weights=route_w_dev
        )
        torch.npu.synchronize()
        _check_flags(buffer, buffer.epoch, rank, world)
        expected = _cpu_golden(
            x_deq,
            routes,
            route_w,
            rank,
            world,
            case["S"],
            case["I_s"],
            case["clamp"],
            case["topk_type"],
            routed_format,
            shared_format,
            routed_scaling_factor,
        )
        got = out.float().cpu().numpy()
        metrics = golden_error_metrics(got, expected)
        if not compare(got, expected)["passed"]:
            raise AssertionError(f"[rank {rank}] {case['name']} compare failed: {metrics}")
        if metrics["relative_rmse"] is None or metrics["relative_rmse"] >= 0.05:
            raise AssertionError(
                f"[rank {rank}] {case['name']} rel_rmse={metrics['relative_rmse']} metrics={metrics}"
            )
        expected_counts = np.zeros((LOCAL_EXPERTS,), dtype=np.int32)
        for source_routes in all_routes:
            for le in range(LOCAL_EXPERTS):
                expected_counts[le] += int(
                    np.sum(source_routes == rank * LOCAL_EXPERTS + le)
                )
        stats = torch.zeros((LOCAL_EXPERTS,), dtype=torch.int32, device=buffer.device)
        out2 = torch.empty_like(out)
        plan.forward(
            x_dev,
            x_sf_dev,
            out=out2,
            topk_idx=topk_dev,
            topk_weights=route_w_dev,
            cumulative_stats=stats,
        )
        torch.npu.synchronize()
        if not torch.equal(out.view(torch.int16), out2.view(torch.int16)):
            raise AssertionError(f"[rank {rank}] {case['name']} repeat changed output")
        m2._check_array(f"{case['name']}.stats", stats, expected_counts, rank)
        _check_flags(buffer, buffer.epoch, rank, world)
        dist.barrier()
        if rank == 0:
            print(
                f"[M4 {case['name']}] rank0 rel_rmse={metrics['relative_rmse']:.6f} PASS",
                flush=True,
            )
    if rank == 0:
        print("[M4] PASS", flush=True)


def main():
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world != 4:
        raise ValueError(f"M4 validation is EP4-only, got world={world}")
    torch.npu.set_device(local_rank)
    if not dist.is_initialized():
        dist.init_process_group(backend="gloo", rank=rank, world_size=world)
    cfg = TritonPlanConfig(
        P=world,
        L=LOCAL_EXPERTS,
        H=HIDDEN,
        I=INTERMEDIATE,
        K=TOPK,
        E=world * LOCAL_EXPERTS,
        S=0,
        B_cap=BATCH_CAP,
    )
    buffer = TritonSymmBuffer(dist.group.WORLD, cfg)
    try:
        if rank == 0:
            print(
                f"[M4] world={world} H={HIDDEN} I={INTERMEDIATE} K={TOPK} "
                f"B_cap={BATCH_CAP} heap={buffer.heap_bytes} dev={buffer.device}",
                flush=True,
            )
        run(rank, world, buffer)
        dist.barrier()
        if rank == 0:
            print(f"[M4] ALL PASS world={world}", flush=True)
    finally:
        try:
            dist.barrier()
        except Exception:
            pass
        buffer.destroy()
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
