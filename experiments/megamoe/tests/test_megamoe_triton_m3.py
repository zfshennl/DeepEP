# Copyright (c) 2026, DeepEP contributors
"""M3 partial EP4 validation of target-shape fused W8A8 MegaMoE.

Only EP4 is available in this environment, so the target model's hidden /
intermediate / top-k geometry and shared-expert configuration are exercised
with a reduced expert count (global E = world * local_experts) and small batch.
The full EP16/EP32 target capacity checks live in the CPU suite; this script
validates kernel numerics, stats, repeated calls, flags, B switching, empty
batch and the single-kernel profiler gate on real NPUs.

One ACLSHMEM session (and therefore one buffer geometry) is created per
process.  Select the target family with ``TRITON_M3_SHAPE``:

    deepseek_v4_pro   (H=7168, I=3072, K=6; S=0 and S=1)
    ep32_bs96         (H=5120, I=2304, K=6; S=1 clamp=10 and S=0)

Run with four cards:

    ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 ASH_MASTER_PORT=29800 \
    PYTHONPATH=... torchrun --standalone --nproc_per_node=4 \
        experiments/megamoe/tests/test_megamoe_triton_m3.py
"""

from __future__ import annotations

import csv
import os
from pathlib import Path
import sys
import tempfile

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


ROUTED_SEED = 3101
SHARED_SEED = 130001

SHAPES = {
    "deepseek_v4_pro": dict(
        H=7168,
        I=3072,
        K=6,
        B_cap=8,
        cases=[
            dict(
                name="deepseek_s0_fp8_b4",
                batch=4,
                S=0,
                I_s=None,
                clamp=None,
                kind="fp8",
                topk_type=0,
                seed=71,
                id_dtype=torch.int64,
            ),
            dict(
                name="deepseek_s1_fp8_b4_clamp10",
                batch=4,
                S=1,
                I_s=3072,
                clamp=10.0,
                kind="fp8",
                topk_type=0,
                seed=72,
                id_dtype=torch.int64,
            ),
            dict(
                name="deepseek_s1_bf16_b1",
                batch=1,
                S=1,
                I_s=3072,
                clamp=None,
                kind="bf16",
                topk_type=1,
                seed=73,
                id_dtype=torch.int32,
            ),
            dict(
                name="deepseek_s1_fp8_b0_empty",
                batch=0,
                S=1,
                I_s=3072,
                clamp=None,
                kind="fp8",
                topk_type=0,
                seed=74,
                id_dtype=torch.int64,
            ),
        ],
    ),
    "ep32_bs96": dict(
        H=5120,
        I=2304,
        K=6,
        B_cap=8,
        cases=[
            dict(
                name="ep32_s1_fp8_b4_clamp10",
                batch=4,
                S=1,
                I_s=2304,
                clamp=10.0,
                kind="fp8",
                topk_type=0,
                seed=81,
                id_dtype=torch.int64,
            ),
            dict(
                name="ep32_s0_fp8_b4",
                batch=4,
                S=0,
                I_s=None,
                clamp=None,
                kind="fp8",
                topk_type=0,
                seed=82,
                id_dtype=torch.int64,
            ),
        ],
    ),
}


def _kernel_rows(directory):
    names = []
    for path in sorted(Path(directory).rglob("kernel_details*.csv")):
        with path.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            for row in reader:
                row = {key.strip(): value for key, value in row.items() if key is not None}
                name = " ".join(
                    row.get(key, "") for key in ("Name", "Type", "Kernel Name")
                ).strip()
                names.append(name)
    return names


def _profiled_forward(plan, args, kwargs, rank, label):
    directory = tempfile.mkdtemp(prefix=f"m3_prof_r{rank}_", dir="/tmp/opencode")
    profiler = torch_npu.profiler
    experimental = profiler._ExperimentalConfig(
        export_type=profiler.ExportType.Text,
        profiler_level=profiler.ProfilerLevel.Level1,
        data_simplification=False,
    )
    with profiler.profile(
        activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
        on_trace_ready=profiler.tensorboard_trace_handler(str(directory)),
        experimental_config=experimental,
    ) as prof:
        out = plan.forward(*args, **kwargs)
        torch.npu.synchronize()
        prof.step()
    rows = _kernel_rows(directory)
    print(f"[M3 profile {label} rank {rank}] kernels={len(rows)} names={rows}", flush=True)
    if len(rows) != 1:
        raise AssertionError(
            f"[rank {rank}] expected exactly 1 device kernel, got {len(rows)}: {rows}"
        )
    normalized = rows[0].replace("_", "").lower()
    if "fusedmegamoe" not in normalized:
        raise AssertionError(f"[rank {rank}] unexpected kernel name {rows[0]!r}")
    return out


def _check_fused_flags(buffer, epoch, rank, world):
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


def _routes(batch, topk, world, local_experts, seed, rank):
    rng = np.random.default_rng(seed + rank)
    total_experts = world * local_experts
    if batch == 0:
        return np.zeros((0, topk), dtype=np.int64)
    return np.stack(
        [rng.choice(total_experts, topk, replace=False) for _ in range(batch)]
    ).astype(np.int64)


def _prepare_device_weights(rank, H, inter, S, I_s, device, local_experts):
    raw1, raw2 = make_weights(local_experts, H, inter, ROUTED_SEED + rank, native_fp8=True)
    kwargs = dict(
        l1_weights=(
            torch.from_numpy(raw1[0].copy()),
            torch.from_numpy(raw1[1].copy()),
        ),
        l2_weights=(
            torch.from_numpy(raw2[0].copy()),
            torch.from_numpy(raw2[1].copy()),
        ),
    )
    if S > 0:
        sraw1, sraw2 = make_weights(S, H, I_s, SHARED_SEED + rank, native_fp8=True)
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
    return PreparedWeights(format=prepared.format, **fields)


def _cpu_golden(
    x_deq,
    routes,
    route_w,
    rank,
    world,
    local_experts,
    H,
    inter,
    S,
    I_s,
    clamp,
    topk_type,
):
    batch, topk = routes.shape
    slot_values = np.zeros((batch, topk, H), dtype=np.float32)
    for owner in range(world):
        raw1, raw2 = make_weights(
            local_experts, H, inter, ROUTED_SEED + owner, native_fp8=True
        )
        for le in range(local_experts):
            expert = owner * local_experts + le
            token_idx, k_idx = np.where(routes == expert)
            if token_idx.size == 0:
                continue
            w1 = unpack_weight((raw1[0][le], raw1[1][le]), fp8=True)
            w2 = unpack_weight((raw2[0][le], raw2[1][le]), fp8=True)
            route_arg = route_w[token_idx, k_idx] if topk_type == 1 else None
            result = expert_forward(x_deq[token_idx], w1, w2, clamp, route_arg)
            if topk_type == 0:
                result = result * route_w[token_idx, k_idx][:, None]
            slot_values[token_idx, k_idx] = result
            del w1, w2
        del raw1, raw2
    acc = np.zeros((batch, H), dtype=np.float32)
    for k in range(topk):
        acc += slot_values[:, k, :]
    if S > 0:
        sraw1, sraw2 = make_weights(S, H, I_s, SHARED_SEED + rank, native_fp8=True)
        sw1 = np.stack(
            [unpack_weight((sraw1[0][s], sraw1[1][s]), fp8=True) for s in range(S)]
        )
        sw2 = np.stack(
            [unpack_weight((sraw2[0][s], sraw2[1][s]), fp8=True) for s in range(S)]
        )
        shared = shared_expert_forward(x_deq, sw1, sw2, clamp)
        for s in range(S):
            acc += shared[s]
    return bf16(acc)


def test_m3(rank, world, local_experts, buffer, shape_name, H, inter, K, cases):
    for case_index, case in enumerate(cases):
        cfg = TritonPlanConfig(
            P=world,
            L=local_experts,
            H=H,
            I=inter,
            K=K,
            E=world * local_experts,
            S=case["S"],
            B_cap=int(buffer.batch_capacity),
            shared_intermediate_hidden=case["I_s"],
            activation_clamp=case["clamp"],
            topk_weights_type=case["topk_type"],
        )
        batch = case["batch"]
        routes = _routes(batch, K, world, local_experts, case["seed"], rank)
        all_routes = m2._gather(routes)
        rng = np.random.default_rng(case["seed"] + 500 + rank)
        x_bf = bf16(rng.normal(0, 0.2, (batch, H)).astype(np.float32))
        x_codes, x_scale = quantize_input(x_bf)
        x_deq = dequantize_input(x_codes, x_scale)
        if case["kind"] == "bf16":
            x_dev = (
                torch.from_numpy(np.ascontiguousarray(x_bf))
                .to(buffer.device)
                .to(torch.bfloat16)
            )
            x_sf_dev = None
        else:
            x_dev = (
                torch.from_numpy(np.ascontiguousarray(x_codes))
                .to(buffer.device)
                .view(torch.float8_e4m3fn)
            )
            x_sf_dev = torch.from_numpy(np.ascontiguousarray(x_scale)).to(buffer.device)
        route_w = rng.normal(0, 1, (batch, K)).astype(np.float32)
        if batch > 0:
            route_w[0, 0] = 0.0
        route_w_dev = torch.from_numpy(np.ascontiguousarray(route_w)).to(buffer.device)
        topk_dev = m2._device_topk(routes, buffer.device, dtype=case["id_dtype"])

        prepared = _prepare_device_weights(
            rank, H, inter, case["S"], case["I_s"], buffer.device, local_experts
        )
        plan = FusedMegaMoEPlan(cfg, prepared, buffer=buffer)
        epoch_before = buffer.epoch
        out = plan.forward(
            x_dev, x_sf_dev, topk_idx=topk_dev, topk_weights=route_w_dev
        )
        torch.npu.synchronize()
        if buffer.epoch != epoch_before + 1:
            raise AssertionError(
                f"forward advanced epoch by {buffer.epoch - epoch_before}"
            )
        _check_fused_flags(buffer, buffer.epoch, rank, world)
        got = out.float().cpu().numpy()
        if batch > 0:
            expected = _cpu_golden(
                x_deq,
                routes,
                route_w,
                rank,
                world,
                local_experts,
                H,
                inter,
                case["S"],
                case["I_s"],
                case["clamp"],
                case["topk_type"],
            )
            metrics = golden_error_metrics(got, expected)
            if not compare(got, expected)["passed"]:
                raise AssertionError(
                    f"[rank {rank}] {case['name']} compare failed: {metrics}"
                )
            if metrics["relative_rmse"] is None or metrics["relative_rmse"] >= 0.05:
                raise AssertionError(
                    f"[rank {rank}] {case['name']} rel_rmse={metrics['relative_rmse']} metrics={metrics}"
                )
        else:
            if tuple(out.shape) != (0, H):
                raise AssertionError(f"[rank {rank}] empty output shape {tuple(out.shape)}")
            metrics = {"relative_rmse": 0.0}

        expected_counts = np.zeros((local_experts,), dtype=np.int32)
        for source_routes in all_routes:
            for le in range(local_experts):
                expected_counts[le] += int(
                    np.sum(source_routes == rank * local_experts + le)
                )
        stats = torch.zeros((local_experts,), dtype=torch.int32, device=buffer.device)
        out2 = torch.empty_like(out)
        replay_kwargs = dict(
            out=out2,
            topk_idx=topk_dev,
            topk_weights=route_w_dev,
            cumulative_stats=stats,
        )
        do_profile = (
            os.environ.get("TRITON_M3_PROFILE", "1") == "1" and case_index == 0
        )
        if do_profile:
            _profiled_forward(
                plan, (x_dev, x_sf_dev), replay_kwargs, rank, case["name"]
            )
        else:
            plan.forward(x_dev, x_sf_dev, **replay_kwargs)
        torch.npu.synchronize()
        if batch > 0 and not torch.equal(out.view(torch.int16), out2.view(torch.int16)):
            raise AssertionError(f"[rank {rank}] {case['name']} repeat changed output")
        m2._check_array(f"{case['name']}.stats", stats, expected_counts, rank)
        _check_fused_flags(buffer, buffer.epoch, rank, world)
        dist.barrier()
        if rank == 0:
            print(
                f"[M3 {shape_name} {case['name']}] rank0 rel_rmse={metrics['relative_rmse']:.6f} PASS",
                flush=True,
            )
    if rank == 0:
        print(f"[M3 {shape_name}] PASS", flush=True)


def main():
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    shape_name = os.environ.get("TRITON_M3_SHAPE", "deepseek_v4_pro")
    if shape_name not in SHAPES:
        raise ValueError(f"unknown TRITON_M3_SHAPE={shape_name!r}; expected {sorted(SHAPES)}")
    shape = SHAPES[shape_name]
    if world != 4:
        raise ValueError(f"M3 partial validation is EP4-only, got world={world}")
    torch.npu.set_device(local_rank)
    if not dist.is_initialized():
        dist.init_process_group(backend="gloo", rank=rank, world_size=world)
    local_experts = 2
    H, inter, K = shape["H"], shape["I"], shape["K"]
    b_cap = int(os.environ.get("TRITON_M3_B_CAP", str(shape["B_cap"])))
    cfg = TritonPlanConfig(
        P=world,
        L=local_experts,
        H=H,
        I=inter,
        K=K,
        E=world * local_experts,
        S=0,
        B_cap=b_cap,
    )
    buffer = TritonSymmBuffer(dist.group.WORLD, cfg)
    capacity = cfg.capacity_report()
    try:
        if rank == 0:
            print(
                f"[M3] shape={shape_name} world={world} local_experts={local_experts} "
                f"H={H} I={inter} K={K} B_cap={b_cap} heap={buffer.heap_bytes} "
                f"local={int(capacity['local_total_bytes'])} dev={buffer.device}",
                flush=True,
            )
        selected = {n for n in os.environ.get("TRITON_M3_CASES", "").split(",") if n}
        cases = [c for c in shape["cases"] if not selected or c["name"] in selected]
        test_m3(rank, world, local_experts, buffer, shape_name, H, inter, K, cases)
        dist.barrier()
        if rank == 0:
            print(f"[M3] ALL PASS shape={shape_name} world={world}", flush=True)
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
