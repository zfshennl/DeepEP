# Copyright (c) 2026, DeepEP contributors
"""M2.5 single-launch fused W8A8 MegaMoE distributed test.

Run with four cards (or eight) through torchrun; initializes ACLSHMEM once per
process and reuses one symmetric buffer across cases:

    ASCEND_RT_VISIBLE_DEVICES=0,1,5,6 ASH_MASTER_PORT=29700 \
    PYTHONPATH=... torchrun --standalone --nproc_per_node=4 \
        experiments/megamoe/tests/test_megamoe_triton_fused.py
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
TESTS = Path(__file__).resolve().parent
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import torch_npu  # noqa: E402, F401

from deep_ep_experimental.megamoe.golden import compare  # noqa: E402
from deep_ep_experimental.megamoe.reference import (  # noqa: E402
    bf16,
    dequantize_input,
    error_metrics as golden_error_metrics,
    quantize_input,
    unpack_weight,
)
from deep_ep_experimental.megamoe_triton import (  # noqa: E402
    STAGE_COMBINE,
    STAGE_DISPATCH,
    STAGE_METADATA,
    FusedMegaMoEPlan,
    TritonMegaMoEPlan,
    TritonPlanConfig,
    TritonSymmBuffer,
)

import test_megamoe_triton_comm as m2  # noqa: E402


BATCH_CAP = m2.BATCH_CAP
HIDDEN = m2.HIDDEN
INTERMEDIATE = m2.INTERMEDIATE
TOPK = m2.TOPK


def _fused_cases():
    return [
        dict(
            name="s0_bf16_b17",
            batch=17,
            S=0,
            I_s=None,
            clamp=None,
            kind="bf16",
            topk_type=0,
            routing="random",
            seed=41,
            id_dtype=torch.int64,
        ),
        dict(
            name="s1_fp8_b1_clamp0",
            batch=1,
            S=1,
            I_s=256,
            clamp=0.0,
            kind="fp8",
            topk_type=0,
            routing="random",
            seed=42,
            id_dtype=torch.int32,
        ),
        dict(
            name="s2_fp8_b96_clamp10_is384",
            batch=96,
            S=2,
            I_s=384,
            clamp=10.0,
            kind="fp8",
            topk_type=0,
            routing="random",
            seed=43,
            id_dtype=torch.int64,
        ),
        dict(
            name="s1_fp8_b5_type1_is128",
            batch=5,
            S=1,
            I_s=128,
            clamp=None,
            kind="fp8",
            topk_type=1,
            routing="random",
            seed=44,
            id_dtype=torch.int64,
        ),
        dict(
            name="s0_fp8_b0_empty",
            batch=0,
            S=0,
            I_s=None,
            clamp=None,
            kind="fp8",
            topk_type=0,
            routing="random",
            seed=45,
            id_dtype=torch.int64,
        ),
        dict(
            name="s1_skewed_b17",
            batch=17,
            S=1,
            I_s=256,
            clamp=None,
            kind="fp8",
            topk_type=0,
            routing="skewed",
            seed=46,
            id_dtype=torch.int32,
        ),
        dict(
            name="s1_local_b5",
            batch=5,
            S=1,
            I_s=128,
            clamp=10.0,
            kind="fp8",
            topk_type=0,
            routing="local",
            seed=47,
            id_dtype=torch.int64,
        ),
        dict(
            name="s2_remote_b5",
            batch=5,
            S=2,
            I_s=128,
            clamp=None,
            kind="bf16",
            topk_type=1,
            routing="remote",
            seed=48,
            id_dtype=torch.int64,
        ),
        dict(
            name="s1_fp8_b5_is96_tail",
            batch=5,
            S=1,
            I_s=96,
            clamp=10.0,
            kind="fp8",
            topk_type=0,
            routing="random",
            seed=49,
            id_dtype=torch.int64,
        ),
        dict(
            name="s0_native_w4_bf16_b17",
            batch=17,
            S=0,
            I_s=None,
            clamp=None,
            kind="bf16",
            topk_type=0,
            routing="random",
            seed=50,
            id_dtype=torch.int64,
            routed_format="fp4_packed",
        ),
        dict(
            name="s1_native_w4_fp8_b5",
            batch=5,
            S=1,
            I_s=256,
            clamp=10.0,
            kind="fp8",
            topk_type=0,
            routing="random",
            seed=51,
            id_dtype=torch.int32,
            routed_format="fp4_packed",
        ),
        dict(
            name="s1_native_w4_fp8_b96",
            batch=96,
            S=1,
            I_s=256,
            clamp=10.0,
            kind="fp8",
            topk_type=0,
            routing="random",
            seed=52,
            id_dtype=torch.int64,
            routed_format="fp4_packed",
        ),
    ]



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


def _profiled_forward(plan, args, kwargs, rank):
    directory = tempfile.mkdtemp(prefix=f"fused_prof_r{rank}_", dir="/tmp/opencode")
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
    print(f"[M2.5 profile rank {rank}] kernels={len(rows)} names={rows}", flush=True)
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


def test_fused_pipeline(rank, world, local_experts, buffer, fixtures):
    selected = os.environ.get("TRITON_FUSED_CASES", "")
    names = {n for n in selected.split(",") if n}
    for case in _fused_cases():
        if names and case["name"] not in names:
            continue
        cfg = TritonPlanConfig(
            P=world,
            L=local_experts,
            H=HIDDEN,
            I=INTERMEDIATE,
            K=TOPK,
            E=world * local_experts,
            S=case["S"],
            B_cap=BATCH_CAP,
            shared_intermediate_hidden=case["I_s"],
            activation_clamp=case["clamp"],
            topk_weights_type=case["topk_type"],
        )
        batch = case["batch"]
        if batch == 0:
            routes = np.zeros((0, TOPK), dtype=np.int64)
        else:
            routes = m2._routes(
                rank, world, local_experts, batch, TOPK, case["routing"], case["seed"]
            )
            if routes is None:
                continue
        all_routes = m2._gather(routes)
        rng = np.random.default_rng(case["seed"] + 300 + rank)
        x_bf = bf16(rng.normal(0, 0.2, (batch, HIDDEN)).astype(np.float32))
        x_codes, x_scale = quantize_input(x_bf)
        x_deq = dequantize_input(x_codes, x_scale)
        if case["kind"] == "bf16":
            x_dev = torch.from_numpy(np.ascontiguousarray(x_bf)).to(buffer.device).to(torch.bfloat16)
            x_sf_dev = None
        else:
            x_dev = (
                torch.from_numpy(np.ascontiguousarray(x_codes))
                .to(buffer.device)
                .view(torch.float8_e4m3fn)
            )
            x_sf_dev = torch.from_numpy(np.ascontiguousarray(x_scale)).to(buffer.device)
        weights = rng.normal(0, 1, (batch, TOPK)).astype(np.float32)
        if batch > 0:
            weights[0, 0] = 0.0
        weights_dev = torch.from_numpy(np.ascontiguousarray(weights)).to(buffer.device)
        topk_dev = m2._device_topk(routes, buffer.device, dtype=case["id_dtype"])

        if case["I_s"] is not None and int(case["I_s"]) % 64:
            # make_weights' packed-scale fixture assumes K % 64; build an
            # explicit %32 tail fixture to exercise the fused K-tail mask.
            key = (rank, HIDDEN, int(case["I_s"]), int(case["S"]))
            if key not in fixtures._shared_raw:
                w_rng = np.random.default_rng(case["seed"] + 900 + rank)
                s_count, i_s = int(case["S"]), int(case["I_s"])
                r1_data = w_rng.integers(48, 80, (s_count, 2 * i_s, HIDDEN), dtype=np.uint8)
                r1_data |= w_rng.integers(0, 2, r1_data.shape, dtype=np.uint8) << 7
                r1_scale = w_rng.integers(124, 128, (s_count, 2 * i_s, HIDDEN // 32), dtype=np.uint8)
                r2_data = w_rng.integers(48, 80, (s_count, HIDDEN, i_s), dtype=np.uint8)
                r2_data |= w_rng.integers(0, 2, r2_data.shape, dtype=np.uint8) << 7
                r2_scale = w_rng.integers(124, 128, (s_count, HIDDEN, i_s // 32), dtype=np.uint8)
                fixtures._shared_raw[key] = ((r1_data, r1_scale), (r2_data, r2_scale))
                fixtures._shared_unpacked[key] = (
                    np.stack(
                        [unpack_weight((r1_data[s], r1_scale[s]), fp8=True) for s in range(s_count)]
                    ),
                    np.stack(
                        [unpack_weight((r2_data[s], r2_scale[s]), fp8=True) for s in range(s_count)]
                    ),
                )
        routed_format = case.get("routed_format", "fp8")
        prepared = m2._prepare_device_weights(
            rank, world, local_experts, HIDDEN, INTERMEDIATE, cfg, fixtures,
            routed_format=routed_format, shared_format="fp8",
        )
        if case["name"] == "s1_fp8_b1_clamp0":
            plan = TritonMegaMoEPlan(cfg, prepared, buffer=buffer, single_kernel=True)
        else:
            plan = FusedMegaMoEPlan(cfg, prepared, buffer=buffer)
        epoch_before = buffer.epoch
        out = plan.forward(x_dev, x_sf_dev, topk_idx=topk_dev, topk_weights=weights_dev)
        torch.npu.synchronize()
        if buffer.epoch != epoch_before + 1:
            raise AssertionError(
                f"fused forward advanced epoch by {buffer.epoch - epoch_before}"
            )
        _check_fused_flags(buffer, buffer.epoch, rank, world)
        got = out.float().cpu().numpy()
        if batch > 0:
            expected = m2._pipeline_cpu_golden(
                x_deq, routes, weights, rank, world, local_experts, HIDDEN, cfg, fixtures,
                routed_format=routed_format,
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
            if tuple(out.shape) != (0, HIDDEN):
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
            topk_weights=weights_dev,
            cumulative_stats=stats,
        )
        do_profile = os.environ.get("TRITON_FUSED_PROFILE", "1") == "1" and case["name"] == "s0_bf16_b17"
        if do_profile:
            _profiled_forward(plan, (x_dev, x_sf_dev), replay_kwargs, rank)
        else:
            plan.forward(x_dev, x_sf_dev, **replay_kwargs)
        torch.npu.synchronize()
        if not torch.equal(out.view(torch.int16), out2.view(torch.int16)):
            raise AssertionError(f"[rank {rank}] {case['name']} repeat changed output")
        m2._check_array(f"{case['name']}.stats", stats, expected_counts, rank)
        _check_fused_flags(buffer, buffer.epoch, rank, world)
        dist.barrier()
        if rank == 0:
            print(
                f"[M2.5 fused {case['name']}] rank0 rel_rmse={metrics['relative_rmse']:.6f} PASS",
                flush=True,
            )
    if rank == 0:
        print("[M2.5 fused] PASS", flush=True)


def main():
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.npu.set_device(local_rank)
    if not dist.is_initialized():
        dist.init_process_group(backend="gloo", rank=rank, world_size=world)
    local_experts = max(1, 8 // world) if world <= 8 else 2
    if 8 % world:
        local_experts = 2
    cfg = TritonPlanConfig(
        P=world,
        L=local_experts,
        H=HIDDEN,
        I=INTERMEDIATE,
        K=TOPK,
        E=world * local_experts,
        S=0,
        B_cap=BATCH_CAP,
    )
    fixtures = m2._PipelineFixtures(rank, world, local_experts)
    buffer = TritonSymmBuffer(dist.group.WORLD, cfg)
    try:
        if rank == 0:
            print(
                f"[M2.5] world={world} local_experts={local_experts} heap={buffer.heap_bytes} dev={buffer.device}",
                flush=True,
            )
        test_fused_pipeline(rank, world, local_experts, buffer, fixtures)
        dist.barrier()
        if rank == 0:
            print(f"[M2.5] ALL PASS world={world}", flush=True)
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
