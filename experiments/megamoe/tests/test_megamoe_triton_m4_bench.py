# Copyright (c) 2026, DeepEP contributors
"""EP4 latency benchmark for the single fused W8A8 MegaMoE kernel.

This is a development benchmark (not a correctness gate): it builds one
ACLSHMEM buffer, prepares weights once per case, warms up and times repeated
single-kernel forwards on four ranks.  Use it for M4 optimization A/B runs.
"""

from __future__ import annotations

import os
from pathlib import Path
import statistics
import sys
import time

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

from deep_ep_experimental.megamoe.reference import (  # noqa: E402
    bf16,
    make_weights,
    quantize_input,
)
from deep_ep_experimental.megamoe_triton import (  # noqa: E402
    FusedMegaMoEPlan,
    PreparedWeights,
    TritonPlanConfig,
    TritonSymmBuffer,
    prepare_weights_triton,
)

import test_megamoe_triton_comm as m2  # noqa: E402

ROUTED_SEED = 4201
SHARED_SEED = 140001

SHAPES = {
    "smoke": dict(
        H=1024,
        I=256,
        K=2,
        B_cap=96,
        cases=[
            dict(
                name="s0_fp8_b96",
                batch=96,
                S=0,
                I_s=None,
                clamp=None,
                topk_type=0,
                routing="random",
                seed=101,
                id_dtype=torch.int64,
            ),
            dict(
                name="s1_fp8_b96_clamp10_is256",
                batch=96,
                S=1,
                I_s=256,
                clamp=10.0,
                topk_type=0,
                routing="random",
                seed=102,
                id_dtype=torch.int64,
            ),
            dict(
                name="s1_fp8_b17_type1_is128",
                batch=17,
                S=1,
                I_s=128,
                clamp=None,
                topk_type=1,
                routing="random",
                seed=103,
                id_dtype=torch.int64,
            ),
            dict(
                name="s1_fp8_b1",
                batch=1,
                S=1,
                I_s=256,
                clamp=None,
                topk_type=0,
                routing="random",
                seed=104,
                id_dtype=torch.int64,
            ),
        ],
    ),
    "target": dict(
        H=5120,
        I=2304,
        K=6,
        B_cap=16,
        cases=[
            dict(
                name="s1_fp8_b16_clamp10",
                batch=16,
                S=1,
                I_s=2304,
                clamp=10.0,
                topk_type=0,
                routing="random",
                seed=111,
                id_dtype=torch.int64,
            ),
            dict(
                name="s0_fp8_b16",
                batch=16,
                S=0,
                I_s=None,
                clamp=None,
                topk_type=0,
                routing="random",
                seed=112,
                id_dtype=torch.int64,
            ),
        ],
    ),
}


def _prepare_device(rank, world, local_experts, H, inter, S, I_s, device):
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


def main():
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world != 4:
        raise ValueError(f"M4 benchmark is EP4-only, got world={world}")
    torch.npu.set_device(local_rank)
    if not dist.is_initialized():
        dist.init_process_group(backend="gloo", rank=rank, world_size=world)
    local_experts = 2
    shape_name = os.environ.get("TRITON_BENCH_SHAPE", "smoke")
    if shape_name not in SHAPES:
        raise ValueError(f"unknown TRITON_BENCH_SHAPE={shape_name!r}; expected {sorted(SHAPES)}")
    shape = SHAPES[shape_name]
    HIDDEN, INTERMEDIATE, TOPK, BATCH_CAP = (
        shape["H"], shape["I"], shape["K"], shape["B_cap"],
    )
    cfg_buffer = TritonPlanConfig(
        P=world,
        L=local_experts,
        H=HIDDEN,
        I=INTERMEDIATE,
        K=TOPK,
        E=world * local_experts,
        S=0,
        B_cap=BATCH_CAP,
    )
    buffer = TritonSymmBuffer(dist.group.WORLD, cfg_buffer)
    iters = int(os.environ.get("TRITON_BENCH_ITERS", "20"))
    warmup = int(os.environ.get("TRITON_BENCH_WARMUP", "5"))
    selected = {n for n in os.environ.get("TRITON_BENCH_CASES", "").split(",") if n}
    if rank == 0:
        print(
            f"[M4 bench shape={shape_name}] H={HIDDEN} I={INTERMEDIATE} K={TOPK} B_cap={BATCH_CAP}",
            flush=True,
        )
    try:
        for case in shape["cases"]:
            if selected and case["name"] not in selected:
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
            routes = m2._routes(
                rank,
                world,
                local_experts,
                batch,
                TOPK,
                case["routing"],
                case["seed"],
            )
            rng = np.random.default_rng(case["seed"] + 700 + rank)
            x_bf = bf16(rng.normal(0, 0.2, (batch, HIDDEN)).astype(np.float32))
            x_codes, x_scale = quantize_input(x_bf)
            x_dev = (
                torch.from_numpy(np.ascontiguousarray(x_codes))
                .to(buffer.device)
                .view(torch.float8_e4m3fn)
            )
            x_sf = torch.from_numpy(np.ascontiguousarray(x_scale)).to(buffer.device)
            weights = rng.normal(0, 1, (batch, TOPK)).astype(np.float32)
            if batch > 0:
                weights[0, 0] = 0.0
            weights_dev = torch.from_numpy(np.ascontiguousarray(weights)).to(buffer.device)
            topk_dev = m2._device_topk(routes, buffer.device, dtype=case["id_dtype"])
            prepared = _prepare_device(
                rank,
                world,
                local_experts,
                HIDDEN,
                INTERMEDIATE,
                case["S"],
                case["I_s"],
                buffer.device,
            )
            plan = FusedMegaMoEPlan(cfg, prepared, buffer=buffer)
            out = torch.empty((batch, HIDDEN), dtype=torch.bfloat16, device=buffer.device)
            for _ in range(warmup):
                plan.forward(
                    x_dev,
                    x_sf,
                    out=out,
                    topk_idx=topk_dev,
                    topk_weights=weights_dev,
                )
            torch.npu.synchronize()
            dist.barrier()
            wall_samples = []
            event_samples = []
            for _ in range(3):
                dist.barrier()
                start_event = torch.npu.Event(enable_timing=True)
                end_event = torch.npu.Event(enable_timing=True)
                torch.npu.synchronize()
                start = time.perf_counter()
                start_event.record()
                for _ in range(iters):
                    plan.forward(
                        x_dev,
                        x_sf,
                        out=out,
                        topk_idx=topk_dev,
                        topk_weights=weights_dev,
                    )
                end_event.record()
                torch.npu.synchronize()
                wall_samples.append((time.perf_counter() - start) * 1e3 / iters)
                event_samples.append(start_event.elapsed_time(end_event) / iters)
            if rank == 0:
                print(
                    f"[M4 bench {case['name']}] wall={statistics.median(wall_samples):.3f} ms "
                    f"event={statistics.median(event_samples):.3f} ms "
                    f"event_all={[round(x, 3) for x in event_samples]} iters={iters}",
                    flush=True,
                )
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
