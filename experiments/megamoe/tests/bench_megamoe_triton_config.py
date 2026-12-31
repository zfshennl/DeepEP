# Copyright (c) 2026, DeepEP contributors
"""EP8 latency + phase breakdown benchmark for MegaMoE Triton configs.

Default target:
  /home/shenzhaofeng/megamoe/configs/ep64_ll_a8w4_e384.json  (E=384 -> L=48 on 8 ranks)
  /home/shenzhaofeng/megamoe/configs/ep64_ll_a8w4_e448.json  (E=448 -> L=56 on 8 ranks)

The full model geometry from the JSON config is kept unchanged
(H=5120, I=2304, K=6, S=1, clamp=10, deepll-a8w4 prepared weight layout).
``B_cap`` is the maximum requested batch size so both bs values share one
symmetric buffer.  Weight preparation is done outside the timed region in the
exact prepared native W4A8 layout consumed by the kernel by default:
routed packed E2M1 ``Weight4BitnZ`` ``[E,K/32,N/16,16,16]`` uint8 + N-major
E8M0 scales (``--routed-format fp4_packed``), shared FP8
``[E,K,N]``.  ``--routed-format fp4_expanded_fp8`` keeps the old offline
expanded W8A8 comparison layout.  The LL specializations (packed combine and
adaptive-M Linear2 tails) are enabled by default; pass ``--no-low-latency`` to
compare the legacy layout.

Run (8 cards, one config per torchrun process because ACLSHMEM sessions are
one-per-process):
  ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \\
    PYTHONPATH=/home/shenzhaofeng/DeepEP:/home/shenzhaofeng/DeepEP/experiments/megamoe/python \\
    torchrun --standalone --nproc_per_node=8 \\
    experiments/megamoe/tests/bench_megamoe_triton_config.py \\
    --config /home/shenzhaofeng/megamoe/configs/ep64_ll_a8w4_e384.json \\
    --bs 256,1024 --warmup 10 --iters 30 --rounds 3

  # E56 (L=56 on 8 ranks):
  ... --config /home/shenzhaofeng/megamoe/configs/ep64_ll_a8w4_e448.json ...

Phase breakdown is measured with an internal diagnostic cutoff
(``FusedMegaMoEPlan._profile_limit``): each cutoff runs the kernel up to a
phase boundary and the difference of cumulative NPU Event times gives that
phase's latency.  Timing is diagnostic and separate from the steady-state
forward measurements.
"""

from __future__ import annotations

import argparse
import json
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

from deep_ep_experimental.megamoe_triton import (  # noqa: E402
    FusedMegaMoEPlan,
    PreparedWeights,
    TritonPlanConfig,
    TritonSymmBuffer,
)

DEFAULT_CONFIGS = (
    "/home/shenzhaofeng/megamoe/configs/ep64_ll_a8w4_e384.json",
    "/home/shenzhaofeng/megamoe/configs/ep64_ll_a8w4_e448.json",
)
BUILTIN_SPECS = {
    "ep64_ll_a8w4_e384.json": dict(
        hidden=5120,
        intermediate_hidden=2304,
        num_experts=384,
        num_topk=6,
        num_shared_experts=1,
        numerics="deepll-a8w4",
        activation_clamp=10.0,
        shared_weight_bits=8,
        bs_values=[32, 64, 128, 256, 512, 1024],
        warmup=10,
        iters=30,
        seed=1234,
    ),
    "ep64_ll_a8w4_e448.json": dict(
        hidden=5120,
        intermediate_hidden=2304,
        num_experts=448,
        num_topk=6,
        num_shared_experts=1,
        numerics="deepll-a8w4",
        activation_clamp=10.0,
        shared_weight_bits=8,
        bs_values=[32, 64, 128, 256, 512, 1024],
        warmup=10,
        iters=30,
        seed=1234,
    ),
}

PHASE_NAMES = (
    "P0_epoch_flags_start_join",
    "P1_stage_input",
    "P2_route_histogram",
    "P3_prefix_task_tables",
    "P4_slot_table",
    "P5_dispatch_pull",
    "P5b_dispatch_join",
    "P6_linear1_activation",
    "P6b_staging_release_join",
    "P7_linear2",
    "P8_combine_push",
    "P8b_combine_join",
    "P9_reduce_finalize",
    "P10_phase1_join_epoch",
)


def _load_config(path: str) -> dict:
    p = Path(path)
    if p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    name = p.name
    if name in BUILTIN_SPECS:
        return json.loads(json.dumps(BUILTIN_SPECS[name]))
    raise FileNotFoundError(f"config not found: {path}")


def _make_prepared(
    cfg: TritonPlanConfig, device: torch.device, routed_format: str = "fp4_packed"
) -> PreparedWeights:
    """Materialize prepared deepll-a8w4 layouts on device.

    ``fp4_packed`` is the native AscendC Weight4BitnZ layout consumed by the
    AIV0 W4 dequant pipeline: packed E2M1 bytes ``[E,K/32,N/16,16,16]`` and
    N-major E8M0 scales.  ``fp4_expanded_fp8`` keeps the offline-expanded
    W8A8 comparison layout.  Values are constant-filled valid bytes; weight
    preparation stays outside the timed forward loop and data values do not
    affect kernel instruction paths or latency.
    """
    L, H, I, S = int(cfg.L), int(cfg.H), int(cfg.I), int(cfg.S)
    if routed_format not in ("fp4_packed", "fp4_expanded_fp8"):
        raise ValueError(f"unsupported routed_format {routed_format!r}")

    def fp8_tensor(shape):
        return torch.full(shape, 0x38, dtype=torch.uint8, device=device).view(
            torch.float8_e4m3fn
        )

    def u8_tensor(shape, value):
        return torch.full(shape, value, dtype=torch.uint8, device=device)

    def scale_tensor(shape, value):
        return torch.full(shape, value, dtype=torch.uint8, device=device)

    if routed_format == "fp4_packed":
        # scale byte is +6 biased to compensate the 0x9C 2^-6 dequant factor.
        routed_fields = dict(
            w1_data=u8_tensor((L, H // 32, (2 * I) // 16, 16, 16), 0x11),
            w1_scale=scale_tensor((L, 2 * I, H // 32), 133),
            w2_data=u8_tensor((L, I // 32, H // 16, 16, 16), 0x11),
            w2_scale=scale_tensor((L, H, I // 32), 133),
        )
    else:
        routed_fields = dict(
            w1_data=fp8_tensor((L, H, 2 * I)),
            w1_scale=scale_tensor((L, 2 * I, H // 32), 127),
            w2_data=fp8_tensor((L, I, H)),
            w2_scale=scale_tensor((L, H, I // 32), 127),
        )
    fields = dict(
        format="mixed",
        routed_format=routed_format,
        shared_format="fp8",
        **routed_fields,
    )
    if S > 0:
        Is = int(cfg.shared_intermediate)
        fields.update(
            shared_w1_data=fp8_tensor((S, H, 2 * Is)),
            shared_w1_scale=scale_tensor((S, 2 * Is, H // 32), 127),
            shared_w2_data=fp8_tensor((S, Is, H)),
            shared_w2_scale=scale_tensor((S, H, Is // 32), 127),
        )
    return PreparedWeights(**fields)


def _balanced_routes(rank: int, bs: int, world: int, local_experts: int, K: int):
    routes = np.arange(rank * bs * K, (rank + 1) * bs * K, dtype=np.int64)
    ids = ((routes % world) * local_experts + (routes // world) % local_experts)
    return ids.reshape(bs, K).astype(np.int32)


def _event_median(fn, iters: int) -> float:
    """Per-iteration NPU Event median; caller synchronizes ranks as needed."""
    samples = []
    for _ in range(iters):
        dist.barrier()
        torch.npu.synchronize()
        s = torch.npu.Event(enable_timing=True)
        e = torch.npu.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.npu.synchronize()
        samples.append(float(s.elapsed_time(e)))
    return statistics.median(samples)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIGS[0])
    parser.add_argument("--bs", default="256,1024")
    parser.add_argument("--warmup", type=int, default=None)
    parser.add_argument("--iters", type=int, default=None)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--routing", choices=("balanced", "random", "skewed"), default="balanced")
    parser.add_argument(
        "--routed-format",
        choices=("fp4_packed", "fp4_expanded_fp8"),
        default="fp4_packed",
    )
    parser.add_argument(
        "--no-low-latency",
        action="store_true",
        help="disable LL packed-combine / adaptive-M specializations",
    )
    parser.add_argument("--phases", action="store_true", default=True)
    parser.add_argument("--no-phases", dest="phases", action="store_false")
    parser.add_argument("--phase-warmup", type=int, default=2)
    parser.add_argument("--phase-iters", type=int, default=30)
    args = parser.parse_args()

    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    if world < 2:
        raise ValueError("run this benchmark with torchrun and multiple ranks")
    torch.npu.set_device(local_rank)
    device = torch.device(f"npu:{local_rank}")
    if not dist.is_initialized():
        dist.init_process_group("gloo", rank=rank, world_size=world)

    config = args.config.strip()
    if "," in config:
        raise ValueError(
            "pass one config per process (ACLSHMEM supports one session per process)"
        )
    configs = [config]
    bs_list = [int(x) for x in args.bs.split(",") if x.strip()]

    for cfg_path in configs:
        raw = _load_config(cfg_path)
        model = raw["model"]
        E = int(model["num_experts"])
        if E % world:
            raise ValueError(f"config num_experts={E} is not divisible by world={world}")
        L = E // world
        H = int(model["hidden"])
        I = int(model["intermediate_hidden"])
        K = int(model["num_topk"])
        S = int(model["num_shared_experts"])
        clamp = raw.get("activation_clamp", None)
        numerics = raw.get("numerics", "deepll-a8w4")
        if numerics != "deepll-a8w4":
            raise ValueError(f"unsupported numerics {numerics!r}")
        warmup = int(raw.get("warmup", 10) if args.warmup is None else args.warmup)
        iters = int(raw.get("iters", 30) if args.iters is None else args.iters)
        cfg = TritonPlanConfig(
            P=world,
            L=L,
            H=H,
            I=I,
            K=K,
            E=E,
            S=S,
            B_cap=max(bs_list),
            shared_intermediate_hidden=None,
            activation_clamp=clamp,
            topk_weights_type=0,
            routed_scaling_factor=1.0,
            low_latency=not args.no_low_latency,
        )
        if rank == 0:
            print(
                f"[CONFIG] {cfg_path} world={world} L={L} E={E} H={H} I={I} "
                f"K={K} S={S} clamp={clamp} numerics={numerics} "
                f"routed_format={args.routed_format} "
                f"low_latency={not args.no_low_latency} B_cap={max(bs_list)}",
                flush=True,
            )
        buffer = TritonSymmBuffer(dist.group.WORLD, cfg)
        try:
            t0 = time.time()
            prepared = _make_prepared(cfg, device, args.routed_format)
            torch.npu.synchronize()
            dist.barrier()
            if rank == 0:
                print(f"[SETUP] prepared weights OK in {time.time()-t0:.2f}s", flush=True)
            plan = FusedMegaMoEPlan(cfg, prepared, buffer=buffer)
            for bs in bs_list:
                if args.routing == "balanced":
                    ids = _balanced_routes(rank, bs, world, L, K)
                elif args.routing == "random":
                    rng = np.random.default_rng(raw.get("seed", 0) + rank * 1009 + bs)
                    ids = rng.integers(0, E, size=(bs, K), dtype=np.int32)
                else:  # skewed
                    ids = np.broadcast_to(np.arange(K, dtype=np.int32), (bs, K)).copy()
                topk_dev = torch.from_numpy(np.ascontiguousarray(ids)).to(
                    device=device, dtype=torch.int64
                )
                rng = np.random.default_rng(raw.get("seed", 0) + rank * 31 + bs)
                x_dev = torch.from_numpy(
                    rng.integers(48, 80, (bs, H), dtype=np.uint8)
                ).to(device=device).view(torch.float8_e4m3fn)
                x_sf = torch.full((bs, H // 32), 127, dtype=torch.uint8, device=device)
                route_w = torch.full((bs, K), 1.0 / K, dtype=torch.float32, device=device)
                out = torch.empty((bs, H), dtype=torch.bfloat16, device=device)

                def one():
                    plan.forward(
                        x_dev, x_sf, out=out,
                        topk_idx=topk_dev, topk_weights=route_w,
                    )

                t_w = time.time()
                for _ in range(warmup):
                    one()
                torch.npu.synchronize()
                if rank == 0:
                    print(f"[BS {bs}] warmup={warmup} done in {time.time()-t_w:.2f}s", flush=True)
                dist.barrier()
                samples = []
                for _ in range(args.rounds):
                    dist.barrier()
                    s = torch.npu.Event(enable_timing=True)
                    e = torch.npu.Event(enable_timing=True)
                    torch.npu.synchronize()
                    s.record()
                    for _ in range(iters):
                        one()
                    e.record()
                    torch.npu.synchronize()
                    samples.append(float(s.elapsed_time(e)) / iters)
                local_med = statistics.median(samples)
                rank_vals = [None] * world
                dist.all_gather_object(rank_vals, local_med)
                if rank == 0:
                    print(
                        f"[RESULT] cfg={Path(cfg_path).name} world={world} L={L} bs={bs} "
                        f"ms_samples={[round(x, 3) for x in samples]} "
                        f"median={local_med:.3f} rank_min={min(rank_vals):.3f} "
                        f"rank_max={max(rank_vals):.3f} rank_mean={statistics.mean(rank_vals):.3f}",
                        flush=True,
                    )

                if args.phases:
                    # Cumulative phase cutoff: cumulative[s] = kernel time with
                    # phases P0..Ps executed. limit 1 -> P0 only; 0 -> full kernel.
                    limits = list(range(1, 14)) + [0]
                    cum = {}
                    for lim in limits:
                        plan._profile_limit = lim
                        for _ in range(args.phase_warmup):
                            dist.barrier()
                            one()
                            torch.npu.synchronize()
                        dist.barrier()
                        cum[lim] = _event_median(one, args.phase_iters)
                    plan._profile_limit = 0
                    ordered = [cum[i] for i in range(1, 14)] + [cum[0]]
                    deltas = []
                    prev = 0.0
                    for name, raw_total in zip(PHASE_NAMES, ordered):
                        # Suppress event-resolution jitter on tiny (<~0.03 ms)
                        # join phases so cumulative durations stay monotonic.
                        total = max(raw_total, prev)
                        delta = total - prev
                        deltas.append((name, total, delta))
                        prev = total
                    if rank == 0:
                        print(
                            f"[PHASE] cfg={Path(cfg_path).name} L={L} bs={bs} "
                            f"unit=ms cumulative_median (phase-iters={args.phase_iters})",
                            flush=True,
                        )
                        for name, total, delta in deltas:
                            print(
                                f"[PHASE]   {name:28s} delta={delta:8.3f} ms  cumulative={total:8.3f} ms",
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
