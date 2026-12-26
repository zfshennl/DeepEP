# Copyright (c) 2026, DeepEP contributors
"""Installed-package accuracy/performance runner for MegaMoE Triton.

Launch with torchrun, not as a plain python script::

    torchrun --standalone --nproc_per_node=4 \
        -m deep_ep_experimental.megamoe_triton.benchmark \
        --config deepseek_v4_1 --mode perf --input fp8 \
        --bs-values 4096 --timer --output-dir /tmp/megamoe-triton-bench

The CLI, config schema, input generation and result layout follow
``deep_ep_experimental.megamoe.benchmark``; the measured operator is the
single-launch ``FusedMegaMoEPlan`` W8A8/W4A8 Triton kernel.  Routed weights
default to the native AscendC ``Weight4BitnZ`` packed W4 prologue format
(``fp4_packed``); ``--routed-format fp4_expanded_fp8`` keeps the previous
offline-expanded A/B path.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from importlib.resources import files
import json
import math
import os
from pathlib import Path
import statistics

from deep_ep_experimental.megamoe.performance import (
    alignment_config,
    collect_profile,
    summarize_rounds,
)
from deep_ep_experimental.megamoe.timer import parse_rank_list


def parse_ranks(value):
    return parse_rank_list(value, 128)


def _config_resource(name: str):
    packaged = files("deep_ep_experimental.megamoe").joinpath("configs", name + ".json")
    if packaged.is_file():
        return packaged
    local = Path(__file__).resolve().parents[1] / "megamoe" / "configs" / (name + ".json")
    if local.is_file():
        return local
    raise FileNotFoundError(f"MegaMoE config {name!r} not found in packaged configs or {local}")


def load_config(name: str, bs_values: str | None = None):
    path = Path(name)
    if not path.is_file():
        path = _config_resource(name)
    config = json.loads(path.read_text(encoding="utf-8"))
    required = {"schema_version", "model", "bs_values", "warmup", "iters", "seed"}
    supported = required | {"alignment", "activation_clamp", "shared_weight_bits"}
    if not required <= set(config) <= supported or config["schema_version"] != 1:
        raise ValueError("Invalid config schema; see the packaged smoke.json")
    config.setdefault("shared_weight_bits", 8)
    if type(config["shared_weight_bits"]) is not int or config["shared_weight_bits"] not in (4, 8):
        raise ValueError("shared_weight_bits must be 4 or 8")
    clamp = config.setdefault("activation_clamp", None)
    if clamp is not None:
        if (
            isinstance(clamp, bool)
            or not isinstance(clamp, (int, float))
            or not math.isfinite(float(clamp))
            or clamp < 0
        ):
            raise ValueError("activation_clamp must be None or a finite nonnegative number")
        config["activation_clamp"] = float(clamp)
    if set(config["model"]) != {
        "hidden",
        "intermediate_hidden",
        "num_experts",
        "num_topk",
        "num_shared_experts",
    }:
        raise ValueError("Model must specify hidden, intermediate width, global experts, top-k and shared experts")
    for key in ("hidden", "intermediate_hidden", "num_experts", "num_topk", "num_shared_experts"):
        if type(config["model"][key]) is not int or config["model"][key] < 0:
            raise ValueError(f"Invalid model.{key}")
    if config["model"]["hidden"] <= 0 or config["model"]["intermediate_hidden"] <= 0:
        raise ValueError("Model hidden and intermediate width must be positive")
    if config["model"]["num_experts"] <= 0 or config["model"]["num_topk"] <= 0:
        raise ValueError("Model num_experts and num_topk must be positive")
    if bs_values is not None:
        config["bs_values"] = [int(part) for part in bs_values.split(",")]
    batches = config["bs_values"]
    if (
        not batches
        or len(set(batches)) != len(batches)
        or any(type(b) is not int or not 0 < b <= 65536 for b in batches)
    ):
        raise ValueError("BS values must be distinct integers in [1,65536]")
    for key, minimum in (("warmup", 0), ("iters", 1), ("seed", 0)):
        if type(config[key]) is not int or config[key] < minimum:
            raise ValueError(f"Invalid {key}")
    config["alignment"] = alignment_config(config)
    return config


class _TorchGroup:
    """Small adapter matching the StoreGroup methods used by the benchmark."""

    def __init__(self):
        import torch.distributed as dist

        self._dist = dist

    def rank(self):
        return self._dist.get_rank()

    def size(self):
        return self._dist.get_world_size()

    def barrier(self, message=None):
        self._dist.barrier()

    def all_gather(self, value, message=None):
        output = [None] * self.size()
        self._dist.all_gather_object(output, value)
        return output

    def close(self):
        return None


def _collective_check(group, stage, error, signature=None):
    peers = group.all_gather((error, signature), f"check:{stage}")
    failures = [f"rank={rank}: {value[0]}" for rank, value in enumerate(peers) if value[0]]
    if failures:
        raise ValueError(f"MegaMoE Triton {stage} failed: " + "; ".join(failures))
    if any(value[1] != peers[0][1] for value in peers):
        raise ValueError(
            f"MegaMoE Triton {stage}: ranks disagree: "
            + "; ".join(f"rank={rank}: {value[1]}" for rank, value in enumerate(peers))
        )


def _device_pair(torch, pair, device):
    data, scale = pair
    return (
        torch.from_numpy(data).to(device),
        torch.from_numpy(scale).to(device),
    )


def _event_timing(call, torch, config, prefix, timer_ranks, rank):
    alignment = config["alignment"]
    for _ in range(alignment["repeats"]):
        torch.exp(prefix, out=prefix)
    if rank not in timer_ranks:
        for _ in range(config["iters"]):
            call()
        torch.npu.synchronize()
        return []
    events = []
    for _ in range(config["iters"]):
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        call()
        end.record()
        events.append((start, end))
    torch.npu.synchronize()
    return [start.elapsed_time(end) * 1000.0 for start, end in events]


def run(args, config, group):
    import numpy as np
    import torch
    import torch.distributed as dist
    from deep_ep_experimental.megamoe.benchmark import inputs
    from deep_ep_experimental.megamoe.reference import make_weights, quantize_input
    from deep_ep_experimental.megamoe_triton.buffer import TritonSymmBuffer
    from deep_ep_experimental.megamoe_triton.config import TritonPlanConfig
    from deep_ep_experimental.megamoe_triton.modules.fused import FusedMegaMoEPlan
    from deep_ep_experimental.megamoe_triton.weights import prepare_weights_triton

    rank, world = group.rank(), group.size()
    _collective_check(
        group,
        "benchmark configuration",
        None,
        (
            config,
            args.mode,
            args.input,
            args.routing,
            args.routed_format,
            args.timer,
            args.timer_ranks,
            args.check_tokens,
            args.relative_rmse,
        ),
    )
    timer_ranks = args.timer_ranks if args.timer_ranks is not None else list(range(min(world, 8)))
    if any(value < 0 or value >= world for value in timer_ranks):
        raise ValueError("timer rank exceeds EP world size")
    model = config["model"]
    if model["num_experts"] % world:
        raise ValueError("Global experts must divide EP")
    local_experts = model["num_experts"] // world
    shared_experts = model["num_shared_experts"]
    if local_experts > 128:
        raise ValueError(f"local_experts={local_experts} exceeds Triton routed limit 128")
    if shared_experts > 8:
        raise ValueError(f"num_shared_experts={shared_experts} exceeds Triton shared limit 8")

    specs = {}
    if args.mode == "accuracy":
        from deep_ep_experimental.megamoe.golden import contract, load as load_golden

        error = None
        try:
            for bs in config["bs_values"]:
                spec = contract(config, world, bs, args.input, args.routing, args.check_tokens)
                load_golden(args.golden_dir, spec, rank)
                specs[bs] = spec
        except Exception as failure:
            error = f"rank={rank} Golden validation: {failure}"
        _collective_check(group, "accuracy Golden cache", error)

    output_error = None
    try:
        rank_dir = args.output_dir / f"rank_{rank}"
        rank_dir.mkdir(parents=True, exist_ok=False)
    except OSError as error:
        output_error = str(error)
    errors = group.all_gather(output_error, "output directory")
    if any(errors):
        raise RuntimeError(f"Output creation failed; choose a new output directory: {errors}")

    local_rank = int(os.environ["LOCAL_RANK"])
    shared_weight_bits = config["shared_weight_bits"]
    routed_format = args.routed_format
    shared_format = "fp8" if shared_weight_bits == 8 else "fp4_expanded_fp8"
    try:
        build = json.loads(files("deep_ep").joinpath("_build_info.json").read_text())
    except Exception:
        build = None
    manifest = dict(
        config=config,
        input=args.input,
        mode=args.mode,
        routing=args.routing,
        ep_size=world,
        rank=rank,
        local_rank=local_rank,
        timer_ranks=timer_ranks,
        timer_mode="npu_event+sys_cnt" if args.timer else None,
        host_coordination="torch.distributed",
        device_communication="shmem_udma",
        api="FusedMegaMoEPlan",
        integration="triton_megamoe",
        numerical_contract="triton_w8a8_bf16_roundtrip_v1",
        measurement="full_moe",
        weight_storage=dict(
            routed={
                "fp4_packed": "FP4_E2M1_packed_Weight4BitnZ",
                "fp4_expanded_fp8": "FP4_E2M1->FP8_E4M3",
                "fp8": "FP8_E4M3",
            }[routed_format],
            shared="FP8_E4M3" if shared_format == "fp8" else "FP4_E2M1->FP8_E4M3",
        ),
        created_utc=datetime.now(timezone.utc).isoformat(),
        build=build,
    )
    (rank_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    hidden = model["hidden"]
    intermediate = model["intermediate_hidden"]
    max_bs = max(config["bs_values"])
    cfg = TritonPlanConfig(
        P=world,
        L=local_experts,
        H=hidden,
        I=intermediate,
        K=model["num_topk"],
        E=model["num_experts"],
        S=shared_experts,
        B_cap=max_bs,
        shared_intermediate_hidden=intermediate,
        activation_clamp=config["activation_clamp"],
        topk_weights_type=0,
    )
    if rank == 0:
        print(
            f"[SETUP] EP={world} L={local_experts} H={hidden} I={intermediate} "
            f"K={model['num_topk']} E={model['num_experts']} S={shared_experts} "
            f"B_cap={max_bs} clamp={config['activation_clamp']}",
            flush=True,
        )

    device = torch.device(f"npu:{local_rank}")
    raw_routed = make_weights(local_experts, hidden, intermediate, config["seed"] + rank)
    routed_l1 = _device_pair(torch, raw_routed[0], device)
    routed_l2 = _device_pair(torch, raw_routed[1], device)
    del raw_routed
    weight_kwargs = dict(
        l1_weights=routed_l1,
        l2_weights=routed_l2,
        routed_format=routed_format,
        shared_format=shared_format,
    )
    if shared_experts:
        raw_shared = make_weights(
            shared_experts,
            hidden,
            intermediate,
            config["seed"] + 100000,
            weight_bits=shared_weight_bits,
        )
        weight_kwargs["shared_l1_weights"] = _device_pair(torch, raw_shared[0], device)
        weight_kwargs["shared_l2_weights"] = _device_pair(torch, raw_shared[1], device)
        del raw_shared
    prepared = prepare_weights_triton(**weight_kwargs)
    del weight_kwargs, routed_l1, routed_l2
    buffer = TritonSymmBuffer(dist.group.WORLD, cfg)
    plan = FusedMegaMoEPlan(cfg, prepared, buffer=buffer)
    if rank == 0:
        print(
            f"[SETUP] weights ready; symmetric_heap={buffer.heap_bytes / 2**30:.2f}GiB "
            f"local_total={plan.capacity_report['local_total_bytes'] / 2**30:.2f}GiB",
            flush=True,
        )

    try:
        for bs in config["bs_values"]:
            case = rank_dir / f"bs_{bs}"
            case.mkdir()
            report = plan.capacity_report
            (case / "resources.json").write_text(
                json.dumps(
                    dict(
                        workspace_bytes=report["workspace_bytes"],
                        symmetric_buffer_bytes=buffer.heap_bytes,
                        prepared_bs=bs,
                        max_tokens=max_bs,
                        capacity_report=report,
                    ),
                    indent=2,
                ),
                encoding="utf-8",
            )
            x, ids, weights = inputs(config, rank, bs, args.routing, world=world)
            if args.input == "bf16":
                activation = torch.from_numpy(np.ascontiguousarray(x)).to(
                    device=device, dtype=torch.bfloat16
                )
                x_sf = None
            else:
                data, scale = quantize_input(x)
                activation = (
                    torch.from_numpy(np.ascontiguousarray(data)).to(device).view(torch.float8_e4m3fn)
                )
                x_sf = torch.from_numpy(np.ascontiguousarray(scale)).to(device)
            topk_idx = torch.from_numpy(np.ascontiguousarray(ids)).to(device)
            topk_weights = torch.from_numpy(np.ascontiguousarray(weights)).to(device)
            result = torch.empty((bs, hidden), dtype=torch.bfloat16, device=device)

            def call(timer=None, stats=None):
                return plan.forward(
                    activation,
                    x_sf,
                    out=result,
                    topk_idx=topk_idx,
                    topk_weights=topk_weights,
                    cumulative_stats=stats,
                    timer=timer,
                )

            prefix = None
            if args.mode == "perf" or args.timer:
                error = None
                try:
                    alignment = config["alignment"]
                    prefix = torch.zeros(
                        (alignment["rows"], alignment["cols"]),
                        dtype=torch.float32,
                        device=device,
                    )
                    torch.exp(prefix, out=prefix)
                except Exception as failure:
                    error = f"rank={rank} BS={bs} alignment={config['alignment']}: {failure}"
                _collective_check(group, f"alignment allocation BS={bs}", error)
                if rank == 0:
                    print(
                        f"[PROFILE] BS={bs} alignment={alignment} "
                        f"temporary_bytes={alignment['rows'] * alignment['cols'] * 4} "
                        f"batch_iterations={config['iters']}",
                        flush=True,
                    )
            for _ in range(config["warmup"]):
                call()
            torch.npu.synchronize()
            group.barrier(f"warmup BS={bs}")

            if args.mode == "accuracy":
                from deep_ep_experimental.megamoe.golden import cache_path
                from deep_ep_experimental.megamoe.golden import compare as golden_compare
                from deep_ep_experimental.megamoe.golden import load as load_golden
                from deep_ep_experimental.megamoe.reference import error_metrics

                stats = torch.full((local_experts,), 7, dtype=torch.int32, device=device)
                call(stats=stats)
                counts = stats - 7
                call(stats=stats)
                torch.npu.synchronize()
                expected, expected_local, selected = load_golden(args.golden_dir, specs[bs], rank)
                actual = result.float().cpu().numpy()[selected]
                report_acc = golden_compare(actual, expected)
                report_acc.update(error_metrics(actual, expected))
                report_acc.update(
                    rank=rank,
                    checked_token_count=len(selected),
                    total_tokens=bs,
                    check_tokens=args.check_tokens,
                    golden_path=str(cache_path(args.golden_dir, specs[bs], rank)),
                    counts_equal=bool(np.array_equal(counts.cpu().numpy(), expected_local)),
                    cumulative_counts_equal=bool(
                        np.array_equal(stats.cpu().numpy(), 7 + 2 * expected_local)
                    ),
                    policy="cpu_mixed_error",
                    reference="cached_numpy_quantization_aware_not_bitwise",
                )
                report_acc["passed"] &= report_acc["counts_equal"] and report_acc["cumulative_counts_equal"]
                reports = group.all_gather(report_acc, f"accuracy reports BS={bs}")
                (case / "accuracy.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
                if not all(item["passed"] for item in reports):
                    raise AssertionError(f"BS={bs}: accuracy FAILED; see {case / 'accuracy.json'}")
                if rank == 0:
                    print(
                        f"[ACCURACY] BS={bs} backend=triton all {world} ranks passed "
                        f"({args.input}, sampled={args.check_tokens})",
                        flush=True,
                    )
            else:
                samples = collect_profile(
                    call, group, torch, config, prefix, case / "profiler", bs
                )
                (case / "kernel_samples.json").write_text(
                    json.dumps(samples, indent=2), encoding="utf-8"
                )
                timings = [sample["duration_us"] for sample in samples]
                per_rank = group.all_gather(timings, f"profiling BS={bs}")
                ranks_per_node = int(os.environ.get("LOCAL_WORLD_SIZE", str(world)))
                report_perf = summarize_rounds(per_rank, ranks_per_node)
                report_perf["alignment"] = config["alignment"]
                report_perf["measurement"] = "full_moe"
                report_perf["backend"] = "triton"
                report_perf["kernel_names"] = sorted({sample["name"] for sample in samples})
                (case / "profiling.json").write_text(
                    json.dumps(report_perf, indent=2), encoding="utf-8"
                )
                if rank == 0:
                    print(
                        f"[PERF] BS={bs} backend=triton MegaMoe E2E={report_perf['mean_us']:.3f}us "
                        f"rank-max-mean={report_perf['rank_max_mean_us']:.3f}us "
                        f"rounds={report_perf['rounds']}/{report_perf['recorded_rounds']} "
                        f"(last ceil(iters/2); kernel Duration; rank-min mean; timer off)",
                        flush=True,
                    )

            if args.timer:
                uninstrumented = result.float().cpu().numpy() if args.mode == "accuracy" else None
                timer_error = None
                event_us = []
                timer_buffer = None
                phase_decoded = None
                try:
                    torch.npu.synchronize()
                    group.barrier(f"timer before warmup BS={bs}")
                    for _ in range(config["warmup"]):
                        call()
                    torch.npu.synchronize()
                    group.barrier(f"timer batch BS={bs}")
                    event_us = _event_timing(
                        call, torch, config, prefix, timer_ranks, rank
                    )
                    torch.npu.synchronize()
                    group.barrier(f"timer phase batch BS={bs}")
                    # Warm the TIMING=True compiled variant once so JIT load
                    # skew does not appear as route-exchange wait time.  Every
                    # rank runs the same instrumented variant so cross-rank
                    # dependency waits are not distorted by heterogeneous code.
                    warm_timer = plan.allocate_timer()
                    call(timer=warm_timer)
                    torch.npu.synchronize()
                    del warm_timer
                    group.barrier(f"timer phase warmup complete BS={bs}")
                    all_timer = plan.allocate_timer()
                    for _ in range(config["alignment"]["repeats"]):
                        torch.exp(prefix, out=prefix)
                    call(timer=all_timer)
                    torch.npu.synchronize()
                    if rank in timer_ranks:
                        from deep_ep_experimental.megamoe_triton.timing import (
                            decode_timing,
                        )

                        raw_ticks = all_timer.detach().cpu().numpy().astype(
                            "<i8", copy=False
                        )
                        phase_decoded = decode_timing(
                            raw_ticks,
                            rank=rank,
                            grid=plan.timing_shape[0] // 3,
                        )
                        timer_buffer = raw_ticks
                    del all_timer
                    group.barrier(f"timer phase complete BS={bs}")
                except Exception as failure:
                    timer_error = str(failure)
                _collective_check(group, f"timer BS={bs}", timer_error)
                timer_dir = args.output_dir / f"bs_{bs}" / "timer"
                timer_dir.mkdir(parents=True, exist_ok=True)
                if isinstance(timer_buffer, np.ndarray):
                    from deep_ep_experimental.megamoe_triton.timing import (
                        summarize_timing,
                    )

                    timer_buffer.astype("<i8", copy=False).tofile(
                        timer_dir / f"rank_{rank}_phase_ticks.bin"
                    )
                    (timer_dir / f"rank_{rank}_phase.json").write_text(
                        json.dumps(phase_decoded, indent=2), encoding="utf-8"
                    )
                    phase_summary = summarize_timing(phase_decoded)
                    print(
                        f"[TIMER] rank={rank} BS={bs} sys_cnt_envelope="
                        f"{phase_summary['envelope_us']:.3f}us engine_spans="
                        f"{ {k: round(v['max_us'], 3) for k, v in phase_summary['engine_spans_us'].items()} } "
                        "saved",
                        flush=True,
                    )
                else:
                    phase_summary = None
                if event_us:
                    summary = dict(
                        mode="npu_event",
                        rank=rank,
                        iterations=config["iters"],
                        event_us=event_us,
                        mean_us=statistics.mean(event_us),
                        median_us=statistics.median(event_us),
                        min_us=min(event_us),
                        max_us=max(event_us),
                    )
                    (timer_dir / f"rank_{rank}_event_us.json").write_text(
                        json.dumps(summary, indent=2), encoding="utf-8"
                    )
                    print(
                        f"[TIMER] rank={rank} BS={bs} event_mean={summary['mean_us']:.3f}us "
                        f"event_median={summary['median_us']:.3f}us saved",
                        flush=True,
                    )
                records = group.all_gather(
                    (rank, event_us), f"timer records BS={bs}"
                )
                if rank == 0:
                    selected_records = {
                        str(record_rank): values
                        for record_rank, values in records
                        if values
                    }
                    timer_summary = dict(
                        mode="npu_event",
                        bs=bs,
                        timer_ranks=timer_ranks,
                        iters=config["iters"],
                        records=selected_records,
                    )
                    (timer_dir / "event_summary.json").write_text(
                        json.dumps(timer_summary, indent=2), encoding="utf-8"
                    )
                phase_records = group.all_gather(
                    (rank, phase_summary), f"timer phase records BS={bs}"
                )
                if rank == 0:
                    selected_phase = {
                        str(record_rank): summary
                        for record_rank, summary in phase_records
                        if summary is not None
                    }
                    phase_summary_doc = dict(
                        mode="sys_cnt",
                        bs=bs,
                        timer_ranks=timer_ranks,
                        diagnostic_calls=1,
                        records=selected_phase,
                        notes=[
                            "rank-local raw SYS_CNT ticks; cross-rank clocks are not synchronized",
                            "diagnostic invocation; excluded from formal performance samples",
                            "submission stamps do not prove asynchronous completion",
                        ],
                    )
                    (timer_dir / "phase_summary.json").write_text(
                        json.dumps(phase_summary_doc, indent=2), encoding="utf-8"
                    )
                if uninstrumented is not None:
                    from deep_ep_experimental.megamoe.reference import error_metrics

                    metrics = error_metrics(result.float().cpu().numpy(), uninstrumented)
                    comparisons = group.all_gather(
                        dict(rank=rank, **metrics), f"timer accuracy BS={bs}"
                    )
                    (case / "timer_accuracy.json").write_text(
                        json.dumps(comparisons, indent=2), encoding="utf-8"
                    )
                    if any(
                        not item["finite"] or item["relative_rmse"] > args.relative_rmse
                        for item in comparisons
                    ):
                        raise AssertionError(f"BS={bs}: timer-on/off output mismatch")
            del prefix
            group.barrier(f"case complete BS={bs}")
        group.barrier("before SHMEM teardown")
    finally:
        try:
            torch.npu.synchronize()
        except Exception:
            pass
        buffer.destroy()
        group.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="smoke", help="Packaged name or JSON path")
    parser.add_argument("--bs-values", help="Only model config override, e.g. 96,4096")
    parser.add_argument("--mode", choices=("accuracy", "perf"), default="accuracy")
    parser.add_argument("--input", choices=("bf16", "fp8"), default="bf16")
    parser.add_argument(
        "--routed-format",
        choices=("fp4_packed", "fp4_expanded_fp8"),
        default="fp4_packed",
        help="Routed W4 weight format: native AIV0 Weight4BitnZ prologue or offline FP8 expansion",
    )
    parser.add_argument(
        "--routing",
        choices=("balanced", "random", "skewed"),
        default="balanced",
        help="Reproducible accuracy stress pattern; record the same pattern for performance comparisons",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="New run directory; must not already exist",
    )
    parser.add_argument(
        "--timer",
        action="store_true",
        help="Separate NPU-event timed batch plus one SYS_CNT phase-stamped diagnostic call per case",
    )
    parser.add_argument("--timer-ranks", type=parse_ranks, help="Default: global ranks 0..min(7,EP-1)")
    parser.add_argument("--check-tokens", type=int, default=0, help="Accuracy samples per rank; default 0 checks all")
    parser.add_argument(
        "--golden-dir",
        type=Path,
        default=Path("benchmark-golden"),
        help="Precomputed CPU Golden cache",
    )
    parser.add_argument(
        "--relative-rmse",
        type=float,
        default=0.02,
        help="Timer on/off output tolerance only",
    )
    args = parser.parse_args()
    config = load_config(args.config, args.bs_values)
    if args.check_tokens < 0 or not 0 < args.relative_rmse < 1:
        parser.error("Invalid accuracy sample count or tolerance")

    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401 - Registers NPU dtype/device/stream support.

    torch.set_num_threads(1)
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    if not dist.is_initialized():
        dist.init_process_group(
            backend="gloo",
            rank=int(os.environ["RANK"]),
            world_size=int(os.environ["WORLD_SIZE"]),
        )
    group = _TorchGroup()
    try:
        run(args, config, group)
    except BaseException as error:
        print(f"[ERROR] rank={group.rank()} {type(error).__name__}: {error}", flush=True)
        raise


if __name__ == "__main__":
    main()
