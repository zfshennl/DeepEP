# Copyright (c) 2026, DeepEP contributors
"""Device-side SYS_CNT phase timestamps for the fused MegaMoE Triton kernel.

The device records fixed phase stamps per engine (AIC, AIV0, AIV1) of each
logical Cube core.  Slot positions follow the AscendC MegaMoE URMA timer
phases/events: route exchange/summary, pack, local sync, dispatch, GMM1,
activation, shared GMM1/activation, GMM2/shared GMM2, combine, wait/combine
finalize, and reduce.  Timestamps use the NPU ``SYS_CNT`` counter through the
same ``MOV $0, SYS_CNT`` helper as the Triton MegaMoE reference.

Instrumentation positions follow the AscendC MegaMoE URMA timer events:
route prepare/summary (`route_*`, `metadata_ready`, `route_tables_done`),
pack (`pack_*`), local sync (`local_sync_*`), dispatch
(`dispatch_*`), GMM1 waits/tiles (`wait_dispatch_*`, `routed_gmm1_*`,
`shared_gmm1_*`), activation slices (`routed_activation_*`,
`shared_activation_*`), GMM2 tiles/drains (`routed_gmm2_*`,
`shared_gmm2_*`), combine (`combine_*`), and reduce/finalize
(`wait_combine_*`, `finalize_*`).  Input quantization and per-worker metadata
histogram stamps cover the Triton-specific prologue.

This is a diagnostic timestamp table, not a hardware stage timer: submission
stamps do not prove asynchronous completion.  Use a fresh zeroed buffer from
``FusedMegaMoEPlan.allocate_timer()`` for one diagnostic invocation.
"""

from __future__ import annotations

import math

TRITON_TIMING_SCHEMA = 1
TRITON_TIMING_ENGINES = 3
TRITON_TIMING_ENGINE_NAMES = ("AIC", "AIV0", "AIV1")
# MegaMoE timer protocol elsewhere treats system-cycle ticks as 1 GHz.
TRITON_TIMING_TICKS_PER_US = 1000.0

# Keep this tuple aligned with the slot literals in modules/fused.py.
TRITON_TIMING_SLOT_NAMES = (
    "entry",
    "input_quant_start",
    "input_quant_done",
    "input_quant_sync_start",
    "input_quant_sync_done",
    "histogram_start",
    "histogram_done",
    "histogram_sync_start",
    "histogram_sync_done",
    "route_start",
    "metadata_ready",
    "route_tables_done",
    "scatter_done",
    "pack_start",
    "pack_done",
    "shared_gmm1_start",
    "shared_gmm1_done",
    "shared_activation_start",
    "shared_activation_done",
    "dispatch_start",
    "dispatch_done",
    "wait_dispatch_start",
    "wait_dispatch_done",
    "routed_gmm1_start",
    "routed_gmm1_done",
    "routed_activation_start",
    "routed_activation_done",
    "wait_combine_start",
    "wait_combine_done",
    "combine_start",
    "combine_done",
    "routed_gmm2_start",
    "routed_gmm2_done",
    "shared_gmm2_start",
    "shared_gmm2_done",
    "finalize_start",
    "finalize_done",
    "local_sync_start",
    "local_sync_done",
    "exit",
)
TRITON_TIMING_SLOTS = len(TRITON_TIMING_SLOT_NAMES)
# One engine row per 512B (4 cache lines); prevents scalar AIC/AIV stores from
# sharing a cache line across engines.  Only the first TRITON_TIMING_SLOTS
# columns are used.
TRITON_TIMING_ROW_STRIDE = 64

# Named start/end pairs used by the offline decoder.
TRITON_TIMING_INTERVALS = (
    ("input_quant", "input_quant_start", "input_quant_done"),
    ("input_quant_sync", "input_quant_sync_start", "input_quant_sync_done"),
    ("histogram", "histogram_start", "histogram_done"),
    ("histogram_sync", "histogram_sync_start", "histogram_sync_done"),
    ("route_exchange", "route_start", "metadata_ready"),
    ("route_tables", "metadata_ready", "route_tables_done"),
    ("scatter", "route_tables_done", "scatter_done"),
    ("pack", "pack_start", "pack_done"),
    ("shared_gmm1", "shared_gmm1_start", "shared_gmm1_done"),
    ("shared_activation", "shared_activation_start", "shared_activation_done"),
    ("dispatch", "dispatch_start", "dispatch_done"),
    ("wait_dispatch", "wait_dispatch_start", "wait_dispatch_done"),
    ("routed_gmm1", "routed_gmm1_start", "routed_gmm1_done"),
    ("routed_activation", "routed_activation_start", "routed_activation_done"),
    ("wait_combine", "wait_combine_start", "wait_combine_done"),
    ("combine", "combine_start", "combine_done"),
    ("routed_gmm2", "routed_gmm2_start", "routed_gmm2_done"),
    ("shared_gmm2", "shared_gmm2_start", "shared_gmm2_done"),
    ("finalize", "finalize_start", "finalize_done"),
    ("local_sync", "local_sync_start", "local_sync_done"),
)
_SLOT_INDEX = {name: index for index, name in enumerate(TRITON_TIMING_SLOT_NAMES)}


def decode_timing(
    raw,
    *,
    rank: int = 0,
    grid: int | None = None,
    clock_ticks_per_us: float = TRITON_TIMING_TICKS_PER_US,
):
    """Decode a ``[3 * grid, TRITON_TIMING_ROW_STRIDE]`` int64 timestamp table."""
    import numpy as np

    if (
        isinstance(clock_ticks_per_us, bool)
        or not math.isfinite(clock_ticks_per_us)
        or clock_ticks_per_us <= 0
    ):
        raise ValueError("clock_ticks_per_us must be positive and finite")
    if isinstance(raw, (bytes, bytearray, memoryview)):
        if len(raw) % 8:
            raise ValueError("timing byte length must be a multiple of 8")
        values = np.frombuffer(raw, dtype="<i8")
    else:
        if hasattr(raw, "detach"):
            raw = raw.detach().cpu().numpy()
        values = np.asarray(raw)
        if values.dtype.kind not in "iu" or values.dtype.itemsize != 8:
            raise ValueError("timing requires 64-bit integer storage")
        values = values.astype("<i8", copy=False)
    if values.ndim == 1:
        if values.size % TRITON_TIMING_ROW_STRIDE == 0:
            width = TRITON_TIMING_ROW_STRIDE
        elif values.size % TRITON_TIMING_SLOTS == 0:
            width = TRITON_TIMING_SLOTS
        else:
            raise ValueError(
                f"timing size {values.size} is not divisible by a timing row width"
            )
        values = values.reshape(-1, width)
    if values.ndim != 2 or values.shape[1] not in (
        TRITON_TIMING_SLOTS,
        TRITON_TIMING_ROW_STRIDE,
    ):
        raise ValueError(
            "timing must have shape [3*grid, "
            f"{TRITON_TIMING_ROW_STRIDE}] (or legacy {TRITON_TIMING_SLOTS}), "
            f"got {values.shape}"
        )
    if values.shape[0] % TRITON_TIMING_ENGINES:
        raise ValueError(
            f"timing engine count {values.shape[0]} is not a multiple of {TRITON_TIMING_ENGINES}"
        )
    engine_count = int(values.shape[0])
    if grid is not None and engine_count != int(grid) * TRITON_TIMING_ENGINES:
        raise ValueError(
            f"timing engine count {engine_count} differs from 3*grid={3 * int(grid)}"
        )
    if values.dtype.kind == "u":
        if values.size and int(values.max()) > (1 << 63) - 1:
            raise ValueError("timing timestamp exceeds signed int64 range")
        values = values.astype("<i8")

    engines = []
    origin = None
    last = None
    for engine_id, row in enumerate(values):
        stamps = [int(value) for value in row[:TRITON_TIMING_SLOTS]]
        if any(value < 0 for value in stamps):
            raise ValueError(f"engine={engine_id}: negative SYS_CNT timestamp")
        active = [value for value in stamps if value > 0]
        if active:
            origin = min(active) if origin is None else min(origin, min(active))
            last = max(active) if last is None else max(last, max(active))
        intervals = {}
        for name, start_name, end_name in TRITON_TIMING_INTERVALS:
            start = stamps[_SLOT_INDEX[start_name]]
            end = stamps[_SLOT_INDEX[end_name]]
            if start <= 0 or end <= 0:
                continue
            if end < start:
                raise ValueError(
                    f"engine={engine_id} {name}: end tick {end} precedes start tick {start}"
                )
            intervals[name] = dict(
                start_tick=start,
                end_tick=end,
                duration_ticks=end - start,
                duration_us=(end - start) / clock_ticks_per_us,
            )
        entry, exit_tick = stamps[0], stamps[_SLOT_INDEX["exit"]]
        span_ticks = exit_tick - entry if entry > 0 and exit_tick >= entry else None
        engines.append(
            dict(
                engine=engine_id,
                block=engine_id // TRITON_TIMING_ENGINES,
                core_type=TRITON_TIMING_ENGINE_NAMES[engine_id % TRITON_TIMING_ENGINES],
                stamps={
                    name: tick
                    for name, tick in zip(TRITON_TIMING_SLOT_NAMES, stamps)
                    if tick > 0
                },
                intervals=intervals,
                span_ticks=span_ticks,
                span_us=(
                    span_ticks / clock_ticks_per_us if span_ticks is not None else None
                ),
            )
        )
    envelope = (last - origin) if origin is not None and last is not None else None
    return dict(
        schema=TRITON_TIMING_SCHEMA,
        rank=int(rank),
        engine_count=engine_count,
        grid=engine_count // TRITON_TIMING_ENGINES,
        clock_ticks_per_us=float(clock_ticks_per_us),
        clock_source="NPU SYS_CNT system cycle; ticks/us assumed from MegaMoE timer protocol",
        scope="diagnostic invocation; excluded from formal performance samples",
        origin_tick=origin,
        last_tick=last,
        envelope_ticks=envelope,
        envelope_us=(envelope / clock_ticks_per_us if envelope is not None else None),
        engines=engines,
    )


def summarize_timing(decoded):
    """Compact per-rank summary: envelope, engine spans and interval maxima/minima."""
    import statistics
    from collections import defaultdict

    spans = defaultdict(list)
    intervals = defaultdict(lambda: defaultdict(list))
    for engine in decoded["engines"]:
        core_type = engine["core_type"]
        if engine.get("span_us") is not None:
            spans[core_type].append(float(engine["span_us"]))
        for name, item in engine["intervals"].items():
            intervals[core_type][name].append(float(item["duration_us"]))
    engine_spans = {}
    for core_type, values in spans.items():
        engine_spans[core_type] = dict(
            count=len(values),
            max_us=max(values),
            mean_us=statistics.mean(values),
        )
    interval_summary = {}
    for core_type, by_name in intervals.items():
        interval_summary[core_type] = {
            name: dict(
                count=len(values),
                max_us=max(values),
                mean_us=statistics.mean(values),
            )
            for name, values in sorted(by_name.items())
        }
    return dict(
        rank=int(decoded["rank"]),
        grid=int(decoded["grid"]),
        envelope_us=decoded.get("envelope_us"),
        engine_spans_us=engine_spans,
        intervals_us=interval_summary,
    )
