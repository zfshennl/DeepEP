# Copyright (c) 2026, DeepEP contributors
"""Single-launch fused W8A8/W4A8-expanded MegaMoE kernel.

This module converges the verified M1/M2 module logic into one mixed Cube/Vector
Triton kernel launch in ordinary auto-CV style: there are no explicit
``scope(core_mode=...)`` regions and no manual ``sync_block_*`` barriers.  Cube
work is expressed directly with ``tl.dot_scaled`` and vector work uses
``ext.sub_vec_id()`` for task/role assignment (``vpid = pid * 2 + sub``).  The
compiler automatically inserts cross-core synchronization for Cube/Vector GM
dependencies; vector waits are anchored to the VECTOR core and sentinel/touch
dependencies gate the Cube phases without explicit block barriers.

All inter-rank data exchange keeps the M2 protocol: 64-byte epoch signal slots,
UDMA ``putmem_nbi`` + ``quiet_lowlevel`` + ``signal_op``, and vector-core
ACLSHMEM waits before reading remote payloads.

M5 optimization keeps the single-kernel contract while following the phase
diff priority order:
* GMM1 -> activation -> GMM2 pipeline: Cube GMM1 tiles hand off to the routed
  epilogue through automatic CV sync, AIV0 quantizes activation and advances
  per-mblock counters, and Cube GMM2 waits per-mblock activation readiness via
  a vector sentinel; per-GEMM BK (GMM1 up to 512, GMM2 up to 256) reduces
  dot_scaled scalar call count.
* Metadata and dispatch prep: a leader exchanges route counts; table
  construction, scatter (scalar bucket scan for small plans, chunked cumsum for
  large plans), pack and self-dispatch preparation are distributed across all
  vector workers by ``vpid`` with per-task readiness epochs; pack uses wider
  1024-column vector tiles and writes self-dispatch rows directly into recv_*.
* Streaming combine: AIV0 serializes completed GMM2 tiles into per-mblock
  GMM2-ready counters; AIV1 waits per source/mblock and pushes or copies rows
  as soon as an mblock is ready while Cube proceeds to shared GMM2 using its
  own shared-epilogue counters.
* Phase overlap: shared GMM1 runs on Cube while vector workers prepare metadata
  and dispatch; type0 routes skip unused packed_w/recv_w traffic; per-mblock
  activation and shared-epilogue counters let later Cube work start as soon as
  the corresponding vector phase publishes completion.
* AscendC URMA alignment: metadata -> Scatter -> Pack -> Dispatch is
  event-driven through scatterReady/packReady/tableSrc|DstReady epochs; Pack
  writes self-dispatch rows directly into recv_* and skips packed_*;
  invocation counters are reset by the metadata leader at the start of each
  launch before other workers proceed.
"""

from __future__ import annotations

import triton
import triton.language as tl
import triton.language.extra.cann.extension as ext
from triton_dist.language.extra import libshmem_device as sh
from triton_dist.language.core import extern_call as _extern_call
from triton.language import core as _tl_core

from deep_ep_experimental.megamoe.numerics import (
    normalize_clamp,
    normalize_routed_scaling_factor,
)

from ..buffer import (
    STAGE_COMBINE,
    STAGE_DISPATCH,
    STAGE_METADATA,
)
from .metadata import MetadataModule


UDMA_MAX_BYTES = 256 * 1024 * 1024
_UNSET = object()

# Cube tiles are powers of two; BN is fixed at 128 and BK adapts (64/128/256)
# to the K-axis divisibility and workload size.  A 32-element BLOCK_K triggers
# a dot_scaled lowering issue on this compiler, so 64 is the minimum safe BK.


@_tl_core.builtin
def _fused_wait_eq(sig_addr, wait_value, _semantic=None):
    """Vector-core ACLSHMEM equality wait (auto-CV orders against cube).

    ``libshmem_device.signal_wait_until`` is annotated cube_or_vector so a
    mixed kernel duplicates it on AIC and AIV; every wait in this kernel is a
    vector-stream operation, so anchor it to VECTOR and let the compiler's
    automatic CV sync order the dependent GM accesses.
    """
    call = _extern_call(
        "libshmem_device",
        "",
        [
            sig_addr,
            tl.cast(0, tl.int32, _semantic=_semantic),
            tl.cast(wait_value, tl.int32, _semantic=_semantic),
        ],
        {
            (_tl_core.pointer_type(_tl_core.dtype("int32")), tl.int32, tl.int32): (
                "aclshmem_signal_wait_until",
                tl.int32,
            )
        },
        is_pure=False,
        _semantic=_semantic,
    )
    call.handle.set_attr(
        "distributed.core_type",
        _semantic.builder.get_string_attr("vector"),
    )
    return call


@triton.jit
def _fused_input_quant(
    x_bf16,
    x_fp8,
    x_sf,
    B,
    H,
    pid,
    GRID: tl.constexpr,
    QBM: tl.constexpr,
):
    BH: tl.constexpr = 64
    QG: tl.constexpr = 2
    sf_total = H // 32
    m_tiles = tl.cdiv(B, QBM)
    h_tiles = H // BH
    total_tasks = m_tiles * h_tiles
    q_rows = tl.arange(0, QBM)
    q_cols = tl.arange(0, BH)
    q_g = tl.arange(0, QG)
    for task in range(pid, total_tasks, GRID):
        mt = task // h_tiles
        ht = task % h_tiles
        rows = mt * QBM + q_rows
        rmask = rows < B
        cols = ht * BH + q_cols
        values = tl.load(
            x_bf16 + rows[:, None].to(tl.int64) * H + cols[None, :],
            mask=rmask[:, None],
            other=0.0,
        ).to(tl.float32)
        groups = values.reshape(QBM, QG, 32)
        amax = tl.max(tl.abs(groups), axis=2)
        e = tl.where(amax > 0.0, tl.floor(tl.log2(amax)) - 8.0, -127.0)
        e = tl.maximum(e, -127.0)
        q = groups * tl.exp2(-e)[:, :, None]
        q = tl.minimum(tl.maximum(q, -448.0), 448.0)
        tl.store(
            x_fp8 + rows[:, None].to(tl.int64) * H + cols[None, :],
            q.reshape(QBM, BH).to(x_fp8.dtype.element_ty),
            mask=rmask[:, None],
        )
        gcols = ht * QG + q_g
        tl.store(
            x_sf + rows[:, None].to(tl.int64) * sf_total + gcols[None, :],
            (e + 127.0).to(tl.int32).to(tl.uint8),
            mask=rmask[:, None] & (gcols[None, :] < sf_total),
        )


@triton.jit
def _fused_metadata(
    topk_idx,
    count_matrix,
    flags,
    recv_counts,
    expert_offsets,
    source_offsets,
    bucket_offsets,
    send_counts,
    send_dest_offsets,
    all_bucket_offsets,
    scatter_map,
    route_pos,
    bucket_routes,
    expert_counts,
    mblock_offsets,
    scratch,
    hist_partial,
    B,
    epoch,
    RANK: tl.constexpr,
    P: tl.constexpr,
    L: tl.constexpr,
    K: tl.constexpr,
    FLAG_BASE: tl.constexpr,
    SIGNAL_STRIDE_C: tl.constexpr,
    BLOCK_SLOTS: tl.constexpr,
    DO_SERIAL_SCATTER: tl.constexpr,
    PARALLEL_HISTOGRAM: tl.constexpr,
    NUM_WORKERS: tl.constexpr,
):
    E: tl.constexpr = P * L
    EB: tl.constexpr = triton.next_power_of_2(E)
    eb = tl.arange(0, EB)
    num_slots = B * K

    if PARALLEL_HISTOGRAM:
        counts = tl.zeros((EB,), dtype=tl.int64)
        for worker in range(NUM_WORKERS):
            counts += tl.load(
                hist_partial + worker * E + eb,
                mask=eb < E,
                other=0,
            )
    else:
        counts = tl.zeros((EB,), dtype=tl.int64)
        for base in range(0, num_slots, BLOCK_SLOTS):
            idx = base + tl.arange(0, BLOCK_SLOTS)
            valid = idx < num_slots
            experts = tl.load(topk_idx + idx, mask=valid, other=-1).to(tl.int64)
            matches = (experts[None, :] == eb[:, None]) & valid[None, :]
            counts += tl.sum(matches.to(tl.int64), axis=1)
    local_row = count_matrix + RANK * E
    tl.store(local_row + eb, counts, mask=eb < E)

    sh.quiet_lowlevel(transport=sh.ACLSHMEM_TRANSPORT_MTE)
    for peer in range(P):
        if peer != RANK:
            sh.putmem_nbi(local_row, local_row, E * 8, peer)
    for peer in range(P):
        if peer != RANK:
            sh.quiet_lowlevel(peer, transport=sh.ACLSHMEM_TRANSPORT_UDMA)
            sh.signal_op(
                flags + (FLAG_BASE + RANK) * SIGNAL_STRIDE_C,
                epoch,
                sh.ACLSHMEM_SIGNAL_SET,
                peer,
            )

    for peer in range(P):
        if peer != RANK:
            _fused_wait_eq(flags + (FLAG_BASE + peer) * SIGNAL_STRIDE_C, epoch)
    count_ptr = count_matrix

    for le in range(L):
        c_le = tl.full((), 0, tl.int64)
        for src in range(P):
            c = tl.load(count_ptr + (src * P + RANK) * L + le)
            tl.store(recv_counts + src * L + le, c)
            c_le += c
        tl.store(expert_counts + le, c_le)

    total = tl.full((), 0, tl.int64)
    mb_total = tl.full((), 0, tl.int64)
    for le in range(L):
        tl.store(expert_offsets + le, total)
        row_count = tl.load(expert_counts + le)
        tl.store(mblock_offsets + le, mb_total)
        mb_total += tl.cdiv(row_count, 64)
        total += row_count
    tl.store(expert_offsets + L, total)
    tl.store(mblock_offsets + L, mb_total)
    for le in range(L):
        acc = tl.load(expert_offsets + le)
        for src in range(P):
            tl.store(source_offsets + le * P + src, acc)
            acc += tl.load(recv_counts + src * L + le)

    acc = tl.full((), 0, tl.int64)
    for dst in range(P):
        for le in range(L):
            b = dst * L + le
            c = tl.load(count_ptr + (RANK * P + dst) * L + le)
            tl.store(send_counts + b, c)
            tl.store(bucket_offsets + b, acc)
            tl.store(scratch + b, acc)
            acc += c

    if DO_SERIAL_SCATTER:
        for slot in range(0, num_slots):
            route_expert = tl.load(topk_idx + slot).to(tl.int64)
            route_dst = route_expert // L
            route_le = route_expert - route_dst * L
            route_bucket = route_dst * L + route_le
            route_row = tl.load(scratch + route_bucket)
            tl.store(scratch + route_bucket, route_row + 1)
            tl.store(scatter_map + slot, route_row)
            tl.store(bucket_routes + route_row, slot)
            bucket_start = tl.load(bucket_offsets + route_bucket)
            tl.store(route_pos + slot, route_row - bucket_start)


@triton.jit
def _fused_metadata_hist_partial(
    topk_idx,
    hist_partial,
    B,
    K: tl.constexpr,
    pid,
    GRID: tl.constexpr,
    E: tl.constexpr,
    BLOCK_SLOTS: tl.constexpr,
):
    """Compute each vector worker's partial route histogram without atomics."""
    EB: tl.constexpr = triton.next_power_of_2(E)
    eb = tl.arange(0, EB)
    num_slots = B * K
    counts = tl.zeros((EB,), dtype=tl.int64)
    for base in range(pid * BLOCK_SLOTS, num_slots, GRID * BLOCK_SLOTS):
        idx = base + tl.arange(0, BLOCK_SLOTS)
        valid = idx < num_slots
        experts = tl.load(topk_idx + idx, mask=valid, other=-1).to(tl.int64)
        matches = (experts[None, :] == eb[:, None]) & valid[None, :]
        counts += tl.sum(matches.to(tl.int64), axis=1)
    tl.store(
        hist_partial + pid * E + eb,
        counts,
        mask=eb < E,
    )
    sh.quiet_lowlevel(transport=sh.ACLSHMEM_TRANSPORT_MTE)


@triton.jit
def _fused_metadata_tables(
    count_matrix,
    all_bucket_offsets,
    send_dest_offsets,
    flags,
    pipe_flags,
    epoch,
    RANK: tl.constexpr,
    P: tl.constexpr,
    L: tl.constexpr,
    FLAG_BASE: tl.constexpr,
    SIGNAL_STRIDE_C: tl.constexpr,
    TABLE_SRC_READY_BASE: tl.constexpr,
    TABLE_DST_READY_BASE: tl.constexpr,
    pid,
    GRID: tl.constexpr,
):
    """Build heavy receive/combine tables in parallel across vector workers.

    Each task publishes its own epoch once its table rows are drained, mirroring
    AscendC's per-source/per-destination route descriptor readiness instead of
    a vector-wide phase barrier.
    """
    E: tl.constexpr = P * L
    count_ptr = count_matrix
    if pid < 2 * P:
        for task in range(pid, 2 * P, GRID):
            if task < P:
                src_i = task
                acc2 = tl.full((), 0, tl.int64)
                for dst_i in range(P):
                    for le_i in range(L):
                        b_i = dst_i * L + le_i
                        c_i = tl.load(count_ptr + (src_i * P + dst_i) * L + le_i)
                        tl.store(all_bucket_offsets + src_i * E + b_i, acc2)
                        acc2 += c_i
                sh.quiet_lowlevel(transport=sh.ACLSHMEM_TRANSPORT_MTE)
                sh.signal_op(
                    pipe_flags + (TABLE_SRC_READY_BASE + src_i) * SIGNAL_STRIDE_C,
                    epoch,
                    sh.ACLSHMEM_SIGNAL_SET,
                    RANK,
                )
            else:
                dst_i2 = task - P
                e_off = tl.full((), 0, tl.int64)
                for le_i2 in range(L):
                    prefix_src = tl.full((), 0, tl.int64)
                    for src_i2 in range(P):
                        c_i2 = tl.load(count_ptr + (src_i2 * P + dst_i2) * L + le_i2)
                        if src_i2 < RANK:
                            prefix_src += c_i2
                    tl.store(send_dest_offsets + dst_i2 * L + le_i2, e_off + prefix_src)
                    for src_i3 in range(P):
                        e_off += tl.load(count_ptr + (src_i3 * P + dst_i2) * L + le_i2)
                sh.quiet_lowlevel(transport=sh.ACLSHMEM_TRANSPORT_MTE)
                sh.signal_op(
                    pipe_flags + (TABLE_DST_READY_BASE + dst_i2) * SIGNAL_STRIDE_C,
                    epoch,
                    sh.ACLSHMEM_SIGNAL_SET,
                    RANK,
                )


@triton.jit
def _fused_metadata_scatter(
    topk_idx,
    bucket_offsets,
    scatter_map,
    route_pos,
    bucket_routes,
    pipe_flags,
    epoch,
    num_slots,
    pid,
    GRID: tl.constexpr,
    RANK: tl.constexpr,
    E: tl.constexpr,
    BLOCK: tl.constexpr,
    SCATTER_READY_BASE: tl.constexpr,
    SIGNAL_STRIDE_C: tl.constexpr,
):
    """Parallel stable slot->bucket-row permutation (one bucket per worker).

    ``bucket_offsets`` has one entry per global expert id ``b`` for this
    source rank.  Within each bucket, slots are appended in increasing slot
    order via a per-chunk inclusive ``tl.cumsum``, so the result is identical
    to the serial scalar scatter loop in ``_fused_metadata`` without atomics.
    """
    offs = tl.arange(0, BLOCK)
    for b in range(pid, E, GRID):
        base = tl.load(bucket_offsets + b)
        running = tl.full((), 0, tl.int64)
        for start in range(0, num_slots, BLOCK):
            idx = start + offs
            valid = idx < num_slots
            experts = tl.load(topk_idx + idx, mask=valid, other=-1).to(tl.int64)
            match = (experts == b) & valid
            m = match.to(tl.int64)
            c = tl.cumsum(m, axis=0)
            pos = running + c - 1
            row = base + pos
            tl.store(scatter_map + idx, row, mask=match)
            tl.store(route_pos + idx, pos, mask=match)
            tl.store(bucket_routes + row, idx, mask=match)
            running += tl.sum(m, axis=0)
        sh.quiet_lowlevel(transport=sh.ACLSHMEM_TRANSPORT_MTE)
        sh.signal_op(
            pipe_flags + (SCATTER_READY_BASE + b) * SIGNAL_STRIDE_C,
            epoch,
            sh.ACLSHMEM_SIGNAL_SET,
            RANK,
        )


@triton.jit
def _fused_metadata_scatter_bucket(
    topk_idx,
    bucket_offsets,
    scatter_map,
    route_pos,
    bucket_routes,
    pipe_flags,
    epoch,
    num_slots,
    pid,
    GRID: tl.constexpr,
    RANK: tl.constexpr,
    E: tl.constexpr,
    SCATTER_READY_BASE: tl.constexpr,
    SIGNAL_STRIDE_C: tl.constexpr,
):
    """Per-bucket stable slot scatter for small plans (scalar bucket scan)."""
    for b in range(pid, E, GRID):
        base = tl.load(bucket_offsets + b)
        running = tl.full((), 0, tl.int64)
        for slot in range(0, num_slots):
            expert = tl.load(topk_idx + slot).to(tl.int64)
            if expert == b:
                row = base + running
                tl.store(scatter_map + slot, row)
                tl.store(route_pos + slot, running)
                tl.store(bucket_routes + row, slot.to(tl.int64))
                running += 1
        sh.quiet_lowlevel(transport=sh.ACLSHMEM_TRANSPORT_MTE)
        sh.signal_op(
            pipe_flags + (SCATTER_READY_BASE + b) * SIGNAL_STRIDE_C,
            epoch,
            sh.ACLSHMEM_SIGNAL_SET,
            RANK,
        )


@triton.jit
def _fused_zero_pipe_flags(pipe_flags, num_slots, pid, GRID: tl.constexpr):
    BLOCK: tl.constexpr = 128
    offs = tl.arange(0, BLOCK)
    for base in range(pid * BLOCK, num_slots, GRID * BLOCK):
        idx = base + offs
        tl.store(
            pipe_flags + idx * 16,
            0,
            mask=idx < num_slots,
        )


@triton.jit
def _fused_pack_ready_tiles(
    x,
    x_sf,
    topk_weights,
    bucket_routes,
    send_counts,
    bucket_offsets,
    source_offsets,
    recv_x,
    recv_sf,
    recv_w,
    packed_x,
    packed_sf,
    packed_w,
    pipe_flags,
    epoch,
    H,
    K: tl.constexpr,
    BF16_INPUT: tl.constexpr,
    TOPK_WEIGHTS_TYPE: tl.constexpr,
    pid,
    GRID: tl.constexpr,
    RANK: tl.constexpr,
    P: tl.constexpr,
    L: tl.constexpr,
    PACK_READY_BASE: tl.constexpr,
    SCATTER_READY_BASE: tl.constexpr,
    PACK_H_TILES: tl.constexpr,
    SIGNAL_STRIDE_C: tl.constexpr,
):
    """Pack (dst, local_expert, hidden-tile) slices across all vector workers.

    Each task owns one complete hidden tile of one bucket, so it can publish a
    per-(bucket, CV) packReady[peer, cv, h_tile] epoch without a vector-wide
    barrier. Dispatch waits exactly the hidden tiles belonging to its bucket,
    mirroring AscendC's per-peer/CV row completion protocol while keeping all
    vector workers busy on small buckets.
    """
    BM: tl.constexpr = 16
    BH: tl.constexpr = 1024
    G: tl.constexpr = BH // 32
    E: tl.constexpr = P * L
    sf_total = H // 32
    total_tasks = E * PACK_H_TILES
    r_offs = tl.arange(0, BM)
    c_offs = tl.arange(0, BH)
    g_offs = tl.arange(0, G)
    for task in range(pid, total_tasks, GRID):
        b = task // PACK_H_TILES
        ht = task % PACK_H_TILES
        _fused_wait_eq(pipe_flags + (SCATTER_READY_BASE + b) * SIGNAL_STRIDE_C, epoch)
        br = bucket_routes
        count = tl.load(send_counts + b).to(tl.int32)
        base = tl.load(bucket_offsets + b).to(tl.int64)
        dst = b // L
        le = b - dst * L
        self_dst = dst == RANK
        # AscendC SelfDispatch is owned by Pack: self rows go straight into
        # the local receive segment; remote buckets stay in packed_* for UDMA.
        dst_base = tl.load(
            source_offsets + le * P + RANK
        ).to(tl.int64)
        cols = ht * BH + c_offs
        cmask = cols < H
        sf_cols = ht * G + g_offs
        sf_h_mask = sf_cols < sf_total
        for r0 in range(0, count, BM):
            rows = base + r0 + r_offs
            rmask = (r0 + r_offs) < count
            slot = tl.load(br + rows, mask=rmask, other=0).to(tl.int64)
            token = slot // K
            rows64 = rows.to(tl.int64)
            self_rows = dst_base + (r0 + r_offs).to(tl.int64)
            mask = rmask[:, None] & cmask[None, :]
            sf_mask = rmask[:, None] & sf_h_mask[None, :]
            x_ptrs = x + token[:, None] * H + cols[None, :]
            if BF16_INPUT:
                raw = tl.load(
                    x_ptrs,
                    mask=mask,
                    other=0.0,
                ).to(tl.float32)
                groups = raw.reshape(BM, G, 32)
                amax = tl.max(tl.abs(groups), axis=2)
                e = tl.where(
                    amax > 0.0, tl.floor(tl.log2(amax)) - 8.0, -127.0
                )
                e = tl.maximum(e, -127.0)
                q = groups * tl.exp2(-e)[:, :, None]
                q = tl.minimum(tl.maximum(q, -448.0), 448.0)
                values = q.reshape(BM, BH).to(packed_x.dtype.element_ty)
                sf_values = (e + 127.0).to(tl.int32).to(tl.uint8)
            else:
                values = tl.load(
                    x_ptrs,
                    mask=mask,
                    other=0.0,
                )
                sf_values = tl.load(
                    x_sf + token[:, None] * sf_total + sf_cols[None, :],
                    mask=sf_mask,
                    other=0,
                )
            if self_dst:
                tl.store(
                    recv_x + self_rows[:, None] * H + cols[None, :],
                    values,
                    mask=mask,
                )
                tl.store(
                    recv_sf + self_rows[:, None] * sf_total + sf_cols[None, :],
                    sf_values,
                    mask=sf_mask,
                )
                if TOPK_WEIGHTS_TYPE == 1:
                    if ht == 0:
                        w = tl.load(
                            topk_weights + slot, mask=rmask, other=0.0
                        ).to(tl.float32)
                        tl.store(recv_w + self_rows, w, mask=rmask)
            else:
                tl.store(
                    packed_x + rows64[:, None] * H + cols[None, :],
                    values,
                    mask=mask,
                )
                tl.store(
                    packed_sf + rows64[:, None] * sf_total + sf_cols[None, :],
                    sf_values,
                    mask=sf_mask,
                )
                if TOPK_WEIGHTS_TYPE == 1:
                    if ht == 0:
                        w = tl.load(
                            topk_weights + slot, mask=rmask, other=0.0
                        ).to(tl.float32)
                        tl.store(packed_w + rows64, w, mask=rmask)
        sh.quiet_lowlevel(transport=sh.ACLSHMEM_TRANSPORT_MTE)
        sh.signal_op(
            pipe_flags
            + (PACK_READY_BASE + b * PACK_H_TILES + ht) * SIGNAL_STRIDE_C,
            epoch,
            sh.ACLSHMEM_SIGNAL_SET,
            RANK,
        )


@triton.jit
def _fused_dispatch_send(
    packed_x,
    packed_sf,
    packed_w,
    recv_x,
    recv_sf,
    recv_w,
    send_counts,
    bucket_offsets,
    send_dest_offsets,
    pipe_flags,
    flags,
    epoch,
    H,
    pid,
    GRID: tl.constexpr,
    RANK: tl.constexpr,
    P: tl.constexpr,
    L: tl.constexpr,
    TOPK_WEIGHTS_TYPE: tl.constexpr,
    FLAG_BASE: tl.constexpr,
    SIGNAL_STRIDE_C: tl.constexpr,
    LOCAL_DISPATCH_SLOT: tl.constexpr,
    PACK_READY_BASE: tl.constexpr,
    PACK_H_TILES: tl.constexpr,
    TABLE_DST_READY_BASE: tl.constexpr,
    MAX_X_ELEMS: tl.constexpr,
    MAX_SF_ELEMS: tl.constexpr,
    MAX_W_ELEMS: tl.constexpr,
):
    sf_cols = H // 32
    BH: tl.constexpr = 256
    BSF: tl.constexpr = 64
    ROW_CHUNK: tl.constexpr = 16
    recv_x_u8 = recv_x.to(tl.pointer_type(tl.uint8))
    packed_x_u8 = packed_x.to(tl.pointer_type(tl.uint8))
    for dst in range(pid, P, GRID):
        if dst != RANK:
            _fused_wait_eq(pipe_flags + (TABLE_DST_READY_BASE + dst) * SIGNAL_STRIDE_C, epoch)
        for le_wait in range(L):
            b_wait = dst * L + le_wait
            for ht_wait in range(PACK_H_TILES):
                _fused_wait_eq(pipe_flags
                    + (PACK_READY_BASE + b_wait * PACK_H_TILES + ht_wait)
                    * SIGNAL_STRIDE_C, epoch)
        p_x_u8 = packed_x_u8
        p_sf = packed_sf
        p_w = packed_w
        s_cnt = send_counts
        b_off = bucket_offsets
        s_dst = send_dest_offsets
        if dst != RANK:
            for le in range(L):
                b = dst * L + le
                count = tl.load(s_cnt + b).to(tl.int64)
                if count > 0:
                    src_row = tl.load(b_off + b).to(tl.int64)
                    dst_row = tl.load(s_dst + b).to(tl.int64)
                    elem_x = count * H
                    for off in range(0, elem_x, MAX_X_ELEMS):
                        n = tl.minimum(elem_x - off, MAX_X_ELEMS)
                        sh.putmem_nbi(
                            recv_x_u8 + dst_row * H + off,
                            p_x_u8 + src_row * H + off,
                            n.to(tl.int32),
                            dst,
                        )
                    elem_sf = count * sf_cols
                    for off in range(0, elem_sf, MAX_SF_ELEMS):
                        n = tl.minimum(elem_sf - off, MAX_SF_ELEMS)
                        sh.putmem_nbi(
                            recv_sf + dst_row * sf_cols + off,
                            p_sf + src_row * sf_cols + off,
                            n.to(tl.int32),
                            dst,
                        )
                    if TOPK_WEIGHTS_TYPE == 1:
                        for off in range(0, count, MAX_W_ELEMS):
                            n = tl.minimum(count - off, MAX_W_ELEMS)
                            sh.putmem_nbi(
                                recv_w + dst_row + off,
                                p_w + src_row + off,
                                (n * 4).to(tl.int32),
                                dst,
                            )
            sh.quiet_lowlevel(dst, transport=sh.ACLSHMEM_TRANSPORT_UDMA)
            sh.signal_op(
                flags + (FLAG_BASE + RANK) * SIGNAL_STRIDE_C,
                epoch,
                sh.ACLSHMEM_SIGNAL_SET,
                dst,
            )
        else:
            # Self rows were written directly to recv_* by Pack; only publish
            # local dispatch completion after those pack tasks are drained.
            sh.quiet_lowlevel(transport=sh.ACLSHMEM_TRANSPORT_MTE)
            sh.signal_op(
                pipe_flags + LOCAL_DISPATCH_SLOT * SIGNAL_STRIDE_C,
                epoch.to(tl.int32),
                sh.ACLSHMEM_SIGNAL_SET,
                RANK,
            )


@triton.jit
def _fused_gmm1_cube(
    x,
    x_scale,
    weight,
    weight_scale,
    gate_up,
    expert_offsets,
    H,
    I_R,
    pid,
    GRID: tl.constexpr,
    TILE_BN: tl.constexpr,
    TILE_BK: tl.constexpr,
    L: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    hist_partial,
    epoch,
    SENTINEL_OFFSET: tl.constexpr,
):
    BM: tl.constexpr = 64
    BN: tl.constexpr = TILE_BN
    BK: tl.constexpr = TILE_BK
    KG: tl.constexpr = TILE_BK // 32
    k_blocks = H // 32
    k_iters = H // BK
    n_tiles = tl.cdiv(I_R, BN)
    offs_k = tl.arange(0, BK)
    offs_kb = tl.arange(0, KG)
    offs_n_base = tl.arange(0, BN)
    task_id = tl.full((), 0, tl.int32)
    sentinel = tl.load(hist_partial + SENTINEL_OFFSET + pid)
    wait_shift = (sentinel != epoch.to(tl.int64)).to(tl.int32)
    two_i = 2 * I_R
    for g in range(L):
        start = tl.load(expert_offsets + g).to(tl.int32)
        end = tl.load(expert_offsets + g + 1).to(tl.int32)
        count_g = end - start
        m_tiles = tl.cdiv(count_g, BM)
        g64 = g.to(tl.int64)
        w_g = weight + g64 * H * two_i
        ws_g = weight_scale + g64 * two_i * k_blocks
        for nt in range(0, n_tiles):
            offs_n = nt * BN + offs_n_base
            n_mask = offs_n < I_R
            for mt in range(0, m_tiles):
                if (task_id % GRID) == pid:
                    offs_m = start + mt * BM + tl.arange(0, BM) + wait_shift
                    m_mask = offs_m < end
                    acc_gate = tl.zeros((BM, BN), dtype=tl.float32)
                    acc_up = tl.zeros((BM, BN), dtype=tl.float32)
                    for kk in range(0, k_iters):
                        k_ofs = kk * BK
                        kb = kk * KG + offs_kb
                        x_tile = tl.load(
                            x + offs_m[:, None].to(tl.int64) * H + (k_ofs + offs_k)[None, :],
                            mask=m_mask[:, None],
                            other=0.0,
                        )
                        wg_tile = tl.load(
                            w_g + (k_ofs + offs_k)[:, None] * two_i + offs_n[None, :],
                            mask=n_mask[None, :],
                            other=0.0,
                        )
                        wu_tile = tl.load(
                            w_g + (k_ofs + offs_k)[:, None] * two_i + (I_R + offs_n)[None, :],
                            mask=n_mask[None, :],
                            other=0.0,
                        )
                        xs_tile = tl.load(
                            x_scale + offs_m[:, None].to(tl.int64) * k_blocks + kb[None, :],
                            mask=m_mask[:, None],
                            other=0,
                        )
                        wsg_tile = tl.load(
                            ws_g + offs_n[:, None] * k_blocks + kb[None, :],
                            mask=n_mask[:, None],
                            other=0,
                        )
                        wsu_tile = tl.load(
                            ws_g + (I_R + offs_n)[:, None] * k_blocks + kb[None, :],
                            mask=n_mask[:, None],
                            other=0,
                        )
                        ext.compile_hint(x_tile, "dot_pad_only_k")
                        acc_gate = tl.dot_scaled(
                            x_tile, xs_tile, "e4m3", wg_tile, wsg_tile, "e4m3", acc=acc_gate
                        )
                        acc_up = tl.dot_scaled(
                            x_tile, xs_tile, "e4m3", wu_tile, wsu_tile, "e4m3", acc=acc_up
                        )
                    gate_bf = acc_gate.to(tl.bfloat16)
                    up_bf = acc_up.to(tl.bfloat16)
                    rows64 = offs_m[:, None].to(tl.int64)
                    col_mask = m_mask[:, None] & n_mask[None, :]
                    tl.store(
                        gate_up + rows64 * ROW_STRIDE + offs_n[None, :],
                        gate_bf,
                        mask=col_mask,
                    )
                    tl.store(
                        gate_up + rows64 * ROW_STRIDE + (I_R + offs_n)[None, :],
                        up_bf,
                        mask=col_mask,
                    )
                task_id += 1


@triton.jit
def _fused_gmm1_epilogue_pipe(
    gate_up,
    act_fp8,
    act_sf,
    recv_w,
    expert_offsets,
    mblock_offsets,
    pipe_flags,
    limit,
    I_R,
    epoch,
    pid,
    GRID: tl.constexpr,
    L: tl.constexpr,
    TOPK_WEIGHTS_TYPE: tl.constexpr,
    SIGNAL_STRIDE: tl.constexpr,
    RANK: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
):
    BM1: tl.constexpr = 64
    BN1: tl.constexpr = 128
    BMV: tl.constexpr = 32
    BNV: tl.constexpr = 64
    NG: tl.constexpr = BNV // 32
    i_blocks = I_R // 32
    n_tiles = tl.cdiv(I_R, BN1)
    sub_rows = tl.arange(0, BMV)
    sub_cols = tl.arange(0, BNV)
    sub_g = tl.arange(0, NG)
    task_id = tl.full((), 0, tl.int32)
    for g in range(L):
        start = tl.load(expert_offsets + g).to(tl.int32)
        end = tl.load(expert_offsets + g + 1).to(tl.int32)
        count_g = end - start
        m_tiles = tl.cdiv(count_g, BM1)
        mb_base = tl.load(mblock_offsets + g).to(tl.int32)
        for nt in range(0, n_tiles):
            for mt in range(0, m_tiles):
                if (task_id % GRID) == pid:
                    for sr in tl.static_range(0, BM1, BMV):
                        rows = start + mt * BM1 + sr + sub_rows
                        rmask = rows < end
                        rows64 = rows.to(tl.int64)
                        for sc in tl.static_range(0, BN1, BNV):
                            cols = nt * BN1 + sc + sub_cols
                            cmask = cols < I_R
                            gate = tl.load(
                                gate_up + rows64[:, None] * ROW_STRIDE + cols[None, :],
                                mask=rmask[:, None] & cmask[None, :],
                                other=0.0,
                            ).to(tl.float32)
                            up = tl.load(
                                gate_up + rows64[:, None] * ROW_STRIDE + (I_R + cols)[None, :],
                                mask=rmask[:, None] & cmask[None, :],
                                other=0.0,
                            ).to(tl.float32)
                            gate = tl.minimum(gate, limit)
                            up = tl.minimum(tl.maximum(up, -limit), limit)
                            neg_gate = tl.minimum(tl.maximum(-gate, -80.0), 80.0)
                            s = gate / (1.0 + tl.exp(neg_gate)) * up
                            if TOPK_WEIGHTS_TYPE == 1:
                                route = tl.load(
                                    recv_w + rows64, mask=rmask, other=0.0
                                ).to(tl.float32)
                                s = s * route[:, None]
                            s = tl.where(cmask[None, :], s, 0.0)
                            s = s.to(tl.bfloat16).to(tl.float32)
                            groups = s.reshape(BMV, NG, 32)
                            amax = tl.max(tl.abs(groups), axis=2)
                            e = tl.where(
                                amax > 0.0, tl.floor(tl.log2(amax)) - 8.0, -127.0
                            )
                            e = tl.maximum(e, -127.0)
                            q = groups * tl.exp2(-e)[:, :, None]
                            q = tl.minimum(tl.maximum(q, -448.0), 448.0)
                            tl.store(
                                act_fp8 + rows64[:, None] * I_R + cols[None, :],
                                q.reshape(BMV, BNV).to(act_fp8.dtype.element_ty),
                                mask=rmask[:, None] & cmask[None, :],
                            )
                            gcols = nt * (BN1 // 32) + (sc // 32) + sub_g
                            tl.store(
                                act_sf + rows64[:, None] * i_blocks + gcols[None, :],
                                (e + 127.0).to(tl.int32).to(tl.uint8),
                                mask=rmask[:, None] & (gcols[None, :] < i_blocks),
                            )
                    sh.quiet_lowlevel(transport=sh.ACLSHMEM_TRANSPORT_MTE)
                    mb = mb_base + mt
                    sh.signal_op(
                        pipe_flags + mb * SIGNAL_STRIDE,
                        1,
                        sh.ACLSHMEM_SIGNAL_ADD,
                        RANK,
                    )
                task_id += 1


@triton.jit
def _fused_gmm1_epilogue(
    gate_up,
    act_fp8,
    act_sf,
    recv_w,
    expert_offsets,
    limit,
    I_R,
    pid,
    GRID: tl.constexpr,
    L: tl.constexpr,
    TOPK_WEIGHTS_TYPE: tl.constexpr,
):
    BM: tl.constexpr = 32
    BN: tl.constexpr = 64
    NG: tl.constexpr = BN // 32
    total_rows = tl.load(expert_offsets + L).to(tl.int32)
    two_i = 2 * I_R
    i_blocks = I_R // 32
    n_tiles = tl.cdiv(I_R, BN)
    m_tiles = tl.cdiv(total_rows, BM)
    total_tasks = m_tiles * n_tiles
    r_offs = tl.arange(0, BM)
    c_offs = tl.arange(0, BN)
    g_offs = tl.arange(0, NG)
    for task in range(pid, total_tasks, GRID):
        mt = task // n_tiles
        nt = task % n_tiles
        rows = mt * BM + r_offs
        rmask = rows < total_rows
        cols = nt * BN + c_offs
        cmask = cols < I_R
        rows64 = rows.to(tl.int64)
        gate = tl.load(
            gate_up + rows64[:, None] * two_i + cols[None, :],
            mask=rmask[:, None] & cmask[None, :],
            other=0.0,
        ).to(tl.float32)
        up = tl.load(
            gate_up + rows64[:, None] * two_i + (I_R + cols)[None, :],
            mask=rmask[:, None] & cmask[None, :],
            other=0.0,
        ).to(tl.float32)
        gate = tl.minimum(gate, limit)
        up = tl.minimum(tl.maximum(up, -limit), limit)
        neg_gate = tl.minimum(tl.maximum(-gate, -80.0), 80.0)
        s = gate / (1.0 + tl.exp(neg_gate)) * up
        if TOPK_WEIGHTS_TYPE == 1:
            route = tl.load(recv_w + rows64, mask=rmask, other=0.0).to(tl.float32)
            s = s * route[:, None]
        s = tl.where(cmask[None, :], s, 0.0)
        s = s.to(tl.bfloat16).to(tl.float32)
        groups = s.reshape(BM, NG, 32)
        amax = tl.max(tl.abs(groups), axis=2)
        e = tl.where(amax > 0.0, tl.floor(tl.log2(amax)) - 8.0, -127.0)
        e = tl.maximum(e, -127.0)
        q = groups * tl.exp2(-e)[:, :, None]
        q = tl.minimum(tl.maximum(q, -448.0), 448.0)
        tl.store(
            act_fp8 + rows64[:, None] * I_R + cols[None, :],
            q.reshape(BM, BN).to(act_fp8.dtype.element_ty),
            mask=rmask[:, None] & cmask[None, :],
        )
        gcols = nt * NG + g_offs
        tl.store(
            act_sf + rows64[:, None] * i_blocks + gcols[None, :],
            (e + 127.0).to(tl.int32).to(tl.uint8),
            mask=rmask[:, None] & (gcols[None, :] < i_blocks),
        )


@triton.jit
def _fused_gmm2_cube(
    act,
    act_sf,
    weight,
    weight_scale,
    gmm2_out,
    expert_offsets,
    mblock_offsets,
    H,
    I_R,
    pid,
    GRID: tl.constexpr,
    TILE_BN: tl.constexpr,
    TILE_BK: tl.constexpr,
    L: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    hist_partial,
    epoch,
    SENTINEL_OFFSET: tl.constexpr,
):
    BM: tl.constexpr = 64
    BN: tl.constexpr = TILE_BN
    BK: tl.constexpr = TILE_BK
    KG: tl.constexpr = TILE_BK // 32
    i_blocks = I_R // 32
    k_iters = I_R // BK
    n_tiles = tl.cdiv(H, BN)
    offs_k = tl.arange(0, BK)
    offs_kb = tl.arange(0, KG)
    offs_n_base = tl.arange(0, BN)
    task_id = tl.full((), 0, tl.int32)
    sentinel = tl.load(hist_partial + SENTINEL_OFFSET + pid)
    wait_shift = (sentinel != epoch.to(tl.int64)).to(tl.int32)
    for g in range(L):
        start = tl.load(expert_offsets + g).to(tl.int32)
        end = tl.load(expert_offsets + g + 1).to(tl.int32)
        count_g = end - start
        m_tiles = tl.cdiv(count_g, BM)
        g64 = g.to(tl.int64)
        w_g = weight + g64 * I_R * H
        ws_g = weight_scale + g64 * H * i_blocks
        mb_base = tl.load(mblock_offsets + g).to(tl.int32)
        for nt in range(0, n_tiles):
            offs_n = nt * BN + offs_n_base
            n_mask = offs_n < H
            for mt in range(0, m_tiles):
                if (task_id % GRID) == pid:
                    offs_m = start + mt * BM + tl.arange(0, BM) + wait_shift
                    m_mask = offs_m < end
                    acc = tl.zeros((BM, BN), dtype=tl.float32)
                    for kk in range(0, k_iters):
                        k_ofs = kk * BK
                        kb = kk * KG + offs_kb
                        a_tile = tl.load(
                            act + offs_m[:, None].to(tl.int64) * I_R + (k_ofs + offs_k)[None, :],
                            mask=m_mask[:, None],
                            other=0.0,
                        )
                        asf_tile = tl.load(
                            act_sf + offs_m[:, None].to(tl.int64) * i_blocks + kb[None, :],
                            mask=m_mask[:, None],
                            other=0,
                        )
                        w_tile = tl.load(
                            w_g + (k_ofs + offs_k)[:, None] * H + offs_n[None, :],
                            mask=n_mask[None, :],
                            other=0.0,
                        )
                        ws_tile = tl.load(
                            ws_g + offs_n[:, None] * i_blocks + kb[None, :],
                            mask=n_mask[:, None],
                            other=0,
                        )
                        ext.compile_hint(a_tile, "dot_pad_only_k")
                        acc = tl.dot_scaled(
                            a_tile, asf_tile, "e4m3",
                            w_tile, ws_tile, "e4m3", acc=acc,
                        )
                    tl.store(
                        gmm2_out + offs_m[:, None].to(tl.int64) * ROW_STRIDE + offs_n[None, :],
                        acc.to(gmm2_out.dtype.element_ty),
                        mask=m_mask[:, None] & n_mask[None, :],
                    )
                task_id += 1


@triton.jit
def _fused_gmm2_serialize(
    gmm2_out,
    hist_partial,
    expert_offsets,
    mblock_offsets,
    pipe_flags,
    H,
    pid,
    GRID: tl.constexpr,
    L: tl.constexpr,
    TILE_BN: tl.constexpr,
    SIGNAL_STRIDE: tl.constexpr,
    G2_BASE: tl.constexpr,
    RANK: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    epoch,
    TOUCH_OFFSET: tl.constexpr,
):
    BM: tl.constexpr = 64
    n_tiles = tl.cdiv(H, TILE_BN)
    task_id = tl.full((), 0, tl.int32)
    for g in range(L):
        start = tl.load(expert_offsets + g).to(tl.int32)
        end = tl.load(expert_offsets + g + 1).to(tl.int32)
        count_g = end - start
        m_tiles = tl.cdiv(count_g, BM)
        mb_base = tl.load(mblock_offsets + g).to(tl.int32)
        for nt in range(0, n_tiles):
            for mt in range(0, m_tiles):
                if (task_id % GRID) == pid:
                    # A scalar touch of the paired Cube GMM2 output creates
                    # the GM dependency that makes automatic CV sync order
                    # Cube -> Vector before the G2 counter is published.
                    row = start + mt * BM
                    touch = tl.load(gmm2_out + row.to(tl.int64) * ROW_STRIDE)
                    tl.store(
                        hist_partial + TOUCH_OFFSET + pid,
                        touch.to(tl.float32).to(tl.int64),
                    )
                    sh.quiet_lowlevel(transport=sh.ACLSHMEM_TRANSPORT_MTE)
                    mb = mb_base + mt
                    sh.signal_op(
                        pipe_flags + (G2_BASE + mb) * SIGNAL_STRIDE,
                        1,
                        sh.ACLSHMEM_SIGNAL_ADD,
                        RANK,
                    )
                task_id += 1


@triton.jit
def _fused_shared_gmm1_cube(
    x,
    x_scale,
    weight,
    weight_scale,
    shared_gate_up,
    B,
    H,
    I_S,
    S,
    pid,
    GRID: tl.constexpr,
    TILE_BN: tl.constexpr,
    TILE_BK: tl.constexpr,
):
    BM: tl.constexpr = 32
    BN: tl.constexpr = TILE_BN
    BK: tl.constexpr = TILE_BK
    KG: tl.constexpr = TILE_BK // 32
    k_blocks = H // 32
    k_iters = H // BK
    n_tiles = tl.cdiv(I_S, BN)
    m_tiles = tl.cdiv(B, BM)
    offs_k = tl.arange(0, BK)
    offs_kb = tl.arange(0, KG)
    offs_n_base = tl.arange(0, BN)
    row_offs = tl.arange(0, BM)
    task_id = tl.full((), 0, tl.int32)
    two_i = 2 * I_S
    for s in range(S):
        s64 = s.to(tl.int64)
        w_s = weight + s64 * H * two_i
        ws_s = weight_scale + s64 * two_i * k_blocks
        for nt in range(0, n_tiles):
            offs_n = nt * BN + offs_n_base
            n_mask = offs_n < I_S
            for mt in range(0, m_tiles):
                if (task_id % GRID) == pid:
                    offs_m = mt * BM + row_offs
                    m_mask = offs_m < B
                    acc_gate = tl.zeros((BM, BN), dtype=tl.float32)
                    acc_up = tl.zeros((BM, BN), dtype=tl.float32)
                    for kk in range(0, k_iters):
                        k_ofs = kk * BK
                        kb = kk * KG + offs_kb
                        x_tile = tl.load(
                            x + offs_m[:, None].to(tl.int64) * H + (k_ofs + offs_k)[None, :],
                            mask=m_mask[:, None],
                            other=0.0,
                        )
                        wg_tile = tl.load(
                            w_s + (k_ofs + offs_k)[:, None] * two_i + offs_n[None, :],
                            mask=n_mask[None, :],
                            other=0.0,
                        )
                        wu_tile = tl.load(
                            w_s + (k_ofs + offs_k)[:, None] * two_i + (I_S + offs_n)[None, :],
                            mask=n_mask[None, :],
                            other=0.0,
                        )
                        xs_tile = tl.load(
                            x_scale + offs_m[:, None].to(tl.int64) * k_blocks + kb[None, :],
                            mask=m_mask[:, None],
                            other=0,
                        )
                        wsg_tile = tl.load(
                            ws_s + offs_n[:, None] * k_blocks + kb[None, :],
                            mask=n_mask[:, None],
                            other=0,
                        )
                        wsu_tile = tl.load(
                            ws_s + (I_S + offs_n)[:, None] * k_blocks + kb[None, :],
                            mask=n_mask[:, None],
                            other=0,
                        )
                        ext.compile_hint(x_tile, "dot_pad_only_k")
                        acc_gate = tl.dot_scaled(
                            x_tile, xs_tile, "e4m3", wg_tile, wsg_tile, "e4m3", acc=acc_gate
                        )
                        acc_up = tl.dot_scaled(
                            x_tile, xs_tile, "e4m3", wu_tile, wsu_tile, "e4m3", acc=acc_up
                        )
                    rows64 = (s64 * B + offs_m[:, None]).to(tl.int64)
                    col_mask = m_mask[:, None] & n_mask[None, :]
                    tl.store(
                        shared_gate_up + rows64 * two_i + offs_n[None, :],
                        acc_gate.to(tl.bfloat16),
                        mask=col_mask,
                    )
                    tl.store(
                        shared_gate_up + rows64 * two_i + (I_S + offs_n)[None, :],
                        acc_up.to(tl.bfloat16),
                        mask=col_mask,
                    )
                task_id += 1


@triton.jit
def _fused_shared_epilogue(
    shared_gate_up,
    shared_act_fp8,
    shared_act_sf,
    limit,
    B,
    I_S,
    S,
    pid,
    pipe_flags,
    GRID: tl.constexpr,
    SHARED_BASE: tl.constexpr,
    SIGNAL_STRIDE_C: tl.constexpr,
    RANK: tl.constexpr,
):
    # Match _fused_shared_gmm1_cube's tile ownership exactly so each AIV0
    # consumes the shared GMM1 tiles produced by its paired AIC; automatic
    # cross-core synchronization orders the GM dependency.
    BM: tl.constexpr = 32
    BN: tl.constexpr = 128
    BNV: tl.constexpr = 64
    NG: tl.constexpr = BNV // 32
    two_i = 2 * I_S
    pad_blocks = ((I_S + 63) // 64) * 2
    pad_k = pad_blocks * 32
    n_tiles = tl.cdiv(I_S, BN)
    m_tiles = tl.cdiv(B, BM)
    r_offs = tl.arange(0, BM)
    c_offs = tl.arange(0, BNV)
    g_offs = tl.arange(0, NG)
    task_id = tl.full((), 0, tl.int32)
    for s in range(S):
        s64 = s.to(tl.int64)
        for nt in range(0, n_tiles):
            for mt in range(0, m_tiles):
                if (task_id % GRID) == pid:
                    rows = mt * BM + r_offs
                    rmask = rows < B
                    rows64 = s64 * B + rows.to(tl.int64)
                    for sc in tl.static_range(0, BN, BNV):
                        cols = nt * BN + sc + c_offs
                        cmask = cols < I_S
                        gate = tl.load(
                            shared_gate_up + rows64[:, None] * two_i + cols[None, :],
                            mask=rmask[:, None] & cmask[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        up = tl.load(
                            shared_gate_up + rows64[:, None] * two_i + (I_S + cols)[None, :],
                            mask=rmask[:, None] & cmask[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        gate = tl.minimum(gate, limit)
                        up = tl.minimum(tl.maximum(up, -limit), limit)
                        neg_gate = tl.minimum(tl.maximum(-gate, -80.0), 80.0)
                        a = gate / (1.0 + tl.exp(neg_gate)) * up
                        a = tl.where(cmask[None, :], a, 0.0)
                        a = a.to(tl.bfloat16).to(tl.float32)
                        groups = a.reshape(BM, NG, 32)
                        amax = tl.max(tl.abs(groups), axis=2)
                        e = tl.where(
                            amax > 0.0, tl.floor(tl.log2(amax)) - 8.0, -127.0
                        )
                        e = tl.maximum(e, -127.0)
                        q = groups * tl.exp2(-e)[:, :, None]
                        q = tl.minimum(tl.maximum(q, -448.0), 448.0)
                        pad_mask = rmask[:, None] & (cols[None, :] < pad_k)
                        tl.store(
                            shared_act_fp8 + rows64[:, None] * pad_k + cols[None, :],
                            q.reshape(BM, BNV).to(shared_act_fp8.dtype.element_ty),
                            mask=pad_mask,
                        )
                        gcols = nt * (BN // 32) + (sc // 32) + g_offs
                        tl.store(
                            shared_act_sf + rows64[:, None] * pad_blocks + gcols[None, :],
                            (e + 127.0).to(tl.int32).to(tl.uint8),
                            mask=rmask[:, None] & (gcols[None, :] < pad_blocks),
                        )
                    sh.quiet_lowlevel(transport=sh.ACLSHMEM_TRANSPORT_MTE)
                    sh.signal_op(
                        pipe_flags + (SHARED_BASE + s * m_tiles + mt) * SIGNAL_STRIDE_C,
                        1,
                        sh.ACLSHMEM_SIGNAL_ADD,
                        RANK,
                    )
                task_id += 1


@triton.jit
def _fused_shared_gmm2_cube(
    act,
    act_sf,
    weight,
    weight_scale,
    shared_out,
    B,
    H,
    I_S,
    S,
    pid,
    GRID: tl.constexpr,
    TILE_BN: tl.constexpr,
    TILE_BK: tl.constexpr,
    hist_partial,
    epoch,
    SENTINEL_OFFSET: tl.constexpr,
):
    BM: tl.constexpr = 32
    BN: tl.constexpr = TILE_BN
    BK: tl.constexpr = TILE_BK
    KG: tl.constexpr = TILE_BK // 32
    pad_blocks = ((I_S + 63) // 64) * 2
    pad_k = pad_blocks * 32
    k_iters = pad_blocks // KG
    n_tiles = tl.cdiv(H, BN)
    m_tiles = tl.cdiv(B, BM)
    tiles_per_s = m_tiles * n_tiles
    total_tasks = S * tiles_per_s
    offs_k = tl.arange(0, BK)
    offs_kb = tl.arange(0, KG)
    offs_n_base = tl.arange(0, BN)
    row_offs = tl.arange(0, BM)
    sentinel = tl.load(hist_partial + SENTINEL_OFFSET + pid)
    wait_shift = (sentinel != epoch.to(tl.int64)).to(tl.int32)
    for task in range(pid, total_tasks, GRID):
        s = task // tiles_per_s
        rem = task % tiles_per_s
        mt = rem // n_tiles
        nt = rem % n_tiles
        s64 = s.to(tl.int64)
        offs_m = mt * BM + row_offs + wait_shift
        m_mask = offs_m < B
        offs_n = nt * BN + offs_n_base
        n_mask = offs_n < H
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        w_s = weight + s64 * pad_k * H
        ws_s = weight_scale + s64 * H * pad_blocks
        for kk in range(0, k_iters):
            k_ofs = kk * BK
            kb = kk * KG + offs_kb
            rows64 = (s64 * B + offs_m.to(tl.int64))
            a_tile = tl.load(
                act + rows64[:, None] * pad_k + (k_ofs + offs_k)[None, :],
                mask=m_mask[:, None],
                other=0.0,
            )
            asf_tile = tl.load(
                act_sf + rows64[:, None] * pad_blocks + kb[None, :],
                mask=m_mask[:, None],
                other=0,
            )
            w_tile = tl.load(
                w_s + (k_ofs + offs_k)[:, None] * H + offs_n[None, :],
                mask=n_mask[None, :],
                other=0.0,
            )
            ws_tile = tl.load(
                ws_s + offs_n[:, None] * pad_blocks + kb[None, :],
                mask=n_mask[:, None],
                other=0,
            )
            ext.compile_hint(a_tile, "dot_pad_only_k")
            acc = tl.dot_scaled(
                a_tile, asf_tile, "e4m3",
                w_tile, ws_tile, "e4m3", acc=acc,
            )
        out_rows = (s64 * B + offs_m[:, None].to(tl.int64))
        tl.store(
            shared_out + out_rows * H + offs_n[None, :],
            acc.to(shared_out.dtype.element_ty),
            mask=m_mask[:, None] & n_mask[None, :],
        )


@triton.jit
def _fused_wait_routed_activation(
    pipe_flags,
    hist_partial,
    expert_offsets,
    mblock_offsets,
    I_R,
    epoch,
    pid,
    L: tl.constexpr,
    TILE_BN: tl.constexpr,
    SIGNAL_STRIDE: tl.constexpr,
    SENTINEL_OFFSET: tl.constexpr,
):
    BM: tl.constexpr = 64
    n_tiles_act = tl.cdiv(I_R, TILE_BN)
    for g in range(L):
        start = tl.load(expert_offsets + g).to(tl.int32)
        end = tl.load(expert_offsets + g + 1).to(tl.int32)
        m_tiles = tl.cdiv(end - start, BM)
        mb_base = tl.load(mblock_offsets + g).to(tl.int32)
        for mt in range(0, m_tiles):
            mb = mb_base + mt
            _fused_wait_eq(pipe_flags + mb * SIGNAL_STRIDE, n_tiles_act)
    tl.store(hist_partial + SENTINEL_OFFSET + pid, epoch.to(tl.int64))


@triton.jit
def _fused_wait_shared_activation(
    pipe_flags,
    hist_partial,
    I_S,
    B,
    S,
    epoch,
    pid,
    SHARED_BASE: tl.constexpr,
    TILE_BN: tl.constexpr,
    SIGNAL_STRIDE: tl.constexpr,
    SENTINEL_OFFSET: tl.constexpr,
):
    BM: tl.constexpr = 32
    n_tiles = tl.cdiv(I_S, TILE_BN)
    m_tiles = tl.cdiv(B, BM)
    for s in range(S):
        for mt in range(0, m_tiles):
            slot = SHARED_BASE + s * m_tiles + mt
            _fused_wait_eq(pipe_flags + slot * SIGNAL_STRIDE, n_tiles)
    tl.store(hist_partial + SENTINEL_OFFSET + pid, epoch.to(tl.int64))


@triton.jit
def _fused_publish_shared_done(
    shared_out,
    hist_partial,
    pipe_flags,
    epoch,
    pid,
    RANK: tl.constexpr,
    SHARED_DONE_SLOT: tl.constexpr,
    SIGNAL_STRIDE: tl.constexpr,
    TOUCH_OFFSET: tl.constexpr,
):
    touch = tl.load(shared_out)
    tl.store(
        hist_partial + TOUCH_OFFSET + pid,
        touch.to(tl.float32).to(tl.int64),
    )
    sh.quiet_lowlevel(transport=sh.ACLSHMEM_TRANSPORT_MTE)
    sh.signal_op(
        pipe_flags + SHARED_DONE_SLOT * SIGNAL_STRIDE,
        1,
        sh.ACLSHMEM_SIGNAL_ADD,
        RANK,
    )


@triton.jit
def _fused_combine_send(
    gmm2_out,
    returned,
    recv_counts,
    source_offsets,
    expert_offsets,
    mblock_offsets,
    all_bucket_offsets,
    pipe_flags,
    flags,
    epoch,
    H,
    pid,
    GRID: tl.constexpr,
    RANK: tl.constexpr,
    P: tl.constexpr,
    L: tl.constexpr,
    TILE_BN: tl.constexpr,
    G2_BASE: tl.constexpr,
    FLAG_BASE: tl.constexpr,
    SIGNAL_STRIDE_C: tl.constexpr,
    TABLE_SRC_READY_BASE: tl.constexpr,
    SELF_COMBINE_SLOT: tl.constexpr,
    MAX_ELEMS: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
):
    """Stream completed GMM2 mblocks back to each source's returned buffer."""
    BM: tl.constexpr = 64
    ROW_CHUNK: tl.constexpr = 16
    BH: tl.constexpr = 256
    n_tiles_h = tl.cdiv(H, TILE_BN)
    for src in range(pid, P, GRID):
        _fused_wait_eq(pipe_flags + (TABLE_SRC_READY_BASE + src) * SIGNAL_STRIDE_C, epoch)
        abo = all_bucket_offsets
        if src != RANK:
            for le in range(L):
                count = tl.load(recv_counts + src * L + le).to(tl.int64)
                if count > 0:
                    src_row = tl.load(source_offsets + le * P + src).to(tl.int64)
                    dst_row = tl.load(
                        abo + src * (P * L) + RANK * L + le
                    ).to(tl.int64)
                    exp_start = tl.load(expert_offsets + le).to(tl.int64)
                    mb_base = tl.load(mblock_offsets + le).to(tl.int64)
                    first_mt = ((src_row - exp_start) // BM).to(tl.int32)
                    last_mt = ((src_row + count - 1 - exp_start) // BM).to(tl.int32)
                    for mt in range(first_mt, last_mt + 1):
                        mb = mb_base + mt
                        _fused_wait_eq(pipe_flags + (G2_BASE + mb) * SIGNAL_STRIDE_C, n_tiles_h)
                        g2_src = gmm2_out
                        seg_lo = tl.maximum(src_row, exp_start + mt * BM)
                        seg_hi = tl.minimum(src_row + count, exp_start + (mt + 1) * BM)
                        if seg_hi > seg_lo:
                            nrows = seg_hi - seg_lo
                            dst_seg = dst_row + (seg_lo - src_row)
                            if ROW_STRIDE == H:
                                total = nrows * H
                                for off in range(0, total, MAX_ELEMS):
                                    n = tl.minimum(total - off, MAX_ELEMS)
                                    sh.putmem_nbi(
                                        returned + dst_seg * H + off,
                                        g2_src + seg_lo * ROW_STRIDE + off,
                                        (n * 2).to(tl.int32),
                                        src,
                                    )
                            else:
                                for rr in range(0, nrows.to(tl.int32)):
                                    src_row_abs = seg_lo + rr
                                    dst_row_abs = dst_seg + rr
                                    for col0 in range(0, H, MAX_ELEMS):
                                        ncols = tl.minimum(H - col0, MAX_ELEMS)
                                        sh.putmem_nbi(
                                            returned + dst_row_abs * H + col0,
                                            g2_src + src_row_abs * ROW_STRIDE + col0,
                                            (ncols * 2).to(tl.int32),
                                            src,
                                        )
            sh.quiet_lowlevel(src, transport=sh.ACLSHMEM_TRANSPORT_UDMA)
            sh.signal_op(
                flags + (FLAG_BASE + RANK) * SIGNAL_STRIDE_C,
                epoch,
                sh.ACLSHMEM_SIGNAL_SET,
                src,
            )
        else:
            for le in range(L):
                count = tl.load(recv_counts + RANK * L + le).to(tl.int64)
                if count > 0:
                    src_row = tl.load(source_offsets + le * P + RANK).to(tl.int64)
                    dst_row = tl.load(
                        abo + RANK * (P * L) + RANK * L + le
                    ).to(tl.int64)
                    exp_start = tl.load(expert_offsets + le).to(tl.int64)
                    mb_base = tl.load(mblock_offsets + le).to(tl.int64)
                    first_mt = ((src_row - exp_start) // BM).to(tl.int32)
                    last_mt = ((src_row + count - 1 - exp_start) // BM).to(tl.int32)
                    for mt in range(first_mt, last_mt + 1):
                        mb = mb_base + mt
                        _fused_wait_eq(pipe_flags + (G2_BASE + mb) * SIGNAL_STRIDE_C, n_tiles_h)
                        g2_src = gmm2_out
                        seg_lo = tl.maximum(src_row, exp_start + mt * BM)
                        seg_hi = tl.minimum(src_row + count, exp_start + (mt + 1) * BM)
                        if seg_hi > seg_lo:
                            nrows = (seg_hi - seg_lo).to(tl.int32)
                            dst_seg = dst_row + (seg_lo - src_row)
                            for r0 in range(0, nrows, ROW_CHUNK):
                                rr = r0 + tl.arange(0, ROW_CHUNK)
                                rmask = rr < nrows
                                src_rows = seg_lo + rr.to(tl.int64)
                                dst_rows = dst_seg + rr.to(tl.int64)
                                for c0 in range(0, H, BH):
                                    cols = c0 + tl.arange(0, BH)
                                    mask = rmask[:, None] & (cols[None, :] < H)
                                    values = tl.load(
                                        g2_src + src_rows[:, None] * ROW_STRIDE + cols[None, :],
                                        mask=mask,
                                        other=0.0,
                                    )
                                    tl.store(
                                        returned + dst_rows[:, None] * H + cols[None, :],
                                        values,
                                        mask=mask,
                                    )
            sh.quiet_lowlevel(transport=sh.ACLSHMEM_TRANSPORT_MTE)
            sh.signal_op(
                pipe_flags + SELF_COMBINE_SLOT * SIGNAL_STRIDE_C,
                epoch.to(tl.int32),
                sh.ACLSHMEM_SIGNAL_SET,
                RANK,
            )


@triton.jit
def _fused_finalize(
    returned,
    scatter_map,
    topk_weights,
    shared_out,
    out_y,
    counts,
    stats,
    flags,
    pipe_flags,
    B,
    H,
    epoch,
    limit,
    routed_scale,
    pid,
    GRID: tl.constexpr,
    RANK: tl.constexpr,
    P: tl.constexpr,
    L: tl.constexpr,
    K: tl.constexpr,
    S,
    TOPK_WEIGHTS_TYPE: tl.constexpr,
    SCALE_ROUTED: tl.constexpr,
    ADD_STATS,
    FLAG_BASE: tl.constexpr,
    SIGNAL_STRIDE_C: tl.constexpr,
    SELF_COMBINE_SLOT: tl.constexpr,
    SHARED_DONE_SLOT: tl.constexpr,
):
    for peer in range(P):
        if peer != RANK:
            _fused_wait_eq(flags + (FLAG_BASE + peer) * SIGNAL_STRIDE_C, epoch)
    _fused_wait_eq(pipe_flags + SELF_COMBINE_SLOT * SIGNAL_STRIDE_C, epoch)
    if (S > 0) & (B > 0):
        # GRID here is GRID_V; publish_shared_done runs on AIV0 (sub 0) only.
        _fused_wait_eq(pipe_flags + SHARED_DONE_SLOT * SIGNAL_STRIDE_C, GRID // 2)
    ret = returned
    sh_out = shared_out

    if (pid == 0) & (ADD_STATS != 0):
        for i in range(L):
            current = tl.load(stats + i)
            delta = tl.load(counts + i).to(tl.int32)
            tl.store(stats + i, current + delta)

    BH: tl.constexpr = 1024
    h_tiles = tl.cdiv(H, BH)
    total_tasks = B * h_tiles
    h_offs = tl.arange(0, BH)
    for task in range(pid, total_tasks, GRID):
        b = task // h_tiles
        ht = task % h_tiles
        cols = ht * BH + h_offs
        h_mask = cols < H
        b64 = b.to(tl.int64)
        acc = tl.zeros((BH,), dtype=tl.float32)
        for k in range(0, K):
            row = tl.load(scatter_map + b64 * K + k).to(tl.int64)
            val = tl.load(
                ret + row * H + cols,
                mask=h_mask,
                other=0.0,
            ).to(tl.float32)
            if TOPK_WEIGHTS_TYPE == 0:
                weight = tl.load(topk_weights + b64 * K + k).to(tl.float32)
                val = val * weight
            acc += val
        if SCALE_ROUTED:
            acc = acc * routed_scale
        for s in range(0, S):
            s64 = s.to(tl.int64)
            acc += tl.load(
                sh_out + (s64 * B + b64) * H + cols,
                mask=h_mask,
                other=0.0,
            ).to(tl.float32)
        tl.store(
            out_y + b64 * H + cols,
            acc.to(out_y.dtype.element_ty),
            mask=h_mask,
        )


@triton.jit(do_not_specialize=[
    "B", "H", "I_R", "I_S", "S", "epoch", "limit", "routed_scale",
    "ADD_STATS",
])
def _fused_megamoe_kernel(
    # inputs / outputs
    x_in,
    x_sf_in,
    topk_idx,
    topk_weights,
    out_y,
    stats,
    # symmetric buffer
    count_matrix,
    recv_x,
    recv_sf,
    recv_w,
    returned,
    flags,
    pipe_flags,
    # prepared routed weights
    w1_data,
    w1_scale,
    w2_data,
    w2_scale,
    # prepared shared weights (dummy when S == 0)
    sw1_data,
    sw1_scale,
    sw2_data,
    sw2_scale,
    # local workspaces
    packed_x,
    packed_sf,
    packed_w,
    x_fp8_ws,
    x_sf_ws,
    routed_out,
    act_fp8,
    act_sf,
    shared_gate_up,
    shared_act_fp8,
    shared_act_sf,
    shared_out,
    # metadata tables
    recv_counts,
    expert_offsets,
    source_offsets,
    bucket_offsets,
    send_counts,
    send_dest_offsets,
    all_bucket_offsets,
    scatter_map,
    route_pos,
    bucket_routes,
    expert_counts,
    mblock_offsets,
    scratch,
    hist_partial,
    # runtime scalars
    B,
    H,
    I_R,
    I_S,
    S,
    epoch,
    limit,
    routed_scale,
    ADD_STATS,
    # constexpr geometry
    TOPK_WEIGHTS_TYPE: tl.constexpr,
    SCALE_ROUTED: tl.constexpr,
    RANK: tl.constexpr,
    P: tl.constexpr,
    L: tl.constexpr,
    K: tl.constexpr,
    BF16_INPUT: tl.constexpr,
    GRID: tl.constexpr,
    TILE_BN: tl.constexpr,
    TILE_BK_G1: tl.constexpr,
    TILE_BK_G2: tl.constexpr,
    TILE_BK_S2: tl.constexpr,
    BLOCK_SLOTS: tl.constexpr,
    FLAG_META: tl.constexpr,
    FLAG_DISPATCH: tl.constexpr,
    FLAG_COMBINE: tl.constexpr,
    PARALLEL_SCATTER: tl.constexpr,
    MAX_MBLOCKS: tl.constexpr,
    MAX_SHARED_MBLOCKS: tl.constexpr,
    ROUTED_STRIDE: tl.constexpr,
    PARALLEL_HISTOGRAM: tl.constexpr,
    PACK_H_TILES: tl.constexpr,
):
    pid = tl.program_id(0)
    sub = ext.sub_vec_id()
    vpid = pid * 2 + sub
    STRIDE: tl.constexpr = 16
    GRID_V: tl.constexpr = GRID * 2
    E_TOTAL: tl.constexpr = P * L
    G2_BASE: tl.constexpr = MAX_MBLOCKS
    SHARED_BASE: tl.constexpr = 2 * MAX_MBLOCKS
    META_SLOT: tl.constexpr = 2 * MAX_MBLOCKS + MAX_SHARED_MBLOCKS
    LOCAL_DISPATCH_SLOT: tl.constexpr = META_SLOT + 1
    PACK_READY_BASE: tl.constexpr = LOCAL_DISPATCH_SLOT + 1
    PACK_READY_SLOTS: tl.constexpr = E_TOTAL * PACK_H_TILES
    SCATTER_READY_BASE: tl.constexpr = PACK_READY_BASE + PACK_READY_SLOTS
    TABLE_SRC_READY_BASE: tl.constexpr = SCATTER_READY_BASE + E_TOTAL
    TABLE_DST_READY_BASE: tl.constexpr = TABLE_SRC_READY_BASE + P
    SELF_COMBINE_SLOT: tl.constexpr = TABLE_DST_READY_BASE + P
    SHARED_DONE_SLOT: tl.constexpr = SELF_COMBINE_SLOT + 1
    PIPE_SLOT_COUNT: tl.constexpr = SHARED_DONE_SLOT + 1
    # Sentinel/touch scratch in the unused partial-histogram workspace.
    SCRATCH_DISPATCH: tl.constexpr = 0
    SCRATCH_ROUTED_ACT: tl.constexpr = GRID
    SCRATCH_G2_TOUCH: tl.constexpr = 2 * GRID
    SCRATCH_SHARED_ACT: tl.constexpr = 3 * GRID
    SCRATCH_SHARED_DONE: tl.constexpr = 4 * GRID

    # Route prepare: reset local flags and exchange route counts.  The leader
    # owns the reset; all other vector workers wait on META_SLOT, cube workers
    # wait on sentinels published after this point.
    if (sub == 0) & (pid == 0):
        _fused_zero_pipe_flags(pipe_flags, PIPE_SLOT_COUNT, 0, 1)
        _fused_metadata(
            topk_idx, count_matrix, flags,
            recv_counts, expert_offsets, source_offsets,
            bucket_offsets, send_counts, send_dest_offsets,
            all_bucket_offsets, scatter_map, route_pos,
            bucket_routes, expert_counts, mblock_offsets, scratch,
            hist_partial, B, epoch, RANK, P, L, K,
            FLAG_META, STRIDE, BLOCK_SLOTS, False,
            False, GRID_V,
        )
        sh.quiet_lowlevel(transport=sh.ACLSHMEM_TRANSPORT_MTE)
        sh.signal_op(
            pipe_flags + META_SLOT * STRIDE,
            epoch,
            sh.ACLSHMEM_SIGNAL_SET,
            RANK,
        )
    _fused_wait_eq(pipe_flags + META_SLOT * STRIDE, epoch)

    # Vector route tables, scatter and packed/self-dispatch preparation.
    _fused_metadata_tables(
        count_matrix, all_bucket_offsets, send_dest_offsets,
        flags, pipe_flags, epoch, RANK, P, L, FLAG_META, STRIDE,
        TABLE_SRC_READY_BASE, TABLE_DST_READY_BASE,
        vpid, GRID_V,
    )
    if PARALLEL_SCATTER:
        _fused_metadata_scatter(
            topk_idx, bucket_offsets, scatter_map, route_pos,
            bucket_routes, pipe_flags, epoch, B * K,
            vpid, GRID_V, RANK, P * L, 512,
            SCATTER_READY_BASE, STRIDE,
        )
    else:
        _fused_metadata_scatter_bucket(
            topk_idx, bucket_offsets, scatter_map, route_pos,
            bucket_routes, pipe_flags, epoch, B * K,
            vpid, GRID_V, RANK, P * L,
            SCATTER_READY_BASE, STRIDE,
        )
    _fused_pack_ready_tiles(
        x_in, x_sf_in, topk_weights, bucket_routes,
        send_counts, bucket_offsets, source_offsets,
        recv_x, recv_sf, recv_w,
        packed_x, packed_sf, packed_w,
        pipe_flags, epoch, H, K, BF16_INPUT, TOPK_WEIGHTS_TYPE,
        vpid, GRID_V, RANK, P, L,
        PACK_READY_BASE, SCATTER_READY_BASE, PACK_H_TILES, STRIDE,
    )

    # Dispatch send (AIV0); every program then waits the rank's dispatch
    # readiness and publishes a sentinel for its paired AIC.
    if sub == 0:
        _fused_dispatch_send(
            packed_x, packed_sf, packed_w,
            recv_x, recv_sf, recv_w,
            send_counts, bucket_offsets, send_dest_offsets,
            pipe_flags, flags, epoch, H, pid, GRID, RANK, P, L, TOPK_WEIGHTS_TYPE,
            FLAG_DISPATCH, STRIDE, LOCAL_DISPATCH_SLOT,
            PACK_READY_BASE, PACK_H_TILES, TABLE_DST_READY_BASE,
            256 * 1024 * 1024, 256 * 1024 * 1024, 64 * 1024 * 1024,
        )
        _fused_wait_eq(pipe_flags + LOCAL_DISPATCH_SLOT * STRIDE, epoch)
        for peer in range(P):
            if peer != RANK:
                _fused_wait_eq(flags + (FLAG_DISPATCH + peer) * STRIDE, epoch)
        tl.store(hist_partial + SCRATCH_DISPATCH + pid, epoch.to(tl.int64))

    # BF16 input: quantize the shared-expert input rows for this program's
    # paired Cube work (duplicated per program, ordered by automatic CV sync).
    if BF16_INPUT:
        _fused_input_quant(
            x_in, x_fp8_ws, x_sf_ws, B, H, sub, 2, QBM=8,
        )
    if BF16_INPUT:
        x_rows = x_fp8_ws
        x_sfs = x_sf_ws
    else:
        x_rows = x_in
        x_sfs = x_sf_in

    # Shared GMM1 (Cube) -> shared activation (AIV0), synchronized by the
    # compiler through shared_gate_up.
    _fused_shared_gmm1_cube(
        x_rows, x_sfs, sw1_data, sw1_scale, shared_gate_up,
        B, H, I_S, S, pid, GRID, TILE_BN, TILE_BK_G1,
    )
    if sub == 0:
        _fused_shared_epilogue(
            shared_gate_up, shared_act_fp8, shared_act_sf,
            limit, B, I_S, S, pid, pipe_flags, GRID,
            SHARED_BASE, STRIDE, RANK,
        )

    # Routed GMM1 (Cube) -> routed activation (AIV0).
    _fused_gmm1_cube(
        recv_x, recv_sf, w1_data, w1_scale, routed_out, expert_offsets,
        H, I_R, pid, GRID, TILE_BN, TILE_BK_G1, L, ROUTED_STRIDE,
        hist_partial, epoch, SCRATCH_DISPATCH,
    )
    if sub == 0:
        if TOPK_WEIGHTS_TYPE == 1:
            _fused_wait_eq(pipe_flags + LOCAL_DISPATCH_SLOT * STRIDE, epoch)
            for peer in range(P):
                if peer != RANK:
                    _fused_wait_eq(flags + (FLAG_DISPATCH + peer) * STRIDE, epoch)
            rw = recv_w
        else:
            rw = recv_w
        _fused_gmm1_epilogue_pipe(
            routed_out, act_fp8, act_sf, rw, expert_offsets,
            mblock_offsets, pipe_flags,
            limit, I_R, epoch, pid, GRID, L, TOPK_WEIGHTS_TYPE,
            STRIDE, RANK, ROUTED_STRIDE,
        )
        _fused_wait_routed_activation(
            pipe_flags, hist_partial, expert_offsets, mblock_offsets,
            I_R, epoch, pid, L, TILE_BN, STRIDE, SCRATCH_ROUTED_ACT,
        )

    # Routed GMM2 (Cube) -> G2 counter publication (AIV0) / combine (AIV1).
    _fused_gmm2_cube(
        act_fp8, act_sf, w2_data, w2_scale, routed_out,
        expert_offsets, mblock_offsets,
        H, I_R, pid, GRID, TILE_BN, TILE_BK_G2, L, ROUTED_STRIDE,
        hist_partial, epoch, SCRATCH_ROUTED_ACT,
    )
    if sub == 0:
        _fused_gmm2_serialize(
            routed_out, hist_partial, expert_offsets, mblock_offsets,
            pipe_flags, H, pid, GRID, L, TILE_BN, STRIDE, G2_BASE,
            RANK, ROUTED_STRIDE, epoch, SCRATCH_G2_TOUCH,
        )
    else:
        _fused_combine_send(
            routed_out, returned, recv_counts, source_offsets,
            expert_offsets, mblock_offsets, all_bucket_offsets,
            pipe_flags, flags, epoch, H, pid, GRID,
            RANK, P, L, TILE_BN, G2_BASE, FLAG_COMBINE,
            STRIDE, TABLE_SRC_READY_BASE, SELF_COMBINE_SLOT,
            128 * 1024 * 1024, ROUTED_STRIDE,
        )

    # Shared GMM2 waits all shared activations via an AIV0 sentinel.
    if sub == 0:
        _fused_wait_shared_activation(
            pipe_flags, hist_partial, I_S, B, S, epoch, pid,
            SHARED_BASE, TILE_BN, STRIDE, SCRATCH_SHARED_ACT,
        )
    _fused_shared_gmm2_cube(
        shared_act_fp8, shared_act_sf, sw2_data, sw2_scale,
        shared_out, B, H, I_S, S, pid, GRID, TILE_BN, TILE_BK_S2,
        hist_partial, epoch, SCRATCH_SHARED_ACT,
    )
    if sub == 0:
        _fused_publish_shared_done(
            shared_out, hist_partial, pipe_flags, epoch, pid, RANK,
            SHARED_DONE_SLOT, STRIDE, SCRATCH_SHARED_DONE,
        )

    # Reduce/finalize waits on flags and shared completion; no global barrier.
    _fused_finalize(
        returned, scatter_map, topk_weights, shared_out,
        out_y, expert_counts, stats, flags, pipe_flags,
        B, H, epoch, limit, routed_scale,
        vpid, GRID_V,
        RANK, P, L, K, S,
        TOPK_WEIGHTS_TYPE, SCALE_ROUTED, ADD_STATS, FLAG_COMBINE, STRIDE,
        SELF_COMBINE_SLOT, SHARED_DONE_SLOT,
    )

class FusedMegaMoEPlan:
    """Single-launch distributed W8A8/W4A8-expanded MegaMoE plan.

    The complete forward (input quant, count exchange, dispatch, routed GMM1 +
    SwiGLU + MX quant, routed GMM2, shared GMM1/GMM2, combine, finalize, stats)
    is launched as one mixed Cube/Vector Triton kernel.  Host code only
    validates shapes and launches; no device reads or helper kernels occur in
    ``forward``.
    """

    def __init__(
        self,
        cfg,
        weights,
        *,
        buffer,
        activation_clamp=_UNSET,
        routed_scaling_factor=_UNSET,
    ):
        import torch

        self.cfg = cfg
        self.weights = weights
        self.buffer = buffer
        buffer.check_geometry(cfg)
        if weights is None or not getattr(weights, "has_routed", False):
            raise ValueError("FusedMegaMoEPlan requires prepared routed weights")
        if int(weights.num_routed) != int(cfg.L):
            raise ValueError("configuration L differs from prepared routed weights")
        if int(weights.w1_data.shape[1]) != int(cfg.H):
            raise ValueError("configuration H differs from prepared routed weights")
        if int(weights.w2_data.shape[2]) != int(cfg.H):
            raise ValueError("configuration H differs from prepared routed weights")
        if int(weights.w1_data.shape[2]) // 2 != int(cfg.I):
            raise ValueError("configuration I differs from prepared routed weights")
        if int(cfg.S) > 0:
            if not getattr(weights, "has_shared", False):
                raise ValueError("configuration S>0 requires prepared shared weights")
            if int(weights.num_shared) != int(cfg.S):
                raise ValueError("configuration S differs from prepared shared weights")
            if int(weights.shared_intermediate) != int(cfg.shared_intermediate):
                raise ValueError(
                    "configuration shared_intermediate differs from prepared shared weights"
                )
            if int(cfg.shared_intermediate) % 32:
                raise ValueError("shared_intermediate must be divisible by 32")
        cfg.validate_shared_batch(int(cfg.B_cap))
        # Validate symmetric/local capacity before allocating any workspace so
        # oversized target shapes fail deterministically without touching HBM.
        self.capacity_report = cfg.validate_capacity(int(cfg.B_cap))
        self.activation_clamp = (
            cfg.activation_clamp if activation_clamp is _UNSET else activation_clamp
        )
        # Validate clamp eagerly (host only).
        self._clamp_limit = float(normalize_clamp(self.activation_clamp))
        self.routed_scaling_factor = normalize_routed_scaling_factor(
            cfg.routed_scaling_factor
            if routed_scaling_factor is _UNSET
            else routed_scaling_factor
        )

        device = buffer.device
        self.device = device
        self._meta = MetadataModule(cfg, buffer)
        self.recv_counts = self._meta.recv_counts
        self.expert_offsets = self._meta.expert_offsets
        self.source_offsets = self._meta.source_offsets
        self.bucket_offsets = self._meta.bucket_offsets
        self.send_counts = self._meta.send_counts
        self.send_dest_offsets = self._meta.send_dest_offsets
        self.all_bucket_offsets = self._meta.all_bucket_offsets
        self.scatter_map = self._meta.scatter_map
        self.route_pos = self._meta.route_pos
        self.bucket_routes = self._meta.bucket_routes
        self.expert_counts = self._meta.expert_counts
        self.mblock_offsets = torch.empty(
            (int(cfg.L) + 1,), dtype=torch.int64, device=device
        )
        self._scratch = self._meta._scratch

        max_slots = int(cfg.B_cap) * int(cfg.K)
        max_rows = int(buffer.max_recv_rows)
        hidden = int(cfg.H)
        inter = int(cfg.I)
        inter_s = int(cfg.shared_intermediate)
        s_cap = max(int(cfg.S), 1)

        def empty(shape, dtype):
            return torch.empty(shape, dtype=dtype, device=device)

        self.packed_x = empty((max_slots, hidden), torch.float8_e4m3fn)
        self.packed_sf = empty((max_slots, hidden // 32), torch.uint8)
        self.packed_w = empty((max_slots,), torch.float32)
        self.x_fp8_ws = empty((int(cfg.B_cap), hidden), torch.float8_e4m3fn)
        self.x_sf_ws = empty((int(cfg.B_cap), hidden // 32), torch.uint8)
        # GMM1 gate_up and GMM2 output share one row-strided workspace.  GMM2
        # for a row is gated by the activation-ready counter for that mblock,
        # so gate_up rows are dead before gmm2_out overwrites the same slot.
        self._routed_out_cols = max(2 * inter, hidden)
        self.routed_out = empty((max_rows, self._routed_out_cols), torch.bfloat16)
        self.gate_up = self.routed_out
        self.gmm2_out = self.routed_out
        self.act_fp8 = empty((max_rows, inter), torch.float8_e4m3fn)
        self.act_sf = empty((max_rows, inter // 32), torch.uint8)
        inter_s_pad = ((inter_s + 63) // 64) * 64
        self._tile_bn = 128
        self.use_parallel_scatter = bool(int(cfg.B_cap) * int(cfg.K) > 256)
        # Larger BK reduces per-call dot_scaled scalar overhead but must divide
        # the actual K axis of each GEMM.  GMM1 K=H, GMM2 K=I, shared GMM2 K=pad(I_s).
        large = hidden * inter >= 1048576
        if large and hidden % 512 == 0:
            self._tile_bk_g1 = 512
        elif hidden % 256 == 0 and hidden * inter >= 1048576:
            self._tile_bk_g1 = 256
        elif hidden % 128 == 0:
            self._tile_bk_g1 = 128
        else:
            self._tile_bk_g1 = 64
        if large and inter % 256 == 0:
            self._tile_bk_g2 = 256
        elif inter % 128 == 0:
            self._tile_bk_g2 = 128
        else:
            self._tile_bk_g2 = 64
        if large and inter_s_pad % 256 == 0:
            self._tile_bk_s2 = 256
        elif inter_s_pad % 128 == 0:
            self._tile_bk_s2 = 128
        else:
            self._tile_bk_s2 = 64
        self._tile_bk = self._tile_bk_g2
        if int(cfg.S) > 0:
            self.shared_gate_up = empty((s_cap, int(cfg.B_cap), 2 * inter_s), torch.bfloat16)
            self.shared_act_fp8 = empty(
                (s_cap, int(cfg.B_cap), inter_s_pad), torch.float8_e4m3fn
            )
            self.shared_act_sf = empty(
                (s_cap, int(cfg.B_cap), inter_s_pad // 32), torch.uint8
            )
            self.shared_out = empty((s_cap, int(cfg.B_cap), hidden), torch.bfloat16)
        else:
            # S=0 never touches the shared workspaces in the kernel; keep
            # typed 1-element dummies so large routed-only configs do not
            # reserve [B_cap, H] shared buffers.
            self.shared_gate_up = empty((1,), torch.bfloat16)
            self.shared_act_fp8 = empty((1,), torch.float8_e4m3fn)
            self.shared_act_sf = empty((1,), torch.uint8)
            self.shared_out = empty((1,), torch.bfloat16)
        self._dummy_i32 = empty((max(int(cfg.L), 1),), torch.int32)
        self._dummy_fp8 = empty((1,), torch.float8_e4m3fn)
        self._dummy_u8 = empty((1,), torch.uint8)
        if int(cfg.S) > 0:
            self._sw1_data = weights.shared_w1_data
            self._sw1_scale = weights.shared_w1_scale
            if inter_s_pad == inter_s:
                self._sw2_data = weights.shared_w2_data
                self._sw2_scale = weights.shared_w2_scale
            else:
                # dot_scaled cannot lower a masked K-tail on this compiler;
                # pad the shared GMM2 K axis to a multiple of 64 once here
                # (prepared-weight setup, outside the forward launch).
                pad_w2 = torch.zeros(
                    (int(cfg.S), inter_s_pad, hidden),
                    dtype=torch.float8_e4m3fn,
                    device=device,
                )
                pad_w2[:, :inter_s, :].copy_(weights.shared_w2_data)
                pad_w2_scale = torch.zeros(
                    (int(cfg.S), hidden, inter_s_pad // 32),
                    dtype=torch.uint8,
                    device=device,
                )
                pad_w2_scale[:, :, : inter_s // 32].copy_(weights.shared_w2_scale)
                self._sw2_data = pad_w2
                self._sw2_scale = pad_w2_scale
        else:
            self._sw1_data = self._dummy_fp8
            self._sw1_scale = self._dummy_u8
            self._sw2_data = self._dummy_fp8
            self._sw2_scale = self._dummy_u8

        # Use the actual target Cube core count; the kernel grid covers all cores.
        try:
            self._grid = max(1, int(triton.runtime.driver.active.utils.get_aicore_num()))
        except Exception:
            self._grid = 32
        self._grid_v = self._grid * 2
        self.use_parallel_histogram = bool(int(cfg.B_cap) * int(cfg.K) >= 1024)
        hist_elems = max(
            self._grid_v * int(cfg.P) * int(cfg.L),
            5 * self._grid,
        )
        self.hist_partial = torch.empty(
            (hist_elems,), dtype=torch.int64, device=device
        )

        e = int(cfg.P) * int(cfg.L)
        eb = triton.next_power_of_2(e)
        max_block = max(16, min(128, 16384 // max(eb, 1)))
        block_slots = min(
            max_block & -max_block,
            triton.next_power_of_2(max(max_slots, 1)),
        )
        self._block_slots = max(block_slots, 16)
        self._flag_meta = STAGE_METADATA * int(cfg.P)
        self._flag_dispatch = STAGE_DISPATCH * int(cfg.P)
        self._flag_combine = STAGE_COMBINE * int(cfg.P)

    def _validate_forward_inputs(
        self,
        x,
        x_sf,
        out,
        topk_idx,
        topk_weights,
        cumulative_stats,
    ):
        import torch

        cfg = self.cfg
        buffer = self.buffer
        if topk_idx is None or topk_weights is None:
            raise ValueError("fused forward requires topk_idx and topk_weights")
        if not isinstance(x, torch.Tensor) or x.ndim != 2:
            raise ValueError("x must be a 2D [B,H] torch.Tensor")
        batch, hidden = (int(v) for v in x.shape)
        if batch < 0 or batch > int(cfg.B_cap):
            raise ValueError(f"batch {batch} exceeds B_cap={cfg.B_cap}")
        if hidden != int(cfg.H):
            raise ValueError(f"x H={hidden} differs from config H={cfg.H}")
        if x.device != buffer.device or not x.is_contiguous():
            raise ValueError("x must be contiguous on the buffer device")
        if not isinstance(topk_idx, torch.Tensor) or topk_idx.ndim != 2:
            raise ValueError("topk_idx must be a 2D torch.Tensor")
        if topk_idx.dtype not in (torch.int32, torch.int64):
            raise TypeError("topk_idx must be int32 or int64")
        if tuple(int(v) for v in topk_idx.shape) != (batch, int(cfg.K)):
            raise ValueError(
                f"topk_idx must be [{batch},{cfg.K}], got {tuple(topk_idx.shape)}"
            )
        if topk_idx.device != buffer.device or not topk_idx.is_contiguous():
            raise ValueError("topk_idx must be contiguous on the buffer device")
        if not isinstance(topk_weights, torch.Tensor) or topk_weights.dtype != torch.float32:
            raise TypeError("topk_weights must be an FP32 torch.Tensor")
        if tuple(int(v) for v in topk_weights.shape) != (batch, int(cfg.K)):
            raise ValueError(
                f"topk_weights must be [{batch},{cfg.K}], got {tuple(topk_weights.shape)}"
            )
        if topk_weights.device != buffer.device or not topk_weights.is_contiguous():
            raise ValueError("topk_weights must be contiguous on the buffer device")

        if x.dtype == torch.bfloat16:
            if x_sf is not None:
                raise ValueError("x_sf must be omitted when x is BF16")
            x_sf_use = self._dummy_u8
            bf16_input = True
        elif x.dtype == torch.float8_e4m3fn:
            if x_sf is None:
                raise ValueError("FP8 x requires x_sf")
            if not isinstance(x_sf, torch.Tensor):
                raise TypeError("x_sf must be a torch.Tensor")
            if x_sf.dtype == torch.int16:
                if hidden % 64 or tuple(x_sf.shape) != (batch, hidden // 64):
                    raise ValueError(
                        f"packed int16 x_sf must be [{batch},{hidden // 64}], got {tuple(x_sf.shape)}"
                    )
                x_sf = x_sf.view(torch.uint8).reshape(batch, hidden // 32)
            if x_sf.dtype != torch.uint8:
                raise TypeError("x_sf must be uint8 E8M0 or packed int16")
            if tuple(int(v) for v in x_sf.shape) != (batch, hidden // 32):
                raise ValueError(
                    f"x_sf must be [{batch},{hidden // 32}], got {tuple(x_sf.shape)}"
                )
            if x_sf.device != buffer.device or not x_sf.is_contiguous():
                raise ValueError("x_sf must be contiguous on the buffer device")
            x_sf_use = x_sf
            bf16_input = False
        else:
            raise TypeError(f"x must be BF16 or float8_e4m3fn, got {x.dtype}")

        if out is not None:
            if (
                not isinstance(out, torch.Tensor)
                or out.dtype != torch.bfloat16
                or tuple(int(v) for v in out.shape) != (batch, hidden)
                or out.device != buffer.device
                or not out.is_contiguous()
            ):
                raise ValueError(
                    f"out must be contiguous BF16 [{batch},{hidden}] on the buffer device"
                )
        stats = cumulative_stats
        if stats is not None:
            if (
                not isinstance(stats, torch.Tensor)
                or stats.dtype != torch.int32
                or stats.ndim != 1
                or int(stats.numel()) != int(cfg.L)
                or stats.device != buffer.device
                or not stats.is_contiguous()
            ):
                raise ValueError(
                    "cumulative_stats must be contiguous int32 [L] on the buffer device"
                )
        return batch, hidden, x_sf_use, bf16_input, stats

    def forward(
        self,
        x,
        x_sf=None,
        out=None,
        *,
        topk_idx=None,
        topk_weights=None,
        cumulative_stats=None,
        activation_clamp=_UNSET,
        routed_scaling_factor=_UNSET,
    ):
        import torch

        if activation_clamp is _UNSET:
            limit = self._clamp_limit
        else:
            limit = float(normalize_clamp(activation_clamp))
        if routed_scaling_factor is _UNSET:
            routed_scale = self.routed_scaling_factor
        else:
            routed_scale = normalize_routed_scaling_factor(routed_scaling_factor)
        (
            batch,
            hidden,
            x_sf_use,
            bf16_input,
            stats,
        ) = self._validate_forward_inputs(
            x, x_sf, out, topk_idx, topk_weights, cumulative_stats
        )
        if out is None:
            out = torch.empty((batch, hidden), dtype=torch.bfloat16, device=self.device)
        cfg = self.cfg
        buffer = self.buffer
        weights = self.weights
        sw1_d = self._sw1_data
        sw1_s = self._sw1_scale
        sw2_d = self._sw2_data
        sw2_s = self._sw2_scale
        stats_ptr = stats if stats is not None else self._dummy_i32
        add_stats = 1 if stats is not None else 0
        epoch = buffer.next_epoch()
        grid = (self._grid,)
        _fused_megamoe_kernel[grid](
            x,
            x_sf_use,
            topk_idx,
            topk_weights,
            out,
            stats_ptr,
            buffer.count_matrix,
            buffer.recv_x,
            buffer.recv_sf,
            buffer.recv_w,
            buffer.returned,
            buffer.flags,
            buffer.pipe_flags,
            weights.w1_data,
            weights.w1_scale,
            weights.w2_data,
            weights.w2_scale,
            sw1_d,
            sw1_s,
            sw2_d,
            sw2_s,
            self.packed_x,
            self.packed_sf,
            self.packed_w,
            self.x_fp8_ws,
            self.x_sf_ws,
            self.routed_out,
            self.act_fp8,
            self.act_sf,
            self.shared_gate_up,
            self.shared_act_fp8,
            self.shared_act_sf,
            self.shared_out,
            self.recv_counts,
            self.expert_offsets,
            self.source_offsets,
            self.bucket_offsets,
            self.send_counts,
            self.send_dest_offsets,
            self.all_bucket_offsets,
            self.scatter_map,
            self.route_pos,
            self.bucket_routes,
            self.expert_counts,
            self.mblock_offsets,
            self._scratch,
            self.hist_partial,
            batch,
            hidden,
            int(cfg.I),
            int(cfg.shared_intermediate),
            int(cfg.S),
            epoch,
            limit,
            routed_scale,
            add_stats,
            int(cfg.topk_weights_type),
            SCALE_ROUTED=bool(routed_scale != 1.0),
            RANK=int(buffer.rank),
            P=int(cfg.P),
            L=int(cfg.L),
            K=int(cfg.K),
            BF16_INPUT=bool(bf16_input),
            GRID=int(self._grid),
            TILE_BN=int(self._tile_bn),
            TILE_BK_G1=int(self._tile_bk_g1),
            TILE_BK_G2=int(self._tile_bk_g2),
            TILE_BK_S2=int(self._tile_bk_s2),
            BLOCK_SLOTS=int(self._block_slots),
            FLAG_META=int(self._flag_meta),
            FLAG_DISPATCH=int(self._flag_dispatch),
            FLAG_COMBINE=int(self._flag_combine),
            PARALLEL_SCATTER=self.use_parallel_scatter,
            MAX_MBLOCKS=int(buffer.max_mblocks),
            MAX_SHARED_MBLOCKS=int(buffer.max_shared_mblocks),
            ROUTED_STRIDE=int(self._routed_out_cols),
            PARALLEL_HISTOGRAM=self.use_parallel_histogram,
            PACK_H_TILES=int((hidden + 1023) // 1024),
            compile_mode="simd",
        )
        return out

    run = forward
