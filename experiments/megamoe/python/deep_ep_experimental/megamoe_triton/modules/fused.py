# Copyright (c) 2026, DeepEP contributors
"""Refactored single-launch fused W8A8/W4A8-expanded MegaMoE kernel.

The Triton kernel is organised by the AscendC MegaMoE URMA phases and actor
responsibilities (``P0``..``P10``):

* P0/P1  persistent device epoch generation, AIV-only symmetric flag reset,
         optional BF16 -> MXFP8 input quant, route histogram.
* P2/P3  route count exchange, route tables, stable bucket scatter.
* P4/P5  Pack + DispatchSend (AIV1 peer owner), per-le streaming send with
         per-peer per-CV ``dispRdy[src][cv]`` publication; Cube waits only the
         CVs covering each M256 GMM1 group's remote row segments.
* P6/P7  Shared/Routed GMM1 Cube -> BF16 fixpipe into UB -> SwiGLU/MX quant;
         routed GMM1/GMM2 use one AscendC-style interleaved M256-group compute
         task stream with rotated core ownership; paired AIVs consume GMM1 FIX
         output and relay GMM2 completion in the same task order.  Shared
         GMM1/Activation/GMM2 use AscendC ``SharedTaskAt`` M256-group /
         N256 logical tasks, M128 activation slices and per-group completion
         counters; Finalize waits shared output per M256 token group.
* P8/P9  SharedGmm2, CombineSend (<=128-row PUT batches, publishes
         ``combRdy[peer][cv]`` and phase1-finished ``p1[rank]``), fused
         Finalize/Reduce.  Reduce waits only the per-CV Combine slots for its
         token's K routes and the shared counter of its M256 group.
* P10    terminal local join, observe every peer's phase1-finished, commit
         the persistent device epoch, and the second local join.

Compared with the earlier monolithic implementation this version keeps the
same single-kernel contract while improving both structure and pipeline:

1. GMM1 -> Activation handoff uses dedicated UB fixpipe slots and BF16
   pre-quant (``F322BF16``) so the buffers stay clear of ACLSHMEM's reserved
   staging area.  Routed GMM1 is double-buffered (2 slots); shared GMM1 uses a
   single slot.  Cube no longer waits for the final activation tile at the end
   of a GMM1 scope; outstanding free credits are drained once at the terminal
   join.
2. Route histogram and route compaction follow AscendC
   ``RouteOwnedExperts``: every vector worker owns a contiguous global-expert
   range, scans ``topk_idx`` in 64-lane vector blocks, and compacts matches in
   deterministic slot order using a 64-bit mask + ctz emission (equivalent to
   AscendC vector compare + GatherMask/StoreUnAlign).  It avoids both the old
   per-bucket scalar full-slot scan and the pathologically slow ``tl.cumsum``
   lowering; the same ownership formula drives both the histogram and the
   scatter/``scatter_map``/``route_pos``/``bucket_routes`` tables.
3. GMM2 completion stays on the verified AIV0 ``signal_op ADD`` relay path:
   Cube hands each tile to its paired AIV0 with a block-local event (10/13),
   and AIV0 publishes the per-mblock/per-(s,mt) counters.  Direct Cube
   ``signal_op ADD`` is not used because its ACLSHMEM UB-staging path does not
   update counters reliably inside the full mixed kernel.
4. DispatchSend waits for each ``(dst, local_expert)`` bucket independently
   and starts UDMA sends as soon as that bucket's Pack tiles are ready,
   instead of waiting for every bucket of the destination.
"""

from __future__ import annotations

import triton
import triton.extension.buffer.language as bl
import triton.language as tl
import triton_dist.language as dl
import triton.language.extra.cann.extension as ext
from triton.language.extra.cann.extension import semantic as _cann_semantic
from triton.language.extra.cann.extension.core import builtin as _tl_builtin
from triton.language.core import builtin as _core_builtin, _unwrap_if_constexpr
from triton._C.libtriton.ascend import ir as _ascend_ir
from triton_dist.language.extra import libshmem_device as sh

from deep_ep_experimental.megamoe.numerics import (
    normalize_clamp,
    normalize_routed_scaling_factor,
)

from ..buffer import (
    STAGE_COMBINE,
    STAGE_DISPATCH,
    STAGE_METADATA,
)
from ..config import PIPE_RELAY_SLOTS
from ..timing import TRITON_TIMING_ROW_STRIDE
from .metadata import MetadataModule


_UNSET = object()


# ---------------------------------------------------------------------------
# Low-level helpers: fixpipe, timing, MXFP8 quantization, synchronization
# ---------------------------------------------------------------------------


@_tl_builtin
def _fixpipe_f322bf16(
    src,
    dst,
    dual_dst_mode=ext.FixpipeDualDstMode.NO_DUAL,
    dma_mode=ext.FixpipeDMAMode.NZ2ND,
    _semantic=None,
):
    """``ext.fixpipe`` with F32->BF16 rounding (L0C -> BF16 UB)."""
    return _cann_semantic.fixpipe(
        src,
        dst,
        dma_mode,
        dual_dst_mode,
        ext.FixpipePreQuantMode.F322BF16,
        ext.FixpipePreReluMode.NO_RELU,
        _semantic,
    )


def _fused_tla_builder(generator):
    """Lazily create the TLA builder bound to the main codegen context."""
    builder = getattr(generator, "_fused_tla_builder", None)
    if builder is None:
        opts = getattr(getattr(generator, "builder", None), "options", None)
        arch = getattr(opts, "arch", "") or ""
        builder = _ascend_ir.tla_builder(generator.context, arch)
        generator._fused_tla_builder = builder
    return builder


def _fused_emit_intra(semantic, generator, is_set, pipe, flagid):
    """Emit one physical A5 INTRA counter set/wait (no partner offset).

    Logical ``ext.sync_block_*`` accesses both AIV counters in mixed kernels,
    which is unsuitable for AIV0-only W4 prologue credits and AIC->AIV1
    group handoff.  This uses the TLA builder's MODE.INTRA path directly with
    the main builder insertion point.
    """
    pipe = _unwrap_if_constexpr(pipe)
    flag = _unwrap_if_constexpr(flagid)
    main = semantic.builder
    tb = _fused_tla_builder(generator)
    saved_ip = main.get_insertion_point()
    saved_loc = main.get_loc()
    try:
        for attempt in range(2):
            try:
                tb.restore_insertion_point(saved_ip)
                if saved_loc:
                    tb.set_loc(saved_loc)
                if isinstance(flag, tl.tensor):
                    value = flag.handle
                    if value.get_type() != main.get_int64_ty():
                        value = main.create_int_cast(
                            value, main.get_int64_ty(), flag.dtype.is_int_signed()
                        )
                    arg = value
                else:
                    arg = int(flag)
                fn = tb.create_tla_block_set_flag if is_set else tb.create_tla_block_wait_flag
                fn(3, pipe, arg)
                break
            except ValueError as error:
                # ext.scope performs a vector-dry-run of cube bodies before
                # the real cube pass; cube-only pipes are rejected there.
                if attempt == 0 and "not supported by the enclosing vector core" in str(error):
                    pipe = "PIPE_S"
                    continue
                if attempt == 0 and "flagid must be in [0, 15]" in str(error):
                    pipe = "PIPE_S"
                    arg = int(flag) & 15
                    continue
                raise
    finally:
        main.restore_insertion_point(saved_ip)
        if saved_loc:
            main.set_loc(saved_loc)


@_core_builtin
def _fused_intra_set(pipe, flagid, _semantic=None, _generator=None):
    _fused_emit_intra(_semantic, _generator, True, pipe, flagid)


@_core_builtin
def _fused_intra_wait(pipe, flagid, _semantic=None, _generator=None):
    _fused_emit_intra(_semantic, _generator, False, pipe, flagid)


def _fused_emit_set_atomic(semantic, generator, kind):
    main = semantic.builder
    tb = _fused_tla_builder(generator)
    saved_ip = main.get_insertion_point()
    saved_loc = main.get_loc()
    try:
        tb.restore_insertion_point(saved_ip)
        if saved_loc:
            tb.set_loc(saved_loc)
        tb.create_tla_set_atomic(kind, tl.int32.to_ir(main))
    finally:
        main.restore_insertion_point(saved_ip)
        if saved_loc:
            main.set_loc(saved_loc)


@_core_builtin
def _fused_atomic_add_on(_semantic=None, _generator=None):
    _fused_emit_set_atomic(_semantic, _generator, "add")


@_core_builtin
def _fused_atomic_off(_semantic=None, _generator=None):
    _fused_emit_set_atomic(_semantic, _generator, "none")


@_core_builtin
def _fused_pipe_barrier_mte3(_semantic=None, _generator=None):
    main = _semantic.builder
    tb = _fused_tla_builder(_generator)
    saved_ip = main.get_insertion_point()
    saved_loc = main.get_loc()
    try:
        tb.restore_insertion_point(saved_ip)
        if saved_loc:
            tb.set_loc(saved_loc)
        tb.create_tla_barrier("PIPE_MTE3")
    finally:
        main.restore_insertion_point(saved_ip)
        if saved_loc:
            main.set_loc(saved_loc)


@triton.jit
def _fused_gm_atomic_add_one(ptr):
    """Atomic ADD of one int32 into a 64-byte slot via MTE3 atomic mode."""
    with ext.scope(core_mode="vector", disable_auto_sync=True):
        _fused_atomic_add_on()
        idx = tl.arange(0, 1)
        tl.store(ptr + idx, tl.full((1,), 1, tl.int32))
        _fused_atomic_off()


@triton.jit
def _sys_cnt_tick(dummy):
    """Read the NPU system clock for device-side phase attribution."""
    return tl.inline_asm_elementwise(
        asm="MOV $0, SYS_CNT;",
        constraints="=l,l",
        args=[dummy],
        dtype=tl.int64,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _fused_phase_stamp(ts_row_ptr, slot: tl.constexpr):
    """Store one system-clock reading into ``ts_row_ptr[slot]`` (Vector)."""
    dummy = tl.arange(0, 1)
    tick = _sys_cnt_tick(dummy)
    tl.store(ts_row_ptr + slot + dummy, tick)


@triton.jit
def _fused_cube_phase_stamp(ts_row_ptr, slot: tl.constexpr):
    """Store one SYS_CNT reading from AIC with a direct scalar GM store.

    A scalar ``tl.store`` from a Cube scope is dropped during mixed-kernel
    lowering; inline ``ST_IO.b64`` keeps the timestamp write in the AIC
    program.  ``=&l`` prevents the SYS_CNT result from aliasing the address
    input register.
    """
    dummy = tl.arange(0, 1)
    address = (ts_row_ptr + slot + dummy).to(tl.int64)
    tl.inline_asm_elementwise(
        asm="MOV $0, SYS_CNT;\nST_IO.b64 $0, [$1], #0, #0;",
        constraints="=&l,l",
        args=[address],
        dtype=tl.int64,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _fused_cube_stamp(ts_ptr, pid, slot: tl.constexpr, TS_SLOTS: tl.constexpr):
    """Store one system-clock reading into the AIC row of logical core ``pid``."""
    row = pid * 3
    _fused_cube_phase_stamp(ts_ptr + row * TS_SLOTS, slot)


@triton.jit
def _fused_vec_stamp(ts_ptr, pid, slot: tl.constexpr, TS_SLOTS: tl.constexpr):
    """Store one reading into this AIV sub-block's row of logical core ``pid``."""
    row = pid * 3 + 1 + ext.sub_vec_id()
    _fused_phase_stamp(ts_ptr + row * TS_SLOTS, slot)


@triton.jit
def _mxfp8_quantize_rows(x, ROWS: tl.constexpr, COLS: tl.constexpr):
    """Quantize an FP32 ``[ROWS, COLS]`` tile to MXFP8 E4M3 + E8M0 scales."""
    groups = x.reshape(ROWS, COLS // 32, 32)
    amax = tl.max(tl.abs(groups), axis=2)
    e = tl.where(amax > 0.0, tl.floor(tl.log2(amax)) - 8.0, -127.0)
    e = tl.maximum(e, -127.0)
    q = groups * tl.exp2(-e)[:, :, None]
    q = tl.minimum(tl.maximum(q, -448.0), 448.0)
    return q.reshape(ROWS, COLS), (e + 127.0).to(tl.int32).to(tl.uint8)


@triton.jit
def _clamped_swiglu(gate, up, limit):
    """DSV4.1 clamped SwiGLU in FP32 (gate upper bound, up both bounds)."""
    gate = tl.minimum(gate, limit)
    up = tl.minimum(tl.maximum(up, -limit), limit)
    neg_gate = tl.minimum(tl.maximum(-gate, -80.0), 80.0)
    return gate / (1.0 + tl.exp(neg_gate)) * up


@triton.jit
def _signal_epoch_set(pipe_flags, slot, epoch, RANK: tl.constexpr, STRIDE: tl.constexpr):
    sh.signal_op(
        pipe_flags + slot * STRIDE,
        epoch,
        sh.ACLSHMEM_SIGNAL_SET,
        RANK,
    )


@triton.jit
def _wait_epoch(flag_ptr, epoch):
    return dl.wait(flag_ptr, 1, "sys", "acquire", waitValue=epoch)


@triton.jit
def _wait_counter_eq(flag_ptr, target):
    return dl.wait(flag_ptr, 1, "sys", "acquire", waitValue=target)


@triton.jit
def _fused_reset_symmetric_flags(
    flags,
    max_cv,
    pid,
    GRID: tl.constexpr,
    P: tl.constexpr,
    FLAG_BASE: tl.constexpr,
    P1_BASE: tl.constexpr,
    DISP_CV_BASE: tl.constexpr,
    COMB_CV_BASE: tl.constexpr,
    STRIDE: tl.constexpr,
):
    """P1 ResetInvocationFlags for this rank's symmetric signal window.

    Clears the three stage-flag regions, the phase1-finished slots and the
    per-peer per-CV Dispatch/Combine ready slots for the current batch.  The
    persistent epoch slot and phase0 start slots are intentionally preserved:
    a peer's start publication of the new epoch must survive this reset (it
    can arrive before this rank finishes P1), and old p0 values are rejected
    by the exact ``== epoch`` wait.  This runs after P10 observed every peer's
    phase1-finished, so no peer from the previous invocation can still write
    into the region being cleared.
    """
    num_stage: tl.constexpr = FLAG_BASE + P
    # Stage epoch flags: [0, 3P)
    for i in range(pid, num_stage, GRID):
        tl.store(flags + i * STRIDE, 0)
    # Phase1 finished slots: [P1_BASE, P1_BASE + P)
    for i in range(pid, P, GRID):
        tl.store(flags + (P1_BASE + i) * STRIDE, 0)
    cv_slots = P * max_cv
    # Dispatch per-CV ready: [DISP_CV_BASE, +P*max_cv)
    for i in range(pid, cv_slots, GRID):
        tl.store(flags + (DISP_CV_BASE + i) * STRIDE, 0)
    # Combine per-CV ready: [COMB_CV_BASE, +P*max_cv)
    for i in range(pid, cv_slots, GRID):
        tl.store(flags + (COMB_CV_BASE + i) * STRIDE, 0)


# ---------------------------------------------------------------------------
# P1: input quantization and parallel route histogram
# ---------------------------------------------------------------------------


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
    sf_total = H // 32
    m_tiles = tl.cdiv(B, QBM)
    h_tiles = H // BH
    total_tasks = m_tiles * h_tiles
    q_rows = tl.arange(0, QBM)
    q_cols = tl.arange(0, BH)
    q_g = tl.arange(0, 2)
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
        q, sf = _mxfp8_quantize_rows(values, QBM, BH)
        tl.store(
            x_fp8 + rows[:, None].to(tl.int64) * H + cols[None, :],
            q.to(x_fp8.dtype.element_ty),
            mask=rmask[:, None],
        )
        gcols = ht * 2 + q_g
        tl.store(
            x_sf + rows[:, None].to(tl.int64) * sf_total + gcols[None, :],
            sf,
            mask=rmask[:, None] & (gcols[None, :] < sf_total),
        )


@triton.jit
def _ctz64(x):
    """Count trailing zero bits of a non-zero scalar int64 bitmask."""
    low32 = x & 0xFFFFFFFF
    use_hi = low32 == 0
    v = tl.where(use_hi, (x >> 32) & 0xFFFFFFFF, low32)
    pos = tl.where(use_hi, 32, 0).to(tl.int64)
    c = (v & 0xFFFF) == 0
    pos = pos + tl.where(c, 16, 0)
    v = tl.where(c, v >> 16, v)
    c = (v & 0xFF) == 0
    pos = pos + tl.where(c, 8, 0)
    v = tl.where(c, v >> 8, v)
    c = (v & 0xF) == 0
    pos = pos + tl.where(c, 4, 0)
    v = tl.where(c, v >> 4, v)
    c = (v & 0x3) == 0
    pos = pos + tl.where(c, 2, 0)
    v = tl.where(c, v >> 2, v)
    c = (v & 0x1) == 0
    pos = pos + tl.where(c, 1, 0)
    return pos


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
    """AscendC RouteOwnedExperts-style contiguous-expert route histogram.

    Every vector worker owns a contiguous range of global experts and scans
    ``topk_idx`` in vector blocks, comparing each block against all owned
    experts at once.  This mirrors AscendC's per-worker ``CompactOwnedExperts``
    ownership and removes the old all-experts x all-workers partial histogram.
    Only the owned column range of each worker's ``hist_partial`` row is
    written; the leader reads each expert from its unique owner row.
    """
    HBLOCK: tl.constexpr = 256
    each = E // GRID
    extra = E % GRID
    first = pid * each + tl.where(pid < extra, pid, extra)
    owned = each + tl.where(pid < extra, 1, 0)
    OWNED_PAD: tl.constexpr = triton.next_power_of_2((E + GRID - 1) // GRID)
    oe = tl.arange(0, OWNED_PAD)
    experts_owned = first + oe
    valid_owned = oe < owned
    counts = tl.zeros((OWNED_PAD,), dtype=tl.int32)
    num_slots = B * K
    offs = tl.arange(0, HBLOCK)
    for start in range(0, num_slots, HBLOCK):
        idx = start + offs
        valid = idx < num_slots
        ids = tl.load(topk_idx + idx, mask=valid, other=-1).to(tl.int32)
        match = (
            (ids[None, :] == experts_owned[:, None])
            & valid[None, :]
            & valid_owned[:, None]
        )
        counts += tl.sum(match.to(tl.int32), axis=1)
    tl.store(
        hist_partial + pid * E + experts_owned,
        counts.to(tl.int64),
        mask=valid_owned,
    )
    sh.quiet_lowlevel(transport=sh.ACLSHMEM_TRANSPORT_MTE)


# ---------------------------------------------------------------------------
# P2/P3: route count exchange, tables and bucket scatter
# ---------------------------------------------------------------------------


@triton.jit
def _fused_metadata_exchange(
    topk_idx,
    count_matrix,
    flags,
    recv_counts,
    expert_offsets,
    source_offsets,
    bucket_offsets,
    send_counts,
    send_dest_offsets,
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
    P0_BASE: tl.constexpr,
    SIGNAL_STRIDE_C: tl.constexpr,
    BLOCK_SLOTS: tl.constexpr,
    PARALLEL_HISTOGRAM: tl.constexpr,
    NUM_WORKERS: tl.constexpr,
    MAX_MBLOCKS: tl.constexpr,
):
    """Leader-side count exchange and routing offset tables (P2/P3).

    ``mblock_offsets`` now stores M256 compute-group offsets and the task
    table in ``scratch`` maps every group to ``(expert, row_start, rows)``.
    The three fixed-stride fields mirror AscendC's routeSummary task output
    without changing the kernel ABI.
    """
    E: tl.constexpr = P * L
    EB: tl.constexpr = triton.next_power_of_2(E)
    eb = tl.arange(0, EB)
    num_slots = B * K

    if PARALLEL_HISTOGRAM:
        # Inverse of the contiguous expert ownership partition used by
        # _fused_metadata_hist_partial: every expert is read from the unique
        # worker row that owns it instead of summing NUM_WORKERS rows.
        each_w = E // NUM_WORKERS
        extra_w = E % NUM_WORKERS
        high_span = extra_w * (each_w + 1)
        if each_w > 0:
            owner_eb = tl.where(
                eb < high_span,
                eb // (each_w + 1),
                extra_w + (eb - high_span) // each_w,
            )
        else:
            owner_eb = eb
        owner_eb = tl.where(eb < E, owner_eb, 0)
        counts = tl.load(
            hist_partial + owner_eb * E + eb,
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

    # P0/P3 start handshake: wait until each peer has reset its symmetric
    # signal window and published p0[rank] == epoch before writing into it.
    chain = tl.full((), 0, tl.int32)
    for peer in range(P):
        if peer != RANK:
            p0_tok = _wait_epoch(flags + (P0_BASE + peer) * SIGNAL_STRIDE_C, epoch)
            chain = dl.consume_token(chain, p0_tok)

    # Broadcast the local count row over UDMA, then publish each peer epoch.
    sh.quiet_lowlevel(transport=sh.ACLSHMEM_TRANSPORT_MTE)
    for peer in range(P):
        if peer != RANK:
            sh.putmem_nbi_lowlevel(
                local_row,
                local_row,
                E * 8,
                peer,
                transport=sh.ACLSHMEM_TRANSPORT_UDMA,
            )
    for peer in range(P):
        if peer != RANK:
            sh.quiet_lowlevel(peer, transport=sh.ACLSHMEM_TRANSPORT_UDMA)
            dl.notify(
                flags + (FLAG_BASE + RANK) * SIGNAL_STRIDE_C,
                peer,
                signal=epoch,
                sig_op="set",
            )

    for peer in range(P):
        if peer != RANK:
            token = _wait_epoch(flags + (FLAG_BASE + peer) * SIGNAL_STRIDE_C, epoch)
            chain = dl.consume_token(chain, token)
    count_ptr = dl.consume_token(count_matrix, chain)

    for le in range(L):
        c_le = tl.full((), 0, tl.int64)
        for src in range(P):
            c = tl.load(count_ptr + (src * P + RANK) * L + le)
            tl.store(recv_counts + src * L + le, c)
            c_le += c
        tl.store(expert_counts + le, c_le)

    total = tl.full((), 0, tl.int64)
    grp_total = tl.full((), 0, tl.int64)
    for le in range(L):
        tl.store(expert_offsets + le, total)
        row_count = tl.load(expert_counts + le)
        tl.store(mblock_offsets + le, grp_total)
        grp_total += tl.cdiv(row_count, 256)
        total += row_count
    tl.store(expert_offsets + L, total)
    tl.store(mblock_offsets + L, grp_total)
    for le in range(L):
        acc = tl.load(expert_offsets + le)
        for src in range(P):
            tl.store(source_offsets + le * P + src, acc)
            acc += tl.load(recv_counts + src * L + le)

    # Materialize the M256 compute-group task table (AscendC routeSummary).
    task_expert = scratch
    task_row_start = scratch + MAX_MBLOCKS
    task_rows = scratch + 2 * MAX_MBLOCKS
    gidx = tl.full((), 0, tl.int32)
    for le in range(L):
        e_start = tl.load(expert_offsets + le)
        row_count = tl.load(expert_counts + le)
        n_groups = tl.cdiv(row_count, 256).to(tl.int32)
        for grp in range(0, n_groups):
            rem = row_count - grp.to(tl.int64) * 256
            rows = tl.minimum(rem, 256)
            tl.store(task_expert + gidx, le.to(tl.int64))
            tl.store(task_row_start + gidx, e_start + grp.to(tl.int64) * 256)
            tl.store(task_rows + gidx, rows)
            gidx += 1

    acc = tl.full((), 0, tl.int64)
    for dst in range(P):
        for le in range(L):
            b = dst * L + le
            c = tl.load(count_ptr + (RANK * P + dst) * L + le)
            tl.store(send_counts + b, c)
            tl.store(bucket_offsets + b, acc)
            acc += c


@triton.jit
def _fused_route_tables(
    count_matrix,
    all_bucket_offsets,
    send_dest_offsets,
    pipe_flags,
    epoch,
    RANK: tl.constexpr,
    P: tl.constexpr,
    L: tl.constexpr,
    TABLE_SRC_READY_BASE: tl.constexpr,
    TABLE_DST_READY_BASE: tl.constexpr,
    pid,
    GRID: tl.constexpr,
    STRIDE: tl.constexpr,
):
    """Build per-source/per-destination heavy routing tables in parallel."""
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
                _signal_epoch_set(
                    pipe_flags, TABLE_SRC_READY_BASE + src_i, epoch,
                    RANK, STRIDE,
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
                    tl.store(
                        send_dest_offsets + dst_i2 * L + le_i2,
                        e_off + prefix_src,
                    )
                    for src_i3 in range(P):
                        e_off += tl.load(count_ptr + (src_i3 * P + dst_i2) * L + le_i2)
                sh.quiet_lowlevel(transport=sh.ACLSHMEM_TRANSPORT_MTE)
                _signal_epoch_set(
                    pipe_flags, TABLE_DST_READY_BASE + dst_i2, epoch,
                    RANK, STRIDE,
                )


@triton.jit
def _fused_route_scatter(
    topk_idx,
    bucket_offsets,
    send_counts,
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
    META_SLOT: tl.constexpr,
    STRIDE: tl.constexpr,
):
    """AscendC RouteOwnedExperts-style stable route compaction.

    The global expert range is partitioned into contiguous ownership blocks,
    one per vector worker (same formula as AscendC ``RouteOwnedExperts``).
    Each owner scans ``topk_idx`` once per owned expert in 64-lane vector
    blocks, packs the match mask into a 64-bit word, and emits only the
    matched flat route ids in ascending slot order.  This replaces the old
    per-bucket scalar full-slot scan (O(E * B*K) scalar loads) with vectorized
    compare + popcount/ctz compaction (O(E * B*K / 64) vector work plus one
    scalar emission per actual route).
    """
    each = E // GRID
    extra = E % GRID
    first = pid * each + tl.where(pid < extra, pid, extra)
    owned = each + tl.where(pid < extra, 1, 0)
    # Acquire the leader-written bucket offsets / counts before reading them.
    meta_tok = _wait_epoch(pipe_flags + META_SLOT * STRIDE, epoch)
    chain = dl.consume_token(tl.full((), 0, tl.int32), meta_tok)
    b_offs = dl.consume_token(bucket_offsets, chain)
    s_cnts = dl.consume_token(send_counts, chain)
    offs = tl.arange(0, 64)
    bit_vals = tl.full((64,), 1, tl.int64) << offs.to(tl.int64)
    for oe_i in range(0, owned):
        expert = first + oe_i
        base = tl.load(b_offs + expert).to(tl.int64)
        count = tl.load(s_cnts + expert).to(tl.int64)
        if count > 0:
            run_e = tl.full((), 0, tl.int64)
            for start in range(0, num_slots, 64):
                idx = start + offs
                valid = idx < num_slots
                ids = tl.load(topk_idx + idx, mask=valid, other=-1).to(tl.int32)
                match = valid & (ids == expert)
                mask = tl.sum(tl.where(match, bit_vals, 0))
                while mask != 0:
                    bitpos = _ctz64(mask)
                    slot = start.to(tl.int64) + bitpos
                    row = base + run_e
                    tl.store(scatter_map + slot, row)
                    tl.store(route_pos + slot, run_e)
                    tl.store(bucket_routes + row, slot)
                    run_e += 1
                    mask = mask & (mask - 1)
        sh.quiet_lowlevel(transport=sh.ACLSHMEM_TRANSPORT_MTE)
        _signal_epoch_set(
            pipe_flags, SCATTER_READY_BASE + expert, epoch, RANK, STRIDE
        )


# ---------------------------------------------------------------------------
# P4/P5: Pack and DispatchSend
# ---------------------------------------------------------------------------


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

    Self rows are written directly into ``recv_*`` (AscendC self-dispatch
    shortcut); remote rows stay in ``packed_*`` for UDMA sends.  Each task
    publishes a per-(bucket, hidden-tile) epoch so Dispatch can start sending
    a bucket as soon as its tiles are packed.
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
        tok_scatter = _wait_epoch(
            pipe_flags + (SCATTER_READY_BASE + b) * SIGNAL_STRIDE_C, epoch
        )
        scatter_chain = dl.consume_token(tl.full((), 0, tl.int32), tok_scatter)
        br = dl.consume_token(bucket_routes, scatter_chain)
        count = tl.load(send_counts + b).to(tl.int32)
        base = tl.load(bucket_offsets + b).to(tl.int64)
        dst = b // L
        le = b - dst * L
        self_dst = dst == RANK
        dst_base = tl.load(source_offsets + le * P + RANK).to(tl.int64)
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
            values = tl.load(
                x + token[:, None] * H + cols[None, :],
                mask=mask,
                other=0.0,
            )
            sf_mask = rmask[:, None] & sf_h_mask[None, :]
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
        _signal_epoch_set(
            pipe_flags,
            PACK_READY_BASE + b * PACK_H_TILES + ht,
            epoch,
            RANK,
            SIGNAL_STRIDE_C,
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
    B,
    pid,
    GRID: tl.constexpr,
    RANK: tl.constexpr,
    P: tl.constexpr,
    L: tl.constexpr,
    K: tl.constexpr,
    TOPK_WEIGHTS_TYPE: tl.constexpr,
    FLAG_BASE: tl.constexpr,
    P0_BASE: tl.constexpr,
    DISP_CV_BASE: tl.constexpr,
    SIGNAL_STRIDE_C: tl.constexpr,
    LOCAL_DISPATCH_SLOT: tl.constexpr,
    META_SLOT: tl.constexpr,
    PACK_READY_BASE: tl.constexpr,
    PACK_H_TILES: tl.constexpr,
    TABLE_DST_READY_BASE: tl.constexpr,
    MAX_X_ELEMS: tl.constexpr,
    MAX_SF_ELEMS: tl.constexpr,
    MAX_W_ELEMS: tl.constexpr,
):
    """AIV1 peer-owner DispatchSend aligned with AscendC TryDispatch.

    For each destination, wait for its phase0 start / destination table once,
    then stream each local-expert bucket as soon as its hidden Pack tiles are
    published.  Rows are cut at communication CV boundaries (``COMM_CV_ROWS``
    = 256 rows in the source rank's outgoing row layout): after a full CV has
    been submitted and its UDMA writes quieted, the sender publishes
    ``dispRdy[src][cv] = epoch`` to the destination.  The destination Cube
    waits only the CVs covering each M256 GMM1 group's remote rows instead of
    waiting for the entire peer Dispatch.
    """
    CV_ROWS: tl.constexpr = 256
    sf_cols = H // 32
    max_cv = tl.cdiv(B * K, CV_ROWS).to(tl.int32)
    recv_x_u8 = recv_x.to(tl.pointer_type(tl.uint8))
    packed_x_u8 = packed_x.to(tl.pointer_type(tl.uint8))
    for dst in range(pid, P, GRID):
        chain = tl.full((), 0, tl.int32)
        peer_base = tl.full((), 0, tl.int64)
        cv_count = tl.full((), 0, tl.int32)
        published_cv = tl.full((), 0, tl.int32)
        tok_meta = _wait_epoch(
            pipe_flags + META_SLOT * SIGNAL_STRIDE_C, epoch
        )
        chain = dl.consume_token(chain, tok_meta)
        if dst != RANK:
            # Wait for dst's phase0 start publication: it certifies that dst
            # has reset its receive flags and can accept this epoch's data.
            tok_p0 = _wait_epoch(
                flags + (P0_BASE + dst) * SIGNAL_STRIDE_C, epoch
            )
            chain = dl.consume_token(chain, tok_p0)
            tok_table = _wait_epoch(
                pipe_flags
                + (TABLE_DST_READY_BASE + dst) * SIGNAL_STRIDE_C,
                epoch,
            )
            chain = dl.consume_token(chain, tok_table)
            s_cnt_peer = dl.consume_token(send_counts, chain)
            b_off_peer = dl.consume_token(bucket_offsets, chain)
            s_dst_peer = dl.consume_token(send_dest_offsets, chain)
            peer_base = tl.load(b_off_peer + dst * L).to(tl.int64)
            peer_rows = tl.full((), 0, tl.int64)
            for le_total in range(L):
                peer_rows += tl.load(s_cnt_peer + dst * L + le_total)
            cv_count = tl.cdiv(peer_rows, CV_ROWS).to(tl.int32)
        for le in range(L):
            b = dst * L + le
            for ht in range(PACK_H_TILES):
                tok_pack = _wait_epoch(
                    pipe_flags
                    + (PACK_READY_BASE + b * PACK_H_TILES + ht)
                    * SIGNAL_STRIDE_C,
                    epoch,
                )
                chain = dl.consume_token(chain, tok_pack)
            p_x_u8 = dl.consume_token(packed_x_u8, chain)
            p_sf = dl.consume_token(packed_sf, chain)
            p_w = dl.consume_token(packed_w, chain)
            s_cnt = dl.consume_token(send_counts, chain)
            b_off = dl.consume_token(bucket_offsets, chain)
            s_dst = dl.consume_token(send_dest_offsets, chain)
            if dst != RANK:
                count = tl.load(s_cnt + b).to(tl.int64)
                if count > 0:
                    src_row = tl.load(b_off + b).to(tl.int64)
                    dst_row = tl.load(s_dst + b).to(tl.int64)
                    rel_start = src_row - peer_base
                    rel_end = rel_start + count
                    cv_first = (rel_start // CV_ROWS).to(tl.int32)
                    cv_last = ((rel_end - 1) // CV_ROWS).to(tl.int32)
                    for cv in range(cv_first, cv_last + 1):
                        cv_lo = cv.to(tl.int64) * CV_ROWS
                        cv_hi = cv_lo + CV_ROWS
                        row_lo = tl.maximum(rel_start, cv_lo)
                        row_hi = tl.minimum(rel_end, cv_hi)
                        nrows = (row_hi - row_lo).to(tl.int64)
                        if nrows > 0:
                            local_r = row_lo - rel_start
                            src_chunk = src_row + local_r
                            dst_chunk = dst_row + local_r
                            elem_x = nrows * H
                            for off in range(0, elem_x, MAX_X_ELEMS):
                                n = tl.minimum(elem_x - off, MAX_X_ELEMS)
                                sh.putmem_nbi_lowlevel(
                                    recv_x_u8 + dst_chunk * H + off,
                                    p_x_u8 + src_chunk * H + off,
                                    n.to(tl.int32),
                                    dst,
                                    transport=sh.ACLSHMEM_TRANSPORT_UDMA,
                                )
                            elem_sf = nrows * sf_cols
                            for off in range(0, elem_sf, MAX_SF_ELEMS):
                                n = tl.minimum(elem_sf - off, MAX_SF_ELEMS)
                                sh.putmem_nbi_lowlevel(
                                    recv_sf + dst_chunk * sf_cols + off,
                                    p_sf + src_chunk * sf_cols + off,
                                    n.to(tl.int32),
                                    dst,
                                    transport=sh.ACLSHMEM_TRANSPORT_UDMA,
                                )
                            if TOPK_WEIGHTS_TYPE == 1:
                                for off in range(0, nrows, MAX_W_ELEMS):
                                    n = tl.minimum(nrows - off, MAX_W_ELEMS)
                                    sh.putmem_nbi_lowlevel(
                                        recv_w + dst_chunk + off,
                                        p_w + src_chunk + off,
                                        (n * 4).to(tl.int32),
                                        dst,
                                        transport=sh.ACLSHMEM_TRANSPORT_UDMA,
                                    )
                        if row_hi == cv_hi:
                            # Full CV submitted: make its payload visible, then
                            # publish dispRdy[src][cv] to dst.
                            sh.quiet_lowlevel(
                                dst, transport=sh.ACLSHMEM_TRANSPORT_UDMA
                            )
                            if cv >= published_cv:
                                dl.notify(
                                    flags
                                    + (
                                        DISP_CV_BASE
                                        + RANK * max_cv
                                        + cv
                                    )
                                    * SIGNAL_STRIDE_C,
                                    dst,
                                    signal=epoch,
                                    sig_op="set",
                                )
                                published_cv = cv + 1
        if dst != RANK:
            sh.quiet_lowlevel(dst, transport=sh.ACLSHMEM_TRANSPORT_UDMA)
            if published_cv < cv_count:
                for cv in range(published_cv, cv_count):
                    dl.notify(
                        flags
                        + (DISP_CV_BASE + RANK * max_cv + cv)
                        * SIGNAL_STRIDE_C,
                        dst,
                        signal=epoch,
                        sig_op="set",
                    )
            # Legacy per-peer stage epoch remains the final DispatchDone event.
            dl.notify(
                flags + (FLAG_BASE + RANK) * SIGNAL_STRIDE_C,
                dst,
                signal=epoch,
                sig_op="set",
            )
        else:
            # Self rows were written directly into recv_* by Pack.
            sh.quiet_lowlevel(transport=sh.ACLSHMEM_TRANSPORT_MTE)
            sh.signal_op(
                pipe_flags + LOCAL_DISPATCH_SLOT * SIGNAL_STRIDE_C,
                epoch.to(tl.int32),
                sh.ACLSHMEM_SIGNAL_SET,
                RANK,
            )


# ---------------------------------------------------------------------------
# P6/P7 shared & routed GMM1 Cube + activation epilogues (routed double-buffered UB)
# ---------------------------------------------------------------------------


@triton.jit
def _gated_gmm1_accumulate(
    x_ptr,
    x_sf_ptr,
    w_ptr,
    w_sf_ptr,
    row_ids,
    row_mask,
    offs_n,
    n_mask,
    I_DIM,
    H,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """Dual gate/up dot_scaled K-loop sharing the activation tile and scale."""
    KG: tl.constexpr = BK // 32
    k_blocks = H // 32
    k_iters = H // BK
    two_i = 2 * I_DIM
    offs_k = tl.arange(0, BK)
    offs_kb = tl.arange(0, KG)
    rows64 = row_ids.to(tl.int64)
    acc_gate = tl.zeros((BM, BN), dtype=tl.float32)
    acc_up = tl.zeros((BM, BN), dtype=tl.float32)
    for kk in range(0, k_iters):
        k_ofs = kk * BK
        kb = kk * KG + offs_kb
        x_tile = tl.load(
            x_ptr + rows64[:, None] * H + (k_ofs + offs_k)[None, :],
            mask=row_mask[:, None],
            other=0.0,
        )
        wg_tile = tl.load(
            w_ptr + (k_ofs + offs_k)[:, None] * two_i + offs_n[None, :],
            mask=n_mask[None, :],
            other=0.0,
        )
        wu_tile = tl.load(
            w_ptr
            + (k_ofs + offs_k)[:, None] * two_i
            + (I_DIM + offs_n)[None, :],
            mask=n_mask[None, :],
            other=0.0,
        )
        xs_tile = tl.load(
            x_sf_ptr + rows64[:, None] * k_blocks + kb[None, :],
            mask=row_mask[:, None],
            other=0,
        )
        wsg_tile = tl.load(
            w_sf_ptr + offs_n[:, None] * k_blocks + kb[None, :],
            mask=n_mask[:, None],
            other=0,
        )
        wsu_tile = tl.load(
            w_sf_ptr + (I_DIM + offs_n)[:, None] * k_blocks + kb[None, :],
            mask=n_mask[:, None],
            other=0,
        )
        ext.compile_hint(x_tile, "dot_pad_only_k")
        acc_gate = tl.dot_scaled(
            x_tile, xs_tile, "e4m3",
            wg_tile, wsg_tile, "e4m3", acc=acc_gate,
        )
        acc_up = tl.dot_scaled(
            x_tile, xs_tile, "e4m3",
            wu_tile, wsu_tile, "e4m3", acc=acc_up,
        )
    return acc_gate, acc_up


@triton.jit
def _fused_shared_gmm1_cube(
    x_rows,
    x_sfs,
    sw1_data,
    sw1_scale,
    B,
    H,
    I_S,
    S,
    pid,
    GRID: tl.constexpr,
    TILE_BN: tl.constexpr,
    TILE_BK: tl.constexpr,
    SHARED_UB_READY_EVENT: tl.constexpr,
    SHARED_UB_FREE_EVENT: tl.constexpr,
    shared_ub_gate,
    shared_ub_up,
):
    """Shared GMM1 with AscendC SharedTaskAt ownership.

    Logical tasks follow ``group = M256`` / ``tile = N256``; each logical
    task is executed by up to two M128 slices and two N128 physical subtiles.
    Completion/activation counters are per M256 group.
    """
    GROUP_M: tl.constexpr = 256
    BMS: tl.constexpr = 128
    BNS: tl.constexpr = TILE_BN
    BKS: tl.constexpr = TILE_BK
    k_blocks_s = H // 32
    n_groups = tl.cdiv(B, GROUP_M).to(tl.int32)
    n_g1_tiles = tl.cdiv(I_S, 256).to(tl.int32)
    residue = tl.full((), GRID - 1, tl.int32) - pid.to(tl.int32)
    offs_n_s_base = tl.arange(0, BNS)
    offs_m_s_base = tl.arange(0, BMS)
    two_i_s = 2 * I_S
    tiles_done_s = tl.full((), 0, tl.int32)
    for s in range(S):
        s64 = s.to(tl.int64)
        w_s = sw1_data + s64 * H * two_i_s
        ws_s = sw1_scale + s64 * two_i_s * k_blocks_s
        for group in range(0, n_groups):
            rows_grp = tl.minimum(B - group * GROUP_M, GROUP_M)
            slice_count = tl.cdiv(rows_grp, BMS).to(tl.int32)
            base_tile = group * n_g1_tiles
            first_tile = ((residue + GRID - (base_tile % GRID)) % GRID).to(tl.int32)
            for tile in range(first_tile, n_g1_tiles, GRID):
                n_base = tile * 256
                nsub_count = tl.minimum(tl.cdiv(I_S - n_base, 128), 2).to(tl.int32)
                for sl in range(0, slice_count):
                    row_start = group * GROUP_M + sl * BMS
                    offs_m = row_start + offs_m_s_base
                    m_mask = offs_m < B
                    for ns in range(0, nsub_count):
                        offs_n = n_base + ns * 128 + offs_n_s_base
                        n_mask = offs_n < I_S
                        acc_gate, acc_up = _gated_gmm1_accumulate(
                            x_rows, x_sfs, w_s, ws_s,
                            offs_m, m_mask, offs_n, n_mask,
                            I_S, H, BMS, BNS, BKS,
                        )
                        if tiles_done_s > 0:
                            ext.sync_block_wait(
                                "vector", "cube", SHARED_UB_FREE_EVENT,
                                ext.PIPE.PIPE_MTE3, ext.PIPE.PIPE_FIX,
                            )
                        _fixpipe_f322bf16(
                            acc_gate, shared_ub_gate,
                            dual_dst_mode=ext.FixpipeDualDstMode.ROW_SPLIT,
                        )
                        _fixpipe_f322bf16(
                            acc_up, shared_ub_up,
                            dual_dst_mode=ext.FixpipeDualDstMode.ROW_SPLIT,
                        )
                        ext.sync_block_set(
                            "cube", "vector", SHARED_UB_READY_EVENT,
                            ext.PIPE.PIPE_FIX, ext.PIPE.PIPE_V,
                        )
                        tiles_done_s += 1


@triton.jit
def _fused_shared_gmm1_epilogue(
    shared_act_fp8,
    shared_act_sf,
    pipe_flags,
    limit,
    B,
    I_S,
    S,
    pid,
    GRID: tl.constexpr,
    TILE_BN: tl.constexpr,
    RANK: tl.constexpr,
    STRIDE: tl.constexpr,
    SHARED_BASE: tl.constexpr,
    SHARED_RELAY_BASE: tl.constexpr,
    RELAY_SLOTS: tl.constexpr,
    SHARED_UB_READY_EVENT: tl.constexpr,
    SHARED_UB_FREE_EVENT: tl.constexpr,
    shared_ub_gate,
    shared_ub_up,
):
    """Shared GMM1 activation matching SharedTaskAt (group/tile/slice).

    Each logical task is an M128 slice over N256 projection columns, executed
    as two N128 physical UB subtiles.  The per-group activation counter is
    incremented once per completed M128 slice (matching AscendC
    ``sharedActivationDone[group]``).
    """
    GROUP_M: tl.constexpr = 256
    BMS: tl.constexpr = 128
    BNS: tl.constexpr = TILE_BN
    NGS: tl.constexpr = TILE_BN // 32
    SHARED_HALF_M: tl.constexpr = 64
    SHARED_VEC_ROWS: tl.constexpr = 16
    n_groups = tl.cdiv(B, GROUP_M).to(tl.int32)
    n_g1_tiles = tl.cdiv(I_S, 256).to(tl.int32)
    residue = tl.full((), GRID - 1, tl.int32) - pid.to(tl.int32)
    pad_blocks = ((I_S + 63) // 64) * 2
    pad_k = pad_blocks * 32
    offs_n_s_base = tl.arange(0, BNS)
    offs_gp_s = tl.arange(0, NGS)
    relay_seq_s = tl.full((), 0, tl.int32)
    done_ptr_s = pipe_flags + (SHARED_RELAY_BASE + pid) * STRIDE
    ack_ptr_s = pipe_flags + (SHARED_RELAY_BASE + RELAY_SLOTS // 2 + pid) * STRIDE
    for s in range(S):
        s64 = s.to(tl.int64)
        for group in range(0, n_groups):
            rows_grp = tl.minimum(B - group * GROUP_M, GROUP_M)
            slice_count = tl.cdiv(rows_grp, BMS).to(tl.int32)
            base_tile = group * n_g1_tiles
            first_tile = ((residue + GRID - (base_tile % GRID)) % GRID).to(tl.int32)
            for tile in range(first_tile, n_g1_tiles, GRID):
                n_base = tile * 256
                nsub_count = tl.minimum(tl.cdiv(I_S - n_base, 128), 2).to(tl.int32)
                for sl in range(0, slice_count):
                    row_start_s = group * GROUP_M + sl * BMS
                    for ns in range(0, nsub_count):
                        ext.sync_block_wait(
                            "cube", "vector", SHARED_UB_READY_EVENT,
                            ext.PIPE.PIPE_FIX, ext.PIPE.PIPE_V,
                        )
                        sub = ext.sub_vec_id()
                        relay_seq_s += 1
                        col_base = n_base + ns * 128
                        offs_n = col_base + offs_n_s_base
                        cmask = offs_n < I_S
                        col_pad_mask = offs_n < pad_k
                        for row_chunk in tl.static_range(
                            0, SHARED_HALF_M, SHARED_VEC_ROWS
                        ):
                            act = bl.to_tensor(
                                shared_ub_gate.subview(
                                    [row_chunk, 0],
                                    [SHARED_VEC_ROWS, BNS],
                                    [1, 1],
                                ),
                                writable=False,
                            )
                            lin = bl.to_tensor(
                                shared_ub_up.subview(
                                    [row_chunk, 0],
                                    [SHARED_VEC_ROWS, BNS],
                                    [1, 1],
                                ),
                                writable=False,
                            )
                            gate = act.to(tl.float32)
                            up = lin.to(tl.float32)
                            a = _clamped_swiglu(gate, up, limit)
                            a = tl.where(cmask[None, :], a, 0.0)
                            a = a.to(tl.bfloat16).to(tl.float32)
                            q, sf = _mxfp8_quantize_rows(a, SHARED_VEC_ROWS, BNS)
                            rows = (
                                row_start_s + sub * SHARED_HALF_M + row_chunk
                                + tl.arange(0, SHARED_VEC_ROWS)
                            )
                            rmask = rows < B
                            out_rows = s64 * B + rows.to(tl.int64)
                            tl.store(
                                shared_act_fp8
                                + out_rows[:, None] * pad_k + offs_n[None, :],
                                q.to(shared_act_fp8.dtype.element_ty),
                                mask=rmask[:, None] & col_pad_mask[None, :],
                            )
                            gcols = (col_base // 32) + offs_gp_s
                            tl.store(
                                shared_act_sf
                                + out_rows[:, None] * pad_blocks + gcols[None, :],
                                sf,
                                mask=rmask[:, None] & (gcols[None, :] < pad_blocks),
                            )
                        if sub == 0:
                            sh.quiet_lowlevel(transport=sh.ACLSHMEM_TRANSPORT_MTE)
                            tok = _wait_epoch(done_ptr_s, relay_seq_s)
                            pf = dl.consume_token(pipe_flags, tok)
                            if ns == nsub_count - 1:
                                sh.signal_op(
                                    pf + (SHARED_BASE + s * n_groups + group) * STRIDE,
                                    1,
                                    sh.ACLSHMEM_SIGNAL_ADD,
                                    RANK,
                                )
                            sh.signal_op(
                                ack_ptr_s,
                                relay_seq_s,
                                sh.ACLSHMEM_SIGNAL_SET,
                                RANK,
                            )
                        else:
                            sh.quiet_lowlevel(transport=sh.ACLSHMEM_TRANSPORT_MTE)
                            sh.signal_op(
                                done_ptr_s,
                                relay_seq_s,
                                sh.ACLSHMEM_SIGNAL_SET,
                                RANK,
                            )
                            tok_ack = _wait_epoch(ack_ptr_s, relay_seq_s)
                            done_ptr_s = dl.consume_token(done_ptr_s, tok_ack)
                        ext.sync_block_set(
                            "vector", "cube", SHARED_UB_FREE_EVENT,
                            ext.PIPE.PIPE_MTE3, ext.PIPE.PIPE_FIX,
                        )


@triton.jit
def _fused_w4_load_tile(
    w_ptr,
    expert64,
    k_start,
    n_start,
    N_total,
    K_total,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """Load one packed Weight4BitnZ tile and dequantize to FP8 nZ order.

    The AscendC 0x9C shift/mask trick maps each E2M1 nibble to the E4M3 code
    for ``value * 2^-6``.  The matching x64 compensation is applied at weight
    preparation time by biasing the E8M0 scale bytes by +6 (documented in
    ``weights.py``), so no fixpipe scale is needed in the kernel.

    The returned ``[1, BN, BK]`` tensor contains exactly ``[BK/32, BN, 32]``
    flat bytes, the FP8 nZ layout consumed by the Cube L1 B stage.
    """
    KB: tl.constexpr = BK // 32
    k_blocks = (k_start // 32).to(tl.int64) + tl.arange(0, KB).to(tl.int64)
    cols = tl.arange(0, BN * 16)
    n_total64 = N_total.to(tl.int64)
    k_total64 = K_total.to(tl.int64)
    valid_cols = tl.maximum(
        tl.minimum((N_total - n_start) * 16, BN * 16), 0
    )
    base = expert64 * (k_total64 * n_total64 // 2)
    offs = (
        base
        + k_blocks[:, None] * (n_total64 * 16)
        + (n_start.to(tl.int64) * 16 + cols.to(tl.int64))[None, :]
    )
    mask = (tl.arange(0, KB)[:, None] >= 0) & (cols[None, :] < valid_cols)
    packed = tl.load(w_ptr + offs, mask=mask, other=0)
    p = packed.to(tl.int8, bitcast=True)
    m9c = tl.full((), -100, tl.int8)
    hi = (p >> tl.full((), 2, tl.int8)) & m9c
    lo = ((p << tl.full((), 4, tl.int8)) >> tl.full((), 2, tl.int8)) & m9c
    tile = tl.interleave(lo, hi).to(tl.float8e4nv, bitcast=True)
    return tl.reshape(tile, (1, BN, BK))


@triton.jit
def _fused_w4_emit_b_tile(
    w_ptr,
    expert64,
    k_start,
    n_start,
    N_total,
    K_total,
    b_l1,
    slot,
    BN: tl.constexpr,
    BK: tl.constexpr,
    BEMPTY_BASE: tl.constexpr,
    BFULL_BASE: tl.constexpr,
):
    """AIV0 producer: wait BEmpty, dequantize into UB, copy to L1, set BFull."""
    with ext.scope(core_mode="vector", disable_auto_sync=True):
        _fused_intra_wait("PIPE_MTE3", BEMPTY_BASE + slot)
        tile = _fused_w4_load_tile(
            w_ptr, expert64, k_start, n_start, N_total, K_total, BN, BK
        )
        dest = bl.subview(b_l1, [slot, 0, 0], [1, BN, BK], [1, 1, 1])
        ext.copy(bl.to_buffer(tile, ext.ascend_address_space.UB), dest)
        _fused_intra_set("PIPE_MTE3", BFULL_BASE + slot)


@triton.jit
def _fused_gated_gmm1_accumulate_w4(
    x_ptr,
    x_sf_ptr,
    w_sf_ptr,
    offs_m,
    row_mask,
    n_offset,
    I_DIM,
    H,
    k_blocks,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    b_l1,
    b_seq,
    BFULL_BASE: tl.constexpr,
    BEMPTY_BASE: tl.constexpr,
):
    """Fused gate/up W4 GMM1 accumulation consuming AIV0 N256 L1 B stages.

    Prepared routed GMM1 native weights/scales use the AscendC
    ``_interleave_gate_up_128`` order, so the N256 B tile and scale rows for a
    logical N128 tile (``out_base = nt * 256``) are contiguous.
    """
    STAGES: tl.constexpr = 4
    BN2: tl.constexpr = 2 * BN
    KG: tl.constexpr = BK // 32
    k_iters = H // BK
    offs_k = tl.arange(0, BK)
    offs_kb = tl.arange(0, KG)
    rows64 = offs_m.to(tl.int64)
    row_ids = tl.arange(0, BN2)
    n_idx = n_offset + row_ids
    n_valid = n_idx < (2 * I_DIM)
    acc = tl.zeros((BM, BN2), dtype=tl.float32)
    for kk in range(0, k_iters):
        k_ofs = kk * BK
        kb = kk * KG + offs_kb
        x_tile = tl.load(
            x_ptr + rows64[:, None] * H + (k_ofs + offs_k)[None, :],
            mask=row_mask[:, None],
            other=0.0,
        )
        xs_tile = tl.load(
            x_sf_ptr + rows64[:, None] * k_blocks + kb[None, :],
            mask=row_mask[:, None],
            other=0,
        )
        ws_tile = tl.load(
            w_sf_ptr + n_idx[:, None] * k_blocks + kb[None, :],
            mask=n_valid[:, None],
            other=0,
        )
        slot = b_seq % STAGES
        with ext.scope(core_mode="cube", disable_auto_sync=True):
            _fused_intra_wait("PIPE_MTE1", BFULL_BASE + slot)
        sbuf = bl.subview(b_l1, [slot, 0, 0], [1, BN2, BK], [1, 1, 1])
        bt = tl.reshape(bl.to_tensor(sbuf), (BN2, BK))
        ext.compile_hint(x_tile, "dot_pad_only_k")
        acc = tl.dot_scaled(
            x_tile, xs_tile, "e4m3",
            tl.trans(bt), ws_tile, "e4m3", acc=acc,
        )
        with ext.scope(core_mode="cube", disable_auto_sync=True):
            _fused_intra_set("PIPE_MTE1", BEMPTY_BASE + slot)
        b_seq += 1
    return acc, b_seq


@triton.jit
def _fused_routed_w4_prologue(
    w1_data,
    w2_data,
    group_offsets,
    task_table,
    pipe_flags,
    H,
    I_R,
    epoch,
    pid,
    GRID: tl.constexpr,
    TILE_BN: tl.constexpr,
    TILE_BK_G1: tl.constexpr,
    TILE_BK_G2: tl.constexpr,
    L: tl.constexpr,
    STRIDE: tl.constexpr,
    META_SLOT: tl.constexpr,
    MAX_MBLOCKS: tl.constexpr,
    b_l1,
    BEMPTY_BASE: tl.constexpr,
    BFULL_BASE: tl.constexpr,
):
    """AIV0-only native W4 dequant prologue (AscendC RunCubeAndPrologue)."""
    with ext.scope(core_mode="vector", disable_auto_sync=True):
        BM1: tl.constexpr = 128
        BN1: tl.constexpr = TILE_BN
        BM2: tl.constexpr = 128
        BN2: tl.constexpr = 256
        STAGES: tl.constexpr = 4
        G1_LOGICAL_N: tl.constexpr = TILE_BN
        G2_LOGICAL_N: tl.constexpr = 256
        G1_NSUB: tl.constexpr = 1
        G2_NSUB: tl.constexpr = G2_LOGICAL_N // BN2
        # Mirror the AIC schedule's group/tile loops exactly so every produced B
        # stage matches the Cube wait/dot order.
        chain = tl.full((), 0, tl.int32)
        tok_meta = _wait_epoch(pipe_flags + META_SLOT * STRIDE, epoch)
        chain = dl.consume_token(chain, tok_meta)
        group_offsets = dl.consume_token(group_offsets, chain)
        task_table = dl.consume_token(task_table, chain)
        task_expert = task_table
        task_rows = task_table + 2 * MAX_MBLOCKS
        num_groups = tl.load(group_offsets + L).to(tl.int32)
        n_tiles_g1 = tl.cdiv(I_R, G1_LOGICAL_N).to(tl.int32)
        n_tiles_g2 = tl.cdiv(H, G2_LOGICAL_N).to(tl.int32)
        total_steps = 2 * num_groups
        w1_u8 = w1_data.to(tl.pointer_type(tl.uint8))
        w2_u8 = w2_data.to(tl.pointer_type(tl.uint8))
        b_seq = tl.full((), 0, tl.int32)
        two_i_r = 2 * I_R
        for step in range(0, total_steps):
            is_g1 = (step < total_steps - 1) & ((step == 0) | ((step & 1) == 1))
            gidx = tl.where(
                is_g1,
                tl.where(step == 0, 0, (step + 1) // 2),
                tl.where(step == total_steps - 1, num_groups - 1, step // 2 - 1),
            ).to(tl.int32)
            gidx64 = gidx.to(tl.int64)
            g = tl.load(task_expert + gidx64).to(tl.int32)
            rows = tl.load(task_rows + gidx64).to(tl.int32)
            g64 = g.to(tl.int64)
            if is_g1:
                tile_begin = gidx64 * n_tiles_g1
                base_mod = (tile_begin + gidx64) % GRID
                residue = tl.full((), GRID - 1, tl.int64) - pid.to(tl.int64)
                first_tile = ((residue + GRID - base_mod) % GRID).to(tl.int32)
                if first_tile < n_tiles_g1:
                    n_sub_m = tl.cdiv(rows, BM1).to(tl.int32)
                    for nt in range(first_tile, n_tiles_g1, GRID):
                        for nsub in range(0, G1_NSUB):
                            n_base = nt * G1_LOGICAL_N + nsub * BN1
                            for mi in range(0, n_sub_m):
                                for kk in range(0, H // TILE_BK_G1):
                                    k_ofs = kk * TILE_BK_G1
                                    slot = b_seq % STAGES
                                    out_base = (
                                        nt * (2 * G1_LOGICAL_N)
                                        + nsub * (2 * BN1)
                                    )
                                    _fused_w4_emit_b_tile(
                                        w1_u8, g64, k_ofs, out_base,
                                        two_i_r, H,
                                        b_l1, slot, 2 * BN1, TILE_BK_G1,
                                        BEMPTY_BASE, BFULL_BASE,
                                    )
                                    b_seq += 1
            else:
                tile_begin = gidx64 * n_tiles_g2
                base_mod = (tile_begin + gidx64) % GRID
                residue = pid.to(tl.int64)
                first_tile = ((residue + GRID - base_mod) % GRID).to(tl.int32)
                if first_tile < n_tiles_g2:
                    n_sub_m = tl.cdiv(rows, BM2).to(tl.int32)
                    for nt in range(first_tile, n_tiles_g2, GRID):
                        for nsub in range(0, G2_NSUB):
                            n_base = nt * G2_LOGICAL_N + nsub * BN2
                            for mi in range(0, n_sub_m):
                                for kk in range(0, I_R // TILE_BK_G2):
                                    k_ofs = kk * TILE_BK_G2
                                    slot = b_seq % STAGES
                                    _fused_w4_emit_b_tile(
                                        w2_u8, g64, k_ofs, n_base, H, I_R,
                                        b_l1, slot, BN2, TILE_BK_G2,
                                        BEMPTY_BASE, BFULL_BASE,
                                    )
                                    b_seq += 1
        # Consume the final four BEmpty credits returned by the AIC.
        for i in tl.static_range(0, STAGES):
            _fused_intra_wait("PIPE_MTE3", BEMPTY_BASE + i)


@triton.jit
def _fused_routed_cube_w4_schedule(
    recv_x,
    recv_sf,
    w1_scale,
    w2_scale,
    gmm2_out,
    act,
    act_sf,
    group_offsets,
    task_table,
    recv_counts,
    source_offsets,
    all_bucket_offsets,
    pipe_flags,
    flags,
    max_cv,
    epoch,
    H,
    I_R,
    pid,
    GRID: tl.constexpr,
    TILE_BN: tl.constexpr,
    TILE_BK_G1: tl.constexpr,
    TILE_BK_G2: tl.constexpr,
    L: tl.constexpr,
    RANK: tl.constexpr,
    P: tl.constexpr,
    STRIDE: tl.constexpr,
    FLAG_DISPATCH: tl.constexpr,
    DISP_CV_BASE: tl.constexpr,
    LOCAL_DISPATCH_SLOT: tl.constexpr,
    META_SLOT: tl.constexpr,
    TABLE_SRC_READY_BASE: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    MAX_MBLOCKS: tl.constexpr,
    G1_FULL_LOCAL: tl.constexpr,
    G2_FULL_LOCAL: tl.constexpr,
    BFULL_BASE: tl.constexpr,
    BEMPTY_BASE: tl.constexpr,
    b_l1,
    ts_row,
    TIMING: tl.constexpr,
):
    """AIC routed schedule consuming AIV0 L1-B W4 stages."""
    BM1: tl.constexpr = 128
    BN1: tl.constexpr = TILE_BN
    BM2: tl.constexpr = 128
    BN2: tl.constexpr = 256
    STAGES: tl.constexpr = 4
    G1_LOGICAL_N: tl.constexpr = TILE_BN
    G2_LOGICAL_N: tl.constexpr = 256
    G1_NSUB: tl.constexpr = 1
    G2_NSUB: tl.constexpr = G2_LOGICAL_N // BN2
    KG2: tl.constexpr = TILE_BK_G2 // 32

    if TIMING:
        _fused_cube_phase_stamp(ts_row, 21)
    chain4 = tl.full((), 0, tl.int32)
    token4_local = _wait_epoch(
        pipe_flags + LOCAL_DISPATCH_SLOT * STRIDE, epoch
    )
    chain4 = dl.consume_token(chain4, token4_local)
    tok_meta4 = _wait_epoch(pipe_flags + META_SLOT * STRIDE, epoch)
    chain4 = dl.consume_token(chain4, tok_meta4)
    for src_tbl in range(P):
        tok_tbl = _wait_epoch(
            pipe_flags + (TABLE_SRC_READY_BASE + src_tbl) * STRIDE,
            epoch,
        )
        chain4 = dl.consume_token(chain4, tok_tbl)
    recv_counts = dl.consume_token(recv_counts, chain4)
    source_offsets = dl.consume_token(source_offsets, chain4)
    all_bucket_offsets = dl.consume_token(all_bucket_offsets, chain4)
    group_offsets = dl.consume_token(group_offsets, chain4)
    task_table = dl.consume_token(task_table, chain4)
    recv_x_u8 = recv_x.to(tl.pointer_type(tl.uint8))
    E_TOT: tl.constexpr = P * L
    # Provide the initial four BEmpty credits to the AIV0 prologue.
    for i in tl.static_range(0, STAGES):
        with ext.scope(core_mode="cube", disable_auto_sync=True):
            _fused_intra_set("PIPE_MTE1", BEMPTY_BASE + i)
    if TIMING:
        _fused_cube_phase_stamp(ts_row, 22)

    task_expert = task_table
    task_row_start = task_table + MAX_MBLOCKS
    task_rows = task_table + 2 * MAX_MBLOCKS
    num_groups = tl.load(group_offsets + L).to(tl.int32)
    n_tiles_g1 = tl.cdiv(I_R, G1_LOGICAL_N).to(tl.int32)
    n_tiles_g2 = tl.cdiv(H, G2_LOGICAL_N).to(tl.int32)
    k_blocks_g1 = H // 32
    i_blocks = I_R // 32
    total_steps = 2 * num_groups
    b_seq = tl.full((), 0, tl.int32)
    offs_k2 = tl.arange(0, TILE_BK_G2)
    offs_kb2 = tl.arange(0, KG2)

    for step in range(0, total_steps):
        is_g1 = (step < total_steps - 1) & ((step == 0) | ((step & 1) == 1))
        gidx = tl.where(
            is_g1,
            tl.where(step == 0, 0, (step + 1) // 2),
            tl.where(step == total_steps - 1, num_groups - 1, step // 2 - 1),
        ).to(tl.int32)
        gidx64 = gidx.to(tl.int64)
        g = tl.load(task_expert + gidx64).to(tl.int32)
        row_start = tl.load(task_row_start + gidx64)
        rows = tl.load(task_rows + gidx64).to(tl.int32)
        g64 = g.to(tl.int64)

        if is_g1:
            tile_begin = gidx64 * n_tiles_g1
            base_mod = (tile_begin + gidx64) % GRID
            residue = tl.full((), GRID - 1, tl.int64) - pid.to(tl.int64)
            first_tile = ((residue + GRID - base_mod) % GRID).to(tl.int32)
            if first_tile < n_tiles_g1:
                grp_chain = chain4
                row_end = row_start + rows.to(tl.int64)
                for src_i in range(P):
                    if src_i != RANK:
                        src_start = tl.load(source_offsets + g * P + src_i)
                        src_count = tl.load(recv_counts + src_i * L + g)
                        seg_lo = tl.maximum(row_start, src_start)
                        seg_hi = tl.minimum(row_end, src_start + src_count)
                        if seg_hi > seg_lo:
                            peer_base_cv = tl.load(
                                all_bucket_offsets + src_i * E_TOT + RANK * L
                            )
                            bucket_cv_base = tl.load(
                                all_bucket_offsets
                                + src_i * E_TOT + RANK * L + g
                            )
                            end_rel = (
                                bucket_cv_base - peer_base_cv
                                + (seg_hi - src_start)
                            )
                            need_cv = ((end_rel - 1) // 256).to(tl.int32)
                            tok_disp = _wait_epoch(
                                flags
                                + (DISP_CV_BASE + src_i * max_cv + need_cv) * STRIDE,
                                epoch,
                            )
                            grp_chain = dl.consume_token(grp_chain, tok_disp)
                g_xp_u8 = dl.consume_token(recv_x_u8, grp_chain)
                g_xp = g_xp_u8.to(tl.pointer_type(tl.float8e4nv))
                g_sxp = dl.consume_token(recv_sf, grp_chain)
                two_i_r = 2 * I_R
                ws_g = w1_scale + g64 * two_i_r * k_blocks_g1
                n_sub_m = tl.cdiv(rows, BM1).to(tl.int32)
                for nt in range(first_tile, n_tiles_g1, GRID):
                    for nsub in range(0, G1_NSUB):
                        n_base = nt * G1_LOGICAL_N + nsub * BN1
                        out_base = nt * (2 * G1_LOGICAL_N) + nsub * (2 * BN1)
                        out_cols = out_base + tl.arange(0, 2 * BN1)
                        for mi in range(0, n_sub_m):
                            offs_m = row_start + mi * BM1 + tl.arange(0, BM1)
                            rows64 = offs_m.to(tl.int64)
                            m_mask = offs_m < (row_start + rows.to(tl.int64))
                            acc_gu, b_seq = _fused_gated_gmm1_accumulate_w4(
                                g_xp, g_sxp, ws_g,
                                offs_m, m_mask, out_base,
                                I_R, H, k_blocks_g1,
                                BM1, BN1, TILE_BK_G1,
                                b_l1, b_seq, BFULL_BASE, BEMPTY_BASE,
                            )
                            tl.store(
                                gmm2_out
                                + rows64[:, None] * ROW_STRIDE
                                + out_cols[None, :],
                                acc_gu.to(gmm2_out.dtype.element_ty),
                                mask=m_mask[:, None]
                                & (out_cols[None, :] < 2 * I_R),
                            )
                # Hand the completed GMM1 group to AIV1 activation.
                with ext.scope(core_mode="cube", disable_auto_sync=True):
                    _fused_intra_set(
                        "PIPE_FIX",
                        tl.full((), 16 + G1_FULL_LOCAL, tl.int64),
                    )
        else:
            tile_begin = gidx64 * n_tiles_g2
            base_mod = (tile_begin + gidx64) % GRID
            residue = pid.to(tl.int64)
            first_tile = ((residue + GRID - base_mod) % GRID).to(tl.int32)
            if first_tile < n_tiles_g2:
                sh.signal_wait_until(
                    pipe_flags + gidx * STRIDE,
                    sh.ACLSHMEM_CMP_EQ,
                    n_tiles_g1,
                )
                ws_g = w2_scale + g64 * H * i_blocks
                n_sub_m = tl.cdiv(rows, BM2).to(tl.int32)
                for nt in range(first_tile, n_tiles_g2, GRID):
                    for nsub in range(0, G2_NSUB):
                        n_base = nt * G2_LOGICAL_N + nsub * BN2
                        offs_n = n_base + tl.arange(0, BN2)
                        n_mask = offs_n < H
                        for mi in range(0, n_sub_m):
                            offs_m = row_start + mi * BM2 + tl.arange(0, BM2)
                            rows64 = offs_m.to(tl.int64)
                            m_mask = offs_m < (row_start + rows.to(tl.int64))
                            acc = tl.zeros((BM2, BN2), dtype=tl.float32)
                            for kk in range(0, I_R // TILE_BK_G2):
                                k_ofs = kk * TILE_BK_G2
                                kb = kk * KG2 + offs_kb2
                                a_tile = tl.load(
                                    act
                                    + rows64[:, None] * I_R
                                    + (k_ofs + offs_k2)[None, :],
                                    mask=m_mask[:, None],
                                    other=0.0,
                                )
                                asf_tile = tl.load(
                                    act_sf
                                    + rows64[:, None] * i_blocks
                                    + kb[None, :],
                                    mask=m_mask[:, None],
                                    other=0,
                                )
                                ws_tile = tl.load(
                                    ws_g
                                    + offs_n[:, None] * i_blocks
                                    + kb[None, :],
                                    mask=n_mask[:, None],
                                    other=0,
                                )
                                slot = b_seq % STAGES
                                ext.compile_hint(a_tile, "dot_pad_only_k")
                                with ext.scope(core_mode="cube", disable_auto_sync=True):
                                    _fused_intra_wait("PIPE_MTE1", BFULL_BASE + slot)
                                sbuf = bl.subview(
                                    b_l1, [slot, 0, 0],
                                    [1, BN2, TILE_BK_G2], [1, 1, 1],
                                )
                                bt = tl.reshape(
                                    bl.to_tensor(sbuf), (BN2, TILE_BK_G2)
                                )
                                acc = tl.dot_scaled(
                                    a_tile, asf_tile, "e4m3",
                                    tl.trans(bt), ws_tile, "e4m3", acc=acc,
                                )
                                with ext.scope(core_mode="cube", disable_auto_sync=True):
                                    _fused_intra_set("PIPE_MTE1", BEMPTY_BASE + slot)
                                b_seq += 1
                            tl.store(
                                gmm2_out
                                + rows64[:, None] * ROW_STRIDE
                                + offs_n[None, :],
                                acc.to(gmm2_out.dtype.element_ty),
                                mask=m_mask[:, None] & n_mask[None, :],
                            )
                # Hand the completed GMM2 group to AIV1 completion counter.
                with ext.scope(core_mode="cube", disable_auto_sync=True):
                    _fused_intra_set(
                        "PIPE_FIX",
                        tl.full((), 16 + G2_FULL_LOCAL, tl.int64),
                    )


@triton.jit
def _fused_routed_w4_activation(
    gmm2_out,
    act_fp8,
    act_sf,
    recv_w,
    group_offsets,
    task_table,
    pipe_flags,
    flags,
    limit,
    I_R,
    H,
    epoch,
    pid,
    GRID: tl.constexpr,
    TILE_BN: tl.constexpr,
    L: tl.constexpr,
    TOPK_WEIGHTS_TYPE: tl.constexpr,
    RANK: tl.constexpr,
    P: tl.constexpr,
    STRIDE: tl.constexpr,
    FLAG_DISPATCH: tl.constexpr,
    LOCAL_DISPATCH_SLOT: tl.constexpr,
    META_SLOT: tl.constexpr,
    G2_BASE: tl.constexpr,
    MAX_MBLOCKS: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    G1_FULL_LOCAL: tl.constexpr,
    G2_FULL_LOCAL: tl.constexpr,
):
    """AIV1-only routed activation and GMM2 completion counter publication."""
    with ext.scope(core_mode="vector", disable_auto_sync=True):
        BM1: tl.constexpr = 128
        BN1: tl.constexpr = TILE_BN
        UB_VEC_ROWS: tl.constexpr = 32
        NG1: tl.constexpr = BN1 // 32
        G1_LOGICAL_N: tl.constexpr = TILE_BN
        G2_LOGICAL_N: tl.constexpr = 256
        G1_NSUB: tl.constexpr = 1
        chain5 = tl.full((), 0, tl.int32)
        token5_meta = _wait_epoch(pipe_flags + META_SLOT * STRIDE, epoch)
        chain5 = dl.consume_token(chain5, token5_meta)
        group_offsets = dl.consume_token(group_offsets, chain5)
        task_table = dl.consume_token(task_table, chain5)
        task_expert = task_table
        task_row_start = task_table + MAX_MBLOCKS
        task_rows = task_table + 2 * MAX_MBLOCKS
        num_groups = tl.load(group_offsets + L).to(tl.int32)
        n_tiles_g1 = tl.cdiv(I_R, G1_LOGICAL_N).to(tl.int32)
        n_tiles_g2 = tl.cdiv(H, G2_LOGICAL_N).to(tl.int32)
        i_blocks_r = I_R // 32
        total_steps = 2 * num_groups
        offs_gp_g1 = tl.arange(0, NG1)
        if TOPK_WEIGHTS_TYPE == 1:
            token5_local = _wait_epoch(
                pipe_flags + LOCAL_DISPATCH_SLOT * STRIDE, epoch
            )
            chain5 = dl.consume_token(chain5, token5_local)
            for peer in range(P):
                if peer != RANK:
                    token5 = _wait_epoch(
                        flags + (FLAG_DISPATCH + peer) * STRIDE, epoch
                    )
                    chain5 = dl.consume_token(chain5, token5)
            rw5 = dl.consume_token(recv_w, chain5)
        else:
            rw5 = recv_w

        for step in range(0, total_steps):
            is_g1 = (step < total_steps - 1) & ((step == 0) | ((step & 1) == 1))
            gidx = tl.where(
                is_g1,
                tl.where(step == 0, 0, (step + 1) // 2),
                tl.where(step == total_steps - 1, num_groups - 1, step // 2 - 1),
            ).to(tl.int32)
            gidx64 = gidx.to(tl.int64)
            if is_g1:
                row_start = tl.load(task_row_start + gidx64)
                rows = tl.load(task_rows + gidx64).to(tl.int32)
                tile_begin = gidx64 * n_tiles_g1
                base_mod = (tile_begin + gidx64) % GRID
                residue = tl.full((), GRID - 1, tl.int64) - pid.to(tl.int64)
                first_tile = ((residue + GRID - base_mod) % GRID).to(tl.int32)
                if first_tile < n_tiles_g1:
                    _fused_intra_wait("PIPE_S", G1_FULL_LOCAL)
                    n_sub_m = tl.cdiv(rows, BM1).to(tl.int32)
                    for nt in range(first_tile, n_tiles_g1, GRID):
                        for nsub in range(0, G1_NSUB):
                            n_base = nt * G1_LOGICAL_N + nsub * BN1
                            offs_n = n_base + tl.arange(0, BN1)
                            n_mask = offs_n < I_R
                            gm_base = nt * (2 * G1_LOGICAL_N) + nsub * (2 * BN1)
                            gm_gate = gm_base + tl.arange(0, BN1)
                            gm_up = gm_gate + BN1
                            for mi in range(0, n_sub_m):
                                row_base = row_start + mi * BM1
                                for row_chunk in tl.static_range(0, BM1, UB_VEC_ROWS):
                                    rows_idx = (
                                        row_base + row_chunk
                                        + tl.arange(0, UB_VEC_ROWS)
                                    )
                                    rmask = rows_idx < (row_start + rows.to(tl.int64))
                                    rows64 = rows_idx.to(tl.int64)
                                    gate = tl.load(
                                        gmm2_out
                                        + rows64[:, None] * ROW_STRIDE
                                        + gm_gate[None, :],
                                        mask=rmask[:, None] & n_mask[None, :],
                                        other=0.0,
                                    ).to(tl.float32)
                                    up = tl.load(
                                        gmm2_out
                                        + rows64[:, None] * ROW_STRIDE
                                        + gm_up[None, :],
                                        mask=rmask[:, None] & n_mask[None, :],
                                        other=0.0,
                                    ).to(tl.float32)
                                    s = _clamped_swiglu(gate, up, limit)
                                    if TOPK_WEIGHTS_TYPE == 1:
                                        route = tl.load(
                                            rw5 + rows64, mask=rmask, other=0.0
                                        ).to(tl.float32)
                                        s = s * route[:, None]
                                    s = tl.where(n_mask[None, :], s, 0.0)
                                    s = s.to(tl.bfloat16).to(tl.float32)
                                    q, sf = _mxfp8_quantize_rows(
                                        s, UB_VEC_ROWS, BN1
                                    )
                                    tl.store(
                                        act_fp8
                                        + rows64[:, None] * I_R
                                        + offs_n[None, :],
                                        q.to(act_fp8.dtype.element_ty),
                                        mask=rmask[:, None] & n_mask[None, :],
                                    )
                                    gcols = (n_base // 32) + offs_gp_g1
                                    tl.store(
                                        act_sf
                                        + rows64[:, None] * i_blocks_r
                                        + gcols[None, :],
                                        sf,
                                        mask=rmask[:, None]
                                        & (gcols[None, :] < i_blocks_r),
                                    )
                        # All source rows for this N tile are quantized.
                        _fused_pipe_barrier_mte3()
                        _fused_gm_atomic_add_one(pipe_flags + gidx * STRIDE)
            else:
                tile_begin = gidx64 * n_tiles_g2
                base_mod = (tile_begin + gidx64) % GRID
                residue = pid.to(tl.int64)
                first_tile = ((residue + GRID - base_mod) % GRID).to(tl.int32)
                if first_tile < n_tiles_g2:
                    _fused_intra_wait("PIPE_S", G2_FULL_LOCAL)
                    for nt in range(first_tile, n_tiles_g2, GRID):
                        _fused_gm_atomic_add_one(
                            pipe_flags + (G2_BASE + gidx) * STRIDE
                        )


@triton.jit
def _fused_routed_cube_schedule(
    recv_x,
    recv_sf,
    w1_data,
    w1_scale,
    w2_data,
    w2_scale,
    gmm2_out,
    act,
    act_sf,
    group_offsets,
    task_table,
    recv_counts,
    source_offsets,
    all_bucket_offsets,
    pipe_flags,
    flags,
    max_cv,
    epoch,
    H,
    I_R,
    pid,
    GRID: tl.constexpr,
    TILE_BN: tl.constexpr,
    TILE_BK_G1: tl.constexpr,
    TILE_BK_G2: tl.constexpr,
    L: tl.constexpr,
    RANK: tl.constexpr,
    P: tl.constexpr,
    STRIDE: tl.constexpr,
    FLAG_DISPATCH: tl.constexpr,
    DISP_CV_BASE: tl.constexpr,
    LOCAL_DISPATCH_SLOT: tl.constexpr,
    META_SLOT: tl.constexpr,
    TABLE_SRC_READY_BASE: tl.constexpr,
    UB_READY_EVENT: tl.constexpr,
    UB_FREE_EVENT: tl.constexpr,
    G2_EVENT: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    MAX_MBLOCKS: tl.constexpr,
    ub_gate0,
    ub_up0,
    ub_gate1,
    ub_up1,
    ts_row,
    TIMING: tl.constexpr,
):
    """AIC unified routed compute schedule (AscendC `RunCubeAndPrologue`).

    The global task order is the routed compute-batch sequence: GMM1 runs one
    M256 group ahead of GMM2, so activation of an earlier group overlaps the
    GMM2 of the group before it.  Ownership follows AscendC
    ``FirstOwnedGroupTile``: GMM1 walks the reversed core residue and GMM2 the
    forward residue, both phase-rotated by the global group index.
    """
    BM1: tl.constexpr = 128
    BN1: tl.constexpr = TILE_BN
    BM2: tl.constexpr = 128
    BN2: tl.constexpr = 256
    SLOTS: tl.constexpr = 2
    GROUP_M: tl.constexpr = 256
    # Routed GMM1 uses one physical N tile per logical task (N128 at the
    # baseline, N256 when blocks are enlarged); routed GMM2 keeps the M256
    # group fixed and splits its logical N256 into 256/TILE_BN physical tiles.
    G1_LOGICAL_N: tl.constexpr = TILE_BN
    G2_LOGICAL_N: tl.constexpr = 256
    G1_NSUB: tl.constexpr = 1
    G2_NSUB: tl.constexpr = G2_LOGICAL_N // BN2
    KG2: tl.constexpr = TILE_BK_G2 // 32

    if TIMING:
        _fused_cube_phase_stamp(ts_row, 21)
    chain4 = tl.full((), 0, tl.int32)
    # Self rows are ready once the local Dispatch owner has drained Pack and
    # published the local dispatch slot.  Remote rows are checked per M256
    # group against per-peer per-CV dispRdy slots inside the group loop,
    # matching AscendC AreGroupInputsReady/GatherInput gate granularity.
    token4_local = _wait_epoch(
        pipe_flags + LOCAL_DISPATCH_SLOT * STRIDE, epoch
    )
    chain4 = dl.consume_token(chain4, token4_local)
    # AcquireRouteSummary + source table epochs: all metadata/table pointers
    # are attached to the acquire chain before any scalar/vector read.
    tok_meta4 = _wait_epoch(pipe_flags + META_SLOT * STRIDE, epoch)
    chain4 = dl.consume_token(chain4, tok_meta4)
    for src_tbl in range(P):
        tok_tbl = _wait_epoch(
            pipe_flags + (TABLE_SRC_READY_BASE + src_tbl) * STRIDE,
            epoch,
        )
        chain4 = dl.consume_token(chain4, tok_tbl)
    recv_counts = dl.consume_token(recv_counts, chain4)
    source_offsets = dl.consume_token(source_offsets, chain4)
    all_bucket_offsets = dl.consume_token(all_bucket_offsets, chain4)
    group_offsets = dl.consume_token(group_offsets, chain4)
    task_table = dl.consume_token(task_table, chain4)
    recv_x_u8 = recv_x.to(tl.pointer_type(tl.uint8))
    E_TOT: tl.constexpr = P * L
    if TIMING:
        _fused_cube_phase_stamp(ts_row, 22)

    task_expert = task_table
    task_row_start = task_table + MAX_MBLOCKS
    task_rows = task_table + 2 * MAX_MBLOCKS
    num_groups = tl.load(group_offsets + L).to(tl.int32)
    n_tiles_g1 = tl.cdiv(I_R, G1_LOGICAL_N).to(tl.int32)
    n_tiles_g2 = tl.cdiv(H, G2_LOGICAL_N).to(tl.int32)
    k_blocks_g1 = H // 32
    i_blocks = I_R // 32
    total_steps = 2 * num_groups
    g1_tiles_done = tl.full((), 0, tl.int32)
    offs_k2 = tl.arange(0, TILE_BK_G2)
    offs_kb2 = tl.arange(0, KG2)

    for step in range(0, total_steps):
        is_g1 = (step < total_steps - 1) & ((step == 0) | ((step & 1) == 1))
        gidx = tl.where(
            is_g1,
            tl.where(step == 0, 0, (step + 1) // 2),
            tl.where(step == total_steps - 1, num_groups - 1, step // 2 - 1),
        ).to(tl.int32)
        gidx64 = gidx.to(tl.int64)
        g = tl.load(task_expert + gidx64).to(tl.int32)
        row_start = tl.load(task_row_start + gidx64)
        rows = tl.load(task_rows + gidx64).to(tl.int32)
        g64 = g.to(tl.int64)

        if is_g1:
            tile_begin = gidx64 * n_tiles_g1
            base_mod = (tile_begin + gidx64) % GRID
            residue = tl.full((), GRID - 1, tl.int64) - pid.to(tl.int64)
            first_tile = ((residue + GRID - base_mod) % GRID).to(tl.int32)
            if first_tile < n_tiles_g1:
                # AreGroupInputsReady: for every remote source segment that
                # intersects this M256 group, wait the highest Dispatch CV
                # covering the segment.  Dispatch publishes CV flags in
                # ascending order, so the highest CV covers all lower ones.
                grp_chain = chain4
                row_end = row_start + rows.to(tl.int64)
                for src_i in range(P):
                    if src_i != RANK:
                        src_start = tl.load(source_offsets + g * P + src_i)
                        src_count = tl.load(recv_counts + src_i * L + g)
                        seg_lo = tl.maximum(row_start, src_start)
                        seg_hi = tl.minimum(row_end, src_start + src_count)
                        if seg_hi > seg_lo:
                            peer_base_cv = tl.load(
                                all_bucket_offsets
                                + src_i * E_TOT + RANK * L
                            )
                            bucket_cv_base = tl.load(
                                all_bucket_offsets
                                + src_i * E_TOT + RANK * L + g
                            )
                            end_rel = (
                                bucket_cv_base - peer_base_cv
                                + (seg_hi - src_start)
                            )
                            need_cv = ((end_rel - 1) // 256).to(tl.int32)
                            tok_disp = _wait_epoch(
                                flags
                                + (
                                    DISP_CV_BASE
                                    + src_i * max_cv
                                    + need_cv
                                )
                                * STRIDE,
                                epoch,
                            )
                            grp_chain = dl.consume_token(grp_chain, tok_disp)
                g_xp_u8 = dl.consume_token(recv_x_u8, grp_chain)
                g_xp = g_xp_u8.to(tl.pointer_type(tl.float8e4nv))
                g_sxp = dl.consume_token(recv_sf, grp_chain)
                two_i_r = 2 * I_R
                w_g = w1_data + g64 * H * two_i_r
                ws_g = w1_scale + g64 * two_i_r * k_blocks_g1
                n_sub_m = tl.cdiv(rows, BM1).to(tl.int32)
                for nt in range(first_tile, n_tiles_g1, GRID):
                    for nsub in range(0, G1_NSUB):
                        n_base = nt * G1_LOGICAL_N + nsub * BN1
                        offs_n = n_base + tl.arange(0, BN1)
                        n_mask = offs_n < I_R
                        for mi in range(0, n_sub_m):
                            offs_m = row_start + mi * BM1 + tl.arange(0, BM1)
                            m_mask = offs_m < (row_start + rows.to(tl.int64))
                            acc_gate, acc_up = _gated_gmm1_accumulate(
                                g_xp, g_sxp, w_g, ws_g,
                                offs_m, m_mask, offs_n, n_mask,
                                I_R, H, BM1, BN1, TILE_BK_G1,
                            )
                            if g1_tiles_done >= SLOTS:
                                ext.sync_block_wait(
                                    "vector", "cube", UB_FREE_EVENT,
                                    ext.PIPE.PIPE_MTE3, ext.PIPE.PIPE_FIX,
                                )
                            slot_g1 = g1_tiles_done % SLOTS
                            if slot_g1 == 0:
                                _fixpipe_f322bf16(
                                    acc_gate, ub_gate0,
                                    dual_dst_mode=ext.FixpipeDualDstMode.ROW_SPLIT,
                                )
                                _fixpipe_f322bf16(
                                    acc_up, ub_up0,
                                    dual_dst_mode=ext.FixpipeDualDstMode.ROW_SPLIT,
                                )
                            else:
                                _fixpipe_f322bf16(
                                    acc_gate, ub_gate1,
                                    dual_dst_mode=ext.FixpipeDualDstMode.ROW_SPLIT,
                                )
                                _fixpipe_f322bf16(
                                    acc_up, ub_up1,
                                    dual_dst_mode=ext.FixpipeDualDstMode.ROW_SPLIT,
                                )
                            ext.sync_block_set(
                                "cube", "vector", UB_READY_EVENT,
                                ext.PIPE.PIPE_FIX, ext.PIPE.PIPE_V,
                            )
                            g1_tiles_done += 1
        else:
            tile_begin = gidx64 * n_tiles_g2
            base_mod = (tile_begin + gidx64) % GRID
            residue = pid.to(tl.int64)
            first_tile = ((residue + GRID - base_mod) % GRID).to(tl.int32)
            if first_tile < n_tiles_g2:
                sh.signal_wait_until(
                    pipe_flags + gidx * STRIDE,
                    sh.ACLSHMEM_CMP_EQ,
                    n_tiles_g1,
                )
                w_g = w2_data + g64 * I_R * H
                ws_g = w2_scale + g64 * H * i_blocks
                n_sub_m = tl.cdiv(rows, BM2).to(tl.int32)
                for nt in range(first_tile, n_tiles_g2, GRID):
                    for nsub in range(0, G2_NSUB):
                        n_base = nt * G2_LOGICAL_N + nsub * BN2
                        offs_n = n_base + tl.arange(0, BN2)
                        n_mask = offs_n < H
                        for mi in range(0, n_sub_m):
                            offs_m = row_start + mi * BM2 + tl.arange(0, BM2)
                            rows64 = offs_m.to(tl.int64)
                            m_mask = offs_m < (row_start + rows.to(tl.int64))
                            acc = tl.zeros((BM2, BN2), dtype=tl.float32)
                            for kk in range(0, I_R // TILE_BK_G2):
                                k_ofs = kk * TILE_BK_G2
                                kb = kk * KG2 + offs_kb2
                                a_tile = tl.load(
                                    act
                                    + rows64[:, None] * I_R
                                    + (k_ofs + offs_k2)[None, :],
                                    mask=m_mask[:, None],
                                    other=0.0,
                                )
                                asf_tile = tl.load(
                                    act_sf
                                    + rows64[:, None] * i_blocks
                                    + kb[None, :],
                                    mask=m_mask[:, None],
                                    other=0,
                                )
                                w_tile = tl.load(
                                    w_g
                                    + (k_ofs + offs_k2)[:, None] * H
                                    + offs_n[None, :],
                                    mask=n_mask[None, :],
                                    other=0.0,
                                )
                                ws_tile = tl.load(
                                    ws_g
                                    + offs_n[:, None] * i_blocks
                                    + kb[None, :],
                                    mask=n_mask[:, None],
                                    other=0,
                                )
                                ext.compile_hint(a_tile, "dot_pad_only_k")
                                acc = tl.dot_scaled(
                                    a_tile, asf_tile, "e4m3",
                                    w_tile, ws_tile, "e4m3", acc=acc,
                                )
                            tl.store(
                                gmm2_out
                                + rows64[:, None] * ROW_STRIDE
                                + offs_n[None, :],
                                acc.to(gmm2_out.dtype.element_ty),
                                mask=m_mask[:, None] & n_mask[None, :],
                            )
                    ext.sync_block_set(
                        "cube", "vector", G2_EVENT,
                        ext.PIPE.PIPE_FIX, ext.PIPE.PIPE_MTE2,
                    )

    # Drain the last <=2 routed GMM1 UB credits at the end of the unified
    # compute stream instead of waiting at the boundary between GMM phases.
    for i in tl.static_range(0, SLOTS):
        if g1_tiles_done > i:
            ext.sync_block_wait(
                "vector", "cube", UB_FREE_EVENT,
                ext.PIPE.PIPE_MTE3, ext.PIPE.PIPE_FIX,
            )


@triton.jit
def _fused_routed_vector_schedule(
    act_fp8,
    act_sf,
    recv_w,
    group_offsets,
    task_table,
    pipe_flags,
    flags,
    limit,
    I_R,
    H,
    epoch,
    pid,
    GRID: tl.constexpr,
    TILE_BN: tl.constexpr,
    L: tl.constexpr,
    TOPK_WEIGHTS_TYPE: tl.constexpr,
    RANK: tl.constexpr,
    P: tl.constexpr,
    STRIDE: tl.constexpr,
    FLAG_DISPATCH: tl.constexpr,
    LOCAL_DISPATCH_SLOT: tl.constexpr,
    META_SLOT: tl.constexpr,
    ROUTED_RELAY_BASE: tl.constexpr,
    RELAY_SLOTS: tl.constexpr,
    UB_READY_EVENT: tl.constexpr,
    UB_FREE_EVENT: tl.constexpr,
    G2_EVENT: tl.constexpr,
    G2_BASE: tl.constexpr,
    MAX_MBLOCKS: tl.constexpr,
    ub_gate0,
    ub_up0,
    ub_gate1,
    ub_up1,
):
    """Paired AIV cooperative routed loop: GMM1 activation + GMM2 relay.

    Both sub-blocks consume the GMM1 FIX UB mailbox together (ROW_SPLIT).
    AIV0 additionally consumes the paired Cube GMM2 completion events in the
    same interleaved task order and publishes the per-M256-group counters.
    """
    BM1: tl.constexpr = 128
    BN1: tl.constexpr = TILE_BN
    SLOTS: tl.constexpr = 2
    UB_HALF_M: tl.constexpr = BM1 // 2
    UB_VEC_ROWS: tl.constexpr = 32
    NG1: tl.constexpr = BN1 // 32
    G1_LOGICAL_N: tl.constexpr = TILE_BN
    G2_LOGICAL_N: tl.constexpr = 256
    G1_NSUB: tl.constexpr = 1

    chain5 = tl.full((), 0, tl.int32)
    token5_meta = _wait_epoch(
        pipe_flags + META_SLOT * STRIDE, epoch
    )
    chain5 = dl.consume_token(chain5, token5_meta)
    group_offsets = dl.consume_token(group_offsets, chain5)
    task_table = dl.consume_token(task_table, chain5)
    task_expert = task_table
    task_row_start = task_table + MAX_MBLOCKS
    task_rows = task_table + 2 * MAX_MBLOCKS
    num_groups = tl.load(group_offsets + L).to(tl.int32)
    n_tiles_g1 = tl.cdiv(I_R, G1_LOGICAL_N).to(tl.int32)
    n_tiles_g2 = tl.cdiv(H, G2_LOGICAL_N).to(tl.int32)
    i_blocks_r = I_R // 32
    total_steps = 2 * num_groups
    sub = ext.sub_vec_id()
    offs_gp_g1 = tl.arange(0, NG1)

    if TOPK_WEIGHTS_TYPE == 1:
        token5_local = _wait_epoch(
            pipe_flags + LOCAL_DISPATCH_SLOT * STRIDE, epoch
        )
        chain5 = dl.consume_token(chain5, token5_local)
        for peer in range(P):
            if peer != RANK:
                token5 = _wait_epoch(
                    flags + (FLAG_DISPATCH + peer) * STRIDE, epoch
                )
                chain5 = dl.consume_token(chain5, token5)
        rw5 = dl.consume_token(recv_w, chain5)
    else:
        rw5 = recv_w

    relay_seq = tl.full((), 0, tl.int32)
    tiles_done_g1 = tl.full((), 0, tl.int32)
    done_ptr_g1 = pipe_flags + (ROUTED_RELAY_BASE + pid) * STRIDE
    ack_ptr_g1 = pipe_flags + (ROUTED_RELAY_BASE + RELAY_SLOTS // 2 + pid) * STRIDE

    for step in range(0, total_steps):
        is_g1 = (step < total_steps - 1) & ((step == 0) | ((step & 1) == 1))
        gidx = tl.where(
            is_g1,
            tl.where(step == 0, 0, (step + 1) // 2),
            tl.where(step == total_steps - 1, num_groups - 1, step // 2 - 1),
        ).to(tl.int32)
        gidx64 = gidx.to(tl.int64)
        if is_g1:
            row_start = tl.load(task_row_start + gidx64)
            rows = tl.load(task_rows + gidx64).to(tl.int32)
            tile_begin = gidx64 * n_tiles_g1
            base_mod = (tile_begin + gidx64) % GRID
            residue = tl.full((), GRID - 1, tl.int64) - pid.to(tl.int64)
            first_tile = ((residue + GRID - base_mod) % GRID).to(tl.int32)
            n_sub_m = tl.cdiv(rows, BM1).to(tl.int32)
            for nt in range(first_tile, n_tiles_g1, GRID):
                for nsub in range(0, G1_NSUB):
                    n_base = nt * G1_LOGICAL_N + nsub * BN1
                    offs_n = n_base + tl.arange(0, BN1)
                    n_mask = offs_n < I_R
                    for mi in range(0, n_sub_m):
                        ext.sync_block_wait(
                            "cube", "vector", UB_READY_EVENT,
                            ext.PIPE.PIPE_FIX, ext.PIPE.PIPE_V,
                        )
                        relay_seq += 1
                        slot_g1 = tiles_done_g1 % SLOTS
                        row_base = row_start + mi * BM1
                        for row_chunk in tl.static_range(
                            0, UB_HALF_M, UB_VEC_ROWS
                        ):
                            if slot_g1 == 0:
                                act = bl.to_tensor(
                                    ub_gate0.subview(
                                        [row_chunk, 0],
                                        [UB_VEC_ROWS, BN1],
                                        [1, 1],
                                    ),
                                    writable=False,
                                )
                                lin = bl.to_tensor(
                                    ub_up0.subview(
                                        [row_chunk, 0],
                                        [UB_VEC_ROWS, BN1],
                                        [1, 1],
                                    ),
                                    writable=False,
                                )
                            else:
                                act = bl.to_tensor(
                                    ub_gate1.subview(
                                        [row_chunk, 0],
                                        [UB_VEC_ROWS, BN1],
                                        [1, 1],
                                    ),
                                    writable=False,
                                )
                                lin = bl.to_tensor(
                                    ub_up1.subview(
                                        [row_chunk, 0],
                                        [UB_VEC_ROWS, BN1],
                                        [1, 1],
                                    ),
                                    writable=False,
                                )
                            gate = act.to(tl.float32)
                            up = lin.to(tl.float32)
                            s = _clamped_swiglu(gate, up, limit)
                            rows_idx = (
                                row_base + sub * UB_HALF_M + row_chunk
                                + tl.arange(0, UB_VEC_ROWS)
                            )
                            rmask = rows_idx < (row_start + rows.to(tl.int64))
                            rows64 = rows_idx.to(tl.int64)
                            if TOPK_WEIGHTS_TYPE == 1:
                                route = tl.load(
                                    rw5 + rows64, mask=rmask, other=0.0
                                ).to(tl.float32)
                                s = s * route[:, None]
                            s = tl.where(n_mask[None, :], s, 0.0)
                            s = s.to(tl.bfloat16).to(tl.float32)
                            q, sf = _mxfp8_quantize_rows(s, UB_VEC_ROWS, BN1)
                            tl.store(
                                act_fp8 + rows64[:, None] * I_R + offs_n[None, :],
                                q.to(act_fp8.dtype.element_ty),
                                mask=rmask[:, None] & n_mask[None, :],
                            )
                            gcols = (n_base // 32) + offs_gp_g1
                            tl.store(
                                act_sf
                                + rows64[:, None] * i_blocks_r + gcols[None, :],
                                sf,
                                mask=rmask[:, None] & (gcols[None, :] < i_blocks_r),
                            )
                        if sub == 0:
                            sh.quiet_lowlevel(transport=sh.ACLSHMEM_TRANSPORT_MTE)
                            tok = _wait_epoch(done_ptr_g1, relay_seq)
                            pf = dl.consume_token(pipe_flags, tok)
                            if mi == n_sub_m - 1:
                                sh.signal_op(
                                    pf + gidx * STRIDE,
                                    1,
                                    sh.ACLSHMEM_SIGNAL_ADD,
                                    RANK,
                                )
                            sh.signal_op(
                                ack_ptr_g1,
                                relay_seq,
                                sh.ACLSHMEM_SIGNAL_SET,
                                RANK,
                            )
                        else:
                            sh.quiet_lowlevel(transport=sh.ACLSHMEM_TRANSPORT_MTE)
                            sh.signal_op(
                                done_ptr_g1,
                                relay_seq,
                                sh.ACLSHMEM_SIGNAL_SET,
                                RANK,
                            )
                            tok_ack = _wait_epoch(ack_ptr_g1, relay_seq)
                            done_ptr_g1 = dl.consume_token(done_ptr_g1, tok_ack)
                        ext.sync_block_set(
                            "vector", "cube", UB_FREE_EVENT,
                            ext.PIPE.PIPE_MTE3, ext.PIPE.PIPE_FIX,
                        )
                        tiles_done_g1 += 1
        else:
            if sub == 0:
                tile_begin = gidx64 * n_tiles_g2
                base_mod = (tile_begin + gidx64) % GRID
                residue = pid.to(tl.int64)
                first_tile = ((residue + GRID - base_mod) % GRID).to(tl.int32)
                for nt in range(first_tile, n_tiles_g2, GRID):
                    ext.sync_block_wait(
                        "cube", "vector", G2_EVENT,
                        ext.PIPE.PIPE_FIX, ext.PIPE.PIPE_MTE2,
                    )
                    sh.quiet_lowlevel(transport=sh.ACLSHMEM_TRANSPORT_MTE)
                    sh.signal_op(
                        pipe_flags + (G2_BASE + gidx) * STRIDE,
                        1,
                        sh.ACLSHMEM_SIGNAL_ADD,
                        RANK,
                    )


# ---------------------------------------------------------------------------
# P7/P8: GMM2 Cube + AIV0 completion relay + SharedGmm2 + CombineSend
# ---------------------------------------------------------------------------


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
    pipe_flags,
    GRID: tl.constexpr,
    TILE_BN: tl.constexpr,
    TILE_BK: tl.constexpr,
    SHARED_BASE: tl.constexpr,
    SIGNAL_STRIDE_C: tl.constexpr,
    SHARED_G2_EVENT: tl.constexpr,
):
    """Shared GMM2 with AscendC M256-group / N256 logical tasks.

    Each logical tile waits ``sharedActivationDone[group]`` (per-M128-slice
    count) and emits one completion event after its up-to-four physical
    M128xN128 subtiles are stored.
    """
    GROUP_M: tl.constexpr = 256
    BM: tl.constexpr = 128
    BN: tl.constexpr = TILE_BN
    BK: tl.constexpr = TILE_BK
    KG: tl.constexpr = TILE_BK // 32
    pad_blocks = ((I_S + 63) // 64) * 2
    pad_k = pad_blocks * 32
    k_iters = pad_blocks // KG
    n_groups = tl.cdiv(B, GROUP_M).to(tl.int32)
    n_g1_tiles = tl.cdiv(I_S, 256).to(tl.int32)
    n_g2_tiles = tl.cdiv(H, 256).to(tl.int32)
    offs_k = tl.arange(0, BK)
    offs_kb = tl.arange(0, KG)
    offs_n_base = tl.arange(0, BN)
    row_offs = tl.arange(0, BM)
    for s in range(S):
        s64 = s.to(tl.int64)
        w_s = weight + s64 * pad_k * H
        ws_s = weight_scale + s64 * H * pad_blocks
        for group in range(0, n_groups):
            rows_grp = tl.minimum(B - group * GROUP_M, GROUP_M)
            slice_count = tl.cdiv(rows_grp, BM).to(tl.int32)
            base_tile = group * n_g2_tiles
            first_tile = (
                (pid.to(tl.int32) + GRID - (base_tile % GRID)) % GRID
            ).to(tl.int32)
            if first_tile < n_g2_tiles:
                expected_act = (n_g1_tiles * slice_count).to(tl.int32)
                sh.signal_wait_until(
                    pipe_flags
                    + (SHARED_BASE + s * n_groups + group) * SIGNAL_STRIDE_C,
                    sh.ACLSHMEM_CMP_EQ,
                    expected_act,
                )
                for tile in range(first_tile, n_g2_tiles, GRID):
                    n_base = tile * 256
                    nsub_count = tl.minimum(
                        tl.cdiv(H - n_base, 128), 2
                    ).to(tl.int32)
                    for sl in range(0, slice_count):
                        row_start = group * GROUP_M + sl * BM
                        offs_m = row_start + row_offs
                        m_mask = offs_m < B
                        for ns in range(0, nsub_count):
                            offs_n = n_base + ns * 128 + offs_n_base
                            n_mask = offs_n < H
                            acc = tl.zeros((BM, BN), dtype=tl.float32)
                            for kk in range(0, k_iters):
                                k_ofs = kk * BK
                                kb = kk * KG + offs_kb
                                rows64 = s64 * B + offs_m.to(tl.int64)
                                a_tile = tl.load(
                                    act + rows64[:, None] * pad_k
                                    + (k_ofs + offs_k)[None, :],
                                    mask=m_mask[:, None],
                                    other=0.0,
                                )
                                asf_tile = tl.load(
                                    act_sf + rows64[:, None] * pad_blocks
                                    + kb[None, :],
                                    mask=m_mask[:, None],
                                    other=0,
                                )
                                w_tile = tl.load(
                                    w_s + (k_ofs + offs_k)[:, None] * H
                                    + offs_n[None, :],
                                    mask=n_mask[None, :],
                                    other=0.0,
                                )
                                ws_tile = tl.load(
                                    ws_s + offs_n[:, None] * pad_blocks
                                    + kb[None, :],
                                    mask=n_mask[:, None],
                                    other=0,
                                )
                                ext.compile_hint(a_tile, "dot_pad_only_k")
                                acc = tl.dot_scaled(
                                    a_tile, asf_tile, "e4m3",
                                    w_tile, ws_tile, "e4m3", acc=acc,
                                )
                            out_rows = s64 * B + offs_m[:, None].to(tl.int64)
                            tl.store(
                                shared_out + out_rows * H + offs_n[None, :],
                                acc.to(shared_out.dtype.element_ty),
                                mask=m_mask[:, None] & n_mask[None, :],
                            )
                    ext.sync_block_set(
                        "cube", "vector", SHARED_G2_EVENT,
                        ext.PIPE.PIPE_FIX, ext.PIPE.PIPE_MTE2,
                    )


@triton.jit
def _fused_shared_gmm2_serialize(
    pipe_flags,
    B,
    H,
    S,
    pid,
    GRID: tl.constexpr,
    TILE_BN: tl.constexpr,
    SHARED_G2_EVENT: tl.constexpr,
    SHARED_OUT_BASE: tl.constexpr,
    SIGNAL_STRIDE_C: tl.constexpr,
    RANK: tl.constexpr,
):
    """AIV0: publish per-M256-group shared GMM2 completion counts."""
    GROUP_M: tl.constexpr = 256
    n_groups = tl.cdiv(B, GROUP_M).to(tl.int32)
    n_g2_tiles = tl.cdiv(H, 256).to(tl.int32)
    for s in range(S):
        for group in range(0, n_groups):
            base_tile = group * n_g2_tiles
            first_tile = (
                (pid.to(tl.int32) + GRID - (base_tile % GRID)) % GRID
            ).to(tl.int32)
            for tile in range(first_tile, n_g2_tiles, GRID):
                ext.sync_block_wait(
                    "cube", "vector", SHARED_G2_EVENT,
                    ext.PIPE.PIPE_FIX, ext.PIPE.PIPE_MTE2,
                )
                sh.quiet_lowlevel(transport=sh.ACLSHMEM_TRANSPORT_MTE)
                sh.signal_op(
                    pipe_flags
                    + (SHARED_OUT_BASE + s * n_groups + group)
                    * SIGNAL_STRIDE_C,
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
    B,
    pid,
    GRID: tl.constexpr,
    RANK: tl.constexpr,
    P: tl.constexpr,
    L: tl.constexpr,
    K: tl.constexpr,
    TILE_BN: tl.constexpr,
    G2_BASE: tl.constexpr,
    FLAG_BASE: tl.constexpr,
    P0_BASE: tl.constexpr,
    P1_BASE: tl.constexpr,
    META_SLOT: tl.constexpr,
    SIGNAL_STRIDE_C: tl.constexpr,
    TABLE_SRC_READY_BASE: tl.constexpr,
    SELF_COMBINE_SLOT: tl.constexpr,
    MAX_ELEMS: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
):
    """AIV1: stream completed GMM2 M256 groups back to each source rank.

    Rows are sent in ascending returned-layout order.  As each communication
    CV chunk (``COMM_CV_ROWS``) completes, the sender publishes a per-peer
    per-CV ready slot so Finalize can consume tokens as soon as their own
    routed rows (and shared group) are ready, matching AscendC Reduce's
    per-token dependencies instead of waiting for every peer globally.
    """
    GROUP_M: tl.constexpr = 256
    CV_ROWS: tl.constexpr = 256
    ROW_CHUNK: tl.constexpr = 16
    PUT_ROWS: tl.constexpr = 128
    BH: tl.constexpr = 256
    E: tl.constexpr = P * L
    n_tiles_h = tl.cdiv(H, GROUP_M)
    max_cv = tl.cdiv(B * K, CV_ROWS).to(tl.int32)
    # [5P+1, +P*max_cv) is Dispatch CV ready; Combine CV slots follow it.
    CV_FLAG_BASE = FLAG_BASE + 3 * P + 1 + P * max_cv
    for src in range(pid, P, GRID):
        src_chain = tl.full((), 0, tl.int32)
        tok_src_meta = _wait_epoch(
            pipe_flags + META_SLOT * SIGNAL_STRIDE_C, epoch
        )
        src_chain = dl.consume_token(src_chain, tok_src_meta)
        if src != RANK:
            # P0/P8 start handshake: the source rank has reset its flags and
            # can accept this epoch's Returned rows / Combine CV signals.
            tok_p0 = _wait_epoch(
                flags + (P0_BASE + src) * SIGNAL_STRIDE_C, epoch
            )
            src_chain = dl.consume_token(src_chain, tok_p0)
        tok_src = _wait_epoch(
            pipe_flags
            + (TABLE_SRC_READY_BASE + src) * SIGNAL_STRIDE_C,
            epoch,
        )
        src_chain = dl.consume_token(src_chain, tok_src)
        recv_counts = dl.consume_token(recv_counts, src_chain)
        source_offsets = dl.consume_token(source_offsets, src_chain)
        expert_offsets = dl.consume_token(expert_offsets, src_chain)
        mblock_offsets = dl.consume_token(mblock_offsets, src_chain)
        abo = dl.consume_token(all_bucket_offsets, src_chain)
        peer_base = tl.load(abo + src * E + RANK * L).to(tl.int64)
        if RANK + 1 < P:
            peer_end = tl.load(abo + src * E + (RANK + 1) * L).to(tl.int64)
        else:
            peer_end = (B * K).to(tl.int64)
        peer_rows = peer_end - peer_base
        cv_count = tl.cdiv(peer_rows, CV_ROWS).to(tl.int32)
        published_cv = tl.full((), 0, tl.int32)
        if src != RANK:
            for le in range(L):
                count = tl.load(recv_counts + src * L + le).to(tl.int64)
                if count > 0:
                    src_row = tl.load(source_offsets + le * P + src).to(tl.int64)
                    dst_row = tl.load(
                        abo + src * E + RANK * L + le
                    ).to(tl.int64)
                    exp_start = tl.load(expert_offsets + le).to(tl.int64)
                    grp_base = tl.load(mblock_offsets + le).to(tl.int32)
                    first_grp = ((src_row - exp_start) // GROUP_M).to(tl.int32)
                    last_grp = (
                        (src_row + count - 1 - exp_start) // GROUP_M
                    ).to(tl.int32)
                    for grp in range(first_grp, last_grp + 1):
                        grp_idx = grp_base + grp
                        tok = _wait_counter_eq(
                            pipe_flags
                            + (G2_BASE + grp_idx) * SIGNAL_STRIDE_C,
                            n_tiles_h,
                        )
                        chain = dl.consume_token(
                            tl.full((), 0, tl.int32), tok
                        )
                        g2_src = dl.consume_token(gmm2_out, chain)
                        seg_lo = tl.maximum(
                            src_row, exp_start + grp.to(tl.int64) * GROUP_M
                        )
                        seg_hi = tl.minimum(
                            src_row + count,
                            exp_start + (grp.to(tl.int64) + 1) * GROUP_M,
                        )
                        if seg_hi > seg_lo:
                            nrows = seg_hi - seg_lo
                            dst_seg = dst_row + (seg_lo - src_row)
                            if ROW_STRIDE == H:
                                # AscendC TryRemote batches each URMA PUT at
                                # most 128 BF16 rows.
                                nrows32 = nrows.to(tl.int32)
                                for r0 in range(0, nrows32, PUT_ROWS):
                                    chunk = tl.minimum(
                                        nrows - r0.to(tl.int64),
                                        PUT_ROWS,
                                    )
                                    total = chunk * H
                                    src_base = seg_lo + r0.to(tl.int64)
                                    dst_base = dst_seg + r0.to(tl.int64)
                                    for off in range(0, total, MAX_ELEMS):
                                        n = tl.minimum(total - off, MAX_ELEMS)
                                        sh.putmem_nbi_lowlevel(
                                            returned
                                            + dst_base * H + off,
                                            g2_src
                                            + src_base * ROW_STRIDE + off,
                                            (n * 2).to(tl.int32),
                                            src,
                                            transport=sh.ACLSHMEM_TRANSPORT_UDMA,
                                        )
                            else:
                                for rr in range(0, nrows.to(tl.int32)):
                                    src_row_abs = seg_lo + rr
                                    dst_row_abs = dst_seg + rr
                                    for col0 in range(0, H, MAX_ELEMS):
                                        ncols = tl.minimum(
                                            H - col0, MAX_ELEMS
                                        )
                                        sh.putmem_nbi_lowlevel(
                                            returned
                                            + dst_row_abs * H + col0,
                                            g2_src
                                            + src_row_abs * ROW_STRIDE + col0,
                                            (ncols * 2).to(tl.int32),
                                            src,
                                            transport=sh.ACLSHMEM_TRANSPORT_UDMA,
                                        )
                            sent_rel = dst_seg + nrows - peer_base
                            completed_cv = (sent_rel // CV_ROWS).to(tl.int32)
                            if completed_cv > published_cv:
                                sh.quiet_lowlevel(
                                    src,
                                    transport=sh.ACLSHMEM_TRANSPORT_UDMA,
                                )
                                for cv in range(published_cv, completed_cv):
                                    dl.notify(
                                        flags
                                        + (
                                            CV_FLAG_BASE
                                            + RANK * max_cv
                                            + cv
                                        )
                                        * SIGNAL_STRIDE_C,
                                        src,
                                        signal=epoch,
                                        sig_op="set",
                                    )
                                published_cv = completed_cv
            if published_cv < cv_count:
                sh.quiet_lowlevel(src, transport=sh.ACLSHMEM_TRANSPORT_UDMA)
                for cv in range(published_cv, cv_count):
                    dl.notify(
                        flags
                        + (CV_FLAG_BASE + RANK * max_cv + cv)
                        * SIGNAL_STRIDE_C,
                        src,
                        signal=epoch,
                        sig_op="set",
                    )
            sh.quiet_lowlevel(src, transport=sh.ACLSHMEM_TRANSPORT_UDMA)
            dl.notify(
                flags + (FLAG_BASE + RANK) * SIGNAL_STRIDE_C,
                src,
                signal=epoch,
                sig_op="set",
            )
            # Phase1 finished: all Combine CVs for this source are committed
            # and the local QP is quiet.  The source rank observes p1 at P10.
            dl.notify(
                flags + (P1_BASE + RANK) * SIGNAL_STRIDE_C,
                src,
                signal=epoch,
                sig_op="set",
            )
        else:
            for le in range(L):
                count = tl.load(recv_counts + RANK * L + le).to(tl.int64)
                if count > 0:
                    src_row = tl.load(
                        source_offsets + le * P + RANK
                    ).to(tl.int64)
                    dst_row = tl.load(
                        abo + RANK * E + RANK * L + le
                    ).to(tl.int64)
                    exp_start = tl.load(expert_offsets + le).to(tl.int64)
                    grp_base = tl.load(mblock_offsets + le).to(tl.int32)
                    first_grp = ((src_row - exp_start) // GROUP_M).to(tl.int32)
                    last_grp = (
                        (src_row + count - 1 - exp_start) // GROUP_M
                    ).to(tl.int32)
                    for grp in range(first_grp, last_grp + 1):
                        grp_idx = grp_base + grp
                        tok = _wait_counter_eq(
                            pipe_flags
                            + (G2_BASE + grp_idx) * SIGNAL_STRIDE_C,
                            n_tiles_h,
                        )
                        chain = dl.consume_token(
                            tl.full((), 0, tl.int32), tok
                        )
                        g2_src = dl.consume_token(gmm2_out, chain)
                        seg_lo = tl.maximum(
                            src_row, exp_start + grp.to(tl.int64) * GROUP_M
                        )
                        seg_hi = tl.minimum(
                            src_row + count,
                            exp_start + (grp.to(tl.int64) + 1) * GROUP_M,
                        )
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
                                        g2_src
                                        + src_rows[:, None] * ROW_STRIDE
                                        + cols[None, :],
                                        mask=mask,
                                        other=0.0,
                                    )
                                    tl.store(
                                        returned
                                        + dst_rows[:, None] * H
                                        + cols[None, :],
                                        values,
                                        mask=mask,
                                    )
                            sent_rel = (
                                dst_seg + (seg_hi - seg_lo) - peer_base
                            )
                            completed_cv = (sent_rel // CV_ROWS).to(tl.int32)
                            if completed_cv > published_cv:
                                sh.quiet_lowlevel(
                                    transport=sh.ACLSHMEM_TRANSPORT_MTE
                                )
                                for cv in range(published_cv, completed_cv):
                                    sh.signal_op(
                                        flags
                                        + (
                                            CV_FLAG_BASE
                                            + RANK * max_cv
                                            + cv
                                        )
                                        * SIGNAL_STRIDE_C,
                                        epoch,
                                        sh.ACLSHMEM_SIGNAL_SET,
                                        RANK,
                                    )
                                published_cv = completed_cv
            if published_cv < cv_count:
                sh.quiet_lowlevel(transport=sh.ACLSHMEM_TRANSPORT_MTE)
                for cv in range(published_cv, cv_count):
                    sh.signal_op(
                        flags
                        + (CV_FLAG_BASE + RANK * max_cv + cv)
                        * SIGNAL_STRIDE_C,
                        epoch,
                        sh.ACLSHMEM_SIGNAL_SET,
                        RANK,
                    )
            sh.quiet_lowlevel(transport=sh.ACLSHMEM_TRANSPORT_MTE)
            sh.signal_op(
                pipe_flags + SELF_COMBINE_SLOT * SIGNAL_STRIDE_C,
                epoch,
                sh.ACLSHMEM_SIGNAL_SET,
                RANK,
            )
            # Self-completion equivalent of phase1 finished (no network).
            sh.signal_op(
                flags + (P1_BASE + RANK) * SIGNAL_STRIDE_C,
                epoch,
                sh.ACLSHMEM_SIGNAL_SET,
                RANK,
            )


# ---------------------------------------------------------------------------
# P9: Finalize / Reduce (routed + fused shared add)
# ---------------------------------------------------------------------------


@triton.jit
def _fused_finalize(
    returned,
    scatter_map,
    topk_idx,
    bucket_offsets,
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
    META_SLOT: tl.constexpr,
    SHARED_OUT_BASE: tl.constexpr,
    TILE_BN: tl.constexpr,
    SCATTER_READY_BASE: tl.constexpr,
    ts_row,
    TIMING: tl.constexpr,
):
    """P9 Reduce aligned with AscendC ReduceGeneric<FuseShared>.

    Each token waits only the per-peer per-CV Combine ready slots covering its
    own K routed rows (Combine publishes CV flags monotonically, so waiting
    the highest CV observed for a peer also covers all lower CVs), then waits
    the SharedGmm2 completion counter of its M256 group.  There is no global
    per-peer combine barrier: tokens whose routed+shared inputs are already
    ready proceed independently, matching AscendC's per-token dependency scan.
    """
    if TIMING:
        _fused_phase_stamp(ts_row, 27)
    # Acquire the route summary and scatter tables before reading
    # scatter_map/bucket_offsets.  The scatter bucket flags are signaled after
    # their MTE-clean writes; the metadata epoch covers leader-written tables.
    meta_tok = _wait_epoch(
        pipe_flags + META_SLOT * SIGNAL_STRIDE_C, epoch
    )
    meta_chain = dl.consume_token(tl.full((), 0, tl.int32), meta_tok)
    scat_tok = dl.wait(
        pipe_flags + SCATTER_READY_BASE * SIGNAL_STRIDE_C,
        P * L,
        "sys",
        "acquire",
        waitValue=epoch,
    )
    chain = dl.consume_token(meta_chain, scat_tok)
    scat_ptr = dl.consume_token(scatter_map, chain)
    bkt_ptr = dl.consume_token(bucket_offsets, chain)
    if TIMING:
        _fused_phase_stamp(ts_row, 28)

    if (pid == 0) & (ADD_STATS != 0):
        for i in range(L):
            current = tl.load(stats + i)
            delta = tl.load(counts + i).to(tl.int32)
            tl.store(stats + i, current + delta)

    BH: tl.constexpr = 1024
    CV_ROWS: tl.constexpr = 256
    h_tiles = tl.cdiv(H, BH)
    n_groups_s = tl.cdiv(B, 256)
    n_tiles_h = tl.cdiv(H, 256)
    max_cv = tl.cdiv(B * K, CV_ROWS).to(tl.int32)
    # [5P+1, +P*max_cv) is Dispatch CV ready; Combine CV slots follow it.
    CV_FLAG_BASE = FLAG_BASE + 3 * P + 1 + P * max_cv
    h_offs = tl.arange(0, BH)
    for b in range(pid, B, GRID):
        b64 = b.to(tl.int64)
        tok_chain = chain
        # Per-peer highest CV needed by this token's K routes.  CV flags are
        # published in ascending CV order after UDMA/MTE quiet, so waiting for
        # the maximum CV of each peer covers every lower CV of that peer.
        for o in tl.static_range(0, P):
            need = tl.full((), 0, tl.int32)
            for k in range(0, K):
                slot = b64 * K + k
                expert = tl.load(topk_idx + slot).to(tl.int64)
                owner = (expert // L).to(tl.int32)
                row = tl.load(scat_ptr + slot).to(tl.int64)
                peer_base = tl.load(bkt_ptr + owner * L).to(tl.int64)
                cv = ((row - peer_base) // CV_ROWS).to(tl.int32)
                need = tl.where(owner == o, tl.maximum(need, cv + 1), need)
            if need > 0:
                tok_cv = _wait_epoch(
                    flags
                    + (
                        CV_FLAG_BASE
                        + o * max_cv
                        + (need - 1)
                    )
                    * SIGNAL_STRIDE_C,
                    epoch,
                )
                tok_chain = dl.consume_token(tok_chain, tok_cv)
        sh_chain = tok_chain
        for s in range(0, S):
            tok_sh = _wait_counter_eq(
                pipe_flags
                + (SHARED_OUT_BASE + s * n_groups_s + (b // 256))
                * SIGNAL_STRIDE_C,
                n_tiles_h,
            )
            sh_chain = dl.consume_token(sh_chain, tok_sh)
        ret = dl.consume_token(returned, tok_chain)
        sh_out = dl.consume_token(shared_out, sh_chain)
        for ht in range(0, h_tiles):
            cols = ht * BH + h_offs
            h_mask = cols < H
            acc = tl.zeros((BH,), dtype=tl.float32)
            for k in range(0, K):
                row = tl.load(scat_ptr + b64 * K + k).to(tl.int64)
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


# ---------------------------------------------------------------------------
# P10: terminal cleanup
# ---------------------------------------------------------------------------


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
def _fused_drain_shared_ub_free(
    B,
    I_S,
    S,
    pid,
    GRID: tl.constexpr,
    TILE_BN: tl.constexpr,
    SHARED_UB_FREE_EVENT: tl.constexpr,
):
    """Consume the last shared GMM1 free credit at terminal join.

    There is a single shared FIX UB slot, so a block has at most one pending
    shared UB_free credit after the last physical tile.
    """
    GROUP_M: tl.constexpr = 256
    n_groups = tl.cdiv(B, GROUP_M).to(tl.int32)
    n_g1_tiles = tl.cdiv(I_S, 256).to(tl.int32)
    residue = tl.full((), GRID - 1, tl.int32) - pid.to(tl.int32)
    has_work = tl.full((), 0, tl.int32)
    for s in range(S):
        for group in range(0, n_groups):
            base_tile = group * n_g1_tiles
            first_tile = ((residue + GRID - (base_tile % GRID)) % GRID).to(tl.int32)
            if first_tile < n_g1_tiles:
                has_work = 1
    if has_work != 0:
        ext.sync_block_wait(
            "vector", "cube", SHARED_UB_FREE_EVENT,
            ext.PIPE.PIPE_MTE3, ext.PIPE.PIPE_FIX,
        )


# ---------------------------------------------------------------------------
# Kernel entry: phase orchestration
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=[
    "B", "H", "I_R", "I_S", "S", "host_epoch", "limit", "routed_scale",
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
    shared_gate_up,  # legacy workspace kept in the ABI; direct-UB path unused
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
    scratch,  # legacy workspace kept in the ABI; scalar scatter needs none
    hist_partial,
    # optional SYS_CNT phase timestamp table [3 * GRID, TS_SLOTS]
    ts_ptr,
    # runtime scalars
    B,
    H,
    I_R,
    I_S,
    S,
    host_epoch,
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
    PARALLEL_SCATTER: tl.constexpr,  # legacy flag; scatter is always bucket-parallel
    MAX_MBLOCKS: tl.constexpr,
    MAX_SHARED_MBLOCKS: tl.constexpr,
    ROUTED_STRIDE: tl.constexpr,
    PARALLEL_HISTOGRAM: tl.constexpr,
    PACK_H_TILES: tl.constexpr,
    RELAY_SLOTS: tl.constexpr,
    TS_SLOTS: tl.constexpr,
    TIMING: tl.constexpr,
    ROUTED_W4_PACKED: tl.constexpr,
):
    pid = tl.program_id(0)
    ts_cube_row = ts_ptr + (pid * 3) * TS_SLOTS
    STRIDE: tl.constexpr = 16
    GRID_V: tl.constexpr = GRID * 2
    E_TOTAL: tl.constexpr = P * L
    G2_BASE: tl.constexpr = MAX_MBLOCKS
    SHARED_BASE: tl.constexpr = 2 * MAX_MBLOCKS
    SHARED_OUT_BASE: tl.constexpr = SHARED_BASE + MAX_SHARED_MBLOCKS
    META_SLOT: tl.constexpr = SHARED_OUT_BASE + MAX_SHARED_MBLOCKS
    LOCAL_DISPATCH_SLOT: tl.constexpr = META_SLOT + 1
    SELF_COMBINE_SLOT: tl.constexpr = LOCAL_DISPATCH_SLOT + 1
    PACK_READY_BASE: tl.constexpr = SELF_COMBINE_SLOT + 1
    PACK_READY_SLOTS: tl.constexpr = E_TOTAL * PACK_H_TILES
    SCATTER_READY_BASE: tl.constexpr = PACK_READY_BASE + PACK_READY_SLOTS
    TABLE_SRC_READY_BASE: tl.constexpr = SCATTER_READY_BASE + E_TOTAL
    TABLE_DST_READY_BASE: tl.constexpr = TABLE_SRC_READY_BASE + P
    ROUTED_RELAY_BASE: tl.constexpr = TABLE_DST_READY_BASE + P
    SHARED_RELAY_BASE: tl.constexpr = ROUTED_RELAY_BASE + RELAY_SLOTS
    PIPE_SLOT_COUNT: tl.constexpr = SHARED_RELAY_BASE + RELAY_SLOTS
    # Symmetric flags layout (matches TritonSymmBuffer/config):
    #   stage flags [0, 3P), p0 [3P, 4P), p1 [4P, 5P), epoch [5P],
    #   Dispatch CV ready [5P+1, +P*max_cv), Combine CV ready follows it.
    P0_BASE: tl.constexpr = FLAG_COMBINE + P
    P1_BASE: tl.constexpr = P0_BASE + P
    EPOCH_SLOT: tl.constexpr = P1_BASE + P
    DISP_CV_BASE: tl.constexpr = EPOCH_SLOT + 1
    G2_EVENT: tl.constexpr = 13
    SHARED_G2_EVENT: tl.constexpr = 10
    UB_READY_EVENT: tl.constexpr = 8
    UB_FREE_EVENT: tl.constexpr = 9
    SHARED_UB_READY_EVENT: tl.constexpr = 12
    SHARED_UB_FREE_EVENT: tl.constexpr = 14
    UB_HALF_M: tl.constexpr = 64
    SHARED_HALF_M: tl.constexpr = 64

    # P0 Prologue / Epoch: read the persistent device generation bypassing any
    # stale host-side value, and advance it monotonically.  max(host_epoch,
    # device_epoch + 1) keeps standalone metadata/dispatch/combine epochs (which
    # advance the host value) consistent while still making ACLGraph replay
    # progress without host participation.
    _epoch_dev = tl.load(
        flags + EPOCH_SLOT * STRIDE, volatile=True
    ).to(tl.int32)
    epoch = tl.maximum(
        host_epoch.to(tl.int32), _epoch_dev + 1
    ).to(tl.int32)
    max_cv_cur = tl.cdiv(B * K, 256).to(tl.int32)

    # Fixpipe UB slots: routed GMM1 is double-buffered, shared GMM1 uses a
    # single slot.  BF16 fixpipe pre-quant keeps the total UB footprint low
    # enough to avoid overlapping ACLSHMEM's reserved staging area (188 KiB).
    ub_gate0 = bl.alloc(tl.bfloat16, [UB_HALF_M, TILE_BN], ext.ascend_address_space.UB)
    ub_up0 = bl.alloc(tl.bfloat16, [UB_HALF_M, TILE_BN], ext.ascend_address_space.UB)
    ub_gate1 = bl.alloc(tl.bfloat16, [UB_HALF_M, TILE_BN], ext.ascend_address_space.UB)
    ub_up1 = bl.alloc(tl.bfloat16, [UB_HALF_M, TILE_BN], ext.ascend_address_space.UB)
    shared_ub_gate = bl.alloc(
        tl.bfloat16, [SHARED_HALF_M, TILE_BN], ext.ascend_address_space.UB
    )
    shared_ub_up = bl.alloc(
        tl.bfloat16, [SHARED_HALF_M, TILE_BN], ext.ascend_address_space.UB
    )

    if TIMING:
        with ext.scope(core_mode="vector", disable_auto_sync=True):
            _fused_vec_stamp(ts_ptr, pid, 0, TS_SLOTS)
        with ext.scope(core_mode="cube", disable_auto_sync=True):
            _fused_cube_stamp(ts_ptr, pid, 0, TS_SLOTS)

    # P1 ResetInvocationFlags (AIV-only) + publication of phase0 start.
    with ext.scope(core_mode="vector"):
        _comb_cv_base_reset = DISP_CV_BASE + P * max_cv_cur
        _fused_reset_symmetric_flags(
            flags, max_cv_cur,
            pid * 2 + ext.sub_vec_id(), GRID_V, P,
            FLAG_COMBINE, P1_BASE, DISP_CV_BASE, _comb_cv_base_reset, STRIDE,
        )
        sh.quiet_lowlevel(transport=sh.ACLSHMEM_TRANSPORT_MTE)
    ext.sync_block_all("all_vector", 1)
    with ext.scope(core_mode="vector"):
        if pid == 0:
            if ext.sub_vec_id() == 0:
                for peer in range(P):
                    if peer != RANK:
                        # Publish this rank's phase0 start on the peer's window:
                        # peers wait local p0[RANK] before writing to us.
                        dl.notify(
                            flags + (P0_BASE + RANK) * STRIDE,
                            peer,
                            signal=epoch,
                            sig_op="set",
                        )
                        sh.quiet_lowlevel(peer, transport=sh.ACLSHMEM_TRANSPORT_UDMA)

    # P1: optional BF16 -> MXFP8 input quantization.
    if BF16_INPUT:
        with ext.scope(core_mode="vector"):
            if TIMING:
                _fused_vec_stamp(ts_ptr, pid, 1, TS_SLOTS)
            _fused_input_quant(
                x_in, x_fp8_ws, x_sf_ws, B, H,
                pid * 2 + ext.sub_vec_id(), GRID_V, QBM=8,
            )
            if TIMING:
                _fused_vec_stamp(ts_ptr, pid, 2, TS_SLOTS)
        if TIMING:
            with ext.scope(core_mode="vector", disable_auto_sync=True):
                _fused_vec_stamp(ts_ptr, pid, 3, TS_SLOTS)
        ext.sync_block_all("all", 0)
        if TIMING:
            with ext.scope(core_mode="vector", disable_auto_sync=True):
                _fused_vec_stamp(ts_ptr, pid, 4, TS_SLOTS)

    if BF16_INPUT:
        x_rows = x_fp8_ws
        x_sfs = x_sf_ws
    else:
        x_rows = x_in
        x_sfs = x_sf_in

    # P1: optional parallel route histogram.
    if PARALLEL_HISTOGRAM:
        with ext.scope(core_mode="vector"):
            if TIMING:
                _fused_vec_stamp(ts_ptr, pid, 5, TS_SLOTS)
            vpid = pid * 2 + ext.sub_vec_id()
            _fused_metadata_hist_partial(
                topk_idx, hist_partial, B, K,
                vpid, GRID_V, E_TOTAL, BLOCK_SLOTS,
            )
            if TIMING:
                _fused_vec_stamp(ts_ptr, pid, 6, TS_SLOTS)
        if TIMING:
            with ext.scope(core_mode="vector", disable_auto_sync=True):
                _fused_vec_stamp(ts_ptr, pid, 7, TS_SLOTS)
        ext.sync_block_all("all_vector", 2)
        if TIMING:
            with ext.scope(core_mode="vector", disable_auto_sync=True):
                _fused_vec_stamp(ts_ptr, pid, 8, TS_SLOTS)

    # P3/P6 shared track: SharedGmm1 overlaps route/pack on Vector.
    if S > 0:
        with ext.scope(core_mode="cube", disable_auto_sync=True):
            if TIMING:
                _fused_cube_stamp(ts_ptr, pid, 15, TS_SLOTS)
            _fused_shared_gmm1_cube(
                x_rows, x_sfs, sw1_data, sw1_scale,
                B, H, I_S, S, pid, GRID, TILE_BN, TILE_BK_G1,
                SHARED_UB_READY_EVENT, SHARED_UB_FREE_EVENT,
                shared_ub_gate, shared_ub_up,
            )
            if TIMING:
                _fused_cube_stamp(ts_ptr, pid, 16, TS_SLOTS)

    # P2/P3/P4 route exchange -> tables -> scatter -> Pack (all AIV workers).
    with ext.scope(core_mode="vector"):
        if TIMING:
            _fused_vec_stamp(ts_ptr, pid, 9, TS_SLOTS)
        vpid = pid * 2 + ext.sub_vec_id()
        if ext.sub_vec_id() == 0:
            if pid == 0:
                _fused_metadata_exchange(
                    topk_idx, count_matrix, flags,
                    recv_counts, expert_offsets, source_offsets,
                    bucket_offsets, send_counts, send_dest_offsets,
                    expert_counts, mblock_offsets, scratch,
                    hist_partial, B, epoch, RANK, P, L, K,
                    FLAG_META, P0_BASE, STRIDE, BLOCK_SLOTS,
                    PARALLEL_HISTOGRAM, GRID_V, MAX_MBLOCKS,
                )
                sh.quiet_lowlevel(transport=sh.ACLSHMEM_TRANSPORT_MTE)
                sh.signal_op(
                    pipe_flags + META_SLOT * STRIDE,
                    epoch,
                    sh.ACLSHMEM_SIGNAL_SET,
                    RANK,
                )
        tok_meta = _wait_epoch(pipe_flags + META_SLOT * STRIDE, epoch)
        count_ptr_meta = dl.consume_token(count_matrix, tok_meta)
        if TIMING:
            _fused_vec_stamp(ts_ptr, pid, 10, TS_SLOTS)
        _fused_route_tables(
            count_ptr_meta, all_bucket_offsets, send_dest_offsets,
            pipe_flags, epoch, RANK, P, L,
            TABLE_SRC_READY_BASE, TABLE_DST_READY_BASE,
            vpid, GRID_V, STRIDE,
        )
        if TIMING:
            _fused_vec_stamp(ts_ptr, pid, 11, TS_SLOTS)
        _fused_route_scatter(
            topk_idx, bucket_offsets, send_counts,
            scatter_map, route_pos, bucket_routes,
            pipe_flags, epoch, B * K,
            vpid, GRID_V, RANK, E_TOTAL,
            SCATTER_READY_BASE, META_SLOT, STRIDE,
        )
        if TIMING:
            _fused_vec_stamp(ts_ptr, pid, 12, TS_SLOTS)
            _fused_vec_stamp(ts_ptr, pid, 13, TS_SLOTS)
        _fused_pack_ready_tiles(
            x_rows, x_sfs, topk_weights, bucket_routes,
            send_counts, bucket_offsets, source_offsets,
            recv_x, recv_sf, recv_w,
            packed_x, packed_sf, packed_w,
            pipe_flags, epoch, H, K, TOPK_WEIGHTS_TYPE,
            vpid, GRID_V, RANK, P, L,
            PACK_READY_BASE, SCATTER_READY_BASE, PACK_H_TILES, STRIDE,
        )
        if TIMING:
            _fused_vec_stamp(ts_ptr, pid, 14, TS_SLOTS)

    # P4 DispatchSend (AIV1 peer owner).
    with ext.scope(core_mode="vector"):
        if ext.sub_vec_id() == 1:
            if TIMING:
                _fused_vec_stamp(ts_ptr, pid, 19, TS_SLOTS)
            _fused_dispatch_send(
                packed_x, packed_sf, packed_w,
                recv_x, recv_sf, recv_w,
                send_counts, bucket_offsets, send_dest_offsets,
                pipe_flags, flags, epoch, H, B, pid, GRID, RANK, P, L, K,
                TOPK_WEIGHTS_TYPE, FLAG_DISPATCH, P0_BASE, DISP_CV_BASE,
                STRIDE,
                LOCAL_DISPATCH_SLOT, META_SLOT, PACK_READY_BASE, PACK_H_TILES,
                TABLE_DST_READY_BASE,
                256 * 1024 * 1024, 256 * 1024 * 1024, 64 * 1024 * 1024,
            )
            if TIMING:
                _fused_vec_stamp(ts_ptr, pid, 20, TS_SLOTS)

    # P6 shared activation epilogue (both AIV sub-blocks).
    if S > 0:
        with ext.scope(core_mode="vector", disable_auto_sync=True):
            if TIMING:
                _fused_vec_stamp(ts_ptr, pid, 17, TS_SLOTS)
            _fused_shared_gmm1_epilogue(
                shared_act_fp8, shared_act_sf, pipe_flags, limit,
                B, I_S, S, pid, GRID, TILE_BN, RANK, STRIDE,
                SHARED_BASE, SHARED_RELAY_BASE, RELAY_SLOTS,
                SHARED_UB_READY_EVENT, SHARED_UB_FREE_EVENT,
                shared_ub_gate, shared_ub_up,
            )
            if TIMING:
                _fused_vec_stamp(ts_ptr, pid, 18, TS_SLOTS)

    # P6/P7 unified routed compute: AIC runs the interleaved GMM1/GMM2
    # M256-group task stream.  For native packed W4 the paired AIV0 runs the
    # Weight4BitnZ dequant prologue into L1 B stages while AIV1 consumes the
    # GMM1 GM output and publishes activation/GMM2 completion counters.
    if ROUTED_W4_PACKED:
        W4_BEMPTY_BASE: tl.constexpr = 0
        W4_BFULL_BASE: tl.constexpr = 4
        W4_G1_FULL_LOCAL: tl.constexpr = 8
        W4_G2_FULL_LOCAL: tl.constexpr = 13
        b_l1_w4 = bl.alloc(
            tl.float8e4nv, [4, 256, TILE_BK_G1],
            ext.ascend_address_space.L1,
        )
        with ext.scope(core_mode="cube", disable_auto_sync=True):
            if TIMING:
                _fused_cube_stamp(ts_ptr, pid, 23, TS_SLOTS)
            _fused_routed_cube_w4_schedule(
                recv_x, recv_sf, w1_scale, w2_scale,
                routed_out, act_fp8, act_sf,
                mblock_offsets, scratch,
                recv_counts, source_offsets, all_bucket_offsets,
                pipe_flags, flags, max_cv_cur,
                epoch, H, I_R, pid,
                GRID, TILE_BN, TILE_BK_G1, TILE_BK_G2, L, RANK, P, STRIDE,
                FLAG_DISPATCH, DISP_CV_BASE, LOCAL_DISPATCH_SLOT,
                META_SLOT, TABLE_SRC_READY_BASE, ROUTED_STRIDE,
                MAX_MBLOCKS,
                W4_G1_FULL_LOCAL, W4_G2_FULL_LOCAL,
                W4_BFULL_BASE, W4_BEMPTY_BASE,
                b_l1_w4,
                ts_cube_row, TIMING,
            )
            if TIMING:
                _fused_cube_stamp(ts_ptr, pid, 24, TS_SLOTS)
        with ext.scope(core_mode="vector"):
            if TIMING:
                _fused_vec_stamp(ts_ptr, pid, 25, TS_SLOTS)
            if ext.sub_vec_id() == 0:
                _fused_routed_w4_prologue(
                    w1_data, w2_data,
                    mblock_offsets, scratch, pipe_flags,
                    H, I_R, epoch, pid,
                    GRID, TILE_BN, TILE_BK_G1, TILE_BK_G2,
                    L, STRIDE, META_SLOT, MAX_MBLOCKS,
                    b_l1_w4,
                    W4_BEMPTY_BASE, W4_BFULL_BASE,
                )
            else:
                _fused_routed_w4_activation(
                    routed_out, act_fp8, act_sf, recv_w,
                    mblock_offsets, scratch, pipe_flags, flags,
                    limit, I_R, H, epoch, pid,
                    GRID, TILE_BN, L, TOPK_WEIGHTS_TYPE, RANK, P, STRIDE,
                    FLAG_DISPATCH, LOCAL_DISPATCH_SLOT, META_SLOT,
                    G2_BASE, MAX_MBLOCKS, ROUTED_STRIDE,
                    W4_G1_FULL_LOCAL, W4_G2_FULL_LOCAL,
                )
            if TIMING:
                _fused_vec_stamp(ts_ptr, pid, 26, TS_SLOTS)
    else:
        with ext.scope(core_mode="cube", disable_auto_sync=True):
            if TIMING:
                _fused_cube_stamp(ts_ptr, pid, 23, TS_SLOTS)
            _fused_routed_cube_schedule(
                recv_x, recv_sf, w1_data, w1_scale, w2_data, w2_scale,
                routed_out, act_fp8, act_sf,
                mblock_offsets, scratch,
                recv_counts, source_offsets, all_bucket_offsets,
                pipe_flags, flags, max_cv_cur,
                epoch, H, I_R, pid,
                GRID, TILE_BN, TILE_BK_G1, TILE_BK_G2, L, RANK, P, STRIDE,
                FLAG_DISPATCH, DISP_CV_BASE, LOCAL_DISPATCH_SLOT,
                META_SLOT, TABLE_SRC_READY_BASE,
                UB_READY_EVENT, UB_FREE_EVENT, G2_EVENT, ROUTED_STRIDE,
                MAX_MBLOCKS,
                ub_gate0, ub_up0, ub_gate1, ub_up1,
                ts_cube_row, TIMING,
            )
            if TIMING:
                _fused_cube_stamp(ts_ptr, pid, 24, TS_SLOTS)
        with ext.scope(core_mode="vector"):
            if TIMING:
                _fused_vec_stamp(ts_ptr, pid, 25, TS_SLOTS)
            _fused_routed_vector_schedule(
                act_fp8, act_sf, recv_w, mblock_offsets, scratch,
                pipe_flags, flags, limit, I_R, H, epoch, pid,
                GRID, TILE_BN, L, TOPK_WEIGHTS_TYPE, RANK, P, STRIDE,
                FLAG_DISPATCH, LOCAL_DISPATCH_SLOT, META_SLOT,
                ROUTED_RELAY_BASE, RELAY_SLOTS,
                UB_READY_EVENT, UB_FREE_EVENT, G2_EVENT,
                G2_BASE, MAX_MBLOCKS,
                ub_gate0, ub_up0, ub_gate1, ub_up1,
            )
            if TIMING:
                _fused_vec_stamp(ts_ptr, pid, 26, TS_SLOTS)

    # P8 vector role work: AIV0 relays SharedGmm2 completion; AIV1 streams
    # CombineSend back to each source rank.
    with ext.scope(core_mode="vector"):
        if ext.sub_vec_id() == 0:
            if S > 0:
                _fused_shared_gmm2_serialize(
                    pipe_flags, B, H, S, pid, GRID, TILE_BN,
                    SHARED_G2_EVENT, SHARED_OUT_BASE, STRIDE, RANK,
                )
        else:
            if TIMING:
                _fused_vec_stamp(ts_ptr, pid, 29, TS_SLOTS)
            _fused_combine_send(
                routed_out, returned, recv_counts, source_offsets,
                expert_offsets, mblock_offsets, all_bucket_offsets,
                pipe_flags, flags, epoch, H, B, pid, GRID,
                RANK, P, L, K, TILE_BN, G2_BASE, FLAG_COMBINE,
                P0_BASE, P1_BASE, META_SLOT,
                STRIDE, TABLE_SRC_READY_BASE, SELF_COMBINE_SLOT,
                128 * 1024 * 1024, ROUTED_STRIDE,
            )
            if TIMING:
                _fused_vec_stamp(ts_ptr, pid, 30, TS_SLOTS)

    # P9 Finalize / Reduce (overlaps remaining Cube work).
    with ext.scope(core_mode="vector"):
        if TIMING:
            _fused_vec_stamp(ts_ptr, pid, 35, TS_SLOTS)
        ts_vec_row = ts_ptr + (pid * 3 + 1 + ext.sub_vec_id()) * TS_SLOTS
        _fused_finalize(
            returned, scatter_map, topk_idx, bucket_offsets,
            topk_weights, shared_out,
            out_y, expert_counts, stats, flags, pipe_flags,
            B, H, epoch, limit, routed_scale,
            pid * 2 + ext.sub_vec_id(), GRID_V,
            RANK, P, L, K, S,
            TOPK_WEIGHTS_TYPE, SCALE_ROUTED, ADD_STATS, FLAG_COMBINE, STRIDE,
            SELF_COMBINE_SLOT, META_SLOT, SHARED_OUT_BASE, TILE_BN,
            SCATTER_READY_BASE,
            ts_vec_row, TIMING,
        )
        if TIMING:
            _fused_vec_stamp(ts_ptr, pid, 36, TS_SLOTS)

    # P8 SharedGmm2 Cube after the interleaved routed compute stream.
    with ext.scope(core_mode="cube"):
        if TIMING:
            if S > 0:
                _fused_cube_stamp(ts_ptr, pid, 33, TS_SLOTS)
        _fused_shared_gmm2_cube(
            shared_act_fp8, shared_act_sf, sw2_data, sw2_scale,
            shared_out, B, H, I_S, S, pid, pipe_flags,
            GRID, TILE_BN, TILE_BK_S2,
            SHARED_BASE, STRIDE, SHARED_G2_EVENT,
        )
        if S > 0:
            _fused_drain_shared_ub_free(
                B, I_S, S, pid, GRID, TILE_BN, SHARED_UB_FREE_EVENT
            )
        if TIMING:
            if S > 0:
                _fused_cube_stamp(ts_ptr, pid, 34, TS_SLOTS)
            _fused_cube_stamp(ts_ptr, pid, 37, TS_SLOTS)

    if TIMING:
        with ext.scope(core_mode="vector", disable_auto_sync=True):
            _fused_vec_stamp(ts_ptr, pid, 37, TS_SLOTS)

    # P10 terminal local join, phase1-finished observe, epoch commit, then the
    # second local join so all Cube/Vector cores return with the new epoch
    # generation visible.  Distributed pipe_flags are reset after the join so
    # the next invocation starts from a clean local counter state.
    ext.sync_block_all("all", 5)
    with ext.scope(core_mode="vector"):
        if TIMING:
            _fused_vec_stamp(ts_ptr, pid, 38, TS_SLOTS)
        _fused_zero_pipe_flags(
            pipe_flags, PIPE_SLOT_COUNT,
            pid * 2 + ext.sub_vec_id(), GRID_V,
        )
        # Observe phase1 finished from every peer (and local self completion):
        # each producer publishes p1[rank] only after all Combine CVs to this
        # source are quiet.  Waiting here closes the reuse loop for symmetric
        # receive/returned buffers before the next invocation.
        p1_chain = tl.full((), 0, tl.int32)
        for owner in range(P):
            tok_p1 = _wait_epoch(
                flags + (P1_BASE + owner) * STRIDE, epoch
            )
            p1_chain = dl.consume_token(p1_chain, tok_p1)
        if pid == 0:
            if ext.sub_vec_id() == 0:
                sh.signal_op(
                    flags + EPOCH_SLOT * STRIDE,
                    epoch.to(tl.int32),
                    sh.ACLSHMEM_SIGNAL_SET,
                    RANK,
                )
                sh.quiet_lowlevel(transport=sh.ACLSHMEM_TRANSPORT_MTE)
        if TIMING:
            _fused_vec_stamp(ts_ptr, pid, 39, TS_SLOTS)
    ext.sync_block_all("all", 6)
    if TIMING:
        with ext.scope(core_mode="cube", disable_auto_sync=True):
            _fused_cube_stamp(ts_ptr, pid, 38, TS_SLOTS)
            _fused_cube_stamp(ts_ptr, pid, 39, TS_SLOTS)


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
        weights.validate()
        if int(weights.num_routed) != int(cfg.L):
            raise ValueError("configuration L differs from prepared routed weights")
        routed_w1_shape, routed_w2_shape = weights.projection_shapes(shared=False)
        if routed_w1_shape[1] != int(cfg.H) or routed_w2_shape[2] != int(cfg.H):
            raise ValueError("configuration H differs from prepared routed weights")
        if routed_w1_shape[2] // 2 != int(cfg.I):
            raise ValueError("configuration I differs from prepared routed weights")
        self._routed_w4_packed = weights.routed_format == "fp4_packed"
        if self._routed_w4_packed:
            # Native packed W4 consumes the packed Weight4BitnZ routed tensors
            # through the AIV0 prologue; shared GMM remains W8A8 in this
            # single-kernel contract.
            if weights.shared_format == "fp4_packed":
                raise NotImplementedError(
                    "native fp4_packed shared weights are not supported by the "
                    "fused Triton kernel; use shared_format='fp8'"
                )
            if int(cfg.I) % 128 or int(cfg.H) % 64:
                raise ValueError("native packed W4 requires H%64==0 and I%128==0")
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
        # The fused ABI reuses the legacy ``scratch`` pointer for the M256
        # compute-group task table (expert, row_start, rows) with a fixed
        # MAX_MBLOCKS stride per field.  Keep the MetadataModule scratch too.
        self._scratch = torch.empty(
            (max(int(cfg.P) * int(cfg.L), 3 * int(buffer.max_mblocks)),),
            dtype=torch.int64,
            device=device,
        )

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
        if self._routed_w4_packed:
            # One shared L1 B ring (4 x 64 KiB max) serves both G1 (fused
            # gate/up N256) and G2 (N256), following AscendC A8W4's
            # B-deep 512 KiB L1 map.  Use a common K tile <=256 so every
            # stage is at most 64 KiB.
            if hidden % 256 == 0 and inter % 256 == 0:
                w4_bk = 256
            elif hidden % 128 == 0 and inter % 128 == 0:
                w4_bk = 128
            elif hidden % 64 == 0 and inter % 64 == 0:
                w4_bk = 64
            else:
                raise ValueError(
                    "native packed W4 requires a common K tile dividing "
                    f"H={hidden} and I={inter} by 64/128/256"
                )
            self._tile_bk_g1 = w4_bk
            self._tile_bk_g2 = w4_bk
            large = False
        else:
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
        self._dummy_i64 = empty((1,), torch.int64)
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
        if self._grid > PIPE_RELAY_SLOTS // 2:
            raise ValueError(
                f"grid {self._grid} exceeds half of PIPE_RELAY_SLOTS={PIPE_RELAY_SLOTS}"
            )
        self._grid_v = self._grid * 2
        self.use_parallel_histogram = bool(int(cfg.B_cap) * int(cfg.K) >= 1024)
        self.hist_partial = torch.empty(
            (self._grid_v, int(cfg.P) * int(cfg.L)),
            dtype=torch.int64,
            device=device,
        )
        self.timing_shape = (3 * self._grid, int(TRITON_TIMING_ROW_STRIDE))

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

    def allocate_timer(self):
        """Return a fresh zeroed SYS_CNT phase timestamp table for diagnostics."""
        import torch

        return torch.zeros(
            self.timing_shape, dtype=torch.int64, device=self.device
        )

    def _validate_timer(self, timer):
        import torch

        if (
            not isinstance(timer, torch.Tensor)
            or timer.dtype != torch.int64
            or tuple(int(v) for v in timer.shape) != self.timing_shape
            or timer.device != self.device
            or not timer.is_contiguous()
        ):
            raise ValueError(
                "timer must be a contiguous int64 [3*grid, slots] tensor on the "
                f"buffer device with shape {self.timing_shape}"
            )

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
        timer=None,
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
        if timer is not None:
            self._validate_timer(timer)
            ts_ptr = timer
            timing = True
        else:
            ts_ptr = self._dummy_i64
            timing = False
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
            ts_ptr,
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
            RELAY_SLOTS=int(PIPE_RELAY_SLOTS),
            TS_SLOTS=int(TRITON_TIMING_ROW_STRIDE),
            TIMING=timing,
            ROUTED_W4_PACKED=self._routed_w4_packed,
            enable_mixed_cv=True,
            compile_mode="simd",
            disable_auto_inject_block_sync=True,
        )
        return out

    run = forward
