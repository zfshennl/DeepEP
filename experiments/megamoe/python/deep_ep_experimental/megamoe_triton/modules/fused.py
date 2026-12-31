# Copyright (c) 2026, DeepEP contributors
"""TLA single-launch fused W8A8 / native-W4A8 MegaMoE kernel.

The kernel follows the AscendC MegaMoE actor/phase organisation while using
the triton-ascend TLA API end to end:

* AIV0 supplies the routed native Weight4BitnZ dequant prologue for W4A8
  (L2 ``US_B8`` nibble expansion into FP8 nZ L1 stages) and shares metadata /
  reduce work with AIV1;
* AIV1 owns the GMM1 activation epilogue, and both AIV sub-blocks cooperate on
  metadata histogram/slot-table, dispatch pull, GMM2 W4 decode and combine
  push;
* AIC owns unified M256/N256 MX GEMM schedules for shared and routed experts,
  including LL adaptive-M routed Linear2 tails.

Weight formats may be mixed per expert side: routed ``fp4_packed`` (native
packed E2M1 ``[E,K/32,N/16,16,16]`` with +6 E8M0 bias), ``fp8`` or offline
``fp4_expanded_fp8``; shared supports ``fp8`` / ``fp4_expanded_fp8``.

Phases ``P0``..``P10``:

* P0  persistent device epoch, local symmetric flag reset, peer start join.
* P1  stage optional BF16 -> MXFP8 quantized input and route metadata into the
      symmetric ``returned`` staging region.
* P2  publish metadata-ready, then both AIV sub-blocks pull peer route
      metadata to build the per-(source, local-expert) receive histogram using
      SIMD compares.
* P3  AIV0 leader builds source offsets, expert offsets, cumulative stats and
      the M256 compute-group task table.
* P4  Both AIV sub-blocks fill the stable source-major ``slot_table`` using
      SIMD match compaction.
* P5  Both AIV sub-blocks pull-dispatch routed rows and scales from peer
      staging into ``recv_x`` / ``recv_sf`` / ``recv_w``; P5b joins ready.
* P6  AIC Linear1 (shared then routed) performs MX GEMM.  Shared W8A8 tiles
      use FP8 GM loads; routed W4 tiles consume AIV0-dequantized packed FP4
      B panels through an L1 ring while AIC hands BF16 results to AIV1 via
      FIX->UB double buffers.  AIV1 applies SwiGLU and MXFP8 quantization.
* P7  AIC Linear2 (shared then routed) writes BF16 GMM2 results to GM.  Routed
      W4 uses both AIV sub-blocks to expand packed weights and LL adaptive-M
      tiles for small expert groups.
* P8  Both AIV sub-blocks push combined rows directly into each source peer's
      ``returned`` buffer using byte DMA views; P8b publishes combine-ready.
* P9  Both AIV sub-blocks reduce route slots in fixed ``k`` order, apply
      route weights, routed-only scaling and shared outputs, and store BF16
      ``out_y``.  The LL path uses the packed ``[token*K + k]`` combine layout.
* P10 cross-rank phase1-finished join and persistent epoch commit.

All data movement, quantization, GEMM and SIMD paths use the triton-ascend
TLA API. Cross-rank epoch handshakes use ACLSHMEM ``signal_op`` /
``signal_wait_until`` slots from ``TritonSymmBuffer.flags``; Cube/Vector FIX
mailboxes use ``MODE.INTRA`` flags and phase boundaries use
``tla.sync.sync_all(True)``.
"""

from __future__ import annotations

from dataclasses import dataclass

import math

import triton
import triton.language as tl
import triton.language.extra.tla as tla
import triton_dist.language as dl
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
from ..weights import weight_logical_shape
from .metadata import MetadataModule


_UNSET = object()


@dataclass(frozen=True)
class FusedWorkerConfig:
    """Per-module vector worker layout for the fused MegaMoE kernel.

    The fused kernel has two kinds of phases:

    * worker-set phases whose work partition is expressed by a contiguous
      worker id and total worker count (route tables, scatter, Pack, parallel
      self-Combine copy, Finalize);
    * structurally paired phases whose core count is fixed by the kernel
      protocol (Reset/Quant/Histogram use all vector workers; SharedGmm1 /
      SharedActivation / Routed GMM1 use paired AIV0+AIV1 FIX mailboxes;
      Dispatch/Combine remote owners need one block per peer; SharedGmm2
      completion uses the paired AIV0 relay).

    This config makes the first group selectable without changing the public
    plan API or any runtime tensor ABI.  Selectors are specified over physical
    block ids ``[0, grid)`` and sub-core index (AIV0/AIV1).  The resolved
    worker ids are contiguous, so each module can use ``worker_id`` with
    ``worker_count`` in its existing stride loops.

    Defaults preserve the M10 layout exactly.  ``report_aligned`` provides the
    closest layout expressible without changing the paired-mailbox phases;
    modules whose report role cannot be selected by worker count alone are
    called out in its docstring.
    """

    # Scatter workers (route compaction and scatter/route_pos/bucket_routes).
    scatter_include_aiv0: bool = True
    scatter_include_aiv1: bool = True
    scatter_aiv0_block_start: int = 0
    scatter_aiv1_block_start: int = 0

    # Pack workers.  ``None`` for pack_aiv1_block_start means ``min(P, grid)``
    # which excludes all AIV1 Dispatch/Combine owner blocks, matching M10.
    pack_include_aiv0: bool = True
    pack_include_aiv1: bool = True
    pack_aiv0_block_start: int = 0
    pack_aiv1_block_start: int | None = None

    # Route-table builder workers.  The current table builder has 2*P tasks,
    # so the configurable range is 1..2*P (extra cores cannot help until the
    # L-dimensional task body is split).
    route_table_workers: int | None = None

    # Parallel self-Combine copy workers among AIV1 blocks ``pid >= P``.
    # ``None`` means ``max(grid - P, 0)`` (M10 default).  0 falls back to the
    # serial self copy on the self Combine owner block.
    self_copy_workers: int | None = None

    # Current M10 default skips the remote Combine owner AIV1 blocks in
    # Finalize and redistributes their token slices.  Set false to include all
    # vector workers (report S=1 Reduce behavior).
    finalize_skip_remote_owners: bool = True

    @classmethod
    def report_aligned(cls, *, P: int, grid: int, S: int = 0) -> "FusedWorkerConfig":
        """Best-effort report-style worker split for the flexible modules.

        * Scatter uses AIV0-only workers (report ``BuildOwnedRouteExperts``).
        * Pack uses AIV1-only helpers.
        * Parallel self-Combine copy uses ``min(P - 1, grid - P)`` helpers
          (report rotates self CVs across ``P - 1`` primary owners).
        * Finalize includes all vector workers when ``S > 0`` and keeps the
          remote-owner skip for ``S == 0``.

        Current Dispatch/Combine owner blocks are ``pid < P`` (including the
        self block), so Pack resolves to ``grid - P`` AIV1 helpers rather than
        the report's ``grid - (P - 1)``.  Paired FIX-mailbox phases remain on
        all blocks/sub-cores; matching their report core counts requires the
        architectural changes (GM shared path, helper-only activation/FIX
        consumption, zero-AIV shared GMM2 completion) rather than a selector.
        """
        owner_blocks = min(int(P), int(grid))
        return cls(
            scatter_include_aiv0=True,
            scatter_include_aiv1=False,
            pack_include_aiv0=False,
            pack_include_aiv1=True,
            pack_aiv1_block_start=owner_blocks,
            route_table_workers=min(2 * int(P), 2 * int(grid)),
            self_copy_workers=min(max(int(P) - 1, 0), max(int(grid) - int(P), 0)),
            finalize_skip_remote_owners=bool(int(S) == 0),
        )

    def resolve(self, *, P: int, grid: int) -> "ResolvedWorkerLayout":
        p = _worker_int("P", P, 1)
        g = _worker_int("grid", grid, 1)

        def selection(prefix: str, include0: bool, include1: bool, start0, start1):
            if not isinstance(include0, bool) or not isinstance(include1, bool):
                raise TypeError(f"{prefix}_include_aiv0/1 must be bool")
            s0 = _worker_int(f"{prefix}_aiv0_block_start", start0, 0, g)
            s1 = _worker_int(f"{prefix}_aiv1_block_start", start1, 0, g)
            n0 = (g - s0) if include0 else 0
            n1 = (g - s1) if include1 else 0
            if n0 + n1 <= 0:
                raise ValueError(f"{prefix} worker selection resolves to zero workers")
            return include0, include1, s0, s1, n0 + n1

        pack_start1 = p if self.pack_aiv1_block_start is None else self.pack_aiv1_block_start
        si0, si1, ss0, ss1, scatter_workers = selection(
            "scatter",
            self.scatter_include_aiv0,
            self.scatter_include_aiv1,
            self.scatter_aiv0_block_start,
            self.scatter_aiv1_block_start,
        )
        pi0, pi1, ps0, ps1, pack_workers = selection(
            "pack",
            self.pack_include_aiv0,
            self.pack_include_aiv1,
            self.pack_aiv0_block_start,
            pack_start1,
        )

        max_route_workers = 2 * p
        route_workers = (
            min(max_route_workers, 2 * g)
            if self.route_table_workers is None
            else self.route_table_workers
        )
        route_workers = _worker_int(
            "route_table_workers", route_workers, 1, max_route_workers
        )

        max_self_copy = max(g - p, 0)
        self_copy = (
            max_self_copy
            if self.self_copy_workers is None
            else self.self_copy_workers
        )
        self_copy = _worker_int(
            "self_copy_workers", self_copy, 0, max_self_copy
        )
        if not isinstance(self.finalize_skip_remote_owners, bool):
            raise TypeError("finalize_skip_remote_owners must be bool")

        return ResolvedWorkerLayout(
            scatter_include_aiv0=si0,
            scatter_include_aiv1=si1,
            scatter_aiv0_block_start=ss0,
            scatter_aiv1_block_start=ss1,
            scatter_workers=scatter_workers,
            pack_include_aiv0=pi0,
            pack_include_aiv1=pi1,
            pack_aiv0_block_start=ps0,
            pack_aiv1_block_start=ps1,
            pack_workers=pack_workers,
            route_table_workers=route_workers,
            self_copy_workers=self_copy,
            finalize_skip_remote_owners=self.finalize_skip_remote_owners,
        )


@dataclass(frozen=True)
class ResolvedWorkerLayout:
    """Validated worker counts/selectors passed to the fused kernel."""

    scatter_include_aiv0: bool
    scatter_include_aiv1: bool
    scatter_aiv0_block_start: int
    scatter_aiv1_block_start: int
    scatter_workers: int
    pack_include_aiv0: bool
    pack_include_aiv1: bool
    pack_aiv0_block_start: int
    pack_aiv1_block_start: int
    pack_workers: int
    route_table_workers: int
    self_copy_workers: int
    finalize_skip_remote_owners: bool


def _worker_int(name: str, value, minimum: int, maximum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < minimum or (maximum is not None and value > maximum):
        bounds = f">= {minimum}" if maximum is None else f"in [{minimum}, {maximum}]"
        raise ValueError(f"{name} must be {bounds}, got {value}")
    return value

# ---------------------------------------------------------------------------
# TLA fused MegaMoE kernel (aligned with the AscendC MegaMoE actor/phase
# design: AIV0 metadata/reduce, AIV1 dispatch/epilogue/combine, AIC unified
# M256/N256 MX GEMM schedules, DIRECT FIX->AIV1 UB handoff, symmetric
# pull-dispatch and direct remote combine writes).
# ---------------------------------------------------------------------------


@tla.jit(
    do_not_specialize=[
        "B",
        "H",
        "I_R",
        "I_S",
        "I_S_PAD",
        "B_CAP",
        "S",
        "host_epoch",
        "limit",
        "routed_scale",
        "ADD_STATS",
        "TOTAL_FLAG_SLOTS",
    ]
)
def _fused_megamoe_kernel(
    # inputs / outputs
    x_in,
    x_sf_in,
    topk_idx,
    topk_weights,
    out_y,
    stats,
    # symmetric buffers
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
    # metadata tables / scratch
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
    slot_table,
    ts_ptr,
    staging_fp8,
    staging_x_u8,
    staging_sf,
    staging_idx,
    staging_w,
    recv_x_u8,
    returned_u8,
    routed_out_u8,
    # runtime scalars
    B,
    H,
    I_R,
    I_S,
    I_S_PAD,
    B_CAP,
    S,
    host_epoch,
    limit,
    routed_scale,
    ADD_STATS,
    TOTAL_FLAG_SLOTS,
    # constexpr geometry / protocol
    TOPK_WEIGHTS_TYPE: tl.constexpr,
    SCALE_ROUTED: tl.constexpr,
    RANK: tl.constexpr,
    P: tl.constexpr,
    L: tl.constexpr,
    K: tl.constexpr,
    BF16_INPUT: tl.constexpr,
    GRID: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK1: tl.constexpr,
    BK2: tl.constexpr,
    ROUTED_STRIDE: tl.constexpr,
    MAX_MBLOCKS: tl.constexpr,
    TIMING: tl.constexpr,
    PROFILE_LIMIT: tl.constexpr,
    ROUTED_W4_PACKED: tl.constexpr,
    LOW_LATENCY: tl.constexpr,
):
    STRIDE: tl.constexpr = 16
    GRID_V: tl.constexpr = GRID * 2
    P0_BASE: tl.constexpr = 3 * P
    P1_BASE: tl.constexpr = 4 * P
    EPOCH_SLOT: tl.constexpr = 5 * P
    P6_BASE: tl.constexpr = 5 * P + 1
    RED_CHUNK: tl.constexpr = 2048
    W4_STAGES: tl.constexpr = 2
    W4_CHUNK_KBLOCKS: tl.constexpr = 4
    W4_BEMPTY_BASE: tl.constexpr = 0
    W4_BFULL_BASE: tl.constexpr = 4

    # ---- on-chip buffers (UB reused across phases; L1/L0C for Cube) ----
    ub_gateup0 = tla.alloc((128, 256), tl.bfloat16, space="ub")
    ub_gateup1 = tla.alloc((128, 256), tl.bfloat16, space="ub")
    ug0_flat = tla.reshape(ub_gateup0, (128 * 256,))
    ug1_flat = tla.reshape(ub_gateup1, (128 * 256,))
    ep_quant = tla.alloc((128, 128), tl.float8e4nv, space="ub")
    epq_flat = tla.reshape(ep_quant, (128 * 128,))
    ep_scale = tla.alloc((128, 32), tl.uint8, space="ub")
    ep_scale_flat = tla.reshape(ep_scale, (128 * 32,))
    ep_scale_dense = tla.alloc((128 * 4,), tl.uint8, space="ub")
    ep_w_ub = tla.alloc((128,), tl.float32, space="ub")
    x_bf_ub = tla.alloc((1024,), tl.bfloat16, space="ub")
    x_quant_ub = tla.alloc((1024,), tl.float8e4nv, space="ub")
    x_scale_ub = tla.alloc((64,), tl.uint8, space="ub")
    # Holds one full BF16 row chunk (2 bytes per element) for combine push
    # and one FP8 row chunk for pull-dispatch.
    copy_u8 = tla.alloc((16384,), tl.uint8, space="ub")
    meta_ub = tla.alloc((1024,), tl.int32, space="ub")
    simd_cnt_ub = tla.alloc((64,), tl.int32, space="ub")
    match_ub = tla.alloc((64,), tl.int32, space="ub")
    red_acc_ub = tla.alloc((2048,), tl.float32, space="ub")
    red_row_ub = tla.alloc((2048,), tl.bfloat16, space="ub")
    red_out_ub = tla.alloc((2048,), tl.bfloat16, space="ub")
    w4_packed_ub = tla.alloc((W4_CHUNK_KBLOCKS * BN * 16,), tl.uint8, space="ub")
    w4_decoded_ub = tla.alloc((W4_CHUNK_KBLOCKS * BN * 32,), tl.float8e4nv, space="ub")

    l1_a1 = tla.alloc((BK1 // 32, BM // 16, 16, 32), tl.float8e4nv, space="l1")
    l1_b1 = tla.alloc((BN // 32, BK1 // 16, 16, 32), tl.float8e4nv, space="l1")
    l1_sa1 = tla.alloc((BM // 16, BK1 // 64, 16, 2), tl.uint8, space="l1")
    l1_sb1 = tla.alloc((BN // 16, BK1 // 64, 16, 2), tl.uint8, space="l1")
    l1_a2 = tla.alloc((BK2 // 32, BM // 16, 16, 32), tl.float8e4nv, space="l1")
    l1_b2 = tla.alloc((BN // 32, BK2 // 16, 16, 32), tl.float8e4nv, space="l1")
    l1_sa2 = tla.alloc((BM // 16, BK2 // 64, 16, 2), tl.uint8, space="l1")
    l1_sb2 = tla.alloc((BN // 16, BK2 // 64, 16, 2), tl.uint8, space="l1")
    # Native packed W4 B ring: each AIV0-produced stage is an FP8 nZ panel
    # [BK/32, N/16, 16, 32] after SIMD nibble expansion.  P6 and P7 are phase
    # separated, so one ring serves both Linear1 and Linear2 (BK1 == BK2 when
    # ROUTED_W4_PACKED is enabled).
    w4_b = tla.alloc((W4_STAGES * BK1 * BN,), tl.float8e4nv, space="l1")
    acc_buf = tla.alloc((BM * BN,), tl.float32, space="l0c")
    acc = tla.reshape(acc_buf, (BN // 16, BM // 16, 16, 16))
    acc16 = tla.reshape(
        tla.subview(acc_buf, (0,), (16 * BN,)),
        (BN // 16, 1, 16, 16),
    )
    acc128 = tla.reshape(
        tla.subview(acc_buf, (0,), (128 * BN,)),
        (BN // 16, 8, 16, 16),
    )

    if PROFILE_LIMIT != 0:
        # Keep the diagnostic phase-cut variants as mixed AIC+AIV kernels even
        # when their cutoff omits the P6/P7 Cube scopes.  The branch is never
        # taken at runtime (B >= 0).
        with tla.scope.cube():
            if B < 0:
                tla.store_scalar(tla.view(scratch, (1,)), 0)

    # ------------------------------------------------------------------
    # P0: epoch + local symmetric-flag reset + phase-0 start handshake
    # ------------------------------------------------------------------
    with tla.scope.vector():
        vpid = (tla.program_id(0) * 2 + tla.sub_block_id()).to(tl.int32)
        dev_epoch = tla.load_scalar(
            tla.view(flags + EPOCH_SLOT * STRIDE, (1,))
        ).to(tl.int32)
        epoch0 = tl.maximum(host_epoch.to(tl.int32), dev_epoch + 1)
        for i in tla.range(vpid, TOTAL_FLAG_SLOTS, GRID_V):
            if ((i < P0_BASE) | (i >= P1_BASE)) & (i != EPOCH_SLOT):
                tla.store_scalar(tla.view(flags + i * STRIDE, (1,)), 0)
    tla.sync.sync_all(True)
    with tla.scope.vector():
        dev_epoch1 = tla.load_scalar(
            tla.view(flags + EPOCH_SLOT * STRIDE, (1,))
        ).to(tl.int32)
        epoch1 = tl.maximum(host_epoch.to(tl.int32), dev_epoch1 + 1)
        if (tla.program_id(0) == 0) & (tla.sub_block_id() == 0):
            for peer in tla.range(P):
                if peer != RANK:
                    sh.signal_op(
                        flags + (P0_BASE + RANK) * STRIDE,
                        epoch1,
                        sh.ACLSHMEM_SIGNAL_SET,
                        peer,
                    )
        for peer in tla.range(P):
            if peer != RANK:
                sh.signal_wait_until(flags + (P0_BASE + peer) * STRIDE, sh.ACLSHMEM_CMP_EQ, epoch1)
    tla.sync.sync_all(True)

    # ------------------------------------------------------------------
    # P1: stage input into symmetric `returned` staging region
    #   layout: [x_fp8 (B*H)] [x_sf] [topk_idx int32] [topk_weights fp32]
    # ------------------------------------------------------------------
    if (PROFILE_LIMIT == 0) or (PROFILE_LIMIT >= 2):
        with tla.scope.vector():
            vpid = (tla.program_id(0) * 2 + tla.sub_block_id()).to(tl.int32)
            H64 = H.to(tl.int64)
            B64 = B.to(tl.int64)

            if BF16_INPUT:
                x_in_bf = x_in
                for row in tla.range(vpid, B, GRID_V):
                    row64 = row.to(tl.int64)
                    for col in tla.range(0, H, 1024):
                        n = tl.minimum(1024, H - col)
                        tla.load_gm_to_ub(
                            tla.view(x_in_bf + row64 * H64 + col, (n,)),
                            tla.subview(x_bf_ub, (0,), (n,)),
                        )
                        with tla.scope.simd():
                            mag_mask = tla.simd.vdup(0x7FFFFFFF, tl.uint32)
                            first_group = tla.simd.pset(32, "VL32")
                            second_group = tla.simd.vcmps(
                                tla.simd.vci(0), 32, op=tla.simd.CMP.GE
                            )
                            exp8 = tla.simd.vdup(8, tl.uint32)
                            inv255 = tla.simd.vdup(255, tl.uint32)
                            for c in tla.range(0, n, 64):
                                val = tla.simd.vcvt(
                                    tla.simd.vlds(x_bf_ub[c], dist="UNPK_B16"),
                                    tl.float32,
                                )
                                mag = tla.simd.vand(
                                    tla.simd.vbitcast(val, "u32"), mag_mask
                                )
                                peak0 = tla.simd.vdupv(
                                    tla.simd.vcmax(mag, mask=first_group)
                                )
                                peak1 = tla.simd.vdupv(
                                    tla.simd.vcmax(mag, mask=second_group)
                                )
                                exp0 = tla.simd.vshrs(peak0, 23)
                                exp1 = tla.simd.vshrs(peak1, 23)
                                sc0 = tla.simd.vsub(
                                    tla.simd.vmax(exp0, exp8), exp8
                                )
                                sc1 = tla.simd.vsub(
                                    tla.simd.vmax(exp1, exp8), exp8
                                )
                                sc0 = tla.simd.vsel(
                                    tla.simd.vcmps(
                                        exp0, 255, op=tla.simd.CMP.EQ
                                    ),
                                    inv255,
                                    sc0,
                                )
                                sc1 = tla.simd.vsel(
                                    tla.simd.vcmps(
                                        exp1, 255, op=tla.simd.CMP.EQ
                                    ),
                                    inv255,
                                    sc1,
                                )
                                tla.simd.vsts(
                                    x_scale_ub[(c // 32)],
                                    tla.simd.vpack(tla.simd.vpack(sc0)),
                                    dist="ONEPT_B8",
                                )
                                tla.simd.vsts(
                                    x_scale_ub[(c // 32) + 1],
                                    tla.simd.vpack(tla.simd.vpack(sc1)),
                                    dist="ONEPT_B8",
                                )
                                expv = tla.simd.vsel(
                                    first_group, exp0, exp1
                                )
                                scv = tla.simd.vsel(first_group, sc0, sc1)
                                recip = tla.simd.vshls(
                                    tla.simd.vsub(
                                        tla.simd.vdup(254, tl.uint32), scv
                                    ),
                                    23,
                                )
                                nonfinite = tla.simd.vcmps(
                                    expv, 255, op=tla.simd.CMP.EQ
                                )
                                recip = tla.simd.vsel(
                                    nonfinite,
                                    tla.simd.vdup(0x7FC00000, tl.uint32),
                                    recip,
                                )
                                scaled = tla.simd.vmul(
                                    val, tla.simd.vbitcast(recip, "f32")
                                )
                                bounded = tla.simd.vmins(
                                    tla.simd.vmaxs(scaled, -448.0), 448.0
                                )
                                fp8 = tla.simd.vcvt(
                                    bounded,
                                    tl.float8e4nv,
                                    round=tla.simd.ROUND.R,
                                )
                                words = tla.simd.vsel(
                                    nonfinite,
                                    tla.simd.vdup(0x7F, tl.uint32),
                                    tla.simd.vbitcast(fp8, "u32"),
                                )
                                tla.simd.vsts(
                                    x_quant_ub[c],
                                    tla.simd.vbitcast(words, "fp8e4nv"),
                                    dist="PK4_B32",
                                )
                        tla.store_ub_to_gm(
                            tla.subview(x_quant_ub, (0,), (n,)),
                            tla.view(
                                staging_fp8 + row64 * H64 + col, (n,)
                            ),
                        )
                        nsf = n // 32
                        tla.store_ub_to_gm(
                            tla.subview(x_scale_ub, (0,), (nsf,)),
                            tla.view(
                                staging_sf
                                + row64 * (H64 // 32)
                                + col // 32,
                                (nsf,),
                            ),
                        )
            else:
                x_in_fp8 = x_in
                x_sf_u8 = x_sf_in
                for row in tla.range(vpid, B, GRID_V):
                    row64 = row.to(tl.int64)
                    for col in tla.range(0, H, 16384):
                        n = tl.minimum(16384, H - col)
                        tla.load_gm_to_ub(
                            tla.view(x_in_fp8 + row64 * H64 + col, (n,)),
                            tla.subview(epq_flat, (0,), (n,)),
                        )
                        tla.store_ub_to_gm(
                            tla.subview(epq_flat, (0,), (n,)),
                            tla.view(
                                staging_fp8 + row64 * H64 + col, (n,)
                            ),
                        )
                    for col in tla.range(0, H // 32, 4096):
                        n = tl.minimum(4096, H // 32 - col)
                        tla.load_gm_to_ub(
                            tla.view(
                                x_sf_u8 + row64 * (H64 // 32) + col,
                                (n,),
                            ),
                            tla.subview(ep_scale_flat, (0,), (n,)),
                        )
                        tla.store_ub_to_gm(
                            tla.subview(ep_scale_flat, (0,), (n,)),
                            tla.view(
                                staging_sf + row64 * (H64 // 32) + col, (n,)
                            ),
                        )

            num_slots_stage = B * K
            n_chunks = (num_slots_stage + 1023) // 1024
            for chunk in tla.range(vpid, n_chunks, GRID_V):
                base_s = chunk * 1024
                n_s = tl.minimum(1024, num_slots_stage - base_s)
                for j in tla.range(n_s):
                    s_idx = base_s + j
                    ev = tla.load_scalar(
                        tla.view(topk_idx + s_idx, (1,))
                    ).to(tl.int32)
                    wv = tla.load_scalar(
                        tla.view(topk_weights + s_idx, (1,))
                    ).to(tl.float32)
                    tla.store_scalar(
                        tla.view(staging_idx + s_idx, (1,)), ev
                    )
                    tla.store_scalar(
                        tla.view(staging_w + s_idx, (1,)), wv
                    )
            sh.fence()
            sh.quiet_lowlevel(transport=sh.ACLSHMEM_TRANSPORT_MTE)
        tla.sync.sync_all(True)

    # ------------------------------------------------------------------
    # P2: metadata-ready publication + AIV0 route histogram (counts)
    # ------------------------------------------------------------------
    if (PROFILE_LIMIT == 0) or (PROFILE_LIMIT >= 3):
        with tla.scope.vector():
            pid = tla.program_id(0)
            sub = tla.sub_block_id()
            vpid = pid * 2 + sub
            dev_epoch2 = tla.load_scalar(
                tla.view(flags + EPOCH_SLOT * STRIDE, (1,))
            ).to(tl.int32)
            epoch2 = tl.maximum(host_epoch.to(tl.int32), dev_epoch2 + 1)
            if (pid == 0) & (sub == 0):
                for peer in tla.range(P):
                    if peer != RANK:
                        sh.signal_op(
                            flags + (0 * P + RANK) * STRIDE,
                            epoch2,
                            sh.ACLSHMEM_SIGNAL_SET,
                            peer,
                        )
            chain = tl.full((), 0, tl.int32)
            for peer in tla.range(P):
                if peer != RANK:
                    tok = sh.signal_wait_until(
                        flags + (0 * P + peer) * STRIDE,
                        sh.ACLSHMEM_CMP_EQ,
                        epoch2,
                    )
                    chain = dl.consume_token(chain, tok)
            idx_acq = dl.consume_token(staging_idx, chain)
            num_slots = B * K
            # Both vector sub-cores participate in the (local_expert, source)
            # histogram tasks.  Each 64-lane block is reduced with SIMD compare
            # + vcadd instead of a scalar scan over the staged route ints.
            for task in tla.range(vpid, L * P, GRID_V):
                le = task // P
                src = task - le * P
                expert_global = (RANK * L + le).to(tl.int32)
                r_idx = dl.symm_at(idx_acq, src.to(tl.int32))
                cnt = tl.full((), 0, tl.int64)
                for base in tla.range(0, num_slots, 1024):
                    n = tl.minimum(1024, num_slots - base)
                    tla.load_gm_to_ub(
                        tla.view(r_idx + base, (n,)),
                        tla.subview(meta_ub, (0,), (n,)),
                    )
                    nvec = n // 64
                    with tla.scope.simd():
                        ones = tla.simd.vdup(1, tl.int32)
                        zeros = tla.simd.vdup(0, tl.int32)
                        for c in tla.range(nvec):
                            vals = tla.simd.vlds(meta_ub[c * 64])
                            mask = tla.simd.vcmps(
                                vals, expert_global, op=tla.simd.CMP.EQ
                            )
                            sel = tla.simd.vsel(mask, ones, zeros)
                            total_v = tla.simd.vcadd(sel)
                            tla.simd.vsts(
                                simd_cnt_ub[c], total_v, dist="ONEPT_B32"
                            )
                    for c in tla.range(nvec):
                        cnt = cnt + tla.load_scalar(
                            tla.subview(simd_cnt_ub, (c,), (1,))
                        ).to(tl.int64)
                    for j in tla.range(nvec * 64, n):
                        jv = tla.load_scalar(
                            tla.subview(meta_ub, (j,), (1,))
                        )
                        cnt = cnt + (jv == expert_global).to(tl.int64)
                tla.store_scalar(
                    tla.view(recv_counts + src * L + le, (1,)),
                    cnt,
                )
        tla.sync.sync_all(True)

    # ------------------------------------------------------------------
    # P3: prefix tables, cumulative stats, M256 task table (AIV0 leader)
    # ------------------------------------------------------------------
    if (PROFILE_LIMIT == 0) or (PROFILE_LIMIT >= 4):
        with tla.scope.vector():
            pid = tla.program_id(0)
            sub = tla.sub_block_id()
            if (pid == 0) & (sub == 0):
                total = tl.full((), 0, tl.int64)
                gidx = tl.full((), 0, tl.int64)
                for le in tla.range(L):
                    le_total = tl.full((), 0, tl.int64)
                    src_acc = total
                    for src in tla.range(P):
                        cnt = tla.load_scalar(
                            tla.view(recv_counts + src * L + le, (1,))
                        ).to(tl.int64)
                        tla.store_scalar(
                            tla.view(
                                source_offsets + le * P + src, (1,)
                            ),
                            src_acc,
                        )
                        src_acc = src_acc + cnt
                        le_total = le_total + cnt
                    tla.store_scalar(
                        tla.view(expert_counts + le, (1,)), le_total
                    )
                    tla.store_scalar(
                        tla.view(expert_offsets + le, (1,)), total
                    )
                    if ADD_STATS != 0:
                        old_stat = tla.load_scalar(
                            tla.view(stats + le, (1,))
                        ).to(tl.int32)
                        tla.store_scalar(
                            tla.view(stats + le, (1,)),
                            old_stat + le_total.to(tl.int32),
                        )
                    tla.store_scalar(
                        tla.view(mblock_offsets + le, (1,)), gidx
                    )
                    n_groups = (le_total + BM - 1) // BM
                    for grp in tla.range(n_groups):
                        rem_rows = le_total - grp * BM
                        rows_t = tl.minimum(rem_rows, BM)
                        row_start_t = total + grp * BM
                        tla.store_scalar(
                            tla.view(scratch + gidx, (1,)), le.to(tl.int64)
                        )
                        tla.store_scalar(
                            tla.view(
                                scratch + MAX_MBLOCKS + gidx, (1,)
                            ),
                            row_start_t,
                        )
                        tla.store_scalar(
                            tla.view(
                                scratch + 2 * MAX_MBLOCKS + gidx, (1,)
                            ),
                            rows_t,
                        )
                        gidx = gidx + 1
                    total = total + le_total
                tla.store_scalar(
                    tla.view(expert_offsets + L, (1,)), total
                )
                tla.store_scalar(
                    tla.view(mblock_offsets + L, (1,)), gidx
                )
        tla.sync.sync_all(True)

    # ------------------------------------------------------------------
    # P4: stable source-major route slot table fill
    #     slot_table[row] = (src_rank << 24) | source_route_slot
    # ------------------------------------------------------------------
    if (PROFILE_LIMIT == 0) or (PROFILE_LIMIT >= 5):
        with tla.scope.vector():
            pid = tla.program_id(0)
            sub = tla.sub_block_id()
            vpid = pid * 2 + sub
            num_slots = B * K
            # Split the stable slot-table fill across (local_expert, source)
            # tasks on all vector workers; each task owns a disjoint output
            # range starting at source_offsets[le, src].
            for task in tla.range(vpid, L * P, GRID_V):
                le = task // P
                src = task - le * P
                cnt = tla.load_scalar(
                    tla.view(recv_counts + src * L + le, (1,))
                ).to(tl.int64)
                if cnt > 0:
                    expert_global = (RANK * L + le).to(tl.int32)
                    base_row = tla.load_scalar(
                        tla.view(source_offsets + le * P + src, (1,))
                    ).to(tl.int64)
                    r_idx = dl.symm_at(staging_idx, src.to(tl.int32))
                    run = tl.full((), 0, tl.int64)
                    src_shift = src.to(tl.int32) << 24
                    for base in tla.range(0, num_slots, 1024):
                        n = tl.minimum(1024, num_slots - base)
                        tla.load_gm_to_ub(
                            tla.view(r_idx + base, (n,)),
                            tla.subview(meta_ub, (0,), (n,)),
                        )
                        nvec = n // 64
                        for c in tla.range(nvec):
                            base_c = (base + c * 64).to(tl.int32)
                            with tla.scope.simd():
                                vals = tla.simd.vlds(meta_ub[c * 64])
                                pred = tla.simd.vcmps(
                                    vals, expert_global,
                                    op=tla.simd.CMP.EQ,
                                )
                                ones = tla.simd.vdup(1, tl.int32)
                                zeros = tla.simd.vdup(0, tl.int32)
                                sel = tla.simd.vsel(pred, ones, zeros)
                                cnt_v = tla.simd.vcadd(sel)
                                tla.simd.vsts(
                                    simd_cnt_ub[0], cnt_v,
                                    dist="ONEPT_B32",
                                )
                                slots = tla.simd.vci(base_c)
                                packed_v = tla.simd.vadds(
                                    slots, src_shift
                                )
                                compact = tla.simd.vsqz(packed_v, pred)
                                tla.simd.vsts(
                                    match_ub[0], compact,
                                    dist="NORM_B32",
                                )
                            blk_cnt = tla.load_scalar(
                                tla.subview(simd_cnt_ub, (0,), (1,))
                            )
                            if blk_cnt > 0:
                                tla.store_ub_to_gm(
                                    tla.subview(
                                        match_ub, (0,), (blk_cnt,)
                                    ),
                                    tla.view(
                                        slot_table + base_row + run,
                                        (blk_cnt,),
                                    ),
                                )
                                run = run + blk_cnt.to(tl.int64)
                        for j in tla.range(nvec * 64, n):
                            jv = tla.load_scalar(
                                tla.subview(meta_ub, (j,), (1,))
                            )
                            match = (jv == expert_global).to(tl.int32)
                            if match != 0:
                                slot_flat = base + j
                                packed = (
                                    src_shift | slot_flat.to(tl.int32)
                                )
                                tla.store_scalar(
                                    tla.view(
                                        slot_table + base_row + run,
                                        (1,),
                                    ),
                                    packed,
                                )
                            run = run + match.to(tl.int64)
        tla.sync.sync_all(True)

    # ------------------------------------------------------------------
    # P5: AIV1 dispatch pull from peer symmetric staging into recv buffers
    #     and route weights into recv_w.
    # ------------------------------------------------------------------
    if (PROFILE_LIMIT == 0) or (PROFILE_LIMIT >= 6):
        with tla.scope.vector():
            pid = tla.program_id(0)
            sub = tla.sub_block_id()
            vpid = pid * 2 + sub
            dev_epoch5 = tla.load_scalar(
                tla.view(flags + EPOCH_SLOT * STRIDE, (1,))
            ).to(tl.int32)
            epoch5 = tl.maximum(host_epoch.to(tl.int32), dev_epoch5 + 1)
            chain = tl.full((), 0, tl.int32)
            for peer in tla.range(P):
                if peer != RANK:
                    tok = sh.signal_wait_until(
                        flags + (0 * P + peer) * STRIDE,
                        sh.ACLSHMEM_CMP_EQ,
                        epoch5,
                    )
                    chain = dl.consume_token(chain, tok)
            idx_dep = dl.consume_token(staging_idx, chain)
            sf_acq = dl.consume_token(staging_sf, chain)
            w_acq = dl.consume_token(staging_w, chain)
            recv_sf_u8 = recv_sf
            H64 = H.to(tl.int64)
            total_rows = tla.load_scalar(
                tla.view(expert_offsets + L, (1,))
            ).to(tl.int64)
            sf_cols = H // 32
            sf_cols64 = sf_cols.to(tl.int64)
            # Both vector sub-cores pull disjoint rows; this doubles dispatch
            # bandwidth versus the earlier AIV1-only owner loop.
            for r in tla.range(vpid, total_rows.to(tl.int32), GRID_V):
                r64 = r.to(tl.int64)
                packed = tla.load_scalar(
                    tla.view(slot_table + r64, (1,))
                ).to(tl.int32)
                src = (packed >> 24) & 0xFF
                route_slot = (packed & 0xFFFFFF).to(tl.int64)
                token = route_slot // K
                src = src.to(tl.int32)
                remote_x_base = dl.symm_at(staging_x_u8, src)
                src_row = remote_x_base + token * H64
                dst_row = recv_x_u8 + r64 * H64
                for col in tla.range(0, H, 8192):
                    n = tl.minimum(8192, H - col)
                    tla.load_gm_to_ub(
                        tla.view(src_row + col, (n,)),
                        tla.subview(copy_u8, (0,), (n,)),
                    )
                    tla.store_ub_to_gm(
                        tla.subview(copy_u8, (0,), (n,)),
                        tla.view(dst_row + col, (n,)),
                    )
                remote_sf = dl.symm_at(sf_acq, src)
                src_sf_row = remote_sf + token * sf_cols64
                dst_sf_row = recv_sf_u8 + r64 * sf_cols64
                for col in tla.range(0, sf_cols, 4096):
                    n = tl.minimum(4096, sf_cols - col)
                    tla.load_gm_to_ub(
                        tla.view(src_sf_row + col, (n,)),
                        tla.subview(ep_scale_flat, (0,), (n,)),
                    )
                    tla.store_ub_to_gm(
                        tla.subview(ep_scale_flat, (0,), (n,)),
                        tla.view(dst_sf_row + col, (n,)),
                    )
                remote_w = dl.symm_at(w_acq, src)
                tla.load_gm_to_ub(
                    tla.view(remote_w + route_slot, (1,)),
                    tla.subview(ep_w_ub, (0,), (1,)),
                )
                wval = tla.load_scalar(
                    tla.subview(ep_w_ub, (0,), (1,))
                )
                tla.store_scalar(
                    tla.view(recv_w + r64, (1,)), wval
                )
            sh.quiet_lowlevel(transport=sh.ACLSHMEM_TRANSPORT_MTE)
        tla.sync.sync_all(True)

    if (PROFILE_LIMIT == 0) or (PROFILE_LIMIT >= 7):
        with tla.scope.vector():
            pid = tla.program_id(0)
            sub = tla.sub_block_id()
            dev_epoch5b = tla.load_scalar(
                tla.view(flags + EPOCH_SLOT * STRIDE, (1,))
            ).to(tl.int32)
            epoch5b = tl.maximum(host_epoch.to(tl.int32), dev_epoch5b + 1)
            if (pid == 0) & (sub == 0):
                for peer in tla.range(P):
                    if peer != RANK:
                        sh.signal_op(
                            flags + (1 * P + RANK) * STRIDE,
                            epoch5b,
                            sh.ACLSHMEM_SIGNAL_SET,
                            peer,
                        )
            for peer in tla.range(P):
                if peer != RANK:
                    sh.signal_wait_until(flags + (1 * P + peer) * STRIDE, sh.ACLSHMEM_CMP_EQ, epoch5b)
        tla.sync.sync_all(True)

    # ------------------------------------------------------------------
    # P6: AIC Linear1 schedules (shared then routed), M256/N256,
    #     direct FIX into paired AIV1 UB (two 128x256 stages).
    # ------------------------------------------------------------------
    if (PROFILE_LIMIT == 0) or (PROFILE_LIMIT >= 8):
        with tla.scope.cube():
            pid = tla.program_id(0)
            H64 = H.to(tl.int64)
            I_R64 = I_R.to(tl.int64)
            I_S_PAD64 = I_S_PAD.to(tl.int64)
            total_groups = tla.load_scalar(
                tla.view(mblock_offsets + L, (1,))
            ).to(tl.int32)
            n_m_shared = (B + BM - 1) // BM
            n_n_shared = I_S_PAD // 128
            shared_tasks = S * n_m_shared * n_n_shared
            n_n_r = I_R // 128
            routed_tasks = total_groups * n_n_r
            k_blocks = H // 32
            k_blocks64 = k_blocks.to(tl.int64)
            if ROUTED_W4_PACKED:
                # Two B-ring credits let AIV0 prefetch routed packed weights
                # while Cube runs shared W8A8 work before the routed stream.
                for s in tl.static_range(W4_STAGES):
                    tla.sync.block_set_flag(
                        tla.sync.MODE.INTRA,
                        tla.sync.PIPE.MTE1,
                        W4_BEMPTY_BASE + s,
                    )
            for task in tla.range(pid, shared_tasks, GRID):
                per_s = n_m_shared * n_n_shared
                s_idx = task // per_s
                rem = task - s_idx * per_s
                mg = rem // n_n_shared
                nb = rem - mg * n_n_shared
                row_start = mg.to(tl.int64) * BM
                rows = tl.minimum(B - row_start.to(tl.int32), BM)
                n0 = nb.to(tl.int32) * 128
                half_width = I_S_PAD64
                two_half = half_width * 2
                acts_ptr = staging_fp8
                acts_sf = staging_sf
                w_row_base = sw1_data + s_idx.to(tl.int64) * H64 * two_half
                ws_row_base = sw1_scale + s_idx.to(tl.int64) * two_half * k_blocks64
                for k_ofs in tla.range(0, H, BK1):
                    k_ofs64 = k_ofs.to(tl.int64)
                    tla.load_gm_to_l1(
                        tla.view(
                            acts_ptr + row_start * H64 + k_ofs64,
                            (rows, BK1),
                            strides=(H, 1),
                        ),
                        l1_a1,
                    )
                    b0 = tla.subview(
                        l1_b1, (0, 0, 0, 0), (4, BK1 // 16, 16, 32)
                    )
                    b1 = tla.subview(
                        l1_b1, (4, 0, 0, 0), (4, BK1 // 16, 16, 32)
                    )
                    tla.load_gm_to_l1(
                        tla.view(
                            w_row_base + k_ofs64 * two_half + n0.to(tl.int64),
                            (BK1, 128),
                            strides=(two_half, 1),
                        ),
                        b0,
                    )
                    tla.load_gm_to_l1(
                        tla.view(
                            w_row_base
                            + k_ofs64 * two_half
                            + half_width
                            + n0.to(tl.int64),
                            (BK1, 128),
                            strides=(two_half, 1),
                        ),
                        b1,
                    )
                    tla.load_gm_to_l1_mx_scale(
                        tla.view(
                            acts_sf
                            + row_start * (H64 // 32)
                            + k_ofs64 // 32,
                            (rows, BK1 // 32),
                            strides=(H // 32, 1),
                        ),
                        l1_sa1,
                    )
                    sb0 = tla.subview(
                        l1_sb1, (0, 0, 0, 0), (8, BK1 // 64, 16, 2)
                    )
                    sb1 = tla.subview(
                        l1_sb1, (8, 0, 0, 0), (8, BK1 // 64, 16, 2)
                    )
                    tla.load_gm_to_l1_mx_scale(
                        tla.view(
                            ws_row_base
                            + n0.to(tl.int64) * k_blocks64
                            + k_ofs64 // 32,
                            (128, BK1 // 32),
                            strides=(k_blocks, 1),
                        ),
                        sb0,
                    )
                    tla.load_gm_to_l1_mx_scale(
                        tla.view(
                            ws_row_base
                            + (half_width + n0.to(tl.int64)) * k_blocks64
                            + k_ofs64 // 32,
                            (128, BK1 // 32),
                            strides=(k_blocks, 1),
                        ),
                        sb1,
                    )
                    if k_ofs == 0:
                        tla.cube.mmad_mx(
                            l1_a1, l1_b1, l1_sa1, l1_sb1, acc,
                            transpose_b=False, clear_accum=True,
                        )
                    else:
                        tla.cube.mmad_mx(
                            l1_a1, l1_b1, l1_sa1, l1_sb1, acc,
                            transpose_b=False, clear_accum=False,
                        )
                if task > pid:
                    tla.sync.block_wait_flag(
                        tla.sync.MODE.INTRA, tla.sync.PIPE.S, 16 + 3
                    )
                sec0 = tla.subview(acc, (0, 0, 0, 0), (16, 8, 16, 16))
                tla.copy_l0c_to_ub(
                    sec0, ub_gateup0,
                    tla.FixpipeL0C2UBParams(
                        dma_mode=tla.FixpipeDMAMode.NZ2ND,
                        dual_dst_mode=tla.FixpipeDualDstMode.NO_DUAL,
                        sub_block_idx=tla.FixpipeSubBlock.SUB_BLOCK_1,
                        pre_quant=tla.FixpipePreQuantMode.F322BF16,
                    ),
                )
                sec1 = tla.subview(acc, (0, 8, 0, 0), (16, 8, 16, 16))
                tla.copy_l0c_to_ub(
                    sec1, ub_gateup1,
                    tla.FixpipeL0C2UBParams(
                        dma_mode=tla.FixpipeDMAMode.NZ2ND,
                        dual_dst_mode=tla.FixpipeDualDstMode.NO_DUAL,
                        sub_block_idx=tla.FixpipeSubBlock.SUB_BLOCK_1,
                        pre_quant=tla.FixpipePreQuantMode.F322BF16,
                    ),
                )
                tla.sync.block_set_flag(
                    tla.sync.MODE.INTRA, tla.sync.PIPE.F, 16 + 2
                )
            w4_seq = tl.full((), 0, tl.int32)
            for task in tla.range(pid, routed_tasks, GRID):
                grp = task // n_n_r
                nb = task - grp * n_n_r
                row_start = tla.load_scalar(
                    tla.view(scratch + MAX_MBLOCKS + grp, (1,))
                ).to(tl.int64)
                rows = tla.load_scalar(
                    tla.view(scratch + 2 * MAX_MBLOCKS + grp, (1,))
                ).to(tl.int32)
                expert_idx = tla.load_scalar(
                    tla.view(scratch + grp, (1,))
                ).to(tl.int64)
                n0 = nb.to(tl.int32) * 128
                half_width = I_R64
                two_half = half_width * 2
                acts_ptr = recv_x
                acts_sf = recv_sf
                ws_row_base = w1_scale + expert_idx * two_half * k_blocks64
                if ROUTED_W4_PACKED:
                    for k_ofs in tla.range(0, H, BK1):
                        k_ofs64 = k_ofs.to(tl.int64)
                        stage = w4_seq % W4_STAGES
                        tla.load_gm_to_l1(
                            tla.view(
                                acts_ptr + row_start * H64 + k_ofs64,
                                (rows, BK1),
                                strides=(H, 1),
                            ),
                            l1_a1,
                        )
                        tla.load_gm_to_l1_mx_scale(
                            tla.view(
                                acts_sf
                                + row_start * (H64 // 32)
                                + k_ofs64 // 32,
                                (rows, BK1 // 32),
                                strides=(H // 32, 1),
                            ),
                            l1_sa1,
                        )
                        n_base = nb.to(tl.int64) * BN
                        tla.load_gm_to_l1_mx_scale(
                            tla.view(
                                ws_row_base
                                + n_base * k_blocks64
                                + k_ofs64 // 32,
                                (BN, BK1 // 32),
                                strides=(k_blocks, 1),
                            ),
                            l1_sb1,
                        )
                        tla.sync.block_wait_flag(
                            tla.sync.MODE.INTRA,
                            tla.sync.PIPE.MTE1,
                            W4_BFULL_BASE + stage,
                        )
                        b_stage = tla.reshape(
                            tla.subview(
                                w4_b,
                                (stage * BK1 * BN,),
                                (BK1 * BN,),
                            ),
                            (BK1 // 32, BN // 16, 16, 32),
                        )
                        if k_ofs == 0:
                            tla.cube.mmad_mx(
                                l1_a1, b_stage, l1_sa1, l1_sb1, acc,
                                transpose_b=True, clear_accum=True,
                            )
                        else:
                            tla.cube.mmad_mx(
                                l1_a1, b_stage, l1_sa1, l1_sb1, acc,
                                transpose_b=True, clear_accum=False,
                            )
                        tla.sync.block_set_flag(
                            tla.sync.MODE.INTRA,
                            tla.sync.PIPE.MTE1,
                            W4_BEMPTY_BASE + stage,
                        )
                        w4_seq = w4_seq + 1
                else:
                    w_row_base = w1_data + expert_idx * H64 * two_half
                    for k_ofs in tla.range(0, H, BK1):
                        k_ofs64 = k_ofs.to(tl.int64)
                        tla.load_gm_to_l1(
                            tla.view(
                                acts_ptr + row_start * H64 + k_ofs64,
                                (rows, BK1),
                                strides=(H, 1),
                            ),
                            l1_a1,
                        )
                        b0 = tla.subview(
                            l1_b1, (0, 0, 0, 0), (4, BK1 // 16, 16, 32)
                        )
                        b1 = tla.subview(
                            l1_b1, (4, 0, 0, 0), (4, BK1 // 16, 16, 32)
                        )
                        tla.load_gm_to_l1(
                            tla.view(
                                w_row_base + k_ofs64 * two_half + n0.to(tl.int64),
                                (BK1, 128),
                                strides=(two_half, 1),
                            ),
                            b0,
                        )
                        tla.load_gm_to_l1(
                            tla.view(
                                w_row_base
                                + k_ofs64 * two_half
                                + half_width
                                + n0.to(tl.int64),
                                (BK1, 128),
                                strides=(two_half, 1),
                            ),
                            b1,
                        )
                        tla.load_gm_to_l1_mx_scale(
                            tla.view(
                                acts_sf
                                + row_start * (H64 // 32)
                                + k_ofs64 // 32,
                                (rows, BK1 // 32),
                                strides=(H // 32, 1),
                            ),
                            l1_sa1,
                        )
                        sb0 = tla.subview(
                            l1_sb1, (0, 0, 0, 0), (8, BK1 // 64, 16, 2)
                        )
                        sb1 = tla.subview(
                            l1_sb1, (8, 0, 0, 0), (8, BK1 // 64, 16, 2)
                        )
                        tla.load_gm_to_l1_mx_scale(
                            tla.view(
                                ws_row_base
                                + n0.to(tl.int64) * k_blocks64
                                + k_ofs64 // 32,
                                (128, BK1 // 32),
                                strides=(k_blocks, 1),
                            ),
                            sb0,
                        )
                        tla.load_gm_to_l1_mx_scale(
                            tla.view(
                                ws_row_base
                                + (half_width + n0.to(tl.int64)) * k_blocks64
                                + k_ofs64 // 32,
                                (128, BK1 // 32),
                                strides=(k_blocks, 1),
                            ),
                            sb1,
                        )
                        if k_ofs == 0:
                            tla.cube.mmad_mx(
                                l1_a1, l1_b1, l1_sa1, l1_sb1, acc,
                                transpose_b=False, clear_accum=True,
                            )
                        else:
                            tla.cube.mmad_mx(
                                l1_a1, l1_b1, l1_sa1, l1_sb1, acc,
                                transpose_b=False, clear_accum=False,
                            )
                if (task > pid) | (pid < shared_tasks):
                    tla.sync.block_wait_flag(
                        tla.sync.MODE.INTRA, tla.sync.PIPE.S, 16 + 3
                    )
                sec0 = tla.subview(acc, (0, 0, 0, 0), (16, 8, 16, 16))
                tla.copy_l0c_to_ub(
                    sec0, ub_gateup0,
                    tla.FixpipeL0C2UBParams(
                        dma_mode=tla.FixpipeDMAMode.NZ2ND,
                        dual_dst_mode=tla.FixpipeDualDstMode.NO_DUAL,
                        sub_block_idx=tla.FixpipeSubBlock.SUB_BLOCK_1,
                        pre_quant=tla.FixpipePreQuantMode.F322BF16,
                    ),
                )
                sec1 = tla.subview(acc, (0, 8, 0, 0), (16, 8, 16, 16))
                tla.copy_l0c_to_ub(
                    sec1, ub_gateup1,
                    tla.FixpipeL0C2UBParams(
                        dma_mode=tla.FixpipeDMAMode.NZ2ND,
                        dual_dst_mode=tla.FixpipeDualDstMode.NO_DUAL,
                        sub_block_idx=tla.FixpipeSubBlock.SUB_BLOCK_1,
                        pre_quant=tla.FixpipePreQuantMode.F322BF16,
                    ),
                )
                tla.sync.block_set_flag(
                    tla.sync.MODE.INTRA, tla.sync.PIPE.F, 16 + 2
                )

        # AIV0 native W4 weight producer and paired AIV1 epilogue.
        with tla.scope.vector():
            pid = tla.program_id(0)
            sub = tla.sub_block_id()
            if ROUTED_W4_PACKED:
                if sub == 0:
                    H64 = H.to(tl.int64)
                    I_R64 = I_R.to(tl.int64)
                    total_groups = tla.load_scalar(
                        tla.view(mblock_offsets + L, (1,))
                    ).to(tl.int32)
                    n_n_r = I_R // 128
                    routed_tasks = total_groups * n_n_r
                    two_i = I_R64 * 2
                    w4_seq = tl.full((), 0, tl.int32)
                    for task in tla.range(pid, routed_tasks, GRID):
                        grp = task // n_n_r
                        nb = task - grp * n_n_r
                        expert_idx = tla.load_scalar(
                            tla.view(scratch + grp, (1,))
                        ).to(tl.int64)
                        n_base = nb.to(tl.int64) * BN
                        w_base = w1_data + expert_idx * (H64 * two_i // 2)
                        for k_ofs in tla.range(0, H, BK1):
                            stage = w4_seq % W4_STAGES
                            tla.sync.block_wait_flag(
                                tla.sync.MODE.INTRA,
                                tla.sync.PIPE.MTE3,
                                W4_BEMPTY_BASE + stage,
                            )
                            k_block0 = (k_ofs // 32).to(tl.int64)
                            for c in tl.static_range(BK1 // 128):
                                src_base = (
                                    w_base
                                    + (k_block0 + c * W4_CHUNK_KBLOCKS)
                                    * (two_i * 16)
                                    + n_base * 16
                                )
                                tla.load_gm_to_ub(
                                    tla.view(
                                        src_base,
                                        (W4_CHUNK_KBLOCKS, BN * 16),
                                        strides=(two_i * 16, 1),
                                    ),
                                    tla.reshape(
                                        w4_packed_ub,
                                        (W4_CHUNK_KBLOCKS, BN * 16),
                                    ),
                                )
                                with tla.scope.simd():
                                    shifts = tla.simd.vbitcast(
                                        tla.simd.vdup(4, "u16"), "i8"
                                    )
                                    mag_mask = tla.simd.vdup(0x9c, "u8")
                                    for group in tla.range(BN // 8):
                                        for lane4 in tl.static_range(4):
                                            chunk = group * 4 + lane4
                                            raw = tla.simd.vbitcast(
                                                tla.simd.vlds(
                                                    w4_packed_ub[chunk * 128],
                                                    dist="US_B8",
                                                ),
                                                "i8",
                                            )
                                            shifted = tla.simd.vshrs(
                                                tla.simd.vshl(raw, shifts), 2
                                            )
                                            lanes = tla.simd.vbitcast(
                                                shifted, "u8"
                                            )
                                            bits = tla.simd.vand(
                                                lanes, mag_mask
                                            )
                                            fp8 = tla.simd.vbitcast(
                                                bits, "fp8e4nv"
                                            )
                                            tla.simd.vsts(
                                                w4_decoded_ub[chunk * 256],
                                                fp8,
                                                dist="NORM_B8",
                                            )
                                dst_off = (
                                    stage * (BK1 * BN)
                                    + c * (W4_CHUNK_KBLOCKS * BN * 32)
                                )
                                tla.copy_ub_to_l1(
                                    w4_decoded_ub,
                                    tla.subview(
                                        w4_b,
                                        (dst_off,),
                                        (W4_CHUNK_KBLOCKS * BN * 32,),
                                    ),
                                )
                            tla.sync.block_set_flag(
                                tla.sync.MODE.INTRA,
                                tla.sync.PIPE.MTE3,
                                W4_BFULL_BASE + stage,
                            )
                            w4_seq = w4_seq + 1
                    for s in tl.static_range(W4_STAGES):
                        tla.sync.block_wait_flag(
                            tla.sync.MODE.INTRA,
                            tla.sync.PIPE.MTE3,
                            W4_BEMPTY_BASE + s,
                        )
            if sub == 1:
                I_R64 = I_R.to(tl.int64)
                I_S_PAD64 = I_S_PAD.to(tl.int64)
                total_groups = tla.load_scalar(
                    tla.view(mblock_offsets + L, (1,))
                ).to(tl.int32)
                n_m_shared = (B + BM - 1) // BM
                n_n_shared = I_S_PAD // 128
                shared_tasks = S * n_m_shared * n_n_shared
                n_n_r = I_R // 128
                routed_tasks = total_groups * n_n_r
                act_fp8_ptr = act_fp8
                act_sf_ptr = act_sf
                shared_fp8_ptr = shared_act_fp8
                shared_sf_ptr = shared_act_sf
                recv_w_ptr = recv_w
                for task in tla.range(pid, shared_tasks, GRID):
                    per_s = n_m_shared * n_n_shared
                    s_idx = task // per_s
                    rem = task - s_idx * per_s
                    mg = rem // n_n_shared
                    nb = rem - mg * n_n_shared
                    row_start = mg.to(tl.int64) * BM
                    rows = tl.minimum(B - row_start.to(tl.int32), BM)
                    n0 = nb.to(tl.int32) * 128
                    out_row_base = s_idx.to(tl.int64) * B_CAP.to(tl.int64) + row_start
                    out_stride = I_S_PAD64
                    out_sf_stride = I_S_PAD64 // 32
                    out_fp8 = shared_fp8_ptr
                    out_sf = shared_sf_ptr
                    tla.sync.block_wait_flag(
                        tla.sync.MODE.INTRA, tla.sync.PIPE.S, 2
                    )
                    if TOPK_WEIGHTS_TYPE == 1:
                        with tla.scope.simd():
                            ones_v = tla.simd.vdup(1.0, tl.float32)
                            tla.simd.vsts(ep_w_ub[0], ones_v, dist="NORM_B32")
                            tla.simd.vsts(ep_w_ub[64], ones_v, dist="NORM_B32")
                            tla.simd.membar("VST_VLD")
                    for stage in tl.static_range(2):
                        stage_rows = tl.minimum(
                            tl.maximum(rows - stage * 128, 0), 128
                        )
                        stage_buf = ug0_flat if stage == 0 else ug1_flat
                        with tla.scope.simd():
                            first_group = tla.simd.pset(32, "VL32")
                            second_group = tla.simd.vcmps(
                                tla.simd.vci(0), 32, op=tla.simd.CMP.GE
                            )
                            exp8 = tla.simd.vdup(8, tl.uint32)
                            inv255 = tla.simd.vdup(255, tl.uint32)
                            for r in tla.range(stage_rows):
                                for c in tl.static_range(2):
                                    col = c * 64
                                    gate_bf = tla.simd.vlds(
                                        stage_buf[r * 256 + col], dist="UNPK_B16"
                                    )
                                    up_bf = tla.simd.vlds(
                                        stage_buf[r * 256 + 128 + col], dist="UNPK_B16"
                                    )
                                    gate_f = tla.simd.vcvt(gate_bf, tl.float32)
                                    up_f = tla.simd.vcvt(up_bf, tl.float32)
                                    gate_f = tla.simd.vmins(gate_f, limit)
                                    up_f = tla.simd.vmins(up_f, limit)
                                    up_f = tla.simd.vmaxs(up_f, -limit)
                                    neg = tla.simd.vneg(gate_f)
                                    neg = tla.simd.vmins(neg, 80.0)
                                    neg = tla.simd.vmaxs(neg, -80.0)
                                    denom = tla.simd.vadds(tla.simd.vexp(neg), 1.0)
                                    value = tla.simd.vmul(
                                        tla.simd.vdiv(gate_f, denom), up_f
                                    )
                                    if TOPK_WEIGHTS_TYPE == 1:
                                        wv = tla.simd.vlds(ep_w_ub[r], dist="BRC_B32")
                                        value = tla.simd.vmul(value, wv)
                                    rounded = tla.simd.vcvt(
                                        value, tl.bfloat16,
                                        round=tla.simd.ROUND.R, sat=False,
                                    )
                                    value = tla.simd.vcvt(rounded, tl.float32)
                                    mag = tla.simd.vand(
                                        tla.simd.vbitcast(value, "u32"),
                                        tla.simd.vdup(0x7FFFFFFF, tl.uint32),
                                    )
                                    peak0 = tla.simd.vdupv(
                                        tla.simd.vcmax(mag, mask=first_group)
                                    )
                                    peak1 = tla.simd.vdupv(
                                        tla.simd.vcmax(mag, mask=second_group)
                                    )
                                    exp0 = tla.simd.vshrs(peak0, 23)
                                    exp1 = tla.simd.vshrs(peak1, 23)
                                    sc0 = tla.simd.vsub(
                                        tla.simd.vmax(exp0, exp8), exp8
                                    )
                                    sc1 = tla.simd.vsub(
                                        tla.simd.vmax(exp1, exp8), exp8
                                    )
                                    sc0 = tla.simd.vsel(
                                        tla.simd.vcmps(exp0, 255, op=tla.simd.CMP.EQ),
                                        inv255, sc0,
                                    )
                                    sc1 = tla.simd.vsel(
                                        tla.simd.vcmps(exp1, 255, op=tla.simd.CMP.EQ),
                                        inv255, sc1,
                                    )
                                    tla.simd.vsts(
                                        ep_scale_dense[r * 4 + (col // 32)],
                                        tla.simd.vpack(tla.simd.vpack(sc0)),
                                        dist="ONEPT_B8",
                                    )
                                    tla.simd.vsts(
                                        ep_scale_dense[r * 4 + (col // 32) + 1],
                                        tla.simd.vpack(tla.simd.vpack(sc1)),
                                        dist="ONEPT_B8",
                                    )
                                    expv = tla.simd.vsel(first_group, exp0, exp1)
                                    scv = tla.simd.vsel(first_group, sc0, sc1)
                                    recip = tla.simd.vshls(
                                        tla.simd.vsub(
                                            tla.simd.vdup(254, tl.uint32), scv
                                        ),
                                        23,
                                    )
                                    recip = tla.simd.vsel(
                                        tla.simd.vcmps(expv, 0, op=tla.simd.CMP.EQ),
                                        tla.simd.vdup(0, tl.uint32), recip,
                                    )
                                    nonfinite = tla.simd.vcmps(
                                        expv, 255, op=tla.simd.CMP.EQ
                                    )
                                    recip = tla.simd.vsel(
                                        nonfinite,
                                        tla.simd.vdup(0x7FC00000, tl.uint32),
                                        recip,
                                    )
                                    scaled = tla.simd.vmul(
                                        value, tla.simd.vbitcast(recip, "f32")
                                    )
                                    bounded = tla.simd.vmins(
                                        tla.simd.vmaxs(scaled, -448.0), 448.0
                                    )
                                    fp8v = tla.simd.vcvt(
                                        bounded, tl.float8e4nv, round=tla.simd.ROUND.R
                                    )
                                    words = tla.simd.vsel(
                                        nonfinite,
                                        tla.simd.vdup(0x7F, tl.uint32),
                                        tla.simd.vbitcast(fp8v, "u32"),
                                    )
                                    tla.simd.vsts(
                                        epq_flat[r * 128 + col],
                                        tla.simd.vbitcast(words, "fp8e4nv"),
                                        dist="PK4_B32",
                                    )
                            tla.simd.membar("VST_VLD")
                        if stage_rows > 0:
                            dst_row0 = out_row_base + stage * 128
                            tla.store_ub_to_gm(
                                tla.subview(ep_quant, (0, 0), (stage_rows, 128)),
                                tla.view(
                                    out_fp8
                                    + dst_row0 * out_stride
                                    + n0.to(tl.int64),
                                    (stage_rows, 128),
                                    strides=(out_stride, 1),
                                ),
                            )
                            tla.store_ub_to_gm(
                                tla.subview(
                                    tla.reshape(ep_scale_dense, (128, 4)),
                                    (0, 0),
                                    (stage_rows, 4),
                                ),
                                tla.view(
                                    out_sf
                                    + dst_row0 * out_sf_stride
                                    + n0.to(tl.int64) // 32,
                                    (stage_rows, 4),
                                    strides=(out_sf_stride, 1),
                                ),
                            )
                    tla.sync.block_set_flag(tla.sync.MODE.INTRA, tla.sync.PIPE.MTE3, 3)
                for task in tla.range(pid, routed_tasks, GRID):
                    grp = task // n_n_r
                    nb = task - grp * n_n_r
                    row_start = tla.load_scalar(
                        tla.view(scratch + MAX_MBLOCKS + grp, (1,))
                    ).to(tl.int64)
                    rows = tla.load_scalar(
                        tla.view(scratch + 2 * MAX_MBLOCKS + grp, (1,))
                    ).to(tl.int32)
                    n0 = nb.to(tl.int32) * 128
                    out_row_base = row_start
                    out_stride = I_R.to(tl.int64)
                    out_sf_stride = (I_R // 32).to(tl.int64)
                    out_fp8 = act_fp8_ptr
                    out_sf = act_sf_ptr
                    tla.sync.block_wait_flag(
                        tla.sync.MODE.INTRA, tla.sync.PIPE.S, 2
                    )
                    for stage in tl.static_range(2):
                        stage_rows = tl.minimum(
                            tl.maximum(rows - stage * 128, 0), 128
                        )
                        if TOPK_WEIGHTS_TYPE == 1:
                            if stage_rows > 0:
                                w_row = row_start.to(tl.int32) + stage * 128
                                tla.load_gm_to_ub(
                                    tla.view(recv_w_ptr + w_row, (stage_rows,)),
                                    tla.subview(ep_w_ub, (0,), (stage_rows,)),
                                )
                        stage_buf = ug0_flat if stage == 0 else ug1_flat
                        with tla.scope.simd():
                            first_group = tla.simd.pset(32, "VL32")
                            second_group = tla.simd.vcmps(
                                tla.simd.vci(0), 32, op=tla.simd.CMP.GE
                            )
                            exp8 = tla.simd.vdup(8, tl.uint32)
                            inv255 = tla.simd.vdup(255, tl.uint32)
                            for r in tla.range(stage_rows):
                                for c in tl.static_range(2):
                                    col = c * 64
                                    gate_bf = tla.simd.vlds(
                                        stage_buf[r * 256 + col], dist="UNPK_B16"
                                    )
                                    up_bf = tla.simd.vlds(
                                        stage_buf[r * 256 + 128 + col], dist="UNPK_B16"
                                    )
                                    gate_f = tla.simd.vcvt(gate_bf, tl.float32)
                                    up_f = tla.simd.vcvt(up_bf, tl.float32)
                                    gate_f = tla.simd.vmins(gate_f, limit)
                                    up_f = tla.simd.vmins(up_f, limit)
                                    up_f = tla.simd.vmaxs(up_f, -limit)
                                    neg = tla.simd.vneg(gate_f)
                                    neg = tla.simd.vmins(neg, 80.0)
                                    neg = tla.simd.vmaxs(neg, -80.0)
                                    denom = tla.simd.vadds(tla.simd.vexp(neg), 1.0)
                                    value = tla.simd.vmul(
                                        tla.simd.vdiv(gate_f, denom), up_f
                                    )
                                    if TOPK_WEIGHTS_TYPE == 1:
                                        wv = tla.simd.vlds(ep_w_ub[r], dist="BRC_B32")
                                        value = tla.simd.vmul(value, wv)
                                    rounded = tla.simd.vcvt(
                                        value, tl.bfloat16,
                                        round=tla.simd.ROUND.R, sat=False,
                                    )
                                    value = tla.simd.vcvt(rounded, tl.float32)
                                    mag = tla.simd.vand(
                                        tla.simd.vbitcast(value, "u32"),
                                        tla.simd.vdup(0x7FFFFFFF, tl.uint32),
                                    )
                                    peak0 = tla.simd.vdupv(
                                        tla.simd.vcmax(mag, mask=first_group)
                                    )
                                    peak1 = tla.simd.vdupv(
                                        tla.simd.vcmax(mag, mask=second_group)
                                    )
                                    exp0 = tla.simd.vshrs(peak0, 23)
                                    exp1 = tla.simd.vshrs(peak1, 23)
                                    sc0 = tla.simd.vsub(
                                        tla.simd.vmax(exp0, exp8), exp8
                                    )
                                    sc1 = tla.simd.vsub(
                                        tla.simd.vmax(exp1, exp8), exp8
                                    )
                                    sc0 = tla.simd.vsel(
                                        tla.simd.vcmps(exp0, 255, op=tla.simd.CMP.EQ),
                                        inv255, sc0,
                                    )
                                    sc1 = tla.simd.vsel(
                                        tla.simd.vcmps(exp1, 255, op=tla.simd.CMP.EQ),
                                        inv255, sc1,
                                    )
                                    tla.simd.vsts(
                                        ep_scale_dense[r * 4 + (col // 32)],
                                        tla.simd.vpack(tla.simd.vpack(sc0)),
                                        dist="ONEPT_B8",
                                    )
                                    tla.simd.vsts(
                                        ep_scale_dense[r * 4 + (col // 32) + 1],
                                        tla.simd.vpack(tla.simd.vpack(sc1)),
                                        dist="ONEPT_B8",
                                    )
                                    expv = tla.simd.vsel(first_group, exp0, exp1)
                                    scv = tla.simd.vsel(first_group, sc0, sc1)
                                    recip = tla.simd.vshls(
                                        tla.simd.vsub(
                                            tla.simd.vdup(254, tl.uint32), scv
                                        ),
                                        23,
                                    )
                                    recip = tla.simd.vsel(
                                        tla.simd.vcmps(expv, 0, op=tla.simd.CMP.EQ),
                                        tla.simd.vdup(0, tl.uint32), recip,
                                    )
                                    nonfinite = tla.simd.vcmps(
                                        expv, 255, op=tla.simd.CMP.EQ
                                    )
                                    recip = tla.simd.vsel(
                                        nonfinite,
                                        tla.simd.vdup(0x7FC00000, tl.uint32),
                                        recip,
                                    )
                                    scaled = tla.simd.vmul(
                                        value, tla.simd.vbitcast(recip, "f32")
                                    )
                                    bounded = tla.simd.vmins(
                                        tla.simd.vmaxs(scaled, -448.0), 448.0
                                    )
                                    fp8v = tla.simd.vcvt(
                                        bounded, tl.float8e4nv, round=tla.simd.ROUND.R
                                    )
                                    words = tla.simd.vsel(
                                        nonfinite,
                                        tla.simd.vdup(0x7F, tl.uint32),
                                        tla.simd.vbitcast(fp8v, "u32"),
                                    )
                                    tla.simd.vsts(
                                        epq_flat[r * 128 + col],
                                        tla.simd.vbitcast(words, "fp8e4nv"),
                                        dist="PK4_B32",
                                    )
                            tla.simd.membar("VST_VLD")
                        if stage_rows > 0:
                            dst_row0 = out_row_base + stage * 128
                            tla.store_ub_to_gm(
                                tla.subview(ep_quant, (0, 0), (stage_rows, 128)),
                                tla.view(
                                    out_fp8
                                    + dst_row0 * out_stride
                                    + n0.to(tl.int64),
                                    (stage_rows, 128),
                                    strides=(out_stride, 1),
                                ),
                            )
                            tla.store_ub_to_gm(
                                tla.subview(
                                    tla.reshape(ep_scale_dense, (128, 4)),
                                    (0, 0),
                                    (stage_rows, 4),
                                ),
                                tla.view(
                                    out_sf
                                    + dst_row0 * out_sf_stride
                                    + n0.to(tl.int64) // 32,
                                    (stage_rows, 4),
                                    strides=(out_sf_stride, 1),
                                ),
                            )
                    tla.sync.block_set_flag(tla.sync.MODE.INTRA, tla.sync.PIPE.MTE3, 3)
        tla.sync.sync_all(True)

    # P6b: all peers finished Linear1 so no rank still reads its `returned`
    # staging input before P8 combine writes overwrite it.
    if (PROFILE_LIMIT == 0) or (PROFILE_LIMIT >= 9):
        with tla.scope.vector():
            pid = tla.program_id(0)
            sub = tla.sub_block_id()
            dev_epoch6 = tla.load_scalar(
                tla.view(flags + EPOCH_SLOT * STRIDE, (1,))
            ).to(tl.int32)
            epoch6 = tl.maximum(host_epoch.to(tl.int32), dev_epoch6 + 1)
            if (pid == 0) & (sub == 0):
                for peer in tla.range(P):
                    if peer != RANK:
                        sh.signal_op(
                            flags + (P6_BASE + RANK) * STRIDE,
                            epoch6,
                            sh.ACLSHMEM_SIGNAL_SET,
                            peer,
                        )
            for peer in tla.range(P):
                if peer != RANK:
                    sh.signal_wait_until(
                        flags + (P6_BASE + peer) * STRIDE,
                        sh.ACLSHMEM_CMP_EQ,
                        epoch6,
                    )
        tla.sync.sync_all(True)

    # ------------------------------------------------------------------
    # P7: AIC Linear2 schedules (shared then routed), BF16 FIX->GM.
    # ------------------------------------------------------------------
    if (PROFILE_LIMIT == 0) or (PROFILE_LIMIT >= 10):
        with tla.scope.cube():
            pid = tla.program_id(0)
            H64 = H.to(tl.int64)
            I_R64 = I_R.to(tl.int64)
            I_S_PAD64 = I_S_PAD.to(tl.int64)
            shared_fp8_ptr = shared_act_fp8
            shared_sf_ptr = shared_act_sf
            total_groups = tla.load_scalar(
                tla.view(mblock_offsets + L, (1,))
            ).to(tl.int32)
            n_m_shared = (B + BM - 1) // BM
            n_n_g2 = (H + BN - 1) // BN
            shared_l2_tasks = S * n_m_shared * n_n_g2
            routed_l2_tasks = total_groups * n_n_g2
            if ROUTED_W4_PACKED:
                for s in tl.static_range(W4_STAGES):
                    # Release one credit per AIV sub-core: AIV0 owns counters
                    # [0,16), AIV1 owns [16,32) on the AIC side.
                    tla.sync.block_set_flag(
                        tla.sync.MODE.INTRA,
                        tla.sync.PIPE.MTE1,
                        W4_BEMPTY_BASE + s,
                    )
                    tla.sync.block_set_flag(
                        tla.sync.MODE.INTRA,
                        tla.sync.PIPE.MTE1,
                        16 + W4_BEMPTY_BASE + s,
                    )
            for task in tla.range(pid, shared_l2_tasks, GRID):
                per_s = n_m_shared * n_n_g2
                s_idx = task // per_s
                rem = task - s_idx * per_s
                mg = rem // n_n_g2
                nb = rem - mg * n_n_g2
                row_start = mg.to(tl.int64) * BM
                rows = tl.minimum(B - row_start.to(tl.int32), BM)
                col0 = nb.to(tl.int32) * BN
                k_dim = I_S_PAD64
                a_stride = I_S_PAD64
                asf_stride = I_S_PAD64 // 32
                k_blocks = I_S_PAD // 32
                a_row_base = (
                    shared_fp8_ptr
                    + s_idx.to(tl.int64) * B_CAP.to(tl.int64) * I_S_PAD64
                    + row_start * I_S_PAD64
                )
                asf_row_base = (
                    shared_sf_ptr
                    + s_idx.to(tl.int64) * B_CAP.to(tl.int64) * (I_S_PAD64 // 32)
                    + row_start * (I_S_PAD64 // 32)
                )
                w_base = (
                    sw2_data + s_idx.to(tl.int64) * I_S_PAD64 * H64
                )
                ws_base = (
                    sw2_scale + s_idx.to(tl.int64) * H64 * k_blocks.to(tl.int64)
                )
                out_base = (
                    shared_out
                    + (s_idx.to(tl.int64) * B_CAP.to(tl.int64) + row_start) * H64
                )
                out_stride = H64
                cols = tl.minimum(H - col0, BN)
                for k_ofs in tla.range(0, k_dim, BK2):
                    k_ofs64 = k_ofs.to(tl.int64)
                    tla.load_gm_to_l1(
                        tla.view(
                            a_row_base + k_ofs64,
                            (rows, BK2),
                            strides=(a_stride, 1),
                        ),
                        l1_a2,
                    )
                    tla.load_gm_to_l1(
                        tla.view(
                            w_base + k_ofs64 * H64 + col0.to(tl.int64),
                            (BK2, cols),
                            strides=(H, 1),
                        ),
                        l1_b2,
                    )
                    tla.load_gm_to_l1_mx_scale(
                        tla.view(
                            asf_row_base + k_ofs64 // 32,
                            (rows, BK2 // 32),
                            strides=(asf_stride, 1),
                        ),
                        l1_sa2,
                    )
                    tla.load_gm_to_l1_mx_scale(
                        tla.view(
                            ws_base
                            + col0.to(tl.int64) * k_blocks.to(tl.int64)
                            + k_ofs64 // 32,
                            (cols, BK2 // 32),
                            strides=(k_blocks, 1),
                        ),
                        l1_sb2,
                    )
                    if k_ofs == 0:
                        tla.cube.mmad_mx(
                            l1_a2, l1_b2, l1_sa2, l1_sb2, acc,
                            transpose_b=False, clear_accum=True,
                        )
                    else:
                        tla.cube.mmad_mx(
                            l1_a2, l1_b2, l1_sa2, l1_sb2, acc,
                            transpose_b=False, clear_accum=False,
                        )
                tla.store_l0c_to_gm(
                    acc,
                    tla.view(
                        out_base + col0.to(tl.int64),
                        (rows, cols),
                        strides=(out_stride, 1),
                    ),
                    tla.FixpipeL0C2GMParams(
                        dma_mode=tla.FixpipeDMAMode.NZ2ND,
                        pre_quant=tla.FixpipePreQuantMode.F322BF16,
                    ),
                )
            w4_seq = tl.full((), 0, tl.int32)
            for task in tla.range(pid, routed_l2_tasks, GRID):
                grp = task // n_n_g2
                nb = task - grp * n_n_g2
                row_start = tla.load_scalar(
                    tla.view(scratch + MAX_MBLOCKS + grp, (1,))
                ).to(tl.int64)
                rows = tla.load_scalar(
                    tla.view(scratch + 2 * MAX_MBLOCKS + grp, (1,))
                ).to(tl.int32)
                expert_idx = tla.load_scalar(
                    tla.view(scratch + grp, (1,))
                ).to(tl.int64)
                col0 = nb.to(tl.int32) * BN
                k_dim = I_R64
                a_stride = I_R64
                asf_stride = I_R64 // 32
                k_blocks = I_R // 32
                a_row_base = act_fp8 + row_start * I_R64
                asf_row_base = act_sf + row_start * (I_R64 // 32)
                ws_base = w2_scale + expert_idx * H64 * k_blocks.to(tl.int64)
                out_base = routed_out + row_start * ROUTED_STRIDE
                out_stride = tl.full((), ROUTED_STRIDE, tl.int64)
                cols = tl.minimum(H - col0, BN)
                if ROUTED_W4_PACKED:
                    for k_ofs in tla.range(0, k_dim, BK2):
                        k_ofs64 = k_ofs.to(tl.int64)
                        stage = w4_seq % W4_STAGES
                        tla.load_gm_to_l1(
                            tla.view(
                                a_row_base + k_ofs64,
                                (rows, BK2),
                                strides=(a_stride, 1),
                            ),
                            l1_a2,
                        )
                        tla.load_gm_to_l1_mx_scale(
                            tla.view(
                                asf_row_base + k_ofs64 // 32,
                                (rows, BK2 // 32),
                                strides=(asf_stride, 1),
                            ),
                            l1_sa2,
                        )
                        tla.load_gm_to_l1_mx_scale(
                            tla.view(
                                ws_base
                                + col0.to(tl.int64) * k_blocks.to(tl.int64)
                                + k_ofs64 // 32,
                                (BN, BK2 // 32),
                                strides=(k_blocks, 1),
                            ),
                            l1_sb2,
                        )
                        tla.sync.block_wait_flag(
                            tla.sync.MODE.INTRA,
                            tla.sync.PIPE.MTE1,
                            W4_BFULL_BASE + stage,
                        )
                        tla.sync.block_wait_flag(
                            tla.sync.MODE.INTRA,
                            tla.sync.PIPE.MTE1,
                            16 + W4_BFULL_BASE + stage,
                        )
                        b_stage = tla.reshape(
                            tla.subview(
                                w4_b,
                                (stage * BK2 * BN,),
                                (BK2 * BN,),
                            ),
                            (BK2 // 32, BN // 16, 16, 32),
                        )
                        # LL tail efficiency: use the smallest 16-row M
                        # class covering this expert group instead of always
                        # running a full M256 Cube tile.
                        if LOW_LATENCY:
                            if k_ofs == 0:
                                if rows <= 16:
                                    tla.cube.mmad_mx(
                                        l1_a2, b_stage, l1_sa2, l1_sb2, acc16,
                                        transpose_b=True, real_m=16,
                                        clear_accum=True,
                                    )
                                else:
                                    if rows <= 128:
                                        tla.cube.mmad_mx(
                                            l1_a2, b_stage, l1_sa2, l1_sb2, acc128,
                                            transpose_b=True, real_m=128,
                                            clear_accum=True,
                                        )
                                    else:
                                        tla.cube.mmad_mx(
                                            l1_a2, b_stage, l1_sa2, l1_sb2, acc,
                                            transpose_b=True, clear_accum=True,
                                        )
                            else:
                                if rows <= 16:
                                    tla.cube.mmad_mx(
                                        l1_a2, b_stage, l1_sa2, l1_sb2, acc16,
                                        transpose_b=True, real_m=16,
                                    )
                                else:
                                    if rows <= 128:
                                        tla.cube.mmad_mx(
                                            l1_a2, b_stage, l1_sa2, l1_sb2, acc128,
                                            transpose_b=True, real_m=128,
                                        )
                                    else:
                                        tla.cube.mmad_mx(
                                            l1_a2, b_stage, l1_sa2, l1_sb2, acc,
                                            transpose_b=True,
                                        )
                        else:
                            if k_ofs == 0:
                                tla.cube.mmad_mx(
                                    l1_a2, b_stage, l1_sa2, l1_sb2, acc,
                                    transpose_b=True, clear_accum=True,
                                )
                            else:
                                tla.cube.mmad_mx(
                                    l1_a2, b_stage, l1_sa2, l1_sb2, acc,
                                    transpose_b=True,
                                )
                        tla.sync.block_set_flag(
                            tla.sync.MODE.INTRA,
                            tla.sync.PIPE.MTE1,
                            W4_BEMPTY_BASE + stage,
                        )
                        tla.sync.block_set_flag(
                            tla.sync.MODE.INTRA,
                            tla.sync.PIPE.MTE1,
                            16 + W4_BEMPTY_BASE + stage,
                        )
                        w4_seq = w4_seq + 1
                    if LOW_LATENCY:
                        if rows <= 16:
                            tla.store_l0c_to_gm(
                                acc16,
                                tla.view(
                                    out_base + col0.to(tl.int64),
                                    (rows, cols),
                                    strides=(out_stride, 1),
                                ),
                                tla.FixpipeL0C2GMParams(
                                    dma_mode=tla.FixpipeDMAMode.NZ2ND,
                                    pre_quant=tla.FixpipePreQuantMode.F322BF16,
                                ),
                            )
                        else:
                            if rows <= 128:
                                tla.store_l0c_to_gm(
                                    acc128,
                                    tla.view(
                                        out_base + col0.to(tl.int64),
                                        (rows, cols),
                                        strides=(out_stride, 1),
                                    ),
                                    tla.FixpipeL0C2GMParams(
                                        dma_mode=tla.FixpipeDMAMode.NZ2ND,
                                        pre_quant=tla.FixpipePreQuantMode.F322BF16,
                                    ),
                                )
                            else:
                                tla.store_l0c_to_gm(
                                    acc,
                                    tla.view(
                                        out_base + col0.to(tl.int64),
                                        (rows, cols),
                                        strides=(out_stride, 1),
                                    ),
                                    tla.FixpipeL0C2GMParams(
                                        dma_mode=tla.FixpipeDMAMode.NZ2ND,
                                        pre_quant=tla.FixpipePreQuantMode.F322BF16,
                                    ),
                                )
                    else:
                        tla.store_l0c_to_gm(
                            acc,
                            tla.view(
                                out_base + col0.to(tl.int64),
                                (rows, cols),
                                strides=(out_stride, 1),
                            ),
                            tla.FixpipeL0C2GMParams(
                                dma_mode=tla.FixpipeDMAMode.NZ2ND,
                                pre_quant=tla.FixpipePreQuantMode.F322BF16,
                            ),
                        )
                else:
                    w_base = w2_data + expert_idx * I_R64 * H64
                    for k_ofs in tla.range(0, k_dim, BK2):
                        k_ofs64 = k_ofs.to(tl.int64)
                        tla.load_gm_to_l1(
                            tla.view(
                                a_row_base + k_ofs64,
                                (rows, BK2),
                                strides=(a_stride, 1),
                            ),
                            l1_a2,
                        )
                        tla.load_gm_to_l1(
                            tla.view(
                                w_base + k_ofs64 * H64 + col0.to(tl.int64),
                                (BK2, cols),
                                strides=(H, 1),
                            ),
                            l1_b2,
                        )
                        tla.load_gm_to_l1_mx_scale(
                            tla.view(
                                asf_row_base + k_ofs64 // 32,
                                (rows, BK2 // 32),
                                strides=(asf_stride, 1),
                            ),
                            l1_sa2,
                        )
                        tla.load_gm_to_l1_mx_scale(
                            tla.view(
                                ws_base
                                + col0.to(tl.int64) * k_blocks.to(tl.int64)
                                + k_ofs64 // 32,
                                (cols, BK2 // 32),
                                strides=(k_blocks, 1),
                            ),
                            l1_sb2,
                        )
                        if k_ofs == 0:
                            tla.cube.mmad_mx(
                                l1_a2, l1_b2, l1_sa2, l1_sb2, acc,
                                transpose_b=False, clear_accum=True,
                            )
                        else:
                            tla.cube.mmad_mx(
                                l1_a2, l1_b2, l1_sa2, l1_sb2, acc,
                                transpose_b=False, clear_accum=False,
                            )
                    tla.store_l0c_to_gm(
                        acc,
                        tla.view(
                            out_base + col0.to(tl.int64),
                            (rows, cols),
                            strides=(out_stride, 1),
                        ),
                        tla.FixpipeL0C2GMParams(
                            dma_mode=tla.FixpipeDMAMode.NZ2ND,
                            pre_quant=tla.FixpipePreQuantMode.F322BF16,
                        ),
                    )
        if ROUTED_W4_PACKED:
            with tla.scope.vector():
                pid = tla.program_id(0)
                sub = tla.sub_block_id()
                half = sub.to(tl.int64)
                H64 = H.to(tl.int64)
                I_R64 = I_R.to(tl.int64)
                total_groups = tla.load_scalar(
                    tla.view(mblock_offsets + L, (1,))
                ).to(tl.int32)
                n_n_g2 = H // BN
                routed_l2_tasks = total_groups * n_n_g2
                W4_HALF_KB: tl.constexpr = BK2 // 64
                W4_OUT_BYTES: tl.constexpr = W4_HALF_KB * BN * 32
                W4_GROUPS: tl.constexpr = (W4_HALF_KB * BN * 16) // 512
                w4_seq = tl.full((), 0, tl.int32)
                for task in tla.range(pid, routed_l2_tasks, GRID):
                    grp = task // n_n_g2
                    nb = task - grp * n_n_g2
                    expert_idx = tla.load_scalar(
                        tla.view(scratch + grp, (1,))
                    ).to(tl.int64)
                    col0 = nb.to(tl.int64) * BN
                    w_base = w2_data + expert_idx * (I_R64 * H64 // 2)
                    for k_ofs in tla.range(0, I_R, BK2):
                        stage = w4_seq % W4_STAGES
                        tla.sync.block_wait_flag(
                            tla.sync.MODE.INTRA,
                            tla.sync.PIPE.MTE3,
                            W4_BEMPTY_BASE + stage,
                        )
                        k_block_base = (k_ofs // 32).to(tl.int64) + half * W4_HALF_KB
                        src_base = (
                            w_base
                            + k_block_base * (H64 * 16)
                            + col0 * 16
                        )
                        tla.load_gm_to_ub(
                            tla.view(
                                src_base,
                                (W4_HALF_KB, BN * 16),
                                strides=(H64 * 16, 1),
                            ),
                            tla.reshape(
                                w4_packed_ub,
                                (W4_HALF_KB, BN * 16),
                            ),
                        )
                        with tla.scope.simd():
                            shifts = tla.simd.vbitcast(
                                tla.simd.vdup(4, "u16"), "i8"
                            )
                            mag_mask = tla.simd.vdup(0x9c, "u8")
                            for group in tla.range(W4_GROUPS):
                                for lane4 in tl.static_range(4):
                                    chunk = group * 4 + lane4
                                    raw = tla.simd.vbitcast(
                                        tla.simd.vlds(
                                            w4_packed_ub[chunk * 128],
                                            dist="US_B8",
                                        ),
                                        "i8",
                                    )
                                    shifted = tla.simd.vshrs(
                                        tla.simd.vshl(raw, shifts), 2
                                    )
                                    lanes = tla.simd.vbitcast(
                                        shifted, "u8"
                                    )
                                    bits = tla.simd.vand(
                                        lanes, mag_mask
                                    )
                                    fp8 = tla.simd.vbitcast(
                                        bits, "fp8e4nv"
                                    )
                                    tla.simd.vsts(
                                        w4_decoded_ub[chunk * 256],
                                        fp8,
                                        dist="NORM_B8",
                                    )
                        dst_off = (
                            stage * (BK2 * BN)
                            + half * W4_OUT_BYTES
                        )
                        tla.copy_ub_to_l1(
                            tla.subview(
                                w4_decoded_ub,
                                (0,),
                                (W4_OUT_BYTES,),
                            ),
                            tla.subview(
                                w4_b,
                                (dst_off,),
                                (W4_OUT_BYTES,),
                            ),
                        )
                        tla.sync.block_set_flag(
                            tla.sync.MODE.INTRA,
                            tla.sync.PIPE.MTE3,
                            W4_BFULL_BASE + stage,
                        )
                        w4_seq = w4_seq + 1
                for s in tl.static_range(W4_STAGES):
                    tla.sync.block_wait_flag(
                        tla.sync.MODE.INTRA,
                        tla.sync.PIPE.MTE3,
                        W4_BEMPTY_BASE + s,
                    )
        tla.sync.sync_all(True)

    # ------------------------------------------------------------------
    # P8: AIV1 direct combine push into source ranks' `returned` buffer
    #     row = k * B_CAP + token (AscendC get_combine_m_idx layout).
    # ------------------------------------------------------------------
    if (PROFILE_LIMIT == 0) or (PROFILE_LIMIT >= 11):
        with tla.scope.vector():
            pid = tla.program_id(0)
            sub = tla.sub_block_id()
            vpid = pid * 2 + sub
            H64 = H.to(tl.int64)
            B_CAP64 = B_CAP.to(tl.int64)
            total_rows = tla.load_scalar(
                tla.view(expert_offsets + L, (1,))
            ).to(tl.int64)
            for r in tla.range(vpid, total_rows.to(tl.int32), GRID_V):
                r64 = r.to(tl.int64)
                packed = tla.load_scalar(
                    tla.view(slot_table + r64, (1,))
                ).to(tl.int32)
                src = ((packed >> 24) & 0xFF).to(tl.int32)
                route_slot = (packed & 0xFFFFFF).to(tl.int64)
                token = route_slot // K
                k_idx = route_slot - token * K
                if LOW_LATENCY:
                    # LL packed combine layout: active rows occupy the compact
                    # [token*K + k] prefix instead of K strided banks.
                    combine_row = token * K + k_idx
                else:
                    combine_row = k_idx * B_CAP64 + token
                remote_u8 = dl.symm_at(returned_u8, src)
                src_row = routed_out_u8 + r64 * ROUTED_STRIDE * 2
                dst_row = remote_u8 + combine_row * H64 * 2
                for col in tla.range(0, H, 8192):
                    n = tl.minimum(8192, H - col)
                    c64 = col.to(tl.int64)
                    tla.load_gm_to_ub(
                        tla.view(src_row + c64 * 2, (n * 2,)),
                        tla.subview(copy_u8, (0,), (n * 2,)),
                    )
                    tla.store_ub_to_gm(
                        tla.subview(copy_u8, (0,), (n * 2,)),
                        tla.view(dst_row + c64 * 2, (n * 2,)),
                        tla.StoreUB2GMParams(
                            l2_cache_ctrl=tla.StoreL2CachePolicy.NOTALLOC_CLEAN
                        ),
                    )
            for peer in tla.range(P):
                if peer != RANK:
                    sh.quiet_lowlevel(
                        peer, transport=sh.ACLSHMEM_TRANSPORT_UDMA
                    )
            sh.quiet_lowlevel(transport=sh.ACLSHMEM_TRANSPORT_MTE)
        tla.sync.sync_all(True)

    if (PROFILE_LIMIT == 0) or (PROFILE_LIMIT >= 12):
        with tla.scope.vector():
            pid = tla.program_id(0)
            sub = tla.sub_block_id()
            dev_epoch8 = tla.load_scalar(
                tla.view(flags + EPOCH_SLOT * STRIDE, (1,))
            ).to(tl.int32)
            epoch8 = tl.maximum(host_epoch.to(tl.int32), dev_epoch8 + 1)
            if (pid == 0) & (sub == 0):
                for peer in tla.range(P):
                    if peer != RANK:
                        sh.signal_op(
                            flags + (2 * P + RANK) * STRIDE,
                            epoch8,
                            sh.ACLSHMEM_SIGNAL_SET,
                            peer,
                        )
            for peer in tla.range(P):
                if peer != RANK:
                    sh.signal_wait_until(flags + (2 * P + peer) * STRIDE, sh.ACLSHMEM_CMP_EQ, epoch8)
        tla.sync.sync_all(True)

    # ------------------------------------------------------------------
    # P9: Reduce (both AIV sub-blocks), fixed route-slot accumulation order.
    # ------------------------------------------------------------------
    if (PROFILE_LIMIT == 0) or (PROFILE_LIMIT >= 13):
        with tla.scope.vector():
            pid = tla.program_id(0)
            sub = tla.sub_block_id()
            vpid = pid * 2 + sub
            dev_epoch9 = tla.load_scalar(
                tla.view(flags + EPOCH_SLOT * STRIDE, (1,))
            ).to(tl.int32)
            epoch9 = tl.maximum(host_epoch.to(tl.int32), dev_epoch9 + 1)
            chain9 = tl.full((), 0, tl.int32)
            for peer in tla.range(P):
                if peer != RANK:
                    tok9 = sh.signal_wait_until(
                        flags + (2 * P + peer) * STRIDE,
                        sh.ACLSHMEM_CMP_EQ,
                        epoch9,
                    )
                    chain9 = dl.consume_token(chain9, tok9)
            ret_bf = dl.consume_token(returned, chain9)
            shared_out_ptr = dl.consume_token(shared_out, chain9)
            out_y_ptr = out_y
            H64 = H.to(tl.int64)
            B_CAP64 = B_CAP.to(tl.int64)
            for b in tla.range(vpid, B, GRID_V):
                b64 = b.to(tl.int64)
                for c0 in tla.range(0, H, RED_CHUNK):
                    c064 = c0.to(tl.int64)
                    n = tl.minimum(RED_CHUNK, H - c0)
                    nvec = n // 64
                    with tla.scope.simd():
                        zv = tla.simd.vdup(0.0, tl.float32)
                        for vi in tla.range(nvec):
                            tla.simd.vsts(
                                red_acc_ub[vi * 64],
                                zv,
                                dist="NORM_B32",
                            )
                        tla.simd.membar("VST_VLD")
                    for k in tla.range(K):
                        expert = tla.load_scalar(
                            tla.view(topk_idx + b64 * K + k, (1,))
                        ).to(tl.int32)
                        if expert >= 0:
                            if LOW_LATENCY:
                                combine_row = b64 * K + k.to(tl.int64)
                            else:
                                combine_row = (
                                    k.to(tl.int64) * B_CAP64 + b64
                                )
                            tla.load_gm_to_ub(
                                tla.view(
                                    ret_bf + combine_row * H64 + c064,
                                    (n,),
                                ),
                                tla.subview(
                                    red_row_ub, (0,), (n,)
                                ),
                            )
                            w_scalar = tl.full((), 1.0, tl.float32)
                            if TOPK_WEIGHTS_TYPE == 0:
                                w_scalar = tla.load_scalar(
                                    tla.view(
                                        topk_weights + b64 * K + k, (1,)
                                    )
                                ).to(tl.float32)
                            with tla.scope.simd():
                                for vi in tla.range(nvec):
                                    acc_v = tla.simd.vlds(
                                        red_acc_ub[vi * 64]
                                    )
                                    row_bf = tla.simd.vlds(
                                        red_row_ub[vi * 64],
                                        dist="UNPK_B16",
                                    )
                                    row_f = tla.simd.vcvt(
                                        row_bf, tl.float32
                                    )
                                    row_f = tla.simd.vmuls(
                                        row_f, w_scalar
                                    )
                                    acc_v = tla.simd.vadd(
                                        acc_v, row_f
                                    )
                                    tla.simd.vsts(
                                        red_acc_ub[vi * 64],
                                        acc_v,
                                        dist="NORM_B32",
                                    )
                                tla.simd.membar("VST_VLD")
                    if SCALE_ROUTED:
                        with tla.scope.simd():
                            for vi in tla.range(nvec):
                                acc_v = tla.simd.vlds(
                                    red_acc_ub[vi * 64]
                                )
                                acc_v = tla.simd.vmuls(
                                    acc_v, routed_scale
                                )
                                tla.simd.vsts(
                                    red_acc_ub[vi * 64],
                                    acc_v,
                                    dist="NORM_B32",
                                )
                            tla.simd.membar("VST_VLD")
                    for s in tla.range(S):
                        s_row = s.to(tl.int64) * B_CAP64 + b64
                        tla.load_gm_to_ub(
                            tla.view(
                                shared_out_ptr + s_row * H64 + c064,
                                (n,),
                            ),
                            tla.subview(red_row_ub, (0,), (n,)),
                        )
                        with tla.scope.simd():
                            for vi in tla.range(nvec):
                                acc_v = tla.simd.vlds(
                                    red_acc_ub[vi * 64]
                                )
                                row_bf = tla.simd.vlds(
                                    red_row_ub[vi * 64],
                                    dist="UNPK_B16",
                                )
                                row_f = tla.simd.vcvt(
                                    row_bf, tl.float32
                                )
                                acc_v = tla.simd.vadd(acc_v, row_f)
                                tla.simd.vsts(
                                    red_acc_ub[vi * 64],
                                    acc_v,
                                    dist="NORM_B32",
                                )
                            tla.simd.membar("VST_VLD")
                    with tla.scope.simd():
                        for vi in tla.range(nvec):
                            acc_v = tla.simd.vlds(
                                red_acc_ub[vi * 64]
                            )
                            acc_bf = tla.simd.vcvt(
                                acc_v,
                                tl.bfloat16,
                                round=tla.simd.ROUND.R,
                                sat=False,
                            )
                            tla.simd.vsts(
                                red_out_ub[vi * 64],
                                acc_bf,
                                dist="PK_B32",
                            )
                        tla.simd.membar("VST_VLD")
                    tla.store_ub_to_gm(
                        tla.subview(red_out_ub, (0,), (n,)),
                        tla.view(
                            out_y_ptr + b64 * H64 + c064, (n,)
                        ),
                    )
            sh.quiet_lowlevel(transport=sh.ACLSHMEM_TRANSPORT_MTE)
        tla.sync.sync_all(True)

    # ------------------------------------------------------------------
    # P10: phase1-finished cross-rank join + persistent epoch commit.
    # ------------------------------------------------------------------
    if (PROFILE_LIMIT == 0) or (PROFILE_LIMIT >= 14):
        with tla.scope.vector():
            pid = tla.program_id(0)
            sub = tla.sub_block_id()
            dev_epoch10 = tla.load_scalar(
                tla.view(flags + EPOCH_SLOT * STRIDE, (1,))
            ).to(tl.int32)
            epoch10 = tl.maximum(host_epoch.to(tl.int32), dev_epoch10 + 1)
            if (pid == 0) & (sub == 0):
                for peer in tla.range(P):
                    if peer != RANK:
                        sh.signal_op(
                            flags + (P1_BASE + RANK) * STRIDE,
                            epoch10,
                            sh.ACLSHMEM_SIGNAL_SET,
                            peer,
                        )
            for peer in tla.range(P):
                if peer != RANK:
                    sh.signal_wait_until(flags + (P1_BASE + peer) * STRIDE, sh.ACLSHMEM_CMP_EQ, epoch10)
            if (pid == 0) & (sub == 0):
                sh.signal_op(
                    flags + EPOCH_SLOT * STRIDE,
                    epoch10,
                    sh.ACLSHMEM_SIGNAL_SET,
                    RANK,
                )
                sh.quiet_lowlevel(transport=sh.ACLSHMEM_TRANSPORT_MTE)
        tla.sync.sync_all(True)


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
        worker_config=None,
    ):
        import torch

        self.cfg = cfg
        self.weights = weights
        self.buffer = buffer
        if worker_config is None:
            self.worker_config = FusedWorkerConfig()
        elif isinstance(worker_config, FusedWorkerConfig):
            self.worker_config = worker_config
        else:
            raise TypeError("worker_config must be a FusedWorkerConfig or None")
        buffer.check_geometry(cfg)
        if weights is None or not getattr(weights, "has_routed", False):
            raise ValueError("FusedMegaMoEPlan requires prepared routed weights")
        weights.validate()
        if int(weights.num_routed) != int(cfg.L):
            raise ValueError("configuration L differs from prepared routed weights")
        w1_e, w1_k, w1_n = weight_logical_shape(weights.w1_data, weights.routed_format)
        w2_e, w2_k, w2_n = weight_logical_shape(weights.w2_data, weights.routed_format)
        if w1_e != int(cfg.L) or w2_e != int(cfg.L):
            raise ValueError("prepared routed weight expert count mismatch")
        if w1_k != int(cfg.H) or w2_n != int(cfg.H):
            raise ValueError("configuration H differs from prepared routed weights")
        if w1_n // 2 != int(cfg.I):
            raise ValueError("configuration I differs from prepared routed weights")
        self._routed_w4_packed = weights.routed_format == "fp4_packed"
        if self._routed_w4_packed:
            if weights.shared_format == "fp4_packed":
                raise NotImplementedError(
                    "native fp4_packed shared weights are not supported by the "
                    "fused Triton kernel; use shared_format='fp8'"
                )
            if int(cfg.H) % 256 or int(cfg.I) % 128:
                raise ValueError(
                    "native packed W4 requires H%256==0 and I%128==0 for the "
                    "N256 Weight4BitnZ tile stream"
                )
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
        inter_s_pad = ((inter_s + 127) // 128) * 128
        self._inter_s_pad = inter_s_pad
        self._tile_bn = 256
        self.use_parallel_scatter = bool(int(cfg.B_cap) * int(cfg.K) > 256)

        def _pick_bk(k_dim: int) -> int:
            for candidate in (256, 128, 64):
                if k_dim % candidate == 0:
                    return candidate
            return 64

        # GMM1 K=H; the unified Linear2 phase uses a common BK dividing both
        # routed I and padded shared I_s.
        if self._routed_w4_packed:
            # One shared W4 B ring serves Linear1 and Linear2 (the kernel sizes
            # the ring from BK1), so both projections use a common 128/256 BK
            # that also divides padded shared K for shared W8A8 GMM2.
            w4_bk = 0
            for candidate in (256, 128):
                if (
                    hidden % candidate == 0
                    and inter % candidate == 0
                    and (int(cfg.S) == 0 or inter_s_pad % candidate == 0)
                ):
                    w4_bk = candidate
                    break
            if w4_bk == 0:
                raise ValueError(
                    "native packed W4 requires a common BK in {128,256} dividing "
                    f"H={hidden}, I={inter}, I_s_pad={inter_s_pad}"
                )
            self._tile_bk_g1 = w4_bk
            self._tile_bk_g2 = w4_bk
            self._tile_bk_s2 = w4_bk
            self._tile_bk = w4_bk
        else:
            self._tile_bk_g1 = _pick_bk(hidden)
            g2_gcd = math.gcd(inter, inter_s_pad) if int(cfg.S) > 0 else inter
            self._tile_bk_g2 = _pick_bk(g2_gcd)
            self._tile_bk_s2 = self._tile_bk_g2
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
            if inter_s_pad == inter_s:
                self._sw1_data = weights.shared_w1_data
                self._sw1_scale = weights.shared_w1_scale
            else:
                # Pad the shared gate/up weight halves independently to the
                # N128 tile multiple (zero-filled tails + neutral scales).
                pad_w1 = torch.zeros(
                    (int(cfg.S), hidden, 2 * inter_s_pad),
                    dtype=torch.float8_e4m3fn,
                    device=device,
                )
                pad_w1[:, :, :inter_s].copy_(
                    weights.shared_w1_data[:, :, :inter_s]
                )
                pad_w1[:, :, inter_s_pad:inter_s_pad + inter_s].copy_(
                    weights.shared_w1_data[:, :, inter_s:2 * inter_s]
                )
                pad_w1_scale = torch.zeros(
                    (int(cfg.S), 2 * inter_s_pad, hidden // 32),
                    dtype=torch.uint8,
                    device=device,
                )
                pad_w1_scale[:, :inter_s, :].copy_(
                    weights.shared_w1_scale[:, :inter_s, :]
                )
                pad_w1_scale[
                    :, inter_s_pad:inter_s_pad + inter_s, :
                ].copy_(weights.shared_w1_scale[:, inter_s:2 * inter_s, :])
                self._sw1_data = pad_w1
                self._sw1_scale = pad_w1_scale
            if inter_s_pad == inter_s:
                self._sw2_data = weights.shared_w2_data
                self._sw2_scale = weights.shared_w2_scale
            else:
                # Pad the shared GMM2 K axis to the N128 tile multiple once
                # here (prepared-weight setup, outside the forward launch).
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
        self.slot_table = empty((max_rows,), torch.int32)
        # Internal diagnostic phase cutoff for the benchmark phase-breakdown
        # script. 0 runs the complete fused kernel; 1..14 stop after the
        # corresponding phase boundary (all ranks must use the same value).
        self._profile_limit = 0
        self._total_flag_slots = int(buffer.flags.numel()) // 16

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
        self._worker_layout = self.worker_config.resolve(
            P=int(cfg.P), grid=self._grid
        )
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

    @property
    def worker_layout(self) -> ResolvedWorkerLayout:
        """Resolved per-module worker counts/selectors for this plan."""
        return self._worker_layout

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
        # Symmetric input staging aliases (zero-copy views of `returned`):
        # [x_fp8 (B*H bytes)] [x_sf] [topk_idx int32] [topk_weights fp32].
        hidden_i = int(hidden)
        topk_i = int(cfg.K)
        ret_u8 = buffer.returned.view(torch.uint8).flatten()
        off_sf = ((batch * hidden_i + 31) // 32) * 32
        off_idx = ((off_sf + batch * (hidden_i // 32) + 127) // 128) * 128
        off_w = ((off_idx + batch * topk_i * 4 + 127) // 128) * 128
        x_stage_len = max(batch * hidden_i, 1)
        sf_stage_len = max(batch * (hidden_i // 32), 1)
        idx_stage_bytes = max(batch * topk_i * 4, 4)
        w_stage_bytes = max(batch * topk_i * 4, 4)
        staging_fp8 = ret_u8[:x_stage_len].view(torch.float8_e4m3fn)
        staging_sf = ret_u8[off_sf:off_sf + sf_stage_len]
        staging_idx = ret_u8[off_idx:off_idx + idx_stage_bytes].view(torch.int32)
        staging_w = ret_u8[off_w:off_w + w_stage_bytes].view(torch.float32)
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
            self.slot_table,
            ts_ptr,
            staging_fp8,
            ret_u8[:x_stage_len],
            staging_sf,
            staging_idx,
            staging_w,
            buffer.recv_x.view(torch.uint8).flatten(),
            ret_u8,
            self.routed_out.view(torch.uint8).flatten(),
            batch,
            hidden,
            int(cfg.I),
            int(cfg.shared_intermediate),
            int(self._inter_s_pad),
            int(cfg.B_cap),
            int(cfg.S),
            epoch,
            limit,
            routed_scale,
            add_stats,
            int(self._total_flag_slots),
            TOPK_WEIGHTS_TYPE=int(cfg.topk_weights_type),
            SCALE_ROUTED=bool(routed_scale != 1.0),
            RANK=int(buffer.rank),
            P=int(cfg.P),
            L=int(cfg.L),
            K=int(cfg.K),
            BF16_INPUT=bool(bf16_input),
            GRID=int(self._grid),
            BM=256,
            BN=256,
            BK1=int(self._tile_bk_g1),
            BK2=int(self._tile_bk_g2),
            ROUTED_STRIDE=int(self._routed_out_cols),
            MAX_MBLOCKS=int(buffer.max_mblocks),
            TIMING=timing,
            PROFILE_LIMIT=int(getattr(self, "_profile_limit", 0)),
            ROUTED_W4_PACKED=bool(self._routed_w4_packed),
            LOW_LATENCY=bool(getattr(self.cfg, "low_latency", True)),
        )
        return out

    run = forward
