# Copyright (c) 2026, DeepEP contributors
"""Dispatch module: pack source rows into buckets and ship them with UDMA.

Layout contract (matches ``layout.py`` golden):

* Source rows are packed in ``(dst_rank, local_expert)`` bucket order using
  ``metadata.bucket_routes``.
* Remote buckets are written with explicit UDMA ``putmem_nbi_lowlevel`` to the
  destination's symmetric ``recv_x / recv_sf / recv_w`` at
  ``metadata.send_dest_offsets``;
  the destination receive layout is ``[local_expert][source_rank]``.
* Self traffic uses local MTE copies; UDMA never targets self.
* Each peer is drained with ``quiet_lowlevel(peer, UDMA)`` before its ready
  signal slot is set to the current epoch.
"""

from __future__ import annotations

from dataclasses import dataclass

import triton
import triton.language as tl
import triton_dist.language as dl
from triton_dist.language.extra import libshmem_device as sh

from ..buffer import SIGNAL_STRIDE, STAGE_DISPATCH

UDMA_MAX_BYTES = 256 * 1024 * 1024


@triton.jit(do_not_specialize=["num_slots", "H", "K"])
def _dispatch_pack_kernel(
    x,
    x_sf,
    route_w,
    bucket_routes,
    packed_x,
    packed_sf,
    packed_w,
    num_slots,
    H,
    K,
    HAS_ROUTE_W: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < num_slots
    slot = tl.load(bucket_routes + rows, mask=row_mask, other=0).to(tl.int64)
    token = slot // K
    rows64 = rows.to(tl.int64)
    cols = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    col_mask = cols < H
    mask = row_mask[:, None] & col_mask[None, :]
    values = tl.load(
        x + token[:, None] * H + cols[None, :],
        mask=mask,
        other=0.0,
    )
    tl.store(
        packed_x + rows64[:, None] * H + cols[None, :],
        values,
        mask=mask,
    )

    G: tl.constexpr = BLOCK_H // 32
    sf_cols = pid_h * G + tl.arange(0, G)
    sf_total = H // 32
    sf_mask = row_mask[:, None] & (sf_cols[None, :] < sf_total)
    sf_values = tl.load(
        x_sf + token[:, None] * sf_total + sf_cols[None, :],
        mask=sf_mask,
        other=0,
    )
    tl.store(
        packed_sf + rows64[:, None] * sf_total + sf_cols[None, :],
        sf_values,
        mask=sf_mask,
    )

    if HAS_ROUTE_W:
        if pid_h == 0:
            weights = tl.load(route_w + slot, mask=row_mask, other=0.0).to(tl.float32)
            tl.store(packed_w + rows64, weights, mask=row_mask)


@triton.jit(do_not_specialize=["epoch"])
def _dispatch_send_kernel(
    packed_x,
    packed_sf,
    packed_w,
    recv_x,
    recv_sf,
    recv_w,
    send_counts,
    bucket_offsets,
    send_dest_offsets,
    flags,
    epoch,
    rank: tl.constexpr,
    P: tl.constexpr,
    L: tl.constexpr,
    H: tl.constexpr,
    SF_COLS: tl.constexpr,
    FLAG_BASE: tl.constexpr,
    SIGNAL_STRIDE: tl.constexpr,
    HAS_ROUTE_W: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_SF: tl.constexpr,
    ROW_CHUNK: tl.constexpr,
    MAX_X_ELEMS: tl.constexpr,
    MAX_SF_ELEMS: tl.constexpr,
    MAX_W_ELEMS: tl.constexpr,
):
    dst = tl.program_id(0)
    if dst != rank:
        # Scalar UDMA posting avoids high-level putmem_nbi's UB/MTE3 staging
        # event IDs colliding with Triton pipeline event tokens.
        # putmem_nbi only supports integer/float16/bfloat16 pointer element
        # types on Ascend; reinterpret fp8 payloads as raw bytes for UDMA.
        recv_x_u8 = recv_x.to(tl.pointer_type(tl.uint8))
        packed_x_u8 = packed_x.to(tl.pointer_type(tl.uint8))
        for le in range(L):
            b = dst * L + le
            count = tl.load(send_counts + b).to(tl.int64)
            if count > 0:
                src_row = tl.load(bucket_offsets + b).to(tl.int64)
                dst_row = tl.load(send_dest_offsets + b).to(tl.int64)
                elem_x = count * H
                for off in range(0, elem_x, MAX_X_ELEMS):
                    n = tl.minimum(elem_x - off, MAX_X_ELEMS)
                    sh.putmem_nbi_lowlevel(
                        recv_x_u8 + dst_row * H + off,
                        packed_x_u8 + src_row * H + off,
                        n.to(tl.int32),
                        dst,
                        transport=sh.ACLSHMEM_TRANSPORT_UDMA,
                    )
                elem_sf = count * SF_COLS
                for off in range(0, elem_sf, MAX_SF_ELEMS):
                    n = tl.minimum(elem_sf - off, MAX_SF_ELEMS)
                    sh.putmem_nbi_lowlevel(
                        recv_sf + dst_row * SF_COLS + off,
                        packed_sf + src_row * SF_COLS + off,
                        n.to(tl.int32),
                        dst,
                        transport=sh.ACLSHMEM_TRANSPORT_UDMA,
                    )
                if HAS_ROUTE_W:
                    for off in range(0, count, MAX_W_ELEMS):
                        n = tl.minimum(count - off, MAX_W_ELEMS)
                        sh.putmem_nbi_lowlevel(
                            recv_w + dst_row + off,
                            packed_w + src_row + off,
                            (n * 4).to(tl.int32),
                            dst,
                            transport=sh.ACLSHMEM_TRANSPORT_UDMA,
                        )
        sh.quiet_lowlevel(dst, transport=sh.ACLSHMEM_TRANSPORT_UDMA)
        dl.notify(
            flags + (FLAG_BASE + rank) * SIGNAL_STRIDE,
            dst,
            signal=epoch,
            sig_op="set",
        )
    else:
        for le in range(L):
            b = rank * L + le
            count = tl.load(send_counts + b).to(tl.int32)
            if count > 0:
                src_row = tl.load(bucket_offsets + b).to(tl.int64)
                dst_row = tl.load(send_dest_offsets + b).to(tl.int64)
                for r0 in range(0, count, ROW_CHUNK):
                    rr = r0 + tl.arange(0, ROW_CHUNK)
                    rmask = rr < count
                    src_rows = src_row + rr.to(tl.int64)
                    dst_rows = dst_row + rr.to(tl.int64)
                    for c0 in range(0, H, BLOCK_H):
                        cols = c0 + tl.arange(0, BLOCK_H)
                        mask = rmask[:, None] & (cols[None, :] < H)
                        values = tl.load(
                            packed_x + src_rows[:, None] * H + cols[None, :],
                            mask=mask,
                            other=0.0,
                        )
                        tl.store(
                            recv_x + dst_rows[:, None] * H + cols[None, :],
                            values,
                            mask=mask,
                        )
                    for s0 in range(0, SF_COLS, BLOCK_SF):
                        scols = s0 + tl.arange(0, BLOCK_SF)
                        smask = rmask[:, None] & (scols[None, :] < SF_COLS)
                        values = tl.load(
                            packed_sf + src_rows[:, None] * SF_COLS + scols[None, :],
                            mask=smask,
                            other=0,
                        )
                        tl.store(
                            recv_sf + dst_rows[:, None] * SF_COLS + scols[None, :],
                            values,
                            mask=smask,
                        )
                if HAS_ROUTE_W:
                    for i in range(0, count):
                        value = tl.load(packed_w + src_row + i)
                        tl.store(recv_w + dst_row + i, value)
        sh.quiet_lowlevel(transport=sh.ACLSHMEM_TRANSPORT_MTE)


@triton.jit(do_not_specialize=["epoch"])
def _dispatch_wait_kernel(
    flags,
    recv_x,
    recv_sf,
    recv_w,
    sink,
    epoch,
    rank: tl.constexpr,
    P: tl.constexpr,
    FLAG_BASE: tl.constexpr,
    SIGNAL_STRIDE: tl.constexpr,
    HAS_ROUTE_W: tl.constexpr,
):
    chain = tl.full((), 0, tl.int32)
    for peer in range(P):
        if peer != rank:
            token = dl.wait(
                flags + (FLAG_BASE + peer) * SIGNAL_STRIDE,
                1,
                "sys",
                "acquire",
                waitValue=epoch,
            )
            chain = dl.consume_token(chain, token)
    # consume_token lowering does not accept fp8e4nv pointers; reinterpret the
    # fp8 payload as raw bytes for the dependency token and sink load.
    recv_x_u8 = recv_x.to(tl.pointer_type(tl.uint8))
    xp = dl.consume_token(recv_x_u8, chain)
    sp = dl.consume_token(recv_sf, chain)
    tl.store(sink + 0, tl.load(xp).to(tl.float32))
    tl.store(sink + 1, tl.load(sp).to(tl.float32))
    if HAS_ROUTE_W:
        wp = dl.consume_token(recv_w, chain)
        tl.store(sink + 2, tl.load(wp).to(tl.float32))


@dataclass
class DispatchResult:
    recv_x: object
    recv_sf: object
    recv_w: object
    epoch: int
    metadata: object


class DispatchModule:
    """Pack + UDMA dispatch into this rank's symmetric receive buffers."""

    def __init__(self, cfg, buffer):
        self.cfg = cfg
        self.buffer = buffer
        buffer.check_geometry(cfg)
        import torch

        device = buffer.device
        h = int(cfg.H)
        max_slots = int(cfg.B_cap) * int(cfg.K)
        self.packed_x = torch.empty((max_slots, h), dtype=torch.float8_e4m3fn, device=device)
        self.packed_sf = torch.empty(
            (max_slots, h // 32), dtype=torch.uint8, device=device
        )
        self.packed_w = torch.empty((max_slots,), dtype=torch.float32, device=device)
        self.sync_sink = torch.empty((4,), dtype=torch.float32, device=device)

    def run(
        self,
        x,
        x_sf,
        metadata,
        route_w=None,
        *,
        epoch: int | None = None,
    ) -> DispatchResult:
        import torch

        cfg = self.cfg
        buffer = self.buffer
        if not isinstance(x, torch.Tensor) or x.dtype != torch.float8_e4m3fn:
            raise TypeError("x must be a contiguous float8_e4m3fn tensor")
        if x.ndim != 2:
            raise ValueError(f"x must be 2D [B,H], got shape {tuple(x.shape)}")
        batch, hidden = (int(v) for v in x.shape)
        if hidden != int(cfg.H):
            raise ValueError(f"x H={hidden} differs from config H={cfg.H}")
        if batch < 0 or batch > int(cfg.B_cap):
            raise ValueError(f"batch {batch} exceeds B_cap={cfg.B_cap}")
        if x.device != buffer.device or not x.is_contiguous():
            raise ValueError("x must be contiguous on the buffer device")

        if not isinstance(x_sf, torch.Tensor):
            raise TypeError("x_sf must be a torch.Tensor")
        if x_sf.device != buffer.device or not x_sf.is_contiguous():
            raise ValueError("x_sf must be contiguous on the buffer device")
        if x_sf.dtype == torch.int16:
            if hidden % 64 or tuple(x_sf.shape) != (batch, hidden // 64):
                raise ValueError(
                    f"packed int16 x_sf must be [{batch},{hidden // 64}], got {tuple(x_sf.shape)}"
                )
            x_sf = x_sf.view(torch.uint8).reshape(batch, hidden // 32)
        elif x_sf.dtype != torch.uint8:
            raise TypeError(f"x_sf must be uint8 E8M0 or packed int16, got {x_sf.dtype}")
        if tuple(x_sf.shape) != (batch, hidden // 32):
            raise ValueError(
                f"x_sf must be [{batch},{hidden // 32}], got {tuple(x_sf.shape)}"
            )

        if route_w is not None:
            if not isinstance(route_w, torch.Tensor) or route_w.dtype != torch.float32:
                raise TypeError("route_w must be an FP32 torch.Tensor")
            if route_w.numel() != batch * int(cfg.K) or route_w.device != buffer.device:
                raise ValueError(
                    f"route_w must have {batch * int(cfg.K)} elements on the buffer device"
                )
            if not route_w.is_contiguous():
                raise ValueError("route_w must be contiguous")
            route_flat = route_w.reshape(-1)
        else:
            route_flat = self.packed_w

        for name in (
            "recv_counts",
            "bucket_offsets",
            "send_counts",
            "send_dest_offsets",
            "bucket_routes",
        ):
            if not hasattr(metadata, name):
                raise TypeError(f"metadata is missing {name}")
        if int(metadata.batch) != batch or int(metadata.topk) != int(cfg.K):
            raise ValueError("metadata batch/topk differs from the dispatch input")
        if metadata.bucket_routes.numel() != batch * int(cfg.K):
            raise ValueError("metadata.bucket_routes length differs from B*K")
        for tensor in (
            metadata.send_counts,
            metadata.bucket_offsets,
            metadata.send_dest_offsets,
            metadata.bucket_routes,
        ):
            if tensor.device != buffer.device:
                raise ValueError("metadata tensors must live on the buffer device")

        if epoch is None:
            epoch = buffer.next_epoch()
        else:
            epoch = int(epoch)
            if epoch <= buffer.epoch:
                raise ValueError("epoch must be strictly increasing")
            buffer.epoch = epoch

        num_slots = batch * int(cfg.K)
        block_m = 16
        block_h = max(min(triton.next_power_of_2(max(hidden, 32)), 1024), 32)
        has_route_w = route_w is not None
        if num_slots > 0:
            grid = (
                triton.cdiv(num_slots, block_m),
                triton.cdiv(hidden, block_h),
            )
            _dispatch_pack_kernel[grid](
                x,
                x_sf,
                route_flat,
                metadata.bucket_routes,
                self.packed_x,
                self.packed_sf,
                self.packed_w,
                num_slots,
                hidden,
                int(cfg.K),
                HAS_ROUTE_W=has_route_w,
                BLOCK_M=block_m,
                BLOCK_H=block_h,
            )

        sf_cols = hidden // 32
        block_sf = max(min(triton.next_power_of_2(max(sf_cols, 1)), 64), 1)
        flag_base = STAGE_DISPATCH * int(cfg.P)
        _dispatch_send_kernel[(int(cfg.P),)](
            self.packed_x,
            self.packed_sf,
            self.packed_w,
            buffer.recv_x,
            buffer.recv_sf,
            buffer.recv_w,
            metadata.send_counts,
            metadata.bucket_offsets,
            metadata.send_dest_offsets,
            buffer.flags,
            epoch,
            rank=buffer.rank,
            P=int(cfg.P),
            L=int(cfg.L),
            H=hidden,
            SF_COLS=sf_cols,
            FLAG_BASE=flag_base,
            SIGNAL_STRIDE=SIGNAL_STRIDE,
            HAS_ROUTE_W=has_route_w,
            BLOCK_H=block_h,
            BLOCK_SF=block_sf,
            ROW_CHUNK=16,
            MAX_X_ELEMS=UDMA_MAX_BYTES,
            MAX_SF_ELEMS=UDMA_MAX_BYTES,
            MAX_W_ELEMS=UDMA_MAX_BYTES // 4,
        )
        _dispatch_wait_kernel[(1,)](
            buffer.flags,
            buffer.recv_x,
            buffer.recv_sf,
            buffer.recv_w,
            self.sync_sink,
            epoch,
            rank=buffer.rank,
            P=int(cfg.P),
            FLAG_BASE=flag_base,
            SIGNAL_STRIDE=SIGNAL_STRIDE,
            HAS_ROUTE_W=has_route_w,
        )

        total_rows = metadata.total_recv_rows
        recv_w = buffer.recv_w[:total_rows] if has_route_w else None
        return DispatchResult(
            recv_x=buffer.recv_x[:total_rows],
            recv_sf=buffer.recv_sf[:total_rows],
            recv_w=recv_w,
            epoch=epoch,
            metadata=metadata,
        )

    forward = run
