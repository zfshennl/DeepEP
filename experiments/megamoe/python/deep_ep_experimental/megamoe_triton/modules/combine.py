# Copyright (c) 2026, DeepEP contributors
"""Combine module: return received GMM2 rows to each source's ``returned`` layout.

The destination rank's ``gmm2_out`` is ordered by the receive layout
``[local_expert][source]``.  For each source rank, the segment belonging to a
local expert is contiguous and is copied with UDMA to the source's symmetric
``returned`` buffer at that source's ``(dst_rank, local_expert)`` bucket
offset.  Self traffic uses local MTE copies.  A completion signal per
(destination, source) pair is published after ``quiet_lowlevel`` and awaited
before any further consumer reads ``returned``.
"""

from __future__ import annotations

from dataclasses import dataclass

import triton
import triton.language as tl
import triton_dist.language as dl
from triton_dist.language.extra import libshmem_device as sh

from ..buffer import SIGNAL_STRIDE, STAGE_COMBINE

UDMA_MAX_BYTES = 256 * 1024 * 1024


@triton.jit(do_not_specialize=["epoch"])
def _combine_send_kernel(
    gmm2_out,
    returned,
    recv_counts,
    source_offsets,
    all_bucket_offsets,
    flags,
    epoch,
    rank: tl.constexpr,
    P: tl.constexpr,
    L: tl.constexpr,
    H: tl.constexpr,
    FLAG_BASE: tl.constexpr,
    SIGNAL_STRIDE: tl.constexpr,
    BLOCK_H: tl.constexpr,
    ROW_CHUNK: tl.constexpr,
    MAX_ELEMS: tl.constexpr,
):
    src = tl.program_id(0)
    if src != rank:
        # Scalar UDMA posting avoids high-level putmem_nbi's UB/MTE3 staging
        # event IDs colliding with Triton pipeline event tokens.
        for le in range(L):
            count = tl.load(recv_counts + src * L + le).to(tl.int64)
            if count > 0:
                src_row = tl.load(source_offsets + le * P + src).to(tl.int64)
                dst_row = tl.load(
                    all_bucket_offsets + src * (P * L) + rank * L + le
                ).to(tl.int64)
                total = count * H
                for off in range(0, total, MAX_ELEMS):
                    n = tl.minimum(total - off, MAX_ELEMS)
                    sh.putmem_nbi_lowlevel(
                        returned + dst_row * H + off,
                        gmm2_out + src_row * H + off,
                        (n * 2).to(tl.int32),
                        src,
                        transport=sh.ACLSHMEM_TRANSPORT_UDMA,
                    )
        sh.quiet_lowlevel(src, transport=sh.ACLSHMEM_TRANSPORT_UDMA)
        dl.notify(
            flags + (FLAG_BASE + rank) * SIGNAL_STRIDE,
            src,
            signal=epoch,
            sig_op="set",
        )
    else:
        for le in range(L):
            count = tl.load(recv_counts + rank * L + le).to(tl.int32)
            if count > 0:
                src_row = tl.load(source_offsets + le * P + rank).to(tl.int64)
                dst_row = tl.load(
                    all_bucket_offsets + rank * (P * L) + rank * L + le
                ).to(tl.int64)
                for r0 in range(0, count, ROW_CHUNK):
                    rr = r0 + tl.arange(0, ROW_CHUNK)
                    rmask = rr < count
                    src_rows = src_row + rr.to(tl.int64)
                    dst_rows = dst_row + rr.to(tl.int64)
                    for c0 in range(0, H, BLOCK_H):
                        cols = c0 + tl.arange(0, BLOCK_H)
                        mask = rmask[:, None] & (cols[None, :] < H)
                        values = tl.load(
                            gmm2_out + src_rows[:, None] * H + cols[None, :],
                            mask=mask,
                            other=0.0,
                        )
                        tl.store(
                            returned + dst_rows[:, None] * H + cols[None, :],
                            values,
                            mask=mask,
                        )
        sh.quiet_lowlevel(transport=sh.ACLSHMEM_TRANSPORT_MTE)


@triton.jit(do_not_specialize=["epoch"])
def _combine_wait_kernel(
    flags,
    returned,
    sink,
    epoch,
    rank: tl.constexpr,
    P: tl.constexpr,
    FLAG_BASE: tl.constexpr,
    SIGNAL_STRIDE: tl.constexpr,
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
    rp = dl.consume_token(returned, chain)
    tl.store(sink + 2, tl.load(rp).to(tl.float32))


@dataclass
class CombineResult:
    returned: object
    epoch: int
    metadata: object


class CombineModule:
    """Return GMM2 rows to their originating ranks over UDMA/local copies."""

    def __init__(self, cfg, buffer):
        self.cfg = cfg
        self.buffer = buffer
        buffer.check_geometry(cfg)
        import torch

        self.sync_sink = torch.empty((4,), dtype=torch.float32, device=buffer.device)

    def run(self, gmm2_out, metadata, *, epoch: int | None = None) -> CombineResult:
        import torch

        cfg = self.cfg
        buffer = self.buffer
        if not isinstance(gmm2_out, torch.Tensor) or gmm2_out.dtype != torch.bfloat16:
            raise TypeError("gmm2_out must be a BF16 torch.Tensor")
        if gmm2_out.ndim != 2 or int(gmm2_out.shape[1]) != int(cfg.H):
            raise ValueError(f"gmm2_out must be [R,{cfg.H}], got {tuple(gmm2_out.shape)}")
        if gmm2_out.device != buffer.device or not gmm2_out.is_contiguous():
            raise ValueError("gmm2_out must be contiguous on the buffer device")
        for name in ("recv_counts", "source_offsets", "all_bucket_offsets"):
            if not hasattr(metadata, name):
                raise TypeError(f"metadata is missing {name}")
        p, local = int(cfg.P), int(cfg.L)
        if tuple(metadata.recv_counts.shape) != (p, local):
            raise ValueError("metadata.recv_counts must be [P,L]")
        if tuple(metadata.source_offsets.shape) != (local, p):
            raise ValueError("metadata.source_offsets must be [L,P]")
        if tuple(metadata.all_bucket_offsets.shape) != (p, p * local):
            raise ValueError("metadata.all_bucket_offsets must be [P,P*L]")
        for tensor in (
            metadata.recv_counts,
            metadata.source_offsets,
            metadata.all_bucket_offsets,
        ):
            if tensor.device != buffer.device:
                raise ValueError("metadata tensors must live on the buffer device")
        if int(gmm2_out.shape[0]) != int(metadata.total_recv_rows):
            raise ValueError(
                f"gmm2_out rows {gmm2_out.shape[0]} != metadata total_recv_rows {metadata.total_recv_rows}"
            )

        if epoch is None:
            epoch = buffer.next_epoch()
        else:
            epoch = int(epoch)
            if epoch <= buffer.epoch:
                raise ValueError("epoch must be strictly increasing")
            buffer.epoch = epoch

        hidden = int(cfg.H)
        block_h = max(min(triton.next_power_of_2(max(hidden, 32)), 1024), 32)
        flag_base = STAGE_COMBINE * p
        gmm2_ptr = gmm2_out if gmm2_out.numel() else buffer.returned
        _combine_send_kernel[(p,)](
            gmm2_ptr,
            buffer.returned,
            metadata.recv_counts,
            metadata.source_offsets,
            metadata.all_bucket_offsets,
            buffer.flags,
            epoch,
            rank=buffer.rank,
            P=p,
            L=local,
            H=hidden,
            FLAG_BASE=flag_base,
            SIGNAL_STRIDE=SIGNAL_STRIDE,
            BLOCK_H=block_h,
            ROW_CHUNK=16,
            MAX_ELEMS=UDMA_MAX_BYTES // 2,
        )
        _combine_wait_kernel[(1,)](
            buffer.flags,
            buffer.returned,
            self.sync_sink,
            epoch,
            rank=buffer.rank,
            P=p,
            FLAG_BASE=flag_base,
            SIGNAL_STRIDE=SIGNAL_STRIDE,
        )
        rows = int(metadata.batch) * int(metadata.topk)
        return CombineResult(
            returned=buffer.returned[:rows],
            epoch=epoch,
            metadata=metadata,
        )

    forward = run
