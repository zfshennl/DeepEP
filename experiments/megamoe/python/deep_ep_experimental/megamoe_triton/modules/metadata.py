# Copyright (c) 2026, DeepEP contributors
"""Device routing metadata exchange for the distributed Triton MegaMoE path.

Each rank computes its local ``[P, L]`` expert counts from ``topk_idx``,
broadcasts that count row to every peer's symmetric ``count_matrix`` over
UDMA, and derives all routing tables from the complete ``[P, P, L]`` matrix.
Signals use the buffer's monotonically increasing epoch, so a stale signal
from a previous invocation can never satisfy the current wait.
"""

from __future__ import annotations

from dataclasses import dataclass

import triton
import triton.language as tl
import triton_dist.language as dl
from triton_dist.language.extra import libshmem_device as sh

from ..buffer import SIGNAL_STRIDE, STAGE_METADATA
from ..layout import plan_metadata_outputs


@triton.jit(do_not_specialize=["num_slots", "epoch"])
def _metadata_kernel(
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
    scratch,
    num_slots,
    epoch,
    rank: tl.constexpr,
    P: tl.constexpr,
    L: tl.constexpr,
    FLAG_BASE: tl.constexpr,
    SIGNAL_STRIDE: tl.constexpr,
    BLOCK_SLOTS: tl.constexpr,
):
    E: tl.constexpr = P * L
    EB: tl.constexpr = triton.next_power_of_2(E)
    eb = tl.arange(0, EB)

    # Histogram local routing slots over the flattened (dst_rank, local_expert)
    # buckets.  BLOCK_SLOTS keeps the (EB, BLOCK_SLOTS) comparison tile small
    # enough for the vector UB even at L=128.
    counts = tl.zeros((EB,), dtype=tl.int64)
    for base in range(0, num_slots, BLOCK_SLOTS):
        idx = base + tl.arange(0, BLOCK_SLOTS)
        valid = idx < num_slots
        experts = tl.load(topk_idx + idx, mask=valid, other=-1).to(tl.int64)
        matches = (experts[None, :] == eb[:, None]) & valid[None, :]
        counts += tl.sum(matches.to(tl.int64), axis=1)
    local_row = count_matrix + rank * E
    tl.store(local_row + eb, counts, mask=eb < E)

    # Local count-row stores must be complete before UDMA reads that GM source.
    sh.quiet_lowlevel(transport=sh.ACLSHMEM_TRANSPORT_MTE)
    for peer in range(P):
        if peer != rank:
            # Scalar UDMA posting avoids high-level putmem_nbi's UB/MTE3
            # staging event IDs colliding with Triton pipeline event tokens.
            sh.putmem_nbi_lowlevel(
                local_row,
                local_row,
                E * 8,
                peer,
                transport=sh.ACLSHMEM_TRANSPORT_UDMA,
            )
            sh.quiet_lowlevel(peer, transport=sh.ACLSHMEM_TRANSPORT_UDMA)
            dl.notify(
                flags + (FLAG_BASE + rank) * SIGNAL_STRIDE,
                peer,
                signal=epoch,
                sig_op="set",
            )

    # Wait for every peer count row to land and attach the acquire token to
    # the symmetric count matrix before reading it.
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
    count_ptr = dl.consume_token(count_matrix, chain)

    # Receive layout for this destination rank: [local_expert][source].
    for le in range(L):
        c_le = tl.full((), 0, tl.int64)
        for src in range(P):
            c = tl.load(count_ptr + (src * P + rank) * L + le)
            tl.store(recv_counts + src * L + le, c)
            c_le += c
        tl.store(expert_counts + le, c_le)

    total = tl.full((), 0, tl.int64)
    for le in range(L):
        tl.store(expert_offsets + le, total)
        total += tl.load(expert_counts + le)
    tl.store(expert_offsets + L, total)
    for le in range(L):
        acc = tl.load(expert_offsets + le)
        for src in range(P):
            tl.store(source_offsets + le * P + src, acc)
            acc += tl.load(recv_counts + src * L + le)

    # Local source's send buckets ordered by (dst_rank, local_expert).
    acc = tl.full((), 0, tl.int64)
    for dst in range(P):
        for le in range(L):
            b = dst * L + le
            c = tl.load(count_ptr + (rank * P + dst) * L + le)
            tl.store(send_counts + b, c)
            tl.store(bucket_offsets + b, acc)
            tl.store(scratch + b, acc)
            acc += c

    # Every source's returned-buffer bucket offsets for combine.
    for src in range(P):
        acc2 = tl.full((), 0, tl.int64)
        for dst in range(P):
            for le in range(L):
                b = dst * L + le
                c = tl.load(count_ptr + (src * P + dst) * L + le)
                tl.store(all_bucket_offsets + src * E + b, acc2)
                acc2 += c

    # Destination receive offsets for this source rank's buckets.
    for dst in range(P):
        e_off = tl.full((), 0, tl.int64)
        for le in range(L):
            prefix_src = tl.full((), 0, tl.int64)
            for src in range(P):
                c = tl.load(count_ptr + (src * P + dst) * L + le)
                if src < rank:
                    prefix_src += c
            tl.store(send_dest_offsets + dst * L + le, e_off + prefix_src)
            for src in range(P):
                e_off += tl.load(count_ptr + (src * P + dst) * L + le)

    # Stable source-slot -> returned-row permutation.  Use dedicated variable
    # names so Triton's loop-carried type inference does not mix them with the
    # int32 loop indices used above.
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


@dataclass
class MetadataResult:
    """Device tensors produced by one metadata exchange (views are reused)."""

    cfg: object
    count_matrix: object
    flags: object
    recv_counts: object
    expert_offsets: object
    source_offsets: object
    bucket_offsets: object
    send_counts: object
    send_dest_offsets: object
    all_bucket_offsets: object
    scatter_map: object
    route_pos: object
    bucket_routes: object
    expert_counts: object
    batch: int
    topk: int
    epoch: int

    @property
    def num_slots(self) -> int:
        return self.batch * self.topk

    @property
    def total_recv_rows(self) -> int:
        return int(self.expert_offsets[-1].item())

    @property
    def group_list(self):
        """Cumulative row ends per local expert, suitable for gmm group_list."""
        return self.expert_offsets[1:]


class MetadataModule:
    """Collective device metadata exchange (counts + all routing tables)."""

    def __init__(self, cfg, buffer):
        self.cfg = cfg
        self.buffer = buffer
        buffer.check_geometry(cfg)
        if int(cfg.E if cfg.E is not None else cfg.P * cfg.L) != int(cfg.P * cfg.L):
            raise ValueError("metadata requires E == P * L")
        import torch

        device = buffer.device
        p, local, k = int(cfg.P), int(cfg.L), int(cfg.K)
        e = p * local
        max_slots = int(cfg.B_cap) * k
        i64 = torch.int64
        self.recv_counts = torch.empty((p, local), dtype=i64, device=device)
        self.expert_offsets = torch.empty((local + 1,), dtype=i64, device=device)
        self.source_offsets = torch.empty((local, p), dtype=i64, device=device)
        self.bucket_offsets = torch.empty((p, local), dtype=i64, device=device)
        self.send_counts = torch.empty((p, local), dtype=i64, device=device)
        self.send_dest_offsets = torch.empty((p, local), dtype=i64, device=device)
        self.all_bucket_offsets = torch.empty((p, e), dtype=i64, device=device)
        self.scatter_map = torch.empty((max_slots,), dtype=i64, device=device)
        self.route_pos = torch.empty((max_slots,), dtype=i64, device=device)
        self.bucket_routes = torch.empty((max_slots,), dtype=i64, device=device)
        self.expert_counts = torch.empty((local,), dtype=i64, device=device)
        self._scratch = torch.empty((e,), dtype=i64, device=device)

    def plan_cpu(self, topk_idx_per_source, rank=None):
        """Return CPU golden arrays for the current routing tables."""
        if rank is None:
            rank = self.buffer.rank
        return plan_metadata_outputs(
            topk_idx_per_source, rank, int(self.cfg.L), validate=True
        )

    def run(self, topk_idx, *, epoch: int | None = None) -> MetadataResult:
        import torch

        if not isinstance(topk_idx, torch.Tensor):
            raise TypeError("topk_idx must be a torch.Tensor")
        if topk_idx.dtype not in (torch.int32, torch.int64):
            raise TypeError(f"topk_idx must be int32 or int64, got {topk_idx.dtype}")
        if topk_idx.ndim != 2:
            raise ValueError(f"topk_idx must be 2D [B,K], got shape {tuple(topk_idx.shape)}")
        batch, topk = (int(v) for v in topk_idx.shape)
        cfg = self.cfg
        if topk != int(cfg.K):
            raise ValueError(f"topk_idx K={topk} differs from config K={cfg.K}")
        if batch < 0 or batch > int(cfg.B_cap):
            raise ValueError(f"batch {batch} exceeds B_cap={cfg.B_cap}")
        if topk_idx.device != self.buffer.device:
            raise ValueError("topk_idx must be on the buffer device")
        if not topk_idx.is_contiguous():
            raise ValueError("topk_idx must be contiguous")
        if batch and topk:
            values = topk_idx.detach().cpu().numpy()
            import numpy as np

            if np.any(values < 0) or np.any(values >= int(cfg.P) * int(cfg.L)):
                raise ValueError("topk_idx entries are outside the expert range")
            if topk > 1:
                ordered = np.sort(values, axis=1)
                if np.any(ordered[:, 1:] == ordered[:, :-1]):
                    raise ValueError("topk_idx rows must not contain duplicate experts")

        if epoch is None:
            epoch = self.buffer.next_epoch()
        else:
            epoch = int(epoch)
            if epoch <= self.buffer.epoch:
                raise ValueError("epoch must be strictly increasing")
            self.buffer.epoch = epoch

        e = int(cfg.P) * int(cfg.L)
        eb = triton.next_power_of_2(e)
        max_block = max(16, min(128, 16384 // max(eb, 1)))
        # Keep the block a power of two for the vector tile.
        block_slots = min(
            max_block & -max_block,
            triton.next_power_of_2(max(batch * topk, 1)),
        )
        block_slots = max(block_slots, 16)
        flag_base = STAGE_METADATA * int(cfg.P)
        _metadata_kernel[(1,)](
            topk_idx,
            self.buffer.count_matrix,
            self.buffer.flags,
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
            self._scratch,
            batch * topk,
            epoch,
            rank=self.buffer.rank,
            P=int(cfg.P),
            L=int(cfg.L),
            FLAG_BASE=flag_base,
            SIGNAL_STRIDE=SIGNAL_STRIDE,
            BLOCK_SLOTS=block_slots,
        )

        num_slots = batch * topk
        return MetadataResult(
            cfg=cfg,
            count_matrix=self.buffer.count_matrix,
            flags=self.buffer.flags,
            recv_counts=self.recv_counts,
            expert_offsets=self.expert_offsets,
            source_offsets=self.source_offsets,
            bucket_offsets=self.bucket_offsets,
            send_counts=self.send_counts,
            send_dest_offsets=self.send_dest_offsets,
            all_bucket_offsets=self.all_bucket_offsets,
            scatter_map=self.scatter_map[:num_slots],
            route_pos=self.route_pos[:num_slots],
            bucket_routes=self.bucket_routes[:num_slots],
            expert_counts=self.expert_counts,
            batch=batch,
            topk=topk,
            epoch=epoch,
        )

    forward = run
