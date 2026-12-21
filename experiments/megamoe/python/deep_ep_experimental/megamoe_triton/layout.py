# Copyright (c) 2026, DeepEP contributors
"""Pure host routing/layout planning (CPU testable, no device or SHMEM).

Global expert IDs are grouped continuously by rank: rank ``d`` owns experts
``[d*L, (d+1)*L)``.  All counts and offsets use int64 and flattened bucket order
``(dst_rank, local_expert)``.  These helpers are the CPU golden for the later
metadata/dispatch/combine modules; the current shared-only milestone uses them
only in CPU tests.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _as_topk_array(topk_idx, world_size: int, local_experts: int, *, validate: bool = True):
    if isinstance(topk_idx, np.ndarray):
        array = topk_idx
    else:
        array = np.asarray(topk_idx)
    if array.ndim != 2:
        raise ValueError(f"topk_idx must be 2D [B,K], got shape {array.shape}")
    if array.dtype.kind not in "iu":
        raise TypeError(f"topk_idx must have an integer dtype, got {array.dtype}")
    if validate:
        experts = world_size * local_experts
        if np.any(array < 0) or np.any(array >= experts):
            raise ValueError(f"topk_idx entries must be in [0,{experts})")
        # No duplicate expert slots per token (the MegaMoE contract).
        if array.shape[1] > 1:
            sorted_ids = np.sort(array, axis=1)
            if np.any(sorted_ids[:, 1:] == sorted_ids[:, :-1]):
                raise ValueError("topk_idx rows must not contain duplicate experts")
    return array.astype(np.int64, copy=False)


@dataclass(frozen=True)
class SourceLayout:
    """Source-rank bucket ordering for dispatch/combine and finalize."""

    world_size: int
    local_experts: int
    batch: int
    topk: int
    counts: np.ndarray  # [P, L] number of local slots per (dst, local expert)
    bucket_offsets: np.ndarray  # [P, L] start row in this source's returned buffer
    bucket_bounds: np.ndarray  # [P*L + 1] flattened bucket prefix
    scatter_map: np.ndarray  # [B*K] slot -> returned row (bijection)
    bucket_routes: np.ndarray  # [B*K] returned row -> source flat slot
    route_pos: np.ndarray  # [B*K] slot -> position inside its (dst, le) bucket

    @property
    def send_bucket_offsets(self) -> np.ndarray:
        return self.bucket_offsets

    @property
    def send_bucket_bounds(self) -> np.ndarray:
        return self.bucket_bounds

    @property
    def total_rows(self) -> int:
        return int(self.bucket_bounds[-1])


@dataclass(frozen=True)
class ReceiveLayout:
    """Destination-rank receive layout ordered by ``[local_expert][source]``."""

    world_size: int
    local_experts: int
    dest_rank: int
    counts: np.ndarray  # [P, L] this destination's rows from every source
    expert_offsets: np.ndarray  # [L + 1] prefix of rows per local expert
    source_offsets: np.ndarray  # [L, P] start offset of each source inside expert
    total_rows: int


def plan_source_layout(topk_idx, world_size: int, local_experts: int, *, validate: bool = True) -> SourceLayout:
    """Plan one source rank's ``(dst_rank, local_expert)`` send buckets."""
    if world_size <= 0 or local_experts <= 0:
        raise ValueError("world_size and local_experts must be positive")
    array = _as_topk_array(topk_idx, world_size, local_experts, validate=validate)
    batch, topk = (int(v) for v in array.shape)
    total = batch * topk
    dst = array // local_experts
    le = array - dst * local_experts
    counts = np.zeros((world_size, local_experts), dtype=np.int64)
    np.add.at(counts, (dst.ravel(), le.ravel()), 1)
    bucket_bounds = np.zeros(world_size * local_experts + 1, dtype=np.int64)
    np.cumsum(counts.ravel(), out=bucket_bounds[1:])
    bucket_offsets = bucket_bounds[:-1].reshape(world_size, local_experts)

    scatter_map = np.empty(total, dtype=np.int64)
    route_pos = np.empty(total, dtype=np.int64)
    bucket_routes = np.empty(total, dtype=np.int64)
    cursor = bucket_offsets.reshape(-1).copy()
    flat_buckets = (dst.ravel() * local_experts + le.ravel())
    for slot in range(total):
        bucket = int(flat_buckets[slot])
        row = int(cursor[bucket])
        cursor[bucket] += 1
        scatter_map[slot] = row
        route_pos[slot] = row - int(bucket_bounds[bucket])
        bucket_routes[row] = slot
    if total:
        if np.unique(scatter_map).size != total:
            raise RuntimeError("internal layout error: scatter_map is not a bijection")
        if not np.array_equal(bucket_routes[scatter_map], np.arange(total, dtype=np.int64)):
            raise RuntimeError("internal layout error: bucket_routes inverse mismatch")
    return SourceLayout(
        world_size=world_size,
        local_experts=local_experts,
        batch=batch,
        topk=topk,
        counts=counts,
        bucket_offsets=bucket_offsets,
        bucket_bounds=bucket_bounds,
        scatter_map=scatter_map,
        bucket_routes=bucket_routes,
        route_pos=route_pos,
    )


def build_count_matrix(topk_idx_per_source, world_size: int, local_experts: int, *, validate: bool = True) -> np.ndarray:
    """Return ``C[source, dest, local_expert]`` counts for all source ranks."""
    if len(topk_idx_per_source) != world_size:
        raise ValueError(f"expected {world_size} source routing tables")
    matrix = np.zeros((world_size, world_size, local_experts), dtype=np.int64)
    for source, topk_idx in enumerate(topk_idx_per_source):
        array = _as_topk_array(topk_idx, world_size, local_experts, validate=validate)
        dst = array // local_experts
        le = array - dst * local_experts
        np.add.at(matrix[source], (dst.ravel(), le.ravel()), 1)
    return matrix


def plan_receive_layout(count_matrix, dest_rank: int, *, validate: bool = True) -> ReceiveLayout:
    """Plan the ``[le][source]`` receive row offsets for one destination rank."""
    matrix = np.asarray(count_matrix)
    if matrix.ndim != 3 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"count_matrix must be [P,P,L], got shape {matrix.shape}")
    if matrix.dtype.kind not in "iu" or np.any(matrix < 0):
        raise ValueError("count_matrix must contain nonnegative integer counts")
    world_size, _, local_experts = (int(v) for v in matrix.shape)
    if not 0 <= dest_rank < world_size:
        raise ValueError(f"dest_rank must be in [0,{world_size})")
    counts = matrix[:, dest_rank, :].astype(np.int64, copy=True)  # [P, L]
    expert_counts = counts.sum(axis=0)  # [L]
    expert_offsets = np.zeros(local_experts + 1, dtype=np.int64)
    np.cumsum(expert_counts, out=expert_offsets[1:])
    source_offsets = np.zeros((local_experts, world_size), dtype=np.int64)
    for le in range(local_experts):
        if world_size > 1:
            source_offsets[le, 1:] = np.cumsum(counts[:-1, le])
        source_offsets[le] += expert_offsets[le]
    total_rows = int(expert_offsets[-1])
    if validate and int(counts.sum()) != total_rows:
        raise RuntimeError("internal receive layout mismatch")
    return ReceiveLayout(
        world_size=world_size,
        local_experts=local_experts,
        dest_rank=int(dest_rank),
        counts=counts,
        expert_offsets=expert_offsets,
        source_offsets=source_offsets,
        total_rows=total_rows,
    )


def plan_routing(topk_idx_per_source, world_size: int, local_experts: int, dest_rank: int, *, validate: bool = True):
    """Convenience helper returning (count_matrix, source_layouts, receive_layout)."""
    matrix = build_count_matrix(topk_idx_per_source, world_size, local_experts, validate=validate)
    sources = [
        plan_source_layout(table, world_size, local_experts, validate=validate)
        for table in topk_idx_per_source
    ]
    receive = plan_receive_layout(matrix, dest_rank, validate=validate)
    return matrix, sources, receive
