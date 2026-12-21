# Copyright (c) 2026, DeepEP contributors
"""Finalize module: FP32 routed accumulation + shared-expert addition -> BF16.

The routed and shared contributions are accumulated in FP32 and converted to
BF16 once at the end.  For type-0 routing weights, each routed row is scaled
in FP32 before addition; type-1 weights were already applied before activation
quantization in GMM1 and are not applied again.  ``routed_scaling_factor``
scales only the routed sum (never the shared-expert contribution); callers may
equally fold it into ``topk_weights`` and keep the factor at 1.0.
"""

from __future__ import annotations

import triton
import triton.language as tl

from deep_ep_experimental.megamoe.numerics import normalize_routed_scaling_factor


@triton.jit(do_not_specialize=["B", "H", "K", "S", "L", "routed_scale"])
def _finalize_kernel(
    returned,
    scatter_map,
    topk_weights,
    shared_out,
    out_y,
    counts,
    stats,
    B,
    H,
    K,
    S,
    L,
    routed_scale,
    HAS_RETURNED: tl.constexpr,
    HAS_SHARED: tl.constexpr,
    TOPK_WEIGHTS_TYPE: tl.constexpr,
    SCALE_ROUTED: tl.constexpr,
    ADD_STATS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid_h = tl.program_id(axis=0)
    pid_b = tl.program_id(axis=1)
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = offs_h < H
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    if HAS_RETURNED:
        b64 = pid_b.to(tl.int64)
        for k in range(0, K):
            row = tl.load(scatter_map + b64 * K + k).to(tl.int64)
            val = tl.load(
                returned + row * H + offs_h,
                mask=h_mask,
                other=0.0,
            ).to(tl.float32)
            if TOPK_WEIGHTS_TYPE == 0:
                weight = tl.load(topk_weights + b64 * K + k).to(tl.float32)
                val = val * weight
            acc += val
        if SCALE_ROUTED:
            acc = acc * routed_scale
    if HAS_SHARED:
        for s in range(0, S):
            s64 = s.to(tl.int64)
            acc += tl.load(
                shared_out + (s64 * B + pid_b.to(tl.int64)) * H + offs_h,
                mask=h_mask,
                other=0.0,
            ).to(tl.float32)
    tl.store(
        out_y + pid_b.to(tl.int64) * H + offs_h,
        acc.to(out_y.dtype.element_ty),
        mask=h_mask,
    )
    if ADD_STATS:
        if (pid_h == 0) & (pid_b == 0):
            for i in range(0, L):
                current = tl.load(stats + i)
                delta = tl.load(counts + i).to(tl.int32)
                tl.store(stats + i, current + delta)


class FinalizeModule:
    def __init__(
        self,
        cfg=None,
        topk_weights_type: int | None = None,
        routed_scaling_factor: float | None = None,
    ):
        self.cfg = cfg
        if topk_weights_type is None:
            topk_weights_type = getattr(cfg, "topk_weights_type", 0) if cfg is not None else 0
        if topk_weights_type not in (0, 1):
            raise ValueError("topk_weights_type must be 0 or 1")
        self.topk_weights_type = int(topk_weights_type)
        if routed_scaling_factor is None:
            routed_scaling_factor = (
                getattr(cfg, "routed_scaling_factor", 1.0) if cfg is not None else 1.0
            )
        self.routed_scaling_factor = normalize_routed_scaling_factor(routed_scaling_factor)

    def run(
        self,
        returned=None,
        scatter_map=None,
        topk_weights=None,
        shared_out=None,
        out=None,
        *,
        cumulative_stats=None,
        counts=None,
        topk_weights_type=None,
        routed_scaling_factor=None,
        validate: bool = True,
    ):
        import torch

        if topk_weights_type is None:
            topk_weights_type = self.topk_weights_type
        if topk_weights_type not in (0, 1):
            raise ValueError("topk_weights_type must be 0 or 1")
        if routed_scaling_factor is None:
            routed_scaling_factor = self.routed_scaling_factor
        routed_scale = normalize_routed_scaling_factor(routed_scaling_factor)
        has_returned = returned is not None
        has_shared = shared_out is not None
        if not has_returned and not has_shared:
            raise ValueError("finalize requires returned and/or shared_out")
        if (cumulative_stats is None) != (counts is None):
            raise ValueError("cumulative_stats and counts must be supplied together")

        # Infer B/H.
        if has_shared:
            if not isinstance(shared_out, torch.Tensor) or shared_out.dtype != torch.bfloat16:
                raise TypeError("shared_out must be a BF16 torch.Tensor")
            if shared_out.ndim != 3:
                raise ValueError(f"shared_out must be [S,B,H], got {tuple(shared_out.shape)}")
            s_count, batch, hidden = (int(v) for v in shared_out.shape)
            if s_count < 0 or batch < 0 or hidden <= 0:
                raise ValueError(f"invalid shared_out shape {tuple(shared_out.shape)}")
            if not shared_out.is_contiguous():
                raise ValueError("shared_out must be contiguous")
            device = shared_out.device
        else:
            if not isinstance(topk_weights, torch.Tensor):
                raise TypeError("topk_weights is required with returned")
            if topk_weights.ndim != 2 or topk_weights.dtype != torch.float32:
                raise TypeError("topk_weights must be FP32 [B,K]")
            batch, k_sel = (int(v) for v in topk_weights.shape)
            hidden = int(returned.shape[1])
            s_count = 0
            device = returned.device
        if has_returned:
            if not isinstance(returned, torch.Tensor) or returned.dtype != torch.bfloat16:
                raise TypeError("returned must be a BF16 torch.Tensor")
            if returned.ndim != 2 or int(returned.shape[1]) != hidden:
                raise ValueError(f"returned must be [R,{hidden}], got {tuple(returned.shape)}")
            if not returned.is_contiguous():
                raise ValueError("returned must be contiguous")
            if returned.device != device:
                raise ValueError("returned and shared_out must share device")
            k = int(topk_weights.shape[1]) if isinstance(topk_weights, torch.Tensor) else 0
            if not isinstance(topk_weights, torch.Tensor) or topk_weights.ndim != 2:
                raise TypeError("topk_weights must be a 2D FP32 tensor")
            if topk_weights.dtype != torch.float32 or tuple(topk_weights.shape) != (batch, k):
                raise ValueError(f"topk_weights must be FP32 [{batch},{k}]")
            if topk_weights.device != device or not topk_weights.is_contiguous():
                raise ValueError("topk_weights must be contiguous on the output device")
            if not isinstance(scatter_map, torch.Tensor):
                raise TypeError("scatter_map is required with returned")
            if scatter_map.dtype not in (torch.int32, torch.int64):
                raise TypeError("scatter_map must be int32 or int64")
            if tuple(scatter_map.shape) != (batch, k) or scatter_map.device != device:
                raise ValueError(f"scatter_map must be [{batch},{k}] on the output device")
            if not scatter_map.is_contiguous():
                raise ValueError("scatter_map must be contiguous")
            if validate and batch * k > 0:
                values = scatter_map.detach().cpu().tolist()
                rows = int(returned.shape[0])
                for row_list in values:
                    for row in row_list:
                        if row < 0 or row >= rows:
                            raise ValueError(f"scatter_map entry {row} out of range [0,{rows})")
        elif scatter_map is not None or topk_weights is not None:
            # When returned is absent, scatter_map/topk_weights are unused; allow
            # None or ignored placeholders.
            pass
        if has_shared and self.cfg is not None:
            if getattr(self.cfg, "S", s_count) != s_count:
                raise ValueError("shared_out S differs from configuration")
            if int(getattr(self.cfg, "H", hidden)) != hidden:
                raise ValueError("shared_out H differs from configuration")

        if out is None:
            out = torch.empty((batch, hidden), dtype=torch.bfloat16, device=device)
        else:
            if (
                not isinstance(out, torch.Tensor)
                or out.dtype != torch.bfloat16
                or tuple(out.shape) != (batch, hidden)
                or out.device != device
                or not out.is_contiguous()
            ):
                raise ValueError(f"out must be contiguous BF16 [{batch},{hidden}] on the output device")

        add_stats = cumulative_stats is not None
        l_count = 0
        if add_stats:
            if (
                not isinstance(cumulative_stats, torch.Tensor)
                or cumulative_stats.dtype != torch.int32
                or cumulative_stats.ndim != 1
                or cumulative_stats.device != device
                or not cumulative_stats.is_contiguous()
            ):
                raise ValueError("cumulative_stats must be contiguous int32 [L] on the output device")
            if (
                not isinstance(counts, torch.Tensor)
                or counts.dtype not in (torch.int32, torch.int64)
                or counts.ndim != 1
                or tuple(counts.shape) != tuple(cumulative_stats.shape)
                or counts.device != device
                or not counts.is_contiguous()
            ):
                raise ValueError("counts must be contiguous int32/int64 [L] on the output device")
            l_count = int(cumulative_stats.numel())
        if batch == 0:
            return out

        # Unused pointers are still passed with a valid same-device tensor to
        # keep the launch arg list shape uniform.
        dummy = out
        returned_ptr = returned if has_returned else dummy
        scatter_ptr = scatter_map if has_returned else dummy
        weights_ptr = topk_weights if has_returned else dummy
        shared_ptr = shared_out if has_shared else dummy
        counts_ptr = counts if add_stats else dummy
        stats_ptr = cumulative_stats if add_stats else dummy

        block_h = min(triton.next_power_of_2(hidden), 1024)
        grid = (triton.cdiv(hidden, block_h), batch)
        _finalize_kernel[grid](
            returned_ptr,
            scatter_ptr,
            weights_ptr,
            shared_ptr,
            out,
            counts_ptr,
            stats_ptr,
            batch,
            hidden,
            int(topk_weights.shape[1]) if has_returned else 0,
            s_count,
            l_count,
            routed_scale,
            HAS_RETURNED=has_returned,
            HAS_SHARED=has_shared,
            TOPK_WEIGHTS_TYPE=int(topk_weights_type),
            SCALE_ROUTED=bool(routed_scale != 1.0),
            ADD_STATS=add_stats,
            BLOCK_H=block_h,
        )
        return out

    forward = run
