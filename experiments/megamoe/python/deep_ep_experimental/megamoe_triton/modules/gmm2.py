# Copyright (c) 2026, DeepEP contributors
"""Grouped W8A8 GMM2 kernel: MXFP8 activations x prepared FP8 weights -> BF16."""

from __future__ import annotations

import triton
import triton.language as tl

from .gmm_swiglu_quant import _as_u8, _align32, _num_aicore, _pow2_floor, _validate_group_list


_TILE_BUDGET_BYTES = 512 * 1024 // 2
_BK_MAX = 512
_BK_MIN = 32
_DECODE_ROWS = 16
_BM_CAP = 128


def stage_tiles(rows: int, n: int, k: int):
    rows_eff = max(int(rows), 1)
    if rows_eff <= _DECODE_ROWS:
        block_m, bn_cap = 16, 128
    else:
        block_m = min(triton.next_power_of_2(rows_eff), _BM_CAP)
        bn_cap = 128
    block_n = max(min(triton.next_power_of_2(max(int(n), 1)), bn_cap), 32)
    per_k = _align32(block_m) + _align32(block_n)  # one weight tile (no gate/up pair)
    budget_bk = min(_BK_MAX, max(_BK_MIN, _TILE_BUDGET_BYTES // per_k))
    if block_n >= 128:
        budget_bk = min(budget_bk, 512 if k >= 6144 else 256)
    max_bk = max(_pow2_floor(budget_bk), _BK_MIN)
    lowbit = k & -k
    if lowbit < _BK_MIN:
        raise ValueError(f"K={k} must be divisible by 32 for MX scale groups")
    return block_m, block_n, min(max_bk, lowbit)


_stage_tiles = stage_tiles


@triton.jit(do_not_specialize=["M", "K", "N", "NUM_GROUPS"])
def _gmm2_kernel(
    x,
    x_scale,
    weight,
    weight_scale,
    y,
    group_list,
    M,
    K,
    N,
    NUM_GROUPS,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    CHUNK_M: tl.constexpr,
):
    K_GROUPS: tl.constexpr = BLOCK_K // 32
    pid_n = tl.program_id(axis=0)
    pid_c = tl.program_id(axis=1)
    k_blocks = K // 32
    k_iters = K // BLOCK_K
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    offs_kb = tl.arange(0, K_GROUPS)
    n_mask = offs_n < N

    b_lo = pid_c * CHUNK_M
    b_hi = b_lo + CHUNK_M
    g = 0
    start = 0
    flat = 0
    while (flat < b_hi) & (g < NUM_GROUPS):
        end = tl.load(group_list + g).to(tl.int32)
        blocks_g = tl.cdiv(end - start, BLOCK_M)
        flat_next = flat + blocks_g
        if flat_next > b_lo:
            w_g = weight + g.to(tl.int64) * K * N
            ws_g = weight_scale + g.to(tl.int64) * N * k_blocks
            for pid_m in range(tl.maximum(b_lo - flat, 0), tl.minimum(b_hi - flat, blocks_g)):
                offs_m = start + pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
                m_mask = offs_m < end
                acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                for k in range(0, k_iters):
                    k_ofs = k * BLOCK_K
                    kb = k * K_GROUPS + offs_kb
                    x_tile = tl.load(
                        x + offs_m[:, None].to(tl.int64) * K + (k_ofs + offs_k)[None, :],
                        mask=m_mask[:, None],
                        other=0.0,
                    )
                    xs_tile = tl.load(
                        x_scale + offs_m[:, None].to(tl.int64) * k_blocks + kb[None, :],
                        mask=m_mask[:, None],
                        other=0,
                    )
                    w_tile = tl.load(
                        w_g + (k_ofs + offs_k)[:, None] * N + offs_n[None, :],
                        mask=n_mask[None, :],
                        other=0.0,
                    )
                    ws_tile = tl.load(
                        ws_g + offs_n[:, None] * k_blocks + kb[None, :],
                        mask=n_mask[:, None],
                        other=0,
                    )
                    acc = tl.dot_scaled(x_tile, xs_tile, "e4m3", w_tile, ws_tile, "e4m3", acc=acc)
                tl.store(
                    y + offs_m[:, None].to(tl.int64) * N + offs_n[None, :],
                    acc.to(y.dtype.element_ty),
                    mask=m_mask[:, None] & n_mask[None, :],
                )
        flat = flat_next
        start = end
        g += 1


def _validate_inputs(x, x_scale, weight, weight_scale, group_list, validate_group_list):
    import torch

    if not isinstance(x, torch.Tensor) or not isinstance(weight, torch.Tensor):
        raise TypeError("x and weight must be torch.Tensor")
    if x.dtype != torch.float8_e4m3fn:
        raise TypeError(f"x must be float8_e4m3fn, got {x.dtype}")
    if weight.dtype != torch.float8_e4m3fn:
        raise TypeError(f"weight must be float8_e4m3fn, got {weight.dtype}")
    if x.ndim != 2:
        raise ValueError(f"x must be 2D [M,K], got {tuple(x.shape)}")
    if weight.ndim != 3:
        raise ValueError(f"weight must be 3D [E,K,H], got {tuple(weight.shape)}")
    rows, k = (int(v) for v in x.shape)
    e, kw, n = (int(v) for v in weight.shape)
    if k <= 0 or k % 32:
        raise ValueError(f"K must be a positive multiple of 32, got K={k}")
    if kw != k:
        raise ValueError(f"weight K={kw} differs from x K={k}")
    if e < 1 or n <= 0:
        raise ValueError(f"invalid weight shape {tuple(weight.shape)}")
    if not x.is_contiguous() or not weight.is_contiguous():
        raise ValueError("x and weight must be contiguous")
    if not isinstance(x_scale, torch.Tensor) or not isinstance(weight_scale, torch.Tensor):
        raise TypeError("x_scale and weight_scale must be torch.Tensor")
    if not isinstance(group_list, torch.Tensor):
        raise TypeError("group_list must be a torch.Tensor")
    devices = {x.device, x_scale.device, weight.device, weight_scale.device, group_list.device}
    if len(devices) != 1:
        raise ValueError("all gmm2 tensors must share a device")
    k_blocks = k // 32
    xs = _as_u8(x_scale, "x_scale")
    if xs.ndim != 2 or tuple(xs.shape) != (rows, k_blocks):
        raise ValueError(f"x_scale must be [{rows},{k_blocks}], got {tuple(x_scale.shape)}")
    if not x_scale.is_contiguous():
        raise ValueError("x_scale must be contiguous")
    ws = _as_u8(weight_scale, "weight_scale")
    if ws.ndim != 3 or tuple(ws.shape) != (e, n, k_blocks):
        raise ValueError(f"weight_scale must be [{e},{n},{k_blocks}], got {tuple(weight_scale.shape)}")
    if not weight_scale.is_contiguous():
        raise ValueError("weight_scale must be contiguous")
    _validate_group_list(group_list, e, rows, validate_group_list)
    return rows, k, n, e, xs, ws


def gmm2(
    x,
    x_scale,
    weight,
    weight_scale,
    group_list,
    *,
    validate_group_list: bool = True,
    out=None,
):
    import torch

    rows, k, n, e, xs, ws = _validate_inputs(
        x, x_scale, weight, weight_scale, group_list, validate_group_list
    )
    if out is None:
        out = torch.empty((rows, n), dtype=torch.bfloat16, device=x.device)
    else:
        if out.dtype != torch.bfloat16 or tuple(out.shape) != (rows, n) or out.device != x.device:
            raise ValueError(f"out must be bfloat16 [{rows},{n}] on the input device")
        if not out.is_contiguous():
            raise ValueError("out must be contiguous")
    if rows == 0:
        return out
    rows_eff = max(rows // max(e, 1), 1)
    block_m, block_n, block_k = stage_tiles(rows_eff, n, k)
    num_pid_n = triton.cdiv(n, block_n)
    cores = _num_aicore()
    chunk_m = 8 if num_pid_n >= cores else 1
    m_blocks = min(rows, triton.cdiv(rows, block_m) + e - 1)
    _gmm2_kernel[(num_pid_n, triton.cdiv(m_blocks, chunk_m))](
        x,
        xs,
        weight,
        ws,
        out,
        group_list,
        rows,
        k,
        n,
        e,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        CHUNK_M=chunk_m,
    )
    return out


class Gmm2Module:
    def __init__(self, cfg=None):
        self.cfg = cfg

    def run(
        self,
        x,
        x_scale,
        weight,
        weight_scale,
        group_list=None,
        *,
        out=None,
        validate_group_list=True,
        expert_offsets=None,
    ):
        if group_list is None:
            group_list = expert_offsets
        elif expert_offsets is not None:
            raise TypeError("pass either group_list or expert_offsets, not both")
        if group_list is None:
            raise TypeError("group_list/expert_offsets is required")
        return gmm2(
            x,
            x_scale,
            weight,
            weight_scale,
            group_list,
            validate_group_list=validate_group_list,
            out=out,
        )

    forward = run
