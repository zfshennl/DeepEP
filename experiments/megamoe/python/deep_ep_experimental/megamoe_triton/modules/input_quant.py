# Copyright (c) 2026, DeepEP contributors
"""BF16 -> MXFP8 input quantization (block size 32, E8M0 scales).

The numerical contract matches ``deep_ep_experimental.megamoe.reference``:
the BF16 input is rounded to BF16 (already BF16 here), each 32-element block
computes ``e = max(floor(log2(amax)) - 8, -127)`` (zero block -> scale byte 0),
and the scaled value is clamped to +/-448 before the E4M3 conversion.
"""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def _input_quant_kernel(
    x,
    x_fp8,
    x_sf,
    M,
    K,
    BLOCK_M: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_m = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = offs_h < K
    m_mask = offs_m < M
    mask = m_mask[:, None] & h_mask[None, :]

    values = tl.load(
        x + offs_m[:, None].to(tl.int64) * K + offs_h[None, :],
        mask=mask,
        other=0.0,
    ).to(tl.float32)

    groups_per_block: tl.constexpr = BLOCK_H // 32
    groups = values.reshape(BLOCK_M, groups_per_block, 32)
    amax = tl.max(tl.abs(groups), axis=2)
    exponent = tl.where(amax > 0.0, tl.floor(tl.log2(amax)) - 8.0, -127.0)
    exponent = tl.maximum(exponent, -127.0)
    q = groups * tl.exp2(-exponent)[:, :, None]
    q = tl.minimum(tl.maximum(q, -448.0), 448.0)

    tl.store(
        x_fp8 + offs_m[:, None].to(tl.int64) * K + offs_h[None, :],
        q.reshape(BLOCK_M, BLOCK_H).to(x_fp8.dtype.element_ty),
        mask=mask,
    )
    offs_g = pid_h * groups_per_block + tl.arange(0, groups_per_block)
    k_blocks = K // 32
    tl.store(
        x_sf + offs_m[:, None].to(tl.int64) * k_blocks + offs_g[None, :],
        (exponent + 127.0).to(tl.int32).to(tl.uint8),
        mask=m_mask[:, None] & (offs_g[None, :] * 32 < K),
    )


def _validate_input(x):
    import torch

    if not isinstance(x, torch.Tensor):
        raise TypeError("x must be a torch.Tensor")
    if x.dtype != torch.bfloat16:
        raise TypeError(f"input_quant expects BF16 x, got {x.dtype}")
    if x.ndim != 2:
        raise ValueError(f"input_quant expects 2D [B,H] x, got shape {tuple(x.shape)}")
    if x.shape[1] % 32:
        raise ValueError(f"input_quant requires H divisible by 32, got H={x.shape[1]}")


def _tile_shape(rows: int, hidden: int):
    block_m = 8 if rows > 8 else max(1, triton.next_power_of_2(max(rows, 1)))
    block_m = min(block_m, 16)
    block_h = min(triton.next_power_of_2(max(hidden, 32)), 1024)
    block_h = max(block_h, 32)
    return block_m, block_h


def input_quant(x, out=None, scale_out=None):
    """Quantize BF16 ``x [B,H]`` to FP8 ``[B,H]`` + uint8 scales ``[B,H/32]``."""
    import torch

    _validate_input(x)
    batch, hidden = (int(v) for v in x.shape)
    if out is None:
        out = torch.empty((batch, hidden), dtype=torch.float8_e4m3fn, device=x.device)
    else:
        if out.dtype != torch.float8_e4m3fn or tuple(out.shape) != (batch, hidden) or out.device != x.device:
            raise ValueError("out must be float8_e4m3fn [B,H] on the input device")
        if not out.is_contiguous():
            raise ValueError("out must be contiguous")
    if scale_out is None:
        scale_out = torch.empty((batch, hidden // 32), dtype=torch.uint8, device=x.device)
    else:
        if (
            scale_out.dtype != torch.uint8
            or tuple(scale_out.shape) != (batch, hidden // 32)
            or scale_out.device != x.device
        ):
            raise ValueError("scale_out must be uint8 [B,H/32] on the input device")
        if not scale_out.is_contiguous():
            raise ValueError("scale_out must be contiguous")
    if batch == 0:
        return out, scale_out
    x_contiguous = x if x.is_contiguous() else x.contiguous()
    block_m, block_h = _tile_shape(batch, hidden)
    grid = (triton.cdiv(hidden, block_h), triton.cdiv(batch, block_m))
    _input_quant_kernel[grid](
        x_contiguous,
        out,
        scale_out,
        batch,
        hidden,
        BLOCK_M=block_m,
        BLOCK_H=block_h,
    )
    return out, scale_out


class InputQuantModule:
    def __init__(self, cfg=None):
        self.cfg = cfg

    def run(self, x, out=None, scale_out=None):
        return input_quant(x, out=out, scale_out=scale_out)

    forward = run
