# Copyright (c) 2026, DeepEP contributors
"""Grouped W8A8 GMM1 + clamp + SwiGLU + MXFP8 quantization kernel.

Inputs follow the prepared-weight contract:

    x             [M, K]          float8_e4m3fn
    x_scale       [M, K/32]       uint8 E8M0 (row major)
    weight        [E, K, 2I]      float8_e4m3fn (gate | up along N)
    weight_scale  [E, 2I, K/32]   uint8 E8M0 (N-major)
    group_list    [E]             int64 row cumsum, last == M

Outputs:

    y             [M, I]          float8_e4m3fn
    y_scale       [M, ceil(I/32)] uint8 E8M0
"""

from __future__ import annotations

import triton
import triton.language as tl

from deep_ep_experimental.megamoe.numerics import normalize_clamp


_TILE_BUDGET_BYTES = 512 * 1024 // 2
_BK_MAX = 512
_BK_MIN = 32
_DECODE_ROWS = 16
_BM_CAP = 128
_NUM_B = 2


def _align32(value: int) -> int:
    return (value + 31) // 32 * 32


def _pow2_floor(value: int) -> int:
    return 1 << (value.bit_length() - 1)


def _num_aicore() -> int:
    try:
        return int(triton.runtime.driver.active.utils.get_device_properties("npu")["num_aicore"])
    except Exception:
        return 28


def stage_tiles(rows: int, n: int, k: int):
    """Deterministic grouped GMM1 tile selection.

    ``BLOCK_M`` and ``BLOCK_N`` are powers of two (AIC cube scale-tile
    constraint); ``BLOCK_K`` is a power-of-two divisor of ``K`` so the K loop
    needs no dynamic K-axis mask on the narrow int8 scale tiles.
    """
    rows_eff = max(int(rows), 1)
    if rows_eff <= _DECODE_ROWS:
        block_m, bn_cap = 16, 128
    else:
        block_m = min(triton.next_power_of_2(rows_eff), _BM_CAP)
        bn_cap = 128
    block_n = max(min(triton.next_power_of_2(max(int(n), 1)), bn_cap), 32)
    per_k = _align32(block_m) + _NUM_B * _align32(block_n)
    budget_bk = min(_BK_MAX, max(_BK_MIN, _TILE_BUDGET_BYTES // per_k))
    if block_n >= 128:
        budget_bk = min(budget_bk, 512 if k >= 6144 else 256)
    max_bk = max(_pow2_floor(budget_bk), _BK_MIN)
    lowbit = k & -k
    if lowbit < _BK_MIN:
        raise ValueError(f"K={k} must be divisible by 32 for MX scale groups")
    block_k = min(max_bk, lowbit)
    return block_m, block_n, block_k


_stage_tiles = stage_tiles


def _io_shape(rows: int, intermediate: int):
    return (rows, intermediate), (rows, triton.cdiv(intermediate, 32))


@triton.jit(do_not_specialize=["M", "N", "K", "HALF_N", "NUM_GROUPS", "limit"])
def _gmm_swiglu_quant_kernel(
    x,
    weight,
    x_scale,
    weight_scale,
    y,
    y_scale,
    group_list,
    route_w,
    M,
    N,
    K,
    HALF_N,
    NUM_GROUPS,
    limit,
    CLAMP_DISABLED: tl.constexpr,
    EARLY_ROUTE_WEIGHT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    CHUNK_M: tl.constexpr,
):
    K_GROUPS: tl.constexpr = BLOCK_K // 32
    N_GROUPS: tl.constexpr = BLOCK_N // 32
    pid_n = tl.program_id(axis=0)
    pid_c = tl.program_id(axis=1)
    half_n = HALF_N
    i_blocks = tl.cdiv(half_n, 32)
    k_blocks = K // 32
    k_iters = K // BLOCK_K

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    offs_kb = tl.arange(0, K_GROUPS)
    n_mask = offs_n < half_n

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

                acc_gate = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                acc_up = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                for k in range(0, k_iters):
                    k_ofs = k * BLOCK_K
                    kb = k * K_GROUPS + offs_kb
                    x_tile = tl.load(
                        x + offs_m[:, None].to(tl.int64) * K + (k_ofs + offs_k)[None, :],
                        mask=m_mask[:, None],
                        other=0.0,
                    )
                    wg_tile = tl.load(
                        w_g + (k_ofs + offs_k)[:, None] * N + offs_n[None, :],
                        mask=n_mask[None, :],
                        other=0.0,
                    )
                    wu_tile = tl.load(
                        w_g + (k_ofs + offs_k)[:, None] * N + (half_n + offs_n)[None, :],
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
                        ws_g + (half_n + offs_n)[:, None] * k_blocks + kb[None, :],
                        mask=n_mask[:, None],
                        other=0,
                    )
                    acc_gate = tl.dot_scaled(
                        x_tile, xs_tile, "e4m3", wg_tile, wsg_tile, "e4m3", acc=acc_gate
                    )
                    acc_up = tl.dot_scaled(
                        x_tile, xs_tile, "e4m3", wu_tile, wsu_tile, "e4m3", acc=acc_up
                    )

                gate = acc_gate.to(tl.bfloat16).to(tl.float32)
                up = acc_up.to(tl.bfloat16).to(tl.float32)
                if not CLAMP_DISABLED:
                    gate = tl.minimum(gate, limit)
                    up = tl.minimum(tl.maximum(up, -limit), limit)
                neg_gate = tl.minimum(tl.maximum(-gate, -80.0), 80.0)
                s = gate / (1.0 + tl.exp(neg_gate)) * up
                if EARLY_ROUTE_WEIGHT:
                    route = tl.load(route_w + offs_m.to(tl.int64), mask=m_mask, other=0.0).to(tl.float32)
                    s = s * route[:, None]
                s = tl.where(n_mask[None, :], s, 0.0)
                s = s.to(tl.bfloat16).to(tl.float32)

                groups = s.reshape(BLOCK_M, N_GROUPS, 32)
                amax = tl.max(tl.abs(groups), axis=2)
                e = tl.where(amax > 0.0, tl.floor(tl.log2(amax)) - 8.0, -127.0)
                e = tl.maximum(e, -127.0)
                q = groups * tl.exp2(-e)[:, :, None]
                q = tl.minimum(tl.maximum(q, -448.0), 448.0)
                tl.store(
                    y + offs_m[:, None].to(tl.int64) * half_n + offs_n[None, :],
                    q.reshape(BLOCK_M, BLOCK_N).to(y.dtype.element_ty),
                    mask=m_mask[:, None] & n_mask[None, :],
                )
                offs_gp = tl.arange(0, N_GROUPS)
                g_col = pid_n * N_GROUPS + offs_gp
                tl.store(
                    y_scale + offs_m[:, None].to(tl.int64) * i_blocks + g_col[None, :],
                    (e + 127.0).to(tl.int32).to(tl.uint8),
                    mask=m_mask[:, None] & (g_col[None, :] * 32 < half_n),
                )
        flat = flat_next
        start = end
        g += 1


def _as_u8(tensor, name: str):
    import torch

    e8m0 = getattr(torch, "float8_e8m0fnu", None)
    if tensor.dtype == torch.uint8:
        return tensor
    if e8m0 is not None and tensor.dtype == e8m0:
        return tensor.view(torch.uint8)
    raise TypeError(f"{name} must be uint8 E8M0 scales, got {tensor.dtype}")


def _validate_group_list(group_list, num_groups: int, rows: int, validate: bool):
    import torch

    if not isinstance(group_list, torch.Tensor):
        raise TypeError("group_list must be a torch.Tensor")
    if group_list.dtype != torch.int64:
        raise TypeError(f"group_list must be int64, got {group_list.dtype}")
    if group_list.ndim != 1 or int(group_list.numel()) != num_groups:
        raise ValueError(f"group_list must have shape [{num_groups}], got {tuple(group_list.shape)}")
    if not group_list.is_contiguous():
        raise ValueError("group_list must be contiguous")
    if validate:
        values = group_list.detach().cpu().tolist()
        previous = 0
        for value in values:
            if not isinstance(value, int) or value < previous or value > rows:
                raise ValueError(
                    f"group_list must be nonnegative, monotonic, and <= rows={rows}; got {values}"
                )
            previous = value
        if values and values[-1] != rows:
            raise ValueError(f"group_list last value must equal rows={rows}, got {values[-1]}")
        if not values and rows:
            raise ValueError("group_list must be nonempty when rows > 0")


def _validate_inputs(
    x,
    x_scale,
    weight,
    weight_scale,
    group_list,
    route_w,
    early_route_weight,
    activation_clamp,
    validate_group_list,
):
    import torch

    if not isinstance(x, torch.Tensor):
        raise TypeError("x must be a torch.Tensor")
    if x.dtype != torch.float8_e4m3fn:
        raise TypeError(f"x must be float8_e4m3fn, got {x.dtype}")
    if x.ndim != 2:
        raise ValueError(f"x must be 2D [M,K], got shape {tuple(x.shape)}")
    if not x.is_contiguous():
        raise ValueError("x must be contiguous")
    rows, k = (int(v) for v in x.shape)
    if k <= 0 or k % 32:
        raise ValueError(f"K must be a positive multiple of 32, got K={k}")
    if not isinstance(weight, torch.Tensor) or weight.dtype != torch.float8_e4m3fn:
        raise TypeError("weight must be a contiguous float8_e4m3fn tensor")
    if weight.ndim != 3:
        raise ValueError(f"weight must be 3D [E,K,2I], got shape {tuple(weight.shape)}")
    if int(weight.shape[0]) < 1 or int(weight.shape[1]) != k:
        raise ValueError(f"weight must be [E,K,2I] with E>=1 and K={k}, got {tuple(weight.shape)}")
    e, _, n = (int(v) for v in weight.shape)
    if n <= 0 or n % 2:
        raise ValueError(f"weight N must be a positive even width, got N={n}")
    if not weight.is_contiguous():
        raise ValueError("weight must be contiguous")
    k_blocks = k // 32
    wscale = _as_u8(weight_scale, "weight_scale")
    if wscale.ndim != 3 or tuple(wscale.shape) != (e, n, k_blocks):
        raise ValueError(
            f"weight_scale must be N-major [{e},{n},{k_blocks}], got {tuple(weight_scale.shape)}"
        )
    if not weight_scale.is_contiguous():
        raise ValueError("weight_scale must be contiguous")
    xsc = _as_u8(x_scale, "x_scale")
    if xsc.ndim != 2 or tuple(xsc.shape) != (rows, k_blocks):
        raise ValueError(f"x_scale must be [{rows},{k_blocks}], got {tuple(x_scale.shape)}")
    if not x_scale.is_contiguous():
        raise ValueError("x_scale must be contiguous")
    if not isinstance(group_list, torch.Tensor):
        raise TypeError("group_list must be a torch.Tensor")
    devices = {
        x.device,
        weight.device,
        weight_scale.device,
        x_scale.device,
        group_list.device,
    }
    if len(devices) != 1:
        raise ValueError("all gmm_swiglu_quant tensors must share a device")
    _validate_group_list(group_list, e, rows, validate_group_list)
    if route_w is not None:
        if not isinstance(route_w, torch.Tensor) or route_w.dtype != torch.float32:
            raise TypeError("route_w must be an FP32 torch.Tensor")
        if route_w.ndim != 1 or int(route_w.numel()) != rows or route_w.device != x.device:
            raise ValueError(f"route_w must be FP32 [{rows}] on the input device")
        if not route_w.is_contiguous():
            raise ValueError("route_w must be contiguous")
    if early_route_weight and route_w is None:
        raise ValueError("early_route_weight=True requires route_w")
    if activation_clamp is not None:
        normalize_clamp(activation_clamp)
    return rows, k, n, e, wscale, xsc


def gmm_swiglu_quant(
    x,
    x_scale,
    weight,
    weight_scale,
    group_list,
    route_w=None,
    activation_clamp=None,
    *,
    early_route_weight: bool = False,
    validate_group_list: bool = True,
    out=None,
    scale_out=None,
):
    import torch

    rows, k, n, e, wscale, xsc = _validate_inputs(
        x,
        x_scale,
        weight,
        weight_scale,
        group_list,
        route_w,
        early_route_weight,
        activation_clamp,
        validate_group_list,
    )
    intermediate = n // 2
    y_shape, ys_shape = _io_shape(rows, intermediate)
    if rows == 0:
        if out is None:
            out = torch.empty(y_shape, dtype=torch.float8_e4m3fn, device=x.device)
        if scale_out is None:
            scale_out = torch.empty(ys_shape, dtype=torch.uint8, device=x.device)
        return out, scale_out

    if out is None:
        out = torch.empty(y_shape, dtype=torch.float8_e4m3fn, device=x.device)
    else:
        if out.dtype != torch.float8_e4m3fn or tuple(out.shape) != y_shape or out.device != x.device:
            raise ValueError(f"out must be float8_e4m3fn {y_shape} on the input device")
        if not out.is_contiguous():
            raise ValueError("out must be contiguous")
    if scale_out is None:
        scale_out = torch.empty(ys_shape, dtype=torch.uint8, device=x.device)
    else:
        if scale_out.dtype != torch.uint8 or tuple(scale_out.shape) != ys_shape or scale_out.device != x.device:
            raise ValueError(f"scale_out must be uint8 {ys_shape} on the input device")
        if not scale_out.is_contiguous():
            raise ValueError("scale_out must be contiguous")

    rows_eff = max(rows // max(e, 1), 1)
    block_m, block_n, block_k = stage_tiles(rows_eff, intermediate, k)
    num_pid_n = triton.cdiv(intermediate, block_n)
    cores = _num_aicore()
    chunk_m = 8 if num_pid_n >= cores else 1
    m_blocks = min(rows, triton.cdiv(rows, block_m) + e - 1)
    limit = 0.0 if activation_clamp is None else float(normalize_clamp(activation_clamp))
    route_ptr = route_w if route_w is not None else x_scale
    _gmm_swiglu_quant_kernel[(num_pid_n, triton.cdiv(m_blocks, chunk_m))](
        x,
        weight,
        xsc,
        wscale,
        out,
        scale_out,
        group_list,
        route_ptr,
        rows,
        n,
        k,
        intermediate,
        e,
        limit,
        CLAMP_DISABLED=activation_clamp is None,
        EARLY_ROUTE_WEIGHT=bool(early_route_weight),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        CHUNK_M=chunk_m,
    )
    return out, scale_out


_UNSET = object()


class GmmSwigluQuantModule:
    def __init__(
        self,
        cfg=None,
        activation_clamp=_UNSET,
        early_route_weight: bool = False,
        *,
        clamp=_UNSET,
        early_weight=None,
    ):
        self.cfg = cfg
        if clamp is not _UNSET:
            if activation_clamp is not _UNSET:
                raise TypeError("pass either activation_clamp or clamp, not both")
            activation_clamp = clamp
        if activation_clamp is _UNSET:
            activation_clamp = getattr(cfg, "activation_clamp", None) if cfg is not None else None
        if activation_clamp is not None:
            normalize_clamp(activation_clamp)
        if early_weight is not None:
            early_route_weight = bool(early_weight)
        self.activation_clamp = activation_clamp
        self.early_route_weight = bool(early_route_weight)

    def run(
        self,
        x,
        x_scale,
        weight,
        weight_scale,
        group_list=None,
        route_w=None,
        *,
        activation_clamp=_UNSET,
        out=None,
        scale_out=None,
        validate_group_list: bool = True,
        expert_offsets=None,
        route_weights=None,
    ):
        if group_list is None:
            group_list = expert_offsets
        elif expert_offsets is not None:
            raise TypeError("pass either group_list or expert_offsets, not both")
        if group_list is None:
            raise TypeError("group_list/expert_offsets is required")
        if route_weights is not None:
            if route_w is not None:
                raise TypeError("pass either route_w or route_weights, not both")
            route_w = route_weights
        if activation_clamp is _UNSET:
            activation_clamp = self.activation_clamp
        return gmm_swiglu_quant(
            x,
            x_scale,
            weight,
            weight_scale,
            group_list,
            route_w=route_w,
            activation_clamp=activation_clamp,
            early_route_weight=self.early_route_weight,
            validate_group_list=validate_group_list,
            out=out,
            scale_out=scale_out,
        )

    forward = run
