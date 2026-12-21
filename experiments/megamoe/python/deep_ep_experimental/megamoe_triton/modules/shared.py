# Copyright (c) 2026, DeepEP contributors
"""W8A8 shared-expert Triton module (single fused kernel).

One kernel launch performs, for each shared expert ``s in [0, S)`` and each
owned token row block:

1. optional BF16 -> MXFP8 input quantization (fused, no extra launch),
2. GMM1 with two ``tl.dot_scaled`` accumulators (gate/up) + BF16 rounding +
   clamp + SwiGLU + BF16 rounding + MXFP8 activation quantization,
3. GMM2 with ``tl.dot_scaled`` + BF16 output rounding into
   ``shared_out[s, b, h]``.
4. optionally, an FP32 sum across the ``S`` BF16 expert outputs -> BF16 ``y``.

The intermediate activation lives in a per-call local GM workspace.  Each
program owns a distinct token-row block for the whole shared-expert sequence,
so the intermediate store/load is program-local and needs no cross-program
synchronization.  The final per-expert BF16 rounding is preserved because
``shared_out`` is written before summing for the optional fused final output.
"""

from __future__ import annotations

import triton
import triton.language as tl

from deep_ep_experimental.megamoe.numerics import normalize_clamp


_UNSET = object()


def _align32(value: int) -> int:
    return (value + 31) // 32 * 32


def _pow2_floor(value: int) -> int:
    return 1 << (value.bit_length() - 1)


def shared_stage_tiles(batch: int, hidden: int, intermediate: int):
    """Deterministic (BM, BN1, BK1, BN2, BK2, BLOCK_HQ) for the shared kernel."""
    rows_eff = max(int(batch), 1)
    if rows_eff <= 16:
        block_m = 16
    else:
        block_m = min(triton.next_power_of_2(rows_eff), 128)
    block_n1 = max(min(triton.next_power_of_2(max(int(intermediate), 1)), 128), 32)
    per_k1 = _align32(block_m) + 2 * _align32(block_n1)
    budget_k1 = min(512, max(32, (512 * 1024 // 2) // per_k1))
    if block_n1 >= 128:
        budget_k1 = min(budget_k1, 512 if hidden >= 6144 else 256)
    max_k1 = max(_pow2_floor(budget_k1), 32)
    lowbit_h = hidden & -hidden
    if lowbit_h < 32 or hidden % 32:
        raise ValueError(f"hidden={hidden} must be a positive multiple of 32")
    block_k1 = min(max_k1, lowbit_h)

    block_n2 = max(min(triton.next_power_of_2(max(int(hidden), 1)), 128), 32)
    per_k2 = _align32(block_m) + _align32(block_n2)
    budget_k2 = min(512, max(32, (512 * 1024 // 2) // per_k2))
    if block_n2 >= 128:
        budget_k2 = min(budget_k2, 512 if intermediate >= 6144 else 256)
    max_k2 = max(_pow2_floor(budget_k2), 32)
    lowbit_i = intermediate & -intermediate
    if lowbit_i < 32 or intermediate % 32:
        raise ValueError(f"intermediate={intermediate} must be a positive multiple of 32")
    block_k2 = min(max_k2, lowbit_i)
    block_hq = max(min(128, lowbit_h), 32)
    return block_m, block_n1, block_k1, block_n2, block_k2, block_hq


_stage_tiles = shared_stage_tiles


@triton.jit(do_not_specialize=["B", "H", "I_S", "S", "limit"])
def _shared_fused_kernel(
    x_in,
    x_sf_in,
    x_bf16,
    w1,
    w1_scale,
    w2,
    w2_scale,
    act_fp8,
    act_sf,
    x_fp8_ws,
    x_sf_ws,
    shared_out,
    out_y,
    B,
    H,
    I_S,
    S,
    limit,
    BF16_INPUT: tl.constexpr,
    CLAMP_DISABLED: tl.constexpr,
    WRITE_Y: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N1: tl.constexpr,
    BLOCK_K1: tl.constexpr,
    BLOCK_N2: tl.constexpr,
    BLOCK_K2: tl.constexpr,
    BLOCK_HQ: tl.constexpr,
):
    pid_m = tl.program_id(axis=0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < B

    N1 = 2 * I_S
    k1_blocks = H // 32
    i_s_blocks = I_S // 32
    k1_groups: tl.constexpr = BLOCK_K1 // 32
    n1_groups: tl.constexpr = BLOCK_N1 // 32
    k2_groups: tl.constexpr = BLOCK_K2 // 32
    k1_iters = H // BLOCK_K1
    k2_iters = I_S // BLOCK_K2
    num_n1 = tl.cdiv(I_S, BLOCK_N1)
    num_n2 = tl.cdiv(H, BLOCK_N2)

    offs_k1 = tl.arange(0, BLOCK_K1)
    offs_kb1 = tl.arange(0, k1_groups)
    offs_k2 = tl.arange(0, BLOCK_K2)
    offs_kb2 = tl.arange(0, k2_groups)

    if BF16_INPUT:
        # Quantize only this program's token rows.  BLOCK_HQ divides H and
        # BLOCK_M is a multiple of 16 (QBM), so the loops stay mask-free on
        # columns except for the row tail.
        QBM: tl.constexpr = 16
        QG: tl.constexpr = BLOCK_HQ // 32
        q_offs_m = tl.arange(0, QBM)
        q_offs_h = tl.arange(0, BLOCK_HQ)
        q_offs_g = tl.arange(0, QG)
        q_h_blocks = H // BLOCK_HQ
        for sub in range(0, BLOCK_M // QBM):
            q_rows = pid_m * BLOCK_M + sub * QBM + q_offs_m
            q_mmask = q_rows < B
            for ph in range(0, q_h_blocks):
                q_cols = ph * BLOCK_HQ + q_offs_h
                xv = tl.load(
                    x_bf16 + q_rows[:, None].to(tl.int64) * H + q_cols[None, :],
                    mask=q_mmask[:, None],
                    other=0.0,
                ).to(tl.float32)
                groups_q = xv.reshape(QBM, QG, 32)
                amax_q = tl.max(tl.abs(groups_q), axis=2)
                eq = tl.where(amax_q > 0.0, tl.floor(tl.log2(amax_q)) - 8.0, -127.0)
                eq = tl.maximum(eq, -127.0)
                qq = groups_q * tl.exp2(-eq)[:, :, None]
                qq = tl.minimum(tl.maximum(qq, -448.0), 448.0)
                tl.store(
                    x_fp8_ws + q_rows[:, None].to(tl.int64) * H + q_cols[None, :],
                    qq.reshape(QBM, BLOCK_HQ).to(x_fp8_ws.dtype.element_ty),
                    mask=q_mmask[:, None],
                )
                q_gcols = ph * QG + q_offs_g
                tl.store(
                    x_sf_ws + q_rows[:, None].to(tl.int64) * k1_blocks + q_gcols[None, :],
                    (eq + 127.0).to(tl.int32).to(tl.uint8),
                    mask=q_mmask[:, None],
                )
        x_rows = x_fp8_ws
        x_scales = x_sf_ws
    else:
        x_rows = x_in
        x_scales = x_sf_in

    for s in range(S):
        s64 = s.to(tl.int64)
        w1_s = w1 + s64 * H * N1
        w1_sf_s = w1_scale + s64 * N1 * k1_blocks
        w2_s = w2 + s64 * I_S * H
        w2_sf_s = w2_scale + s64 * H * i_s_blocks

        # ---------------- GMM1 + SwiGLU + MXFP8 quant ----------------
        for pid_n in range(num_n1):
            offs_n = pid_n * BLOCK_N1 + tl.arange(0, BLOCK_N1)
            n_mask = offs_n < I_S
            acc_gate = tl.zeros((BLOCK_M, BLOCK_N1), dtype=tl.float32)
            acc_up = tl.zeros((BLOCK_M, BLOCK_N1), dtype=tl.float32)
            for k in range(k1_iters):
                k_ofs = k * BLOCK_K1
                kb = k * k1_groups + offs_kb1
                x_tile = tl.load(
                    x_rows + offs_m[:, None].to(tl.int64) * H + (k_ofs + offs_k1)[None, :],
                    mask=m_mask[:, None],
                    other=0.0,
                )
                wg_tile = tl.load(
                    w1_s + (k_ofs + offs_k1)[:, None] * N1 + offs_n[None, :],
                    mask=n_mask[None, :],
                    other=0.0,
                )
                wu_tile = tl.load(
                    w1_s + (k_ofs + offs_k1)[:, None] * N1 + (I_S + offs_n)[None, :],
                    mask=n_mask[None, :],
                    other=0.0,
                )
                xs_tile = tl.load(
                    x_scales + offs_m[:, None].to(tl.int64) * k1_blocks + kb[None, :],
                    mask=m_mask[:, None],
                    other=0,
                )
                wsg_tile = tl.load(
                    w1_sf_s + offs_n[:, None] * k1_blocks + kb[None, :],
                    mask=n_mask[:, None],
                    other=0,
                )
                wsu_tile = tl.load(
                    w1_sf_s + (I_S + offs_n)[:, None] * k1_blocks + kb[None, :],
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
            a = gate / (1.0 + tl.exp(neg_gate)) * up
            a = tl.where(n_mask[None, :], a, 0.0)
            a = a.to(tl.bfloat16).to(tl.float32)
            groups = a.reshape(BLOCK_M, n1_groups, 32)
            amax = tl.max(tl.abs(groups), axis=2)
            e = tl.where(amax > 0.0, tl.floor(tl.log2(amax)) - 8.0, -127.0)
            e = tl.maximum(e, -127.0)
            q = groups * tl.exp2(-e)[:, :, None]
            q = tl.minimum(tl.maximum(q, -448.0), 448.0)
            tl.store(
                act_fp8 + offs_m[:, None].to(tl.int64) * I_S + offs_n[None, :],
                q.reshape(BLOCK_M, BLOCK_N1).to(act_fp8.dtype.element_ty),
                mask=m_mask[:, None] & n_mask[None, :],
            )
            offs_gp = tl.arange(0, n1_groups)
            g_col = pid_n * n1_groups + offs_gp
            tl.store(
                act_sf + offs_m[:, None].to(tl.int64) * i_s_blocks + g_col[None, :],
                (e + 127.0).to(tl.int32).to(tl.uint8),
                mask=m_mask[:, None] & (g_col[None, :] * 32 < I_S),
            )

        # ---------------- GMM2 -> per-expert BF16 ----------------
        for pid_n2 in range(num_n2):
            offs_n2 = pid_n2 * BLOCK_N2 + tl.arange(0, BLOCK_N2)
            n2_mask = offs_n2 < H
            acc = tl.zeros((BLOCK_M, BLOCK_N2), dtype=tl.float32)
            for k in range(k2_iters):
                k_ofs = k * BLOCK_K2
                kb = k * k2_groups + offs_kb2
                a_tile = tl.load(
                    act_fp8 + offs_m[:, None].to(tl.int64) * I_S + (k_ofs + offs_k2)[None, :],
                    mask=m_mask[:, None],
                    other=0.0,
                )
                asf_tile = tl.load(
                    act_sf + offs_m[:, None].to(tl.int64) * i_s_blocks + kb[None, :],
                    mask=m_mask[:, None],
                    other=0,
                )
                w2_tile = tl.load(
                    w2_s + (k_ofs + offs_k2)[:, None] * H + offs_n2[None, :],
                    mask=n2_mask[None, :],
                    other=0.0,
                )
                w2sf_tile = tl.load(
                    w2_sf_s + offs_n2[:, None] * i_s_blocks + kb[None, :],
                    mask=n2_mask[:, None],
                    other=0,
                )
                acc = tl.dot_scaled(
                    a_tile, asf_tile, "e4m3", w2_tile, w2sf_tile, "e4m3", acc=acc
                )
            tl.store(
                shared_out
                + (s64 * B + offs_m[:, None].to(tl.int64)) * H
                + offs_n2[None, :],
                acc.to(shared_out.dtype.element_ty),
                mask=m_mask[:, None] & n2_mask[None, :],
            )

    if WRITE_Y:
        for pid_n2 in range(num_n2):
            offs_n2 = pid_n2 * BLOCK_N2 + tl.arange(0, BLOCK_N2)
            n2_mask = offs_n2 < H
            acc_y = tl.zeros((BLOCK_M, BLOCK_N2), dtype=tl.float32)
            for s in range(S):
                s64 = s.to(tl.int64)
                acc_y += tl.load(
                    shared_out
                    + (s64 * B + offs_m[:, None].to(tl.int64)) * H
                    + offs_n2[None, :],
                    mask=m_mask[:, None] & n2_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
            tl.store(
                out_y + offs_m[:, None].to(tl.int64) * H + offs_n2[None, :],
                acc_y.to(out_y.dtype.element_ty),
                mask=m_mask[:, None] & n2_mask[None, :],
            )


def _unpack_pair(value, scale, name: str):
    if scale is None and isinstance(value, (tuple, list)) and len(value) == 2:
        value, scale = value
    if not hasattr(value, "dtype") or not hasattr(scale, "dtype"):
        raise TypeError(f"{name} must be a (data, scale) pair or explicit data/scale arguments")
    return value, scale


class SharedModule:
    """W8A8 dense shared-expert module (single fused Triton kernel)."""

    def __init__(self, cfg=None, activation_clamp=_UNSET, *, clamp=_UNSET):
        self.cfg = cfg
        if clamp is not _UNSET:
            if activation_clamp is not _UNSET:
                raise TypeError("pass either activation_clamp or clamp, not both")
            activation_clamp = clamp
        if activation_clamp is _UNSET:
            activation_clamp = getattr(cfg, "activation_clamp", None) if cfg is not None else None
        if activation_clamp is not None:
            normalize_clamp(activation_clamp)
        self.activation_clamp = activation_clamp

    def run(
        self,
        x,
        x_sf=None,
        *args,
        w1=None,
        w1_scale=None,
        w2=None,
        w2_scale=None,
        out=None,
        out_y=None,
        activation_clamp=_UNSET,
        clamp=_UNSET,
        workspace=None,
        validate: bool = True,
    ):
        import torch

        if clamp is not _UNSET:
            if activation_clamp is not _UNSET:
                raise TypeError("pass either activation_clamp or clamp, not both")
            activation_clamp = clamp
        if x_sf is None and isinstance(x, (tuple, list)) and len(x) == 2:
            x, x_sf = x
        if len(args) == 1 and hasattr(args[0], "shared_w1_data") and hasattr(args[0], "shared_w2_data"):
            if w1 is not None or w2 is not None:
                raise TypeError("prepared weights supplied both positionally and by keyword")
            prepared = args[0]
            w1, w1_scale = prepared.shared_w1_data, prepared.shared_w1_scale
            w2, w2_scale = prepared.shared_w2_data, prepared.shared_w2_scale
            args = ()
        elif len(args) == 1 and hasattr(args[0], "shared_w1") and hasattr(args[0], "shared_w2"):
            if w1 is not None or w2 is not None:
                raise TypeError("prepared weights supplied both positionally and by keyword")
            prepared = args[0]
            w1, w2 = prepared.shared_w1, prepared.shared_w2
            args = ()
        if len(args) == 2:
            if any(v is not None for v in (w1, w1_scale, w2, w2_scale)):
                raise TypeError("pass shared weights either positionally (w1_pair, w2_pair) or by keyword")
            w1, w2 = args
        elif len(args) == 4:
            if any(v is not None for v in (w1, w1_scale, w2, w2_scale)):
                raise TypeError("pass shared weights either positionally or by keyword")
            w1, w1_scale, w2, w2_scale = args
        elif len(args) == 1:
            if w1 is not None:
                raise TypeError("duplicate w1 argument")
            w1 = args[0]
        elif len(args) != 0:
            raise TypeError(f"unexpected positional arguments: expected 0, 2 or 4, got {len(args)}")

        if w1 is None and w2 is None and self.cfg is not None and int(self.cfg.S) == 0:
            if not isinstance(x, torch.Tensor) or x.ndim != 2:
                raise TypeError("x must be a 2D torch.Tensor")
            batch, hidden = (int(v) for v in x.shape)
            if hidden != int(self.cfg.H):
                raise ValueError(f"config H={self.cfg.H} does not match x H={hidden}")
            self.cfg.validate_shared_batch(batch)
            if out is None:
                shared_out = torch.empty((0, batch, hidden), dtype=torch.bfloat16, device=x.device)
            else:
                if (
                    not isinstance(out, torch.Tensor)
                    or out.dtype != torch.bfloat16
                    or tuple(out.shape) != (0, batch, hidden)
                    or out.device != x.device
                    or not out.is_contiguous()
                ):
                    raise ValueError(f"out must be contiguous BF16 [0,{batch},{hidden}] on x.device")
                shared_out = out
            if out_y is not None:
                if (
                    not isinstance(out_y, torch.Tensor)
                    or out_y.dtype != torch.bfloat16
                    or tuple(out_y.shape) != (batch, hidden)
                    or out_y.device != x.device
                    or not out_y.is_contiguous()
                ):
                    raise ValueError(f"out_y must be contiguous BF16 [{batch},{hidden}] on x.device")
                if batch > 0:
                    if x.device.type == "npu":
                        # Keep the single-kernel contract even for the empty
                        # shared-expert case: S=0 skips the expert loops and
                        # the WRITE_Y pass writes the zero FP32 sum once.
                        inter = int(self.cfg.shared_intermediate)
                        dummy_fp8 = torch.empty((1, 64, 128), dtype=torch.float8_e4m3fn, device=x.device)
                        dummy_u8 = torch.empty((1, 128, 4), dtype=torch.uint8, device=x.device)
                        dummy_bf16 = torch.empty((1, 64), dtype=torch.bfloat16, device=x.device)
                        block_m, block_n1, block_k1, block_n2, block_k2, block_hq = shared_stage_tiles(
                            batch, hidden, inter
                        )
                        _shared_fused_kernel[(triton.cdiv(batch, block_m),)](
                            dummy_fp8,
                            dummy_u8,
                            dummy_bf16,
                            dummy_fp8,
                            dummy_u8,
                            dummy_fp8,
                            dummy_u8,
                            dummy_fp8,
                            dummy_u8,
                            dummy_fp8,
                            dummy_u8,
                            shared_out,
                            out_y,
                            batch,
                            hidden,
                            inter,
                            0,
                            0.0,
                            BF16_INPUT=False,
                            CLAMP_DISABLED=True,
                            WRITE_Y=True,
                            BLOCK_M=block_m,
                            BLOCK_N1=block_n1,
                            BLOCK_K1=block_k1,
                            BLOCK_N2=block_n2,
                            BLOCK_K2=block_k2,
                            BLOCK_HQ=block_hq,
                        )
                    else:
                        out_y.zero_()
            return shared_out

        w1, w1_scale = _unpack_pair(w1, w1_scale, "w1")
        w2, w2_scale = _unpack_pair(w2, w2_scale, "w2")

        if activation_clamp is _UNSET:
            activation_clamp = self.activation_clamp
        if activation_clamp is not None:
            clamp_limit = normalize_clamp(activation_clamp)
        else:
            clamp_limit = None

        if not isinstance(x, torch.Tensor):
            raise TypeError("x must be a torch.Tensor")
        if x.ndim != 2:
            raise ValueError(f"x must be 2D [B,H], got shape {tuple(x.shape)}")
        batch, hidden = (int(v) for v in x.shape)
        if hidden <= 0 or hidden % 32:
            raise ValueError(f"hidden must be a positive multiple of 32, got H={hidden}")
        if not x.is_contiguous():
            raise ValueError("x must be contiguous")

        bf16_input = x.dtype == torch.bfloat16
        if bf16_input:
            if x_sf is not None:
                raise ValueError("x_sf must be omitted when x is BF16")
        elif x.dtype == torch.float8_e4m3fn:
            if x_sf is None:
                raise ValueError("FP8 x requires x_sf")
            if not isinstance(x_sf, torch.Tensor):
                raise TypeError("x_sf must be a torch.Tensor")
            if not x_sf.is_contiguous():
                raise ValueError("x_sf must be contiguous")
            if x_sf.dtype == torch.int16:
                # Buffer views may carry packed int16 [B,H/64]; reinterpret
                # bytes as [B,H/32] uint8 without numeric conversion.
                if hidden % 64 or tuple(x_sf.shape) != (batch, hidden // 64):
                    raise ValueError(f"packed x_sf must be int16 [{batch},{hidden // 64}], got {tuple(x_sf.shape)}")
                if x_sf.device != x.device:
                    raise ValueError("x_sf must be on x.device")
                x_sf = x_sf.view(torch.uint8).reshape(batch, hidden // 32)
            elif x_sf.dtype != torch.uint8:
                raise TypeError("x_sf must be a uint8 E8M0 tensor or packed int16")
            if x_sf.ndim != 2 or tuple(x_sf.shape) != (batch, hidden // 32) or x_sf.device != x.device:
                raise ValueError(f"x_sf must be uint8 [{batch},{hidden // 32}] on x.device")
        else:
            raise TypeError(f"x must be BF16 or float8_e4m3fn, got {x.dtype}")

        for name, tensor in (
            ("w1", w1),
            ("w1_scale", w1_scale),
            ("w2", w2),
            ("w2_scale", w2_scale),
        ):
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"{name} must be a torch.Tensor")
        if w1.dtype != torch.float8_e4m3fn or w2.dtype != torch.float8_e4m3fn:
            raise TypeError("shared w1/w2 must be float8_e4m3fn")
        if w1_scale.dtype != torch.uint8 or w2_scale.dtype != torch.uint8:
            raise TypeError("shared w1_scale/w2_scale must be uint8")
        if w1.ndim != 3 or w1.shape[1] != hidden or w1.shape[2] % 2:
            raise ValueError(f"w1 must be [S,H,2I_s] with H={hidden}, got {tuple(w1.shape)}")
        s_count, _, n1 = (int(v) for v in w1.shape)
        inter = n1 // 2
        if s_count <= 0:
            raise ValueError("shared w1 must have S >= 1")
        if inter % 32:
            raise ValueError(f"shared intermediate must be divisible by 32, got I_s={inter}")
        if tuple(w2.shape) != (s_count, inter, hidden):
            raise ValueError(f"w2 must be [S,I_s,H]=[{s_count},{inter},{hidden}], got {tuple(w2.shape)}")
        if tuple(w1_scale.shape) != (s_count, n1, hidden // 32):
            raise ValueError(
                f"w1_scale must be N-major [{s_count},{n1},{hidden // 32}], got {tuple(w1_scale.shape)}"
            )
        if tuple(w2_scale.shape) != (s_count, hidden, inter // 32):
            raise ValueError(
                f"w2_scale must be N-major [{s_count},{hidden},{inter // 32}], got {tuple(w2_scale.shape)}"
            )
        tensors = (w1, w1_scale, w2, w2_scale)
        if x_sf is not None:
            tensors = (*tensors, x_sf)
        if any(t.device != x.device for t in tensors):
            raise ValueError("all shared inputs/weights must share a device")
        if any(not t.is_contiguous() for t in (w1, w1_scale, w2, w2_scale)):
            raise ValueError("shared weights and scales must be contiguous")

        if self.cfg is not None:
            cfg = self.cfg
            if int(cfg.H) != hidden:
                raise ValueError(f"config H={cfg.H} does not match x H={hidden}")
            if int(cfg.S) != s_count:
                raise ValueError(f"config S={cfg.S} does not match weights S={s_count}")
            if int(cfg.shared_intermediate) != inter:
                raise ValueError(
                    f"config shared_intermediate={cfg.shared_intermediate} does not match weights I_s={inter}"
                )
            cfg.validate_shared_batch(batch)

        if out is None:
            shared_out = torch.empty((s_count, batch, hidden), dtype=torch.bfloat16, device=x.device)
        else:
            if (
                not isinstance(out, torch.Tensor)
                or out.dtype != torch.bfloat16
                or tuple(out.shape) != (s_count, batch, hidden)
                or out.device != x.device
                or not out.is_contiguous()
            ):
                raise ValueError(
                    f"out must be contiguous BF16 [{s_count},{batch},{hidden}] on x.device"
                )
            shared_out = out
        if out_y is not None:
            if (
                not isinstance(out_y, torch.Tensor)
                or out_y.dtype != torch.bfloat16
                or tuple(out_y.shape) != (batch, hidden)
                or out_y.device != x.device
                or not out_y.is_contiguous()
            ):
                raise ValueError(f"out_y must be contiguous BF16 [{batch},{hidden}] on x.device")

        if batch == 0:
            return shared_out

        act_fp8 = torch.empty((batch, inter), dtype=torch.float8_e4m3fn, device=x.device)
        act_sf = torch.empty((batch, inter // 32), dtype=torch.uint8, device=x.device)
        if workspace is not None:
            if isinstance(workspace, dict):
                act_fp8 = workspace.get("act_fp8", act_fp8)
                act_sf = workspace.get("act_sf", act_sf)
            elif isinstance(workspace, (tuple, list)) and len(workspace) >= 2:
                act_fp8, act_sf = workspace[0], workspace[1]
            else:
                raise TypeError("workspace must be a dict or a tuple (act_fp8, act_sf)")
            if (
                not isinstance(act_fp8, torch.Tensor)
                or act_fp8.dtype != torch.float8_e4m3fn
                or tuple(act_fp8.shape) != (batch, inter)
                or act_fp8.device != x.device
                or not act_fp8.is_contiguous()
            ):
                raise ValueError(f"workspace act_fp8 must be float8_e4m3fn [{batch},{inter}] on x.device")
            if (
                not isinstance(act_sf, torch.Tensor)
                or act_sf.dtype != torch.uint8
                or tuple(act_sf.shape) != (batch, inter // 32)
                or act_sf.device != x.device
                or not act_sf.is_contiguous()
            ):
                raise ValueError(f"workspace act_sf must be uint8 [{batch},{inter // 32}] on x.device")

        if bf16_input:
            x_fp8_ws = torch.empty((batch, hidden), dtype=torch.float8_e4m3fn, device=x.device)
            x_sf_ws = torch.empty((batch, hidden // 32), dtype=torch.uint8, device=x.device)
            x_in = x_fp8_ws
            x_sf_in = x_sf_ws
            x_bf16 = x
        else:
            x_in = x
            x_sf_in = x_sf
            x_fp8_ws = act_fp8
            x_sf_ws = act_sf
            x_bf16 = x

        block_m, block_n1, block_k1, block_n2, block_k2, block_hq = shared_stage_tiles(
            batch, hidden, inter
        )
        grid = (triton.cdiv(batch, block_m),)
        write_y = out_y is not None
        out_y_arg = out_y if write_y else shared_out
        limit = 0.0 if clamp_limit is None else float(clamp_limit)
        _shared_fused_kernel[grid](
            x_in,
            x_sf_in,
            x_bf16,
            w1,
            w1_scale,
            w2,
            w2_scale,
            act_fp8,
            act_sf,
            x_fp8_ws,
            x_sf_ws,
            shared_out,
            out_y_arg,
            batch,
            hidden,
            inter,
            s_count,
            limit,
            BF16_INPUT=bf16_input,
            CLAMP_DISABLED=clamp_limit is None,
            WRITE_Y=write_y,
            BLOCK_M=block_m,
            BLOCK_N1=block_n1,
            BLOCK_K1=block_k1,
            BLOCK_N2=block_n2,
            BLOCK_K2=block_k2,
            BLOCK_HQ=block_hq,
        )
        return shared_out

    forward = run
