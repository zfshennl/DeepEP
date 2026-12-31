# Copyright (c) 2026, DeepEP contributors
"""Offline W8A8 weight preparation for the MegaMoE Triton kernels.

Raw ND FP8 weights use the repository's ``[E, N, K]`` layout with a gate/up
concatenated first dimension for GMM1 and N-major E8M0 scales.  The Triton
kernels consume ``[E, K, N]`` E4M3 data and ``[E, N, K/32]`` uint8 scales so
that ``tl.dot_scaled`` can load ``[K_tile, N_tile]`` and ``[N_tile, K/32]``
tiles directly without a runtime transpose.

Only byte reinterpretation is applied to scales.  In particular, int16/int32
packed scales are viewed as uint8 rather than converted numerically.  The
``fp4_expanded_fp8`` provider implements the offline W4A8 scheme A: every E2M1
nibble is mapped through the exact E4M3 code table while preserving the raw
E8M0 scale bytes, so the existing W8A8 GMM kernels consume it unchanged.
Routed and shared weights may use different source formats (for example
DSV4.1 routed ``fp4_expanded_fp8`` and shared ``fp8``) through
``routed_format``/``shared_format``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np


SUPPORTED_FORMATS = ("fp8", "fp4_expanded_fp8", "fp4_packed")
IMPLEMENTED_FORMATS = SUPPORTED_FORMATS
NATIVE_W4_FORMAT = "fp4_packed"
# The AscendC A8W4 0x9C dequant trick emits E4M3 codes for value * 2^-6.
# AscendC compensates with a fixpipe scale of 64 at the matrix-multiply
# output.  The fused TLA kernel keeps the shared W8A8 F322BF16 fixpipe path and
# compensates on the weight side by adding +6 to every E8M0 scale byte
# (saturating at 254, preserving the 255 NaN code).  This is mathematically
# identical for all non-saturating scales and matches the established native
# packed layout.
NATIVE_W4_SCALE_BIAS = 6

# Exact E2M1 -> E4M3 code table (low nibble = even logical K element).  All 16
# E2M1 values are representable in E4M3FN; map codes directly, never through
# a numeric FP32 cast, to keep byte-level equivalence with reference.expand_fp4_to_fp8.
_FP4_VALUES = np.array(
    [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6],
    dtype=np.float32,
)


def _build_fp4_fp8_lut() -> np.ndarray:
    codes = np.arange(127)
    positive = np.where(
        codes < 8,
        codes * 2.0**-9,
        (1 + (codes % 8) / 8) * np.exp2(codes // 8 - 7),
    ).astype(np.float32)
    value = np.minimum(np.abs(_FP4_VALUES), 448.0)
    upper = np.searchsorted(positive, value).clip(0, 126)
    lower = np.maximum(upper - 1, 0)
    dl, du = value - positive[lower], positive[upper] - value
    choose_low = (dl < du) | ((dl == du) & ((lower % 2) == 0))
    mag = np.where(choose_low, lower, upper).astype(np.uint8)
    return (mag | (np.signbit(_FP4_VALUES).astype(np.uint8) << 7)).copy()


_FP4_FP8_LUT = _build_fp4_fp8_lut()


def weight_logical_shape(data: Any, weight_format: str) -> tuple[int, int, int]:
    """Return the logical ``(experts, K, N)`` shape of a prepared weight.

    ``fp8``/``fp4_expanded_fp8`` data is stored as ``[E, K, N]``; native
    ``fp4_packed`` data uses the AscendC ``Weight4BitnZ`` layout
    ``[E, K/32, N/16, 16, 16]``.
    """
    shape = tuple(int(v) for v in data.shape)
    if weight_format == NATIVE_W4_FORMAT:
        if len(shape) != 5:
            raise ValueError(
                f"native packed W4 data must be 5D [E,K/32,N/16,16,16], got {shape}"
            )
        experts, k_blocks, n_blocks, n_in, packed_k = shape
        if n_in != 16 or packed_k != 16:
            raise ValueError(
                "native packed W4 inner dimensions must be [16,16], "
                f"got shape {shape}"
            )
        return experts, k_blocks * 32, n_blocks * 16
    if len(shape) != 3:
        raise ValueError(f"prepared weight data must be 3D, got shape {shape}")
    return shape


class WeightPair(NamedTuple):
    data: Any
    scale: Any


@dataclass
class PreparedWeights:
    """Container for prepared W8A8 weights.

    Routed and shared entries are optional so the same interface can be used by
    a routed-only pipeline, a shared-only operator, or both.
    """

    format: str = "fp8"
    w1_data: Any = None
    w1_scale: Any = None
    w2_data: Any = None
    w2_scale: Any = None
    shared_w1_data: Any = None
    shared_w1_scale: Any = None
    shared_w2_data: Any = None
    shared_w2_scale: Any = None
    routed_format: str | None = None
    shared_format: str | None = None

    def __post_init__(self):
        default = "fp8" if self.format == "mixed" else self.format
        if self.format == "mixed" and self.routed_format is None:
            # Mixed helpers that only forward ``format="mixed"`` may omit the
            # per-side tags; a 5-D packed tensor is unambiguously native W4.
            routed_shape = getattr(self.w1_data, "shape", ())
            self.routed_format = (
                NATIVE_W4_FORMAT if len(routed_shape) == 5 else default
            )
        elif self.routed_format is None:
            self.routed_format = default
        if self.format == "mixed" and self.shared_format is None:
            shared_shape = getattr(self.shared_w1_data, "shape", ())
            self.shared_format = (
                NATIVE_W4_FORMAT if len(shared_shape) == 5 else default
            )
        elif self.shared_format is None:
            self.shared_format = default

    @property
    def is_mixed(self) -> bool:
        return self.routed_format != self.shared_format

    @property
    def has_routed(self) -> bool:
        return self.w1_data is not None

    @property
    def has_shared(self) -> bool:
        return self.shared_w1_data is not None

    @property
    def num_routed(self) -> int:
        return 0 if self.w1_data is None else int(self.w1_data.shape[0])

    @property
    def num_shared(self) -> int:
        return 0 if self.shared_w1_data is None else int(self.shared_w1_data.shape[0])

    @property
    def hidden(self) -> int | None:
        if self.w1_data is not None:
            return weight_logical_shape(self.w1_data, self.routed_format)[1]
        if self.shared_w1_data is not None:
            return weight_logical_shape(self.shared_w1_data, self.shared_format)[1]
        return None

    @property
    def intermediate(self) -> int | None:
        if self.w1_data is not None:
            return weight_logical_shape(self.w1_data, self.routed_format)[2] // 2
        return None

    @property
    def shared_intermediate(self) -> int | None:
        if self.shared_w1_data is not None:
            return weight_logical_shape(self.shared_w1_data, self.shared_format)[2] // 2
        return None

    def projection_shapes(self, *, shared: bool = False):
        """Return logical ``[(E, K, N), (E, K, N)]`` projection shapes."""
        fmt = self.shared_format if shared else self.routed_format
        if shared:
            if self.shared_w1_data is None:
                return None
            return (
                weight_logical_shape(self.shared_w1_data, fmt),
                weight_logical_shape(self.shared_w2_data, fmt),
            )
        if self.w1_data is None:
            return None
        return (
            weight_logical_shape(self.w1_data, fmt),
            weight_logical_shape(self.w2_data, fmt),
        )

    @property
    def w1(self) -> WeightPair:
        return WeightPair(self.w1_data, self.w1_scale)

    @property
    def w2(self) -> WeightPair:
        return WeightPair(self.w2_data, self.w2_scale)

    @property
    def shared_w1(self) -> WeightPair:
        return WeightPair(self.shared_w1_data, self.shared_w1_scale)

    @property
    def shared_w2(self) -> WeightPair:
        return WeightPair(self.shared_w2_data, self.shared_w2_scale)

    @property
    def routed(self) -> tuple[WeightPair, WeightPair]:
        return self.w1, self.w2

    @property
    def shared(self) -> tuple[WeightPair, WeightPair]:
        return self.shared_w1, self.shared_w2

    def __iter__(self):
        # Four-pair unpacking follows the design sketch:
        # w1, w2, sw1, sw2 = prepare_weights_triton(...)
        yield self.w1
        yield self.w2
        yield self.shared_w1
        yield self.shared_w2

    def validate(self) -> "PreparedWeights":
        _validate_prepared(self)
        return self


def _torch():
    import torch

    return torch


def _as_torch(value: Any, name: str):
    torch = _torch()
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, np.ndarray):
        return torch.from_numpy(np.ascontiguousarray(value))
    raise TypeError(f"{name} must be a torch.Tensor or numpy.ndarray, got {type(value).__name__}")


def _split_pair(value: Any, name: str):
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise TypeError(f"{name} must be a (data, scale) pair")
    return value[0], value[1]


def _assert_nd_storage(tensor, name: str):
    if getattr(tensor.device, "type", None) != "npu":
        return
    try:
        import torch_npu

        fmt = torch_npu.get_npu_format(tensor)
    except Exception:
        return
    # ND format codes are 0/2; some torch_npu builds report a contiguous
    # format-30 tensor as ND-compatible.  Physical NZ weights must never enter
    # the linear transpose/byte-view path.
    if fmt not in (0, 2) and not (fmt == 30 and tensor.is_contiguous()):
        raise ValueError(
            f"{name} requires contiguous ND storage, got NPU format {fmt}; "
            "do not pass npu_format_cast NZ weights"
        )


def _expand_fp4_codes(packed):
    """Map packed uint8 E2M1 nibbles to contiguous uint8 E4M3 codes."""
    torch = _torch()
    if packed.dtype != torch.uint8:
        raise TypeError(f"packed FP4 weights must be uint8, got {packed.dtype}")
    if not packed.is_contiguous():
        packed = packed.contiguous()
    lut = torch.tensor(_FP4_FP8_LUT, dtype=torch.uint8, device=packed.device)
    low = (packed & 0x0F).to(torch.int64)
    high = ((packed >> 4) & 0x0F).to(torch.int64)
    out = torch.empty(
        (*packed.shape[:-1], packed.shape[-1] * 2),
        dtype=torch.uint8,
        device=packed.device,
    )
    out[..., ::2] = lut[low]
    out[..., 1::2] = lut[high]
    return out


def _pack_native_w4(weight):
    """Pack raw ``[E, N, K/2]`` E2M1 bytes into ``Weight4BitnZ``.

    Layout (AscendC ``MakeLayout<fp8, Weight4BitnZ>``):
    ``[E, K/32, N/16, 16(n_in), 16(packed k bytes)]`` with the low nibble of
    each packed byte holding the even logical K element.
    """
    torch = _torch()
    experts, n, k_half = (int(v) for v in weight.shape)
    if n % 16:
        raise ValueError(f"native packed W4 N must be divisible by 16, got {n}")
    if k_half % 16:
        raise ValueError(
            f"native packed W4 K/2 must be divisible by 16 (K divisible by 32), got {k_half}"
        )
    if not weight.is_contiguous():
        weight = weight.contiguous()
    return (
        weight.reshape(experts, n // 16, 16, k_half // 16, 16)
        .permute(0, 3, 1, 2, 4)
        .contiguous()
    )


def _bias_native_w4_scale(scale):
    """Compensate the 0x9C ``2^-6`` dequant factor with a +6 E8M0 bias."""
    torch = _torch()
    values = scale.to(torch.int16)
    biased = torch.clamp(values + NATIVE_W4_SCALE_BIAS, max=254)
    biased = torch.where(values == 255, torch.full_like(biased, 255), biased)
    return biased.to(torch.uint8).contiguous()


def _weight_to_fp8(weight: Any, name: str, *, weight_format: str = "fp8"):
    torch = _torch()
    tensor = _as_torch(weight, name)
    _assert_nd_storage(tensor, name)
    if weight_format == "fp4_expanded_fp8":
        if tensor.dtype != torch.uint8:
            raise TypeError(
                f"{name} packed FP4 weight must be uint8, got {tensor.dtype}"
            )
        if tensor.ndim not in (2, 3):
            raise ValueError(f"{name} must be 2D or 3D, got shape {tuple(tensor.shape)}")
        tensor = _expand_fp4_codes(tensor)
        return tensor
    if tensor.dtype == torch.uint8:
        # Accept byte-viewed CPU/NUMPY fixtures as E4M3 codes.  Bytes are not
        # transformed, only reinterpreted as the E4M3 storage dtype.
        pass
    elif tensor.dtype != torch.float8_e4m3fn:
        raise TypeError(f"{name} must be float8_e4m3fn (or uint8 byte view), got {tensor.dtype}")
    if tensor.ndim not in (2, 3):
        raise ValueError(f"{name} must be 2D or 3D, got shape {tuple(tensor.shape)}")
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    return tensor


def _scale_bytes(scale: Any, name: str, expected_device):
    torch = _torch()
    tensor = _as_torch(scale, name)
    _assert_nd_storage(tensor, name)
    if expected_device is not None and tensor.device != expected_device:
        raise ValueError(f"{name} device {tensor.device} does not match weight device {expected_device}")
    e8m0 = getattr(torch, "float8_e8m0fnu", None)
    allowed = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.uint16, torch.uint32)
    byte_dtypes = (torch.uint8, torch.int8)
    if e8m0 is not None:
        byte_dtypes = (*byte_dtypes, e8m0)
    if tensor.dtype in (torch.uint16, torch.uint32):
        # Constructed only by unusual callers; viewing as uint8 preserves bytes.
        pass
    elif tensor.dtype not in allowed and tensor.dtype not in byte_dtypes:
        raise TypeError(
            f"{name} must be uint8/int8/int16/int32 packed E8M0 bytes (no numeric cast), got {tensor.dtype}"
        )
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    if tensor.dtype in byte_dtypes:
        byte_view = tensor.view(torch.uint8)
    else:
        byte_view = tensor.view(torch.uint8)
    # ``view(uint8)`` expands the last dimension for int16/int32 on contiguous
    # tensors.  Shape normalization (including the 2D shared single-expert
    # case) is handled by ``_prepare_scale``.
    return byte_view


def _prepare_scale(scale: Any, name: str, experts: int, n: int, k: int, device, *, squeezed_expert_dim: bool = False):
    if k % 32:
        raise ValueError(f"{name}: K={k} must be divisible by 32 for exact E8M0 scale groups")
    k_blocks = k // 32
    byte_view = _scale_bytes(scale, name, device)
    if squeezed_expert_dim:
        # A 2D shared weight has no explicit S=1 axis; its scale may be
        # [N,K/64,2] or [N,K/64] (packed), so normalize by total bytes.
        if byte_view.numel() != n * k_blocks:
            raise ValueError(
                f"{name} must contain {n * k_blocks} E8M0 bytes for N={n}, K/32={k_blocks}, "
                f"got shape {tuple(byte_view.shape)}"
            )
        return byte_view.reshape(1, n, k_blocks).clone()
    if byte_view.ndim < 3 or tuple(byte_view.shape[:2]) != (experts, n):
        raise ValueError(
            f"{name} first two dimensions must be [{experts}, {n}], got {tuple(byte_view.shape)}"
        )
    tail = 1
    for dim in byte_view.shape[2:]:
        tail *= int(dim)
    if tail != k_blocks:
        raise ValueError(
            f"{name} must contain {k_blocks} E8M0 bytes per row (K/32={k_blocks}), "
            f"got shape {tuple(byte_view.shape)}"
        )
    # Own an independent contiguous uint8 buffer with N-major [E, N, K/32].
    return byte_view.reshape(experts, n, k_blocks).clone()


def _prepare_projection(
    pair: Any, name: str, *, shared: bool, gmm1: bool, weight_format: str
):
    torch = _torch()
    raw_weight, raw_scale = _split_pair(pair, name)
    squeezed_expert_dim = False
    native_src = None
    if weight_format == NATIVE_W4_FORMAT:
        weight = _as_torch(raw_weight, f"{name}.data")
        _assert_nd_storage(weight, f"{name}.data")
        if weight.dtype != torch.uint8:
            raise TypeError(
                f"{name}.data native packed FP4 weight must be uint8, got {weight.dtype}"
            )
        if shared:
            if weight.ndim == 2:
                squeezed_expert_dim = True
                weight = weight.unsqueeze(0)
            elif weight.ndim != 3:
                raise ValueError(
                    f"{name}.data must be 2D [N,K/2] or 3D [S,N,K/2], got {tuple(weight.shape)}"
                )
        else:
            if weight.ndim != 3:
                raise ValueError(f"{name}.data must be 3D [L,N,K/2], got {tuple(weight.shape)}")
        if not weight.is_contiguous():
            weight = weight.contiguous()
        experts, n, k_half = (int(v) for v in weight.shape)
        k = k_half * 2
        if k_half % 16:
            raise ValueError(
                f"{name}.data K/2 must be divisible by 16 (K divisible by 32), got K={k}"
            )
        native_src = weight
    else:
        weight = _weight_to_fp8(raw_weight, f"{name}.data", weight_format=weight_format)
        if shared:
            if weight.ndim == 2:
                squeezed_expert_dim = True
                weight = weight.unsqueeze(0)
            elif weight.ndim != 3:
                raise ValueError(f"{name}.data must be 2D [N,K] or 3D [S,N,K], got {tuple(weight.shape)}")
        else:
            if weight.ndim != 3:
                raise ValueError(f"{name}.data must be 3D [L,N,K], got {tuple(weight.shape)}")
        experts, n, k = (int(v) for v in weight.shape)
    if experts <= 0 or n <= 0 or k <= 0:
        raise ValueError(f"{name}.data invalid empty/inverted shape {tuple(weight.shape)}")
    if experts > (8 if shared else 128):
        raise ValueError(f"{name}.data has too many experts ({experts})")
    if gmm1:
        if n % 2:
            raise ValueError(f"{name}.data N must be even (gate and up halves), got N={n}")
        intermediate = n // 2
        if intermediate % 32:
            raise ValueError(f"{name}.data intermediate width must be divisible by 32, got {intermediate}")
        if not shared and intermediate % 128:
            raise ValueError(f"routed {name}.data intermediate width must be divisible by 128, got {intermediate}")
        if k % 64:
            raise ValueError(f"{name}.data hidden K must be divisible by 64, got K={k}")
    else:
        # GMM2 raw shape is [E, H, I] (N=H, K=I).
        if n % 64:
            raise ValueError(f"{name}.data hidden N must be divisible by 64, got N={n}")
        if k % 32:
            raise ValueError(f"{name}.data intermediate K must be divisible by 32, got K={k}")
        if not shared and k % 128:
            raise ValueError(f"routed {name}.data intermediate width must be divisible by 128, got K={k}")

    scale = _prepare_scale(
        raw_scale,
        f"{name}.scale",
        experts,
        n,
        k,
        weight.device,
        squeezed_expert_dim=squeezed_expert_dim,
    )

    if native_src is not None:
        if gmm1 and not shared:
            # Match AscendC _interleave_gate_up_128: routed GMM1's logical N
            # axis becomes [gate128, up128] per 128-column logical tile so
            # the AIV0 prologue can emit one contiguous N256 B stage and the
            # Cube scale loads stay affine/contiguous.
            blocks = n // 256
            if n % 256 or blocks < 1:
                raise ValueError(
                    f"{name}.data native packed routed GMM1 N must be a positive "
                    f"multiple of 256 (intermediate divisible by 128), got N={n}"
                )
            native_src = (
                native_src.reshape(experts, 2, blocks, 128, k // 2)
                .transpose(1, 2)
                .contiguous()
                .reshape(experts, n, k // 2)
            )
            scale = (
                scale.reshape(experts, 2, blocks, 128, k // 32)
                .transpose(1, 2)
                .contiguous()
                .reshape(experts, n, k // 32)
            )
        packed = _pack_native_w4(native_src)
        biased_scale = _bias_native_w4_scale(scale)
        if biased_scale.device != packed.device:
            raise ValueError(f"{name}.scale device mismatch")
        return WeightPair(packed, biased_scale), (experts, k, n)

    # [E, N, K] -> [E, K, N], preserving E4M3 codes byte-for-byte.
    transposed = weight.transpose(1, 2).contiguous()
    if transposed.dtype == torch.uint8:
        transposed = transposed.view(torch.float8_e4m3fn)
    elif transposed.dtype != torch.float8_e4m3fn:
        raise TypeError(f"{name}.data output must be float8_e4m3fn")
    if scale.device != transposed.device:
        raise ValueError(f"{name}.scale device mismatch")
    return WeightPair(transposed, scale), (experts, k, n)


def _validate_projection_pair(
    p1: WeightPair, p2: WeightPair, name: str, *, shared: bool, weight_format: str
):
    torch = _torch()
    expected_data_dtype = torch.uint8 if weight_format == NATIVE_W4_FORMAT else torch.float8_e4m3fn
    logical_shapes = []
    for pair, label in ((p1, f"{name}_w1"), (p2, f"{name}_w2")):
        data, scale = pair
        if not isinstance(data, torch.Tensor) or not isinstance(scale, torch.Tensor):
            raise TypeError(f"{label} must contain torch tensors")
        if data.dtype != expected_data_dtype:
            raise TypeError(
                f"{label}.data must be {expected_data_dtype}, got {data.dtype}"
            )
        if scale.dtype != torch.uint8:
            raise TypeError(f"{label}.scale must be uint8, got {scale.dtype}")
        if not data.is_contiguous() or not scale.is_contiguous():
            raise ValueError(f"{label} prepared tensors must be contiguous")
        if data.device != scale.device:
            raise ValueError(f"{label} data/scale must share device")
        try:
            logical_shapes.append(weight_logical_shape(data, weight_format))
        except ValueError as error:
            raise ValueError(f"{label}.data {error}") from error
    w1_data, w1_scale = p1
    w2_data, w2_scale = p2
    e1, k1, n1 = logical_shapes[0]
    e2, k2, n2 = logical_shapes[1]
    if e1 <= 0 or e2 != e1:
        raise ValueError(f"{name} prepared expert counts differ")
    if n1 % 2:
        raise ValueError(f"{name} GMM1 N must be even")
    inter = n1 // 2
    if k2 != inter or n2 != k1:
        raise ValueError(
            f"{name} incompatible prepared projections: GMM1 [{e1},{k1},{n1}] and GMM2 [{e2},{k2},{n2}]"
        )
    if k1 % 32 or inter % 32:
        raise ValueError(f"{name} prepared K axes must be divisible by 32")
    if k1 % 64:
        raise ValueError(f"{name} prepared hidden axis must be divisible by 64")
    if tuple(w1_scale.shape) != (e1, n1, k1 // 32):
        raise ValueError(f"{name} w1_scale shape must be [{e1},{n1},{k1 // 32}]")
    if tuple(w2_scale.shape) != (e2, n2, inter // 32):
        raise ValueError(f"{name} w2_scale shape must be [{e2},{n2},{inter // 32}]")
    if not shared and (k1 % 64 or inter % 128):
        raise ValueError(f"{name} routed alignment requires H%64==0 and I%128==0")


def _validate_weight_format(label: str, weight_format: str):
    if weight_format not in SUPPORTED_FORMATS:
        raise ValueError(
            f"unknown {label} weight format {weight_format!r}; expected one of {SUPPORTED_FORMATS}"
        )
    if weight_format not in IMPLEMENTED_FORMATS:
        raise NotImplementedError(f"{label} weight format {weight_format!r} is not implemented")


def _validate_prepared(prepared: PreparedWeights):
    if prepared.format not in (*SUPPORTED_FORMATS, "mixed"):
        raise ValueError(f"unknown PreparedWeights format {prepared.format!r}")
    _validate_weight_format("routed", prepared.routed_format)
    _validate_weight_format("shared", prepared.shared_format)
    routed_fields = (prepared.w1_data, prepared.w1_scale, prepared.w2_data, prepared.w2_scale)
    shared_fields = (
        prepared.shared_w1_data,
        prepared.shared_w1_scale,
        prepared.shared_w2_data,
        prepared.shared_w2_scale,
    )
    if any(v is not None for v in routed_fields) and not all(v is not None for v in routed_fields):
        raise ValueError("prepared routed weights require all of w1/w1_scale/w2/w2_scale")
    if any(v is not None for v in shared_fields) and not all(v is not None for v in shared_fields):
        raise ValueError("prepared shared weights require all of shared_w1/shared_w1_scale/shared_w2/shared_w2_scale")
    if not any(v is not None for v in routed_fields) and not any(v is not None for v in shared_fields):
        raise ValueError("PreparedWeights contains no routed or shared weights")
    if all(v is not None for v in routed_fields):
        _validate_projection_pair(
            prepared.w1, prepared.w2, "routed", shared=False,
            weight_format=prepared.routed_format,
        )
    if all(v is not None for v in shared_fields):
        _validate_projection_pair(
            prepared.shared_w1, prepared.shared_w2, "shared", shared=True,
            weight_format=prepared.shared_format,
        )
    if prepared.has_routed and prepared.has_shared:
        if prepared.hidden != weight_logical_shape(
            prepared.shared_w1_data, prepared.shared_format
        )[1]:
            raise ValueError("routed and shared weights must share the same hidden width")
        routed_dev = prepared.w1_data.device
        if prepared.shared_w1_data.device != routed_dev:
            raise ValueError("routed and shared prepared weights must share device")


def prepare_weights_triton(
    l1_weights=None,
    l2_weights=None,
    shared_l1_weights=None,
    shared_l2_weights=None,
    *,
    format: str = "fp8",
    routed_format: str | None = None,
    shared_format: str | None = None,
    **aliases,
):
    """Prepare W8A8 / offline-expanded W4A8 ND weights for Triton kernels.

    Parameters are ``(data, scale)`` pairs.  For ``format="fp8"`` routed weights
    are 3D ``[L, N, K]`` (or 2D only for shared single-expert weights); shared
    2D weights are normalized to ``[1, N, K]``.  For
    ``format="fp4_expanded_fp8"`` data is packed uint8 E2M1 with shape
    ``[..., N, K//2]`` (low nibble = even K) and is expanded offline to E4M3
    codes with the same E8M0 scale bytes.  ``format="fp4_packed"`` keeps raw
    packed E2M1 bytes and prepares the native AscendC ``Weight4BitnZ`` layout
    ``[E, K/32, N/16, 16, 16]`` for the AIV0 W4 dequant prologue, adding +6 to
    each E8M0 scale byte to compensate the 0x9C ``2^-6`` dequant factor.
    Routed GMM1 native data and scales additionally use the AscendC
    ``_interleave_gate_up_128`` N-axis order ``[gate128, up128]`` per logical
    128-column tile so one N256 L1 B stage is contiguous.
    Scales are raw E8M0 bytes reshaped to N-major ``[E, N, K/32]`` uint8
    (apart from the documented native packed +6 bias).

    ``format`` is the default for both sides; ``routed_format`` and
    ``shared_format`` override it independently so mixed layouts (DSV4.1 routed
    FP4-expanded + shared FP8) can be prepared through one container.
    """
    _validate_weight_format("default", format)
    routed_fmt = format if routed_format is None else routed_format
    shared_fmt = format if shared_format is None else shared_format
    _validate_weight_format("routed", routed_fmt)
    _validate_weight_format("shared", shared_fmt)

    alias_map = {
        "l1": "l1_weights",
        "l2": "l2_weights",
        "shared_l1": "shared_l1_weights",
        "shared_l2": "shared_l2_weights",
        "raw_l1": "l1_weights",
        "raw_l2": "l2_weights",
        "raw_shared_l1": "shared_l1_weights",
        "raw_shared_l2": "shared_l2_weights",
    }
    values = {
        "l1_weights": l1_weights,
        "l2_weights": l2_weights,
        "shared_l1_weights": shared_l1_weights,
        "shared_l2_weights": shared_l2_weights,
    }
    for key, value in aliases.items():
        if key not in alias_map:
            raise TypeError(f"unexpected keyword argument {key!r}")
        target = alias_map[key]
        if values[target] is not None:
            raise TypeError(f"duplicate specification of {target}")
        values[target] = value

    routed = (values["l1_weights"], values["l2_weights"])
    shared = (values["shared_l1_weights"], values["shared_l2_weights"])
    if (routed[0] is None) != (routed[1] is None):
        raise ValueError("Supply both routed projections (l1_weights and l2_weights), or neither")
    if (shared[0] is None) != (shared[1] is None):
        raise ValueError("Supply both shared projections (shared_l1_weights and shared_l2_weights), or neither")
    if routed[0] is None and shared[0] is None:
        raise ValueError("Supply routed and/or shared weight pairs")

    if routed[0] is not None and shared[0] is not None:
        if routed_fmt != shared_fmt:
            prepared_format = "mixed"
        else:
            prepared_format = routed_fmt
    elif routed[0] is not None:
        prepared_format = routed_fmt
    else:
        prepared_format = shared_fmt
    prepared = PreparedWeights(
        format=prepared_format,
        routed_format=routed_fmt,
        shared_format=shared_fmt,
    )
    if routed[0] is not None:
        p1, dims1 = _prepare_projection(
            routed[0], "l1_weights", shared=False, gmm1=True, weight_format=routed_fmt
        )
        p2, dims2 = _prepare_projection(
            routed[1], "l2_weights", shared=False, gmm1=False, weight_format=routed_fmt
        )
        e1, h, n1 = dims1
        e2, i2, h2 = dims2
        if e1 != e2 or i2 != n1 // 2 or h2 != h:
            raise ValueError(
                "routed GMM1/GMM2 shapes are inconsistent: "
                f"GMM1 [L,H,2I]={[e1, h, n1]}, GMM2 got [L,I,H]={[e2, i2, h2]}"
            )
        prepared.w1_data, prepared.w1_scale = p1
        prepared.w2_data, prepared.w2_scale = p2
    if shared[0] is not None:
        p1, dims1 = _prepare_projection(
            shared[0], "shared_l1_weights", shared=True, gmm1=True, weight_format=shared_fmt
        )
        p2, dims2 = _prepare_projection(
            shared[1], "shared_l2_weights", shared=True, gmm1=False, weight_format=shared_fmt
        )
        e1, h, n1 = dims1
        e2, i2, h2 = dims2
        if e1 != e2 or i2 != n1 // 2 or h2 != h:
            raise ValueError(
                "shared GMM1/GMM2 shapes are inconsistent: "
                f"GMM1 [S,H,2I_s]={[e1, h, n1]}, GMM2 got [S,I_s,H]={[e2, i2, h2]}"
            )
        prepared.shared_w1_data, prepared.shared_w1_scale = p1
        prepared.shared_w2_data, prepared.shared_w2_scale = p2
    prepared.validate()
    return prepared
