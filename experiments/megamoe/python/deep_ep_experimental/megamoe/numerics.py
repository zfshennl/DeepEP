"""Shared scalar numerical contract; no Torch/device operations."""
import math
import struct

FP32_MAX = float.fromhex('0x1.fffffep+127')


def normalize_clamp(value=None):
    if value is None:
        return FP32_MAX
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError('activation_clamp must be None or a nonnegative number')
    if math.isnan(value) or value < 0:
        raise ValueError('activation_clamp must be nonnegative and not NaN')
    return struct.unpack('f', struct.pack('f', min(float(value), FP32_MAX)))[0]


def normalize_routed_scaling_factor(value=1.0):
    """Normalize the routed-only output scaling factor to a finite FP32 float.

    ``routed_scaling_factor`` multiplies only the routed contribution in
    finalize; shared-expert outputs are never scaled.  A caller may instead fold
    the factor into ``topk_weights`` and keep this value at ``1.0``.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError('routed_scaling_factor must be a finite nonnegative number')
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError('routed_scaling_factor must be finite and nonnegative')
    if number > FP32_MAX:
        raise ValueError('routed_scaling_factor must fit in FP32')
    return struct.unpack('f', struct.pack('f', number))[0]
