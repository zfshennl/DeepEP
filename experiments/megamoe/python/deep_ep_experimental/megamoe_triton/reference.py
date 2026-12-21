# Copyright (c) 2026, DeepEP contributors
"""CPU oracle helpers for the shared W8A8 MegaMoE Triton operators.

The canonical scalar oracle lives in ``deep_ep_experimental.megamoe.reference``;
this module re-exports it and adds shared-expert helpers that preserve the
per-expert BF16 rounding contract.
"""

from __future__ import annotations

from deep_ep_experimental.megamoe.reference import (
    FP4,
    FP8_POSITIVE,
    bf16,
    dequantize_input,
    error_metrics,
    expert_forward,
    fp8_decode,
    fp8_encode,
    make_weights,
    quantize_input,
    unpack_weight,
)

__all__ = [
    "FP4",
    "FP8_POSITIVE",
    "bf16",
    "dequantize_input",
    "error_metrics",
    "expert_forward",
    "fp8_decode",
    "fp8_encode",
    "make_weights",
    "quantize_input",
    "unpack_weight",
    "shared_expert_forward",
    "shared_finalize",
]


def shared_expert_forward(x, shared_w1, shared_w2, activation_clamp=None):
    """Return BF16 shared output ``[S, B, H]`` for each expert separately.

    ``shared_w1``/``shared_w2`` are unpacked float weights of shape
    ``[S, 2I_s, H]`` and ``[S, H, I_s]``; each expert uses the exact
    ``reference.expert_forward`` path and is BF16-rounded independently.
    """
    import numpy as np

    x = np.asarray(x, dtype=np.float32)
    w1 = np.asarray(shared_w1, dtype=np.float32)
    w2 = np.asarray(shared_w2, dtype=np.float32)
    if w1.ndim == 2:
        w1 = w1[None]
    if w2.ndim == 2:
        w2 = w2[None]
    if w1.shape[0] != w2.shape[0]:
        raise ValueError("shared expert counts differ")
    outputs = [expert_forward(x, w1[s], w2[s], activation_clamp) for s in range(w1.shape[0])]
    return np.stack(outputs, axis=0)


def shared_finalize(shared_out, activation_clamp=None):
    """Sum per-expert BF16 shared outputs in FP32 and cast once to BF16."""
    import numpy as np

    out = np.asarray(shared_out, dtype=np.float32)
    if out.ndim == 3:
        out = out.sum(axis=0)
    return bf16(out)
