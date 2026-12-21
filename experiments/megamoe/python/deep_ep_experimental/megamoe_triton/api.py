# Copyright (c) 2026, DeepEP contributors
"""Convenience API wrappers for the shared W8A8 MegaMoE Triton path."""

from __future__ import annotations

from .config import TritonPlanConfig
from .modules.shared import SharedModule, _UNSET
from .pipeline import TritonMegaMoEPlan
from .weights import prepare_weights_triton


def shared_moe_w8a8(
    x,
    x_sf=None,
    *,
    weights=None,
    shared_l1_weights=None,
    shared_l2_weights=None,
    cfg=None,
    activation_clamp=None,
    out=None,
):
    """Run the W8A8 shared-expert FFN and return BF16 ``y [B,H]``.

    ``x`` may be FP8 E4M3 plus ``x_sf`` (uint8 E8M0 ``[B,H/32]``) or BF16
    (quantized inside the same fused kernel).  ``weights`` may be a
    :class:`PreparedWeights` with shared entries, or pass prepared
    ``(data, scale)`` pairs via ``shared_l1_weights`` / ``shared_l2_weights``.
    The call launches one device kernel for nonempty shared work.
    """
    import torch

    if x.ndim != 2:
        raise ValueError(f"x must be [B,H], got {tuple(x.shape)}")
    batch, hidden = (int(v) for v in x.shape)
    if cfg is None:
        if weights is not None:
            if not getattr(weights, "has_shared", False):
                raise ValueError("weights must contain shared entries")
            s_count = int(weights.num_shared)
            inter = int(weights.shared_intermediate)
        elif shared_l1_weights is not None:
            data = shared_l1_weights[0] if isinstance(shared_l1_weights, (tuple, list)) else shared_l1_weights.data
            s_count, _, inter = int(data.shape[0]), int(data.shape[1]), int(data.shape[2]) // 2
        else:
            raise ValueError("provide cfg or weights so S/H/I_s can be inferred")
        cfg = TritonPlanConfig(H=hidden, S=s_count, shared_intermediate_hidden=inter, activation_clamp=activation_clamp)
    if weights is None:
        if shared_l1_weights is None or shared_l2_weights is None:
            raise ValueError("provide weights or both shared_l1_weights/shared_l2_weights")
        w1, w2 = shared_l1_weights, shared_l2_weights
    else:
        w1, w2 = weights.shared_w1, weights.shared_w2
    if out is None:
        out = torch.empty((batch, hidden), dtype=torch.bfloat16, device=x.device)
    module = SharedModule(cfg, activation_clamp=_UNSET if activation_clamp is None else activation_clamp)
    module.run(x, x_sf, w1, w2, out_y=out)
    return out


def mega_moe_triton_shared(*args, **kwargs):
    return shared_moe_w8a8(*args, **kwargs)


# Compatibility aliases reserved by the plan; in the shared-only milestone
# they route to the single fused shared kernel.
mega_moe_triton = shared_moe_w8a8
fp8_mega_moe_triton = shared_moe_w8a8


__all__ = [
    "TritonPlanConfig",
    "TritonMegaMoEPlan",
    "SharedModule",
    "prepare_weights_triton",
    "shared_moe_w8a8",
    "mega_moe_triton",
    "fp8_mega_moe_triton",
    "mega_moe_triton_shared",
]
