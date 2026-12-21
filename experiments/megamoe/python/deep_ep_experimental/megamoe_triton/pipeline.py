# Copyright (c) 2026, DeepEP contributors
"""Shared-only MegaMoE Triton plan using one fused device kernel launch."""

from __future__ import annotations

from .modules.shared import SharedModule, _UNSET


class TritonMegaMoEPlan:
    """Single-kernel shared W8A8 MegaMoE plan.

    The full MegaMoE plan will later combine routed dispatch/combine modules;
    the current single-card scope implements the shared-expert portion as one
    fused Triton kernel (GMM1 + SwiGLU + MX quant + GMM2 + optional final
    FP32 shared sum).  ``forward`` launches exactly one kernel for nonempty
    shared work.
    """

    def __init__(self, cfg, weights=None, shared_l1_weights=None, shared_l2_weights=None, activation_clamp=_UNSET):
        self.cfg = cfg
        if weights is not None:
            if not getattr(weights, "has_shared", False):
                raise ValueError("weights must contain prepared shared weights")
            if int(cfg.S) != int(weights.num_shared):
                raise ValueError("configuration S differs from prepared shared weights")
            if int(cfg.H) != int(weights.shared_w1_data.shape[1]):
                raise ValueError("configuration H differs from prepared shared weights")
            if int(cfg.shared_intermediate) != int(weights.shared_intermediate):
                raise ValueError("configuration shared_intermediate differs from prepared shared weights")
            self.w1 = weights.shared_w1
            self.w2 = weights.shared_w2
        elif shared_l1_weights is not None or shared_l2_weights is not None:
            if shared_l1_weights is None or shared_l2_weights is None:
                raise ValueError("supply both shared_l1_weights and shared_l2_weights")
            self.w1 = shared_l1_weights
            self.w2 = shared_l2_weights
        elif int(cfg.S) == 0:
            self.w1 = None
            self.w2 = None
        else:
            raise ValueError("supply prepared shared weights or shared_l1_weights/shared_l2_weights")
        self.module = SharedModule(cfg, activation_clamp=activation_clamp)

    def forward(
        self,
        x,
        x_sf=None,
        out=None,
        *,
        weights=None,
        shared_l1_weights=None,
        shared_l2_weights=None,
        shared_out=None,
        activation_clamp=_UNSET,
    ):
        """Run the single fused shared kernel and return BF16 ``y [B,H]``."""
        import torch

        w1, w2 = self.w1, self.w2
        if weights is not None:
            if not getattr(weights, "has_shared", False):
                raise ValueError("weights must contain prepared shared weights")
            w1, w2 = weights.shared_w1, weights.shared_w2
        elif shared_l1_weights is not None or shared_l2_weights is not None:
            if shared_l1_weights is None or shared_l2_weights is None:
                raise ValueError("supply both shared_l1_weights and shared_l2_weights")
            w1, w2 = shared_l1_weights, shared_l2_weights
        if out is None:
            out = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
        self.module.run(
            x,
            x_sf,
            w1,
            w2,
            out=shared_out,
            out_y=out,
            activation_clamp=activation_clamp,
        )
        return out

    run = forward


# Clearer aliases for the current shared-only milestone.
SharedMegaMoEPlan = TritonMegaMoEPlan
FusedMegaMoE = TritonMegaMoEPlan
