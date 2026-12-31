# Copyright (c) 2026, DeepEP contributors
"""MegaMoE Triton plans.

The single-card shared-only path remains one fused kernel launch.  The
distributed M2 debug scaffold (metadata -> input_quant (optional) -> dispatch ->
gmm1 -> gmm2 + shared -> combine -> finalize) is still available through
``TritonMegaMoEPlan(..., buffer=..., single_kernel=False)``.  The M2.5 target
form is ``FusedMegaMoEPlan`` / ``FusedMegaMoE`` (or
``TritonMegaMoEPlan(..., buffer=..., single_kernel=True)``), which launches the
whole distributed forward as one mixed Cube/Vector kernel.
"""

from __future__ import annotations

from .modules.combine import CombineModule
from .modules.dispatch import DispatchModule
from .modules.finalize import FinalizeModule
from .modules.fused import FusedMegaMoEPlan
from .modules.gmm2 import Gmm2Module
from .modules.gmm_swiglu_quant import GmmSwigluQuantModule
from .modules.input_quant import InputQuantModule
from .modules.metadata import MetadataModule
from .modules.shared import SharedModule, _UNSET
from .weights import weight_logical_shape


class TritonMegaMoEPlan:
    """MegaMoE plan.

    Without ``buffer`` this is the M1 single-card fused shared W8A8 plan.
    With ``buffer`` (a :class:`TritonSymmBuffer`) it runs the M2 distributed
    debug pipeline over routed + optional shared experts by default; pass
    ``single_kernel=True`` (or use :class:`FusedMegaMoEPlan`) for the single
    fused kernel M2.5 path.
    """

    def __init__(
        self,
        cfg,
        weights=None,
        shared_l1_weights=None,
        shared_l2_weights=None,
        activation_clamp=_UNSET,
        *,
        buffer=None,
        single_kernel=False,
        worker_config=None,
    ):
        self.cfg = cfg
        self.buffer = buffer
        self._distributed = buffer is not None
        self._single_kernel = bool(single_kernel and buffer is not None)
        if self._single_kernel:
            resolved_clamp = cfg.activation_clamp if activation_clamp is _UNSET else activation_clamp
            self.activation_clamp = resolved_clamp
            self._fused_plan = FusedMegaMoEPlan(
                cfg,
                weights,
                buffer=buffer,
                activation_clamp=resolved_clamp,
                worker_config=worker_config,
            )
            return
        if not self._distributed:
            if weights is not None:
                if not getattr(weights, "has_shared", False):
                    raise ValueError("weights must contain prepared shared weights")
                if int(cfg.S) != int(weights.num_shared):
                    raise ValueError("configuration S differs from prepared shared weights")
                sw1_shape = weight_logical_shape(
                    weights.shared_w1_data, weights.shared_format
                )
                if int(cfg.H) != int(sw1_shape[1]):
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
            return

        # ---------------- distributed M2 debug pipeline ----------------
        buffer.check_geometry(cfg)
        if weights is None or not getattr(weights, "has_routed", False):
            raise ValueError("distributed TritonMegaMoEPlan requires prepared routed weights")
        if int(weights.num_routed) != int(cfg.L):
            raise ValueError("configuration L differs from prepared routed weights")
        if weights.routed_format == "fp4_packed":
            raise NotImplementedError(
                "the non-fused distributed debug pipeline does not consume native "
                "fp4_packed weights; use FusedMegaMoEPlan / single_kernel=True"
            )
        r1_shape = weight_logical_shape(weights.w1_data, weights.routed_format)
        r2_shape = weight_logical_shape(weights.w2_data, weights.routed_format)
        if int(r1_shape[1]) != int(cfg.H) or int(r2_shape[2]) != int(cfg.H):
            raise ValueError("configuration H differs from prepared routed weights")
        if int(r1_shape[2]) // 2 != int(cfg.I):
            raise ValueError("configuration I differs from prepared routed weights")
        if int(cfg.S):
            if not getattr(weights, "has_shared", False):
                raise ValueError("configuration S>0 requires prepared shared weights")
            if int(weights.num_shared) != int(cfg.S):
                raise ValueError("configuration S differs from prepared shared weights")
            if int(weights.shared_intermediate) != int(cfg.shared_intermediate):
                raise ValueError("configuration shared_intermediate differs from prepared shared weights")
        self.weights = weights
        self.activation_clamp = (
            cfg.activation_clamp if activation_clamp is _UNSET else activation_clamp
        )
        self.metadata_module = MetadataModule(cfg, buffer)
        self.dispatch_module = DispatchModule(cfg, buffer)
        self.gmm1_module = GmmSwigluQuantModule(
            cfg,
            activation_clamp=self.activation_clamp,
            early_route_weight=(int(cfg.topk_weights_type) == 1),
        )
        self.gmm2_module = Gmm2Module(cfg)
        self.shared_module = SharedModule(cfg, activation_clamp=self.activation_clamp)
        self.combine_module = CombineModule(cfg, buffer)
        self.finalize_module = FinalizeModule(cfg, topk_weights_type=int(cfg.topk_weights_type))
        self.input_quant_module = InputQuantModule(cfg)

        import torch

        device = buffer.device
        max_rows = buffer.max_recv_rows
        self.act_fp8 = torch.empty(
            (max_rows, int(cfg.I)), dtype=torch.float8_e4m3fn, device=device
        )
        self.act_sf = torch.empty(
            (max_rows, int(cfg.I) // 32), dtype=torch.uint8, device=device
        )
        self.gmm2_out = torch.empty(
            (max_rows, int(cfg.H)), dtype=torch.bfloat16, device=device
        )
        self.x_fp8_ws = torch.empty(
            (int(cfg.B_cap), int(cfg.H)), dtype=torch.float8_e4m3fn, device=device
        )
        self.x_sf_ws = torch.empty(
            (int(cfg.B_cap), int(cfg.H) // 32), dtype=torch.uint8, device=device
        )
        self._shared_out = None

    # ------------------------------------------------------------------
    def _forward_distributed(
        self,
        x,
        x_sf,
        out,
        topk_idx,
        topk_weights,
        cumulative_stats,
        activation_clamp,
    ):
        import torch

        cfg = self.cfg
        buffer = self.buffer
        weights = self.weights
        if topk_idx is None or topk_weights is None:
            raise ValueError("distributed forward requires topk_idx and topk_weights")
        if not isinstance(x, torch.Tensor) or x.ndim != 2:
            raise ValueError("x must be a 2D [B,H] torch.Tensor")
        batch, hidden = (int(v) for v in x.shape)
        if batch < 0 or batch > int(cfg.B_cap):
            raise ValueError(f"batch {batch} exceeds B_cap={cfg.B_cap}")
        if hidden != int(cfg.H):
            raise ValueError(f"x H={hidden} differs from config H={cfg.H}")
        if x.device != buffer.device or not x.is_contiguous():
            raise ValueError("x must be contiguous on the buffer device")
        if not isinstance(topk_idx, torch.Tensor) or topk_idx.ndim != 2:
            raise ValueError("topk_idx must be a 2D torch.Tensor")
        if tuple(int(v) for v in topk_idx.shape) != (batch, int(cfg.K)):
            raise ValueError(
                f"topk_idx must be [{batch},{cfg.K}], got {tuple(topk_idx.shape)}"
            )
        if topk_idx.device != buffer.device or not topk_idx.is_contiguous():
            raise ValueError("topk_idx must be contiguous on the buffer device")
        if not isinstance(topk_weights, torch.Tensor) or topk_weights.dtype != torch.float32:
            raise TypeError("topk_weights must be an FP32 torch.Tensor")
        if tuple(int(v) for v in topk_weights.shape) != (batch, int(cfg.K)):
            raise ValueError(
                f"topk_weights must be [{batch},{cfg.K}], got {tuple(topk_weights.shape)}"
            )
        if topk_weights.device != buffer.device or not topk_weights.is_contiguous():
            raise ValueError("topk_weights must be contiguous on the buffer device")

        # 1. Input quantization (shared by routed and shared experts).
        if x.dtype == torch.bfloat16:
            if x_sf is not None:
                raise ValueError("x_sf must be omitted when x is BF16")
            x_fp8 = self.x_fp8_ws[:batch]
            x_sf_use = self.x_sf_ws[:batch]
            self.input_quant_module.run(x, out=x_fp8, scale_out=x_sf_use)
        elif x.dtype == torch.float8_e4m3fn:
            if x_sf is None:
                raise ValueError("FP8 x requires x_sf")
            if not isinstance(x_sf, torch.Tensor):
                raise TypeError("x_sf must be a torch.Tensor")
            if x_sf.dtype == torch.int16:
                if hidden % 64 or tuple(x_sf.shape) != (batch, hidden // 64):
                    raise ValueError(
                        f"packed int16 x_sf must be [{batch},{hidden // 64}], got {tuple(x_sf.shape)}"
                    )
                x_sf = x_sf.view(torch.uint8).reshape(batch, hidden // 32)
            if x_sf.dtype != torch.uint8:
                raise TypeError("x_sf must be a uint8 E8M0 tensor or packed int16")
            if tuple(int(v) for v in x_sf.shape) != (batch, hidden // 32):
                raise ValueError(
                    f"x_sf must be [{batch},{hidden // 32}], got {tuple(x_sf.shape)}"
                )
            if x_sf.device != buffer.device or not x_sf.is_contiguous():
                raise ValueError("x_sf must be contiguous on the buffer device")
            x_fp8 = x
            x_sf_use = x_sf
        else:
            raise TypeError(f"x must be BF16 or float8_e4m3fn, got {x.dtype}")

        # 2. Metadata / 3. Dispatch.
        metadata = self.metadata_module.run(topk_idx)
        dispatch = self.dispatch_module.run(
            x_fp8,
            x_sf_use,
            metadata,
            route_w=(topk_weights if int(cfg.topk_weights_type) == 1 else None),
        )
        total_rows = metadata.total_recv_rows

        # 4. Routed GMM1 + SwiGLU + MX quant / 5. GMM2.
        if total_rows > 0:
            act_fp8 = self.act_fp8[:total_rows]
            act_sf = self.act_sf[:total_rows]
            group_list = metadata.expert_offsets[1:]
            route_w = dispatch.recv_w if int(cfg.topk_weights_type) == 1 else None
            gmm_kwargs = {}
            if activation_clamp is not _UNSET:
                gmm_kwargs["activation_clamp"] = activation_clamp
            self.gmm1_module.run(
                dispatch.recv_x,
                dispatch.recv_sf,
                weights.w1_data,
                weights.w1_scale,
                group_list,
                route_w=route_w,
                out=act_fp8,
                scale_out=act_sf,
                validate_group_list=False,
                **gmm_kwargs,
            )
            gmm2_out = self.gmm2_out[:total_rows]
            self.gmm2_module.run(
                act_fp8,
                act_sf,
                weights.w2_data,
                weights.w2_scale,
                group_list,
                out=gmm2_out,
                validate_group_list=False,
            )
        else:
            gmm2_out = self.gmm2_out[:0]

        # 6. Combine back to sources.
        combine = self.combine_module.run(gmm2_out, metadata)
        returned = combine.returned

        # 7. Shared experts (local dense W8A8, per-expert BF16 output).
        shared_out_use = None
        if int(cfg.S) > 0:
            shared_shape = (int(cfg.S), batch, hidden)
            if self._shared_out is None or tuple(self._shared_out.shape) != shared_shape:
                self._shared_out = torch.empty(
                    shared_shape, dtype=torch.bfloat16, device=buffer.device
                )
            shared_kwargs = {}
            if activation_clamp is not _UNSET:
                shared_kwargs["activation_clamp"] = activation_clamp
            self.shared_module.run(
                x_fp8,
                x_sf_use,
                weights.shared_w1,
                weights.shared_w2,
                out=self._shared_out,
                **shared_kwargs,
            )
            shared_out_use = self._shared_out

        # 8. Finalize / unpermute (+ optional cumulative stats).
        if out is None:
            out = torch.empty((batch, hidden), dtype=torch.bfloat16, device=buffer.device)
        else:
            if (
                not isinstance(out, torch.Tensor)
                or out.dtype != torch.bfloat16
                or tuple(int(v) for v in out.shape) != (batch, hidden)
                or out.device != buffer.device
                or not out.is_contiguous()
            ):
                raise ValueError(
                    f"out must be contiguous BF16 [{batch},{hidden}] on the buffer device"
                )
        counts = metadata.expert_counts if cumulative_stats is not None else None
        self.finalize_module.run(
            returned=returned,
            scatter_map=metadata.scatter_map.view(batch, int(cfg.K)),
            topk_weights=topk_weights,
            shared_out=shared_out_use,
            out=out,
            cumulative_stats=cumulative_stats,
            counts=counts,
        )
        return out

    # ------------------------------------------------------------------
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
        topk_idx=None,
        topk_weights=None,
        cumulative_stats=None,
    ):
        """Run the plan and return BF16 ``y [B,H]``."""
        if self._distributed:
            if weights is not None or shared_l1_weights is not None or shared_l2_weights is not None:
                raise ValueError("distributed plan already owns prepared weights")
            if shared_out is not None:
                raise ValueError("distributed plan allocates its own shared_out")
            if self._single_kernel:
                resolved_clamp = self.activation_clamp if activation_clamp is _UNSET else activation_clamp
                return self._fused_plan.forward(
                    x,
                    x_sf,
                    out=out,
                    topk_idx=topk_idx,
                    topk_weights=topk_weights,
                    cumulative_stats=cumulative_stats,
                    activation_clamp=resolved_clamp,
                )
            return self._forward_distributed(
                x,
                x_sf,
                out,
                topk_idx,
                topk_weights,
                cumulative_stats,
                activation_clamp,
            )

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


# Clearer aliases for the current milestones.
SharedMegaMoEPlan = TritonMegaMoEPlan
FusedMegaMoE = FusedMegaMoEPlan
