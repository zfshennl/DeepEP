# Copyright (c) 2026, DeepEP contributors
"""Experimental MegaMoE Triton operators (W8A8, M2.5 single fused kernel)."""

from .buffer import (
    SIGNAL_STRIDE,
    STAGE_COMBINE,
    STAGE_DISPATCH,
    STAGE_METADATA,
    TritonSymmBuffer,
)
from .config import TritonPlanConfig
from .layout import (
    ReceiveLayout,
    SourceLayout,
    build_count_matrix,
    plan_metadata_outputs,
    plan_receive_layout,
    plan_routing,
    plan_source_layout,
)
from .modules import (
    CombineModule,
    CombineResult,
    DispatchModule,
    DispatchResult,
    FinalizeModule,
    Gmm2Module,
    GmmSwigluQuantModule,
    InputQuantModule,
    MetadataModule,
    MetadataResult,
    SharedModule,
    gmm2,
    gmm_swiglu_quant,
    input_quant,
)
from .modules.fused import FusedMegaMoEPlan, FusedWorkerConfig, ResolvedWorkerLayout
from .pipeline import FusedMegaMoE, SharedMegaMoEPlan, TritonMegaMoEPlan
from .weights import PreparedWeights, WeightPair, prepare_weights_triton

__all__ = [
    "CombineModule",
    "CombineResult",
    "DispatchModule",
    "DispatchResult",
    "FinalizeModule",
    "FusedMegaMoE",
    "FusedMegaMoEPlan",
    "FusedWorkerConfig",
    "Gmm2Module",
    "GmmSwigluQuantModule",
    "InputQuantModule",
    "MetadataModule",
    "MetadataResult",
    "PreparedWeights",
    "ReceiveLayout",
    "ResolvedWorkerLayout",
    "SIGNAL_STRIDE",
    "STAGE_COMBINE",
    "STAGE_DISPATCH",
    "STAGE_METADATA",
    "SharedMegaMoEPlan",
    "SharedModule",
    "SourceLayout",
    "TritonMegaMoEPlan",
    "TritonPlanConfig",
    "TritonSymmBuffer",
    "WeightPair",
    "build_count_matrix",
    "gmm2",
    "gmm_swiglu_quant",
    "input_quant",
    "plan_metadata_outputs",
    "plan_receive_layout",
    "plan_routing",
    "plan_source_layout",
    "prepare_weights_triton",
]
