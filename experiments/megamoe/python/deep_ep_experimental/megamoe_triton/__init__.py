# Copyright (c) 2026, DeepEP contributors
"""Experimental MegaMoE Triton operators (W8A8, shared-expert milestone)."""

from .config import TritonPlanConfig
from .layout import (
    ReceiveLayout,
    SourceLayout,
    build_count_matrix,
    plan_receive_layout,
    plan_routing,
    plan_source_layout,
)
from .modules import (
    FinalizeModule,
    Gmm2Module,
    GmmSwigluQuantModule,
    InputQuantModule,
    SharedModule,
    gmm2,
    gmm_swiglu_quant,
    input_quant,
)
from .pipeline import FusedMegaMoE, SharedMegaMoEPlan, TritonMegaMoEPlan
from .weights import PreparedWeights, WeightPair, prepare_weights_triton

__all__ = [
    "FinalizeModule",
    "FusedMegaMoE",
    "Gmm2Module",
    "GmmSwigluQuantModule",
    "InputQuantModule",
    "PreparedWeights",
    "ReceiveLayout",
    "SharedMegaMoEPlan",
    "SharedModule",
    "SourceLayout",
    "TritonMegaMoEPlan",
    "TritonPlanConfig",
    "WeightPair",
    "build_count_matrix",
    "gmm2",
    "gmm_swiglu_quant",
    "input_quant",
    "plan_receive_layout",
    "plan_routing",
    "plan_source_layout",
    "prepare_weights_triton",
]
