# Copyright (c) 2026, DeepEP contributors
"""Independently callable Triton MegaMoE modules (module-level test entry)."""

from .combine import CombineModule, CombineResult
from .dispatch import DispatchModule, DispatchResult
from .finalize import FinalizeModule
from .fused import FusedMegaMoEPlan, FusedWorkerConfig, ResolvedWorkerLayout
from .gmm2 import Gmm2Module, gmm2
from .gmm_swiglu_quant import GmmSwigluQuantModule, gmm_swiglu_quant
from .input_quant import InputQuantModule, input_quant
from .metadata import MetadataModule, MetadataResult
from .shared import SharedModule, shared_stage_tiles

__all__ = [
    "CombineModule",
    "CombineResult",
    "DispatchModule",
    "DispatchResult",
    "FinalizeModule",
    "FusedMegaMoEPlan",
    "FusedWorkerConfig",
    "Gmm2Module",
    "GmmSwigluQuantModule",
    "InputQuantModule",
    "MetadataModule",
    "MetadataResult",
    "ResolvedWorkerLayout",
    "SharedModule",
    "gmm2",
    "gmm_swiglu_quant",
    "input_quant",
    "shared_stage_tiles",
]
