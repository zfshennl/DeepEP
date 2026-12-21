# Copyright (c) 2026, DeepEP contributors
"""Static plan configuration for the experimental MegaMoE Triton package.

The current v0 implementation targets Ascend 950 W8A8 (E4M3 x E4M3 with E8M0
per-32 MX scales).  The configuration mirrors the field names used by the
MegaMoE Triton design document so a future routed/communication pipeline can
share the same object while the shared-expert path only needs H/I_s/S.
"""

from __future__ import annotations

from dataclasses import dataclass

from deep_ep_experimental.megamoe.numerics import normalize_clamp


def _require_int(name: str, value: int, minimum: int | None = None, maximum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {value}")
    return value


@dataclass(frozen=True)
class TritonPlanConfig:
    """Plan dimensions and static contract validation.

    ``I`` is the routed intermediate width; ``shared_intermediate_hidden`` is
    the optional independent shared width ``I_s`` (defaults to ``I``).  ``S=0``
    is accepted so configurations that temporarily disable shared experts use
    the same validation path.
    """

    P: int = 1
    L: int = 1
    H: int = 1024
    I: int = 256  # noqa: E741 - plan contract uses uppercase I
    K: int = 1
    E: int | None = None
    S: int = 0
    B_cap: int = 65536
    mma_type: str = "fp8xfp8"
    shared_intermediate_hidden: int | None = None
    activation_clamp: float | None = None
    topk_weights_type: int = 0

    def __post_init__(self):
        _require_int("P", self.P, 1)
        _require_int("L", self.L, 1, 128)
        _require_int("H", self.H, 1)
        _require_int("I", self.I, 1)
        _require_int("K", self.K, 1)
        _require_int("S", self.S, 0, 8)
        _require_int("B_cap", self.B_cap, 1, 65536)
        _require_int("topk_weights_type", self.topk_weights_type, 0, 1)
        if self.E is not None:
            _require_int("E", self.E, 1)
        if self.H % 64:
            raise ValueError(f"H must be divisible by 64, got {self.H}")
        if self.I % 128:
            raise ValueError(f"I must be divisible by 128, got {self.I}")
        if self.E is not None and (self.E % self.P or self.E // self.P != self.L):
            raise ValueError(
                f"E must equal P*L with global experts divisible by EP, got E={self.E}, P={self.P}, L={self.L}"
            )
        if self.K > (self.E if self.E is not None else self.P * self.L):
            raise ValueError("K cannot exceed the number of experts")
        if self.mma_type != "fp8xfp8":
            raise ValueError("Triton v0 supports only mma_type='fp8xfp8' (W8A8 E4M3 x E4M3)")
        if self.shared_intermediate_hidden is not None:
            _require_int("shared_intermediate_hidden", self.shared_intermediate_hidden, 1)
            if self.shared_intermediate_hidden % 32:
                raise ValueError(
                    "shared_intermediate_hidden must be divisible by 32 (one MX scale block), "
                    f"got {self.shared_intermediate_hidden}"
                )
        try:
            normalize_clamp(self.activation_clamp)
        except (TypeError, ValueError) as error:
            raise ValueError(f"invalid activation_clamp: {error}") from error

    @property
    def hidden(self) -> int:
        return self.H

    @property
    def intermediate_hidden(self) -> int:
        return self.I

    @property
    def num_shared_experts(self) -> int:
        return self.S

    @property
    def shared_intermediate(self) -> int:
        return self.I if self.shared_intermediate_hidden is None else self.shared_intermediate_hidden

    @property
    def shared_inter(self) -> int:
        return self.shared_intermediate

    @property
    def num_experts(self) -> int:
        return self.P * self.L if self.E is None else self.E

    @property
    def local_experts(self) -> int:
        return self.L

    @property
    def num_topk(self) -> int:
        return self.K

    @property
    def clamp_limit(self) -> float:
        return normalize_clamp(self.activation_clamp)

    @property
    def clamp_disabled(self) -> bool:
        return self.activation_clamp is None

    def validate_shared_batch(self, batch: int) -> int:
        _require_int("B", batch, 0, self.B_cap)
        return batch

    def estimated_shared_workspace_bytes(self, batch: int) -> dict[str, int]:
        """Estimate local buffers needed by the shared W8A8 module."""
        _require_int("batch", batch, 0)
        s, h, inter = self.S, self.H, self.shared_intermediate
        weight_bytes = s * (3 * inter * h + (3 * inter * h) // 32)
        return {
            "shared_weights": weight_bytes,
            "shared_out": s * batch * h * 2,
            "shared_act_fp8": batch * inter,
            "shared_act_scale": batch * (inter // 32),
        }
