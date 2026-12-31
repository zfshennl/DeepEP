# Copyright (c) 2026, DeepEP contributors
"""Static plan configuration for the experimental MegaMoE Triton package.

The current v0 implementation targets Ascend 950 W8A8 (E4M3 x E4M3 with E8M0
per-32 MX scales).  The configuration mirrors the field names used by the
MegaMoE Triton design document so a future routed/communication pipeline can
share the same object while the shared-expert path only needs H/I_s/S.
"""

from __future__ import annotations

from dataclasses import dataclass

from deep_ep_experimental.megamoe.numerics import (
    normalize_clamp,
    normalize_routed_scaling_factor,
)

SHMEM_PAGE_SIZE = 2 * 1024 * 1024
ACLSHMEM_MAX_LOCAL_SIZE = 40 * 1024 * 1024 * 1024
LOCAL_HBM_BUDGET_BYTES = 40 * 1024 * 1024 * 1024
# Symmetric shared-ready flag slots are sized for the maximum supported S so a
# buffer built with an S=0 geometry can be reused by plans with shared experts.
MAX_SHARED_EXPERTS = 8
# Extra local pipe-flag slots beyond the per-mblock counters:
# metadata-ready, local dispatch-ready and self-combine-ready.
PIPE_EXTRA_SLOTS = 3
# Per-core AIV1 -> AIV0 relay slots for routed/shared activation completion.
# The current Ascend 950 grid is 32 AIC blocks; keep headroom for larger grids.
PIPE_RELAY_SLOTS = 128
# Communication CV chunk rows (AscendC SelectCv: EP4/EP8 default 256).
COMM_CV_ROWS = 256


def _align_up(value: int, alignment: int) -> int:
    return -(-int(value) // int(alignment)) * int(alignment)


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
    routed_scaling_factor: float = 1.0
    # Low-latency (LL) specializations: packed combine layout and adaptive-M
    # routed Linear2 tiles.  Correctness is identical when disabled.
    low_latency: bool = True

    def __post_init__(self):
        _require_int("P", self.P, 1)
        _require_int("L", self.L, 1, 128)
        _require_int("H", self.H, 1)
        _require_int("I", self.I, 1)
        _require_int("K", self.K, 1)
        _require_int("S", self.S, 0, 8)
        _require_int("B_cap", self.B_cap, 1, 65536)
        _require_int("topk_weights_type", self.topk_weights_type, 0, 1)
        if not isinstance(self.low_latency, bool):
            raise TypeError("low_latency must be bool")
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
        try:
            scale = normalize_routed_scaling_factor(self.routed_scaling_factor)
        except (TypeError, ValueError) as error:
            raise ValueError(f"invalid routed_scaling_factor: {error}") from error
        object.__setattr__(self, "routed_scaling_factor", scale)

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

    def capacity_report(
        self,
        batch_capacity: int | None = None,
        *,
        symmetric_budget_bytes: int = ACLSHMEM_MAX_LOCAL_SIZE,
        local_budget_bytes: int = LOCAL_HBM_BUDGET_BYTES,
    ) -> dict[str, object]:
        """Exact symmetric/local capacity estimate for the fused plan.

        ``B_cap`` follows the plan contract ``Rmax = P * B_cap * min(K, L)``.
        Symmetric buffers are page-rounded exactly like ``TritonSymmBuffer``;
        local buffers mirror the fused plan's GM workspaces, metadata tables
        and prepared weight copies so oversized target shapes fail before any
        NPU allocation or launch.
        """
        b_cap = self.B_cap if batch_capacity is None else batch_capacity
        _require_int("B_cap", b_cap, 1, 65536)
        symmetric_budget_bytes = int(symmetric_budget_bytes)
        local_budget_bytes = int(local_budget_bytes)
        if symmetric_budget_bytes < 1 or local_budget_bytes < 1:
            raise ValueError("capacity budgets must be positive")

        p, local, h, inter, k, s = (
            int(self.P),
            int(self.L),
            int(self.H),
            int(self.I),
            int(self.K),
            int(self.S),
        )
        e = int(self.num_experts)
        if e != p * local:
            raise ValueError("capacity planning requires E == P * L")
        max_slots = b_cap * k
        max_recv_rows = p * b_cap * min(k, local)
        returned_rows = b_cap * k
        inter_s = int(self.shared_intermediate)
        inter_s_pad = _align_up(inter_s, 64)

        max_mblocks = (max_recv_rows + 63) // 64 + local
        max_shared_mblocks = MAX_SHARED_EXPERTS * ((b_cap + 31) // 32)
        pack_ready_slots = e * ((h + 1023) // 1024)
        max_comm_cvs = (max_slots + COMM_CV_ROWS - 1) // COMM_CV_ROWS
        dispatch_cv_flag_slots = p * max_comm_cvs
        combine_cv_flag_slots = p * max_comm_cvs
        # Per-peer phase0 start / phase1 finished slots + persistent device epoch.
        handshake_epoch_slots = 2 * p + 1
        pipe_extra_slots = (
            PIPE_EXTRA_SLOTS
            + pack_ready_slots
            + e
            + 2 * p
            + 2 * PIPE_RELAY_SLOTS
        )
        symmetric = {
            "count_matrix_bytes": p * p * local * 8,
            "recv_x_bytes": max_recv_rows * h,
            "recv_sf_bytes": max_recv_rows * (h // 32),
            "recv_w_bytes": max_recv_rows * 4,
            "returned_bytes": returned_rows * h * 2,
            # NUM_STAGES * P stage epoch slots, phase0 start / phase1
            # finished + persistent epoch, and per-peer per-CV Dispatch/Combine
            # ready slots.
            "flags_bytes": (
                3 * p
                + handshake_epoch_slots
                + dispatch_cv_flag_slots
                + combine_cv_flag_slots
            ) * 16 * 4,
            # Per-mblock ready counters (activation-ready, GMM2-ready),
            # metadata/local dispatch signals, and per-bucket/per-hidden-tile
            # Pack/Scatter ready plus per-source/destination table epochs.
            "pipe_flags_bytes": (
                2 * max_mblocks + 2 * max_shared_mblocks + pipe_extra_slots
            ) * 16 * 4,
        }
        symmetric_required = sum(symmetric.values())
        symmetric_heap = _align_up(symmetric_required + 4 * SHMEM_PAGE_SIZE, SHMEM_PAGE_SIZE)

        # gate_up and gmm2_out share one row-strided BF16 workspace: GMM2 for
        # a row starts only after all activation tiles for that mblock have
        # consumed gate_up, so the same row slot can be overwritten.
        gate_up_bytes = max_recv_rows * 2 * inter * 2
        gmm2_out_bytes = max_recv_rows * h * 2
        routed_out_bytes = max_recv_rows * max(2 * inter, h) * 2
        local_workspace = {
            "packed_x_bytes": max_slots * h,
            "packed_sf_bytes": max_slots * (h // 32),
            "packed_w_bytes": max_slots * 4,
            "x_fp8_ws_bytes": b_cap * h,
            "x_sf_ws_bytes": b_cap * (h // 32),
            "routed_out_bytes": routed_out_bytes,
            "act_fp8_bytes": max_recv_rows * inter,
            "act_sf_bytes": max_recv_rows * (inter // 32),
        }
        if s > 0:
            local_workspace.update(
                {
                    "shared_gate_up_bytes": s * b_cap * 2 * inter_s * 2,
                    "shared_act_fp8_bytes": s * b_cap * inter_s_pad,
                    "shared_act_sf_bytes": s * b_cap * (inter_s_pad // 32),
                    "shared_out_bytes": s * b_cap * h * 2,
                }
            )
        else:
            local_workspace.update(
                {
                    "shared_gate_up_bytes": 0,
                    "shared_act_fp8_bytes": 0,
                    "shared_act_sf_bytes": 0,
                    "shared_out_bytes": 0,
                }
            )

        metadata = {
            "meta_recv_counts_bytes": p * local * 8,
            "meta_expert_offsets_bytes": (local + 1) * 8,
            "meta_source_offsets_bytes": local * p * 8,
            "meta_bucket_offsets_bytes": p * local * 8,
            "meta_send_counts_bytes": p * local * 8,
            "meta_send_dest_offsets_bytes": p * local * 8,
            "meta_all_bucket_offsets_bytes": p * e * 8,
            "meta_scatter_map_bytes": max_slots * 8,
            "meta_route_pos_bytes": max_slots * 8,
            "meta_bucket_routes_bytes": max_slots * 8,
            "meta_expert_counts_bytes": local * 8,
            "meta_mblock_offsets_bytes": (local + 1) * 8,
            # MetadataModule uses scratch only for stable scatter; the fused
            # plan reuses the same ABI pointer for the M256 compute task table
            # (3 int64 fields per worst-case group slot).
            "meta_scratch_bytes": max(e, 3 * max_mblocks) * 8,
            # Conservative bound for per-vector-worker partial histograms
            # (64 workers = 32 AIC blocks x 2 vector subcores on Ascend 950).
            "meta_hist_partial_bytes": 64 * e * 8,
        }

        weight_bytes = 0
        routed_weight_bytes = local * (3 * inter * h + (3 * inter * h) // 32)
        shared_weight_bytes = 0
        shared_pad_bytes = 0
        if s > 0:
            shared_weight_bytes = s * (3 * inter_s * h + (3 * inter_s * h) // 32)
            if inter_s_pad != inter_s:
                # Plan __init__ keeps a zero-padded shared W2 copy for K%64 tails.
                shared_pad_bytes = s * (
                    inter_s_pad * h + h * (inter_s_pad // 32)
                )
        weight_bytes = routed_weight_bytes + shared_weight_bytes + shared_pad_bytes

        workspace_bytes = sum(local_workspace.values()) + sum(metadata.values())
        local_total = workspace_bytes + weight_bytes
        report: dict[str, object] = {
            "P": p,
            "L": local,
            "H": h,
            "I": inter,
            "K": k,
            "S": s,
            "B_cap": b_cap,
            "E": e,
            "I_s": inter_s,
            "I_s_pad": inter_s_pad,
            "max_slots": max_slots,
            "max_recv_rows": max_recv_rows,
            "max_mblocks": max_mblocks,
            "max_shared_mblocks": max_shared_mblocks,
            "returned_rows": returned_rows,
            **symmetric,
            "symmetric_required_bytes": symmetric_required,
            "symmetric_heap_bytes": symmetric_heap,
            "symmetric_budget_bytes": symmetric_budget_bytes,
            "symmetric_ok": symmetric_heap <= symmetric_budget_bytes,
            **local_workspace,
            **metadata,
            "gate_up_bytes": gate_up_bytes,
            "gmm2_out_bytes": gmm2_out_bytes,
            "routed_weight_bytes": routed_weight_bytes,
            "shared_weight_bytes": shared_weight_bytes,
            "shared_pad_weight_bytes": shared_pad_bytes,
            "weights_bytes": weight_bytes,
            "workspace_bytes": workspace_bytes,
            "local_total_bytes": local_total,
            "local_budget_bytes": local_budget_bytes,
            "local_ok": local_total <= local_budget_bytes,
        }
        report["fits"] = bool(report["symmetric_ok"] and report["local_ok"])
        return report

    def validate_capacity(
        self,
        batch_capacity: int | None = None,
        *,
        symmetric_budget_bytes: int = ACLSHMEM_MAX_LOCAL_SIZE,
        local_budget_bytes: int = LOCAL_HBM_BUDGET_BYTES,
    ) -> dict[str, object]:
        """Raise ``ValueError`` when the plan exceeds symmetric/local budgets."""
        report = self.capacity_report(
            batch_capacity,
            symmetric_budget_bytes=symmetric_budget_bytes,
            local_budget_bytes=local_budget_bytes,
        )
        if not report["symmetric_ok"]:
            raise ValueError(
                f"symmetric heap requires {report['symmetric_heap_bytes']} bytes "
                f"({report['symmetric_heap_bytes'] / 2**30:.2f} GiB) for "
                f"P={report['P']}, L={report['L']}, B_cap={report['B_cap']}, "
                f"H={report['H']}, exceeds cap {report['symmetric_budget_bytes']} bytes "
                f"({report['symmetric_budget_bytes'] / 2**30:.0f} GiB); reduce B_cap or use ring staging"
            )
        if not report["local_ok"]:
            raise ValueError(
                f"local workspace requires {report['local_total_bytes']} bytes "
                f"({report['local_total_bytes'] / 2**30:.2f} GiB) for "
                f"P={report['P']}, L={report['L']}, B_cap={report['B_cap']}, "
                f"H={report['H']}, I={report['I']}, S={report['S']}, "
                f"exceeds local budget {report['local_budget_bytes']} bytes "
                f"({report['local_budget_bytes'] / 2**30:.0f} GiB); reduce B_cap or use streaming"
            )
        return report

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
