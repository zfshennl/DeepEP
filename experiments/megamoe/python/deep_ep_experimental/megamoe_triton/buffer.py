# Copyright (c) 2026, DeepEP contributors
"""ACLSHMEM/UDMA symmetric buffer owner for the experimental Triton MegaMoE path.

The buffer owns one process-wide ACLSHMEM session and every symmetric tensor
used by the communication modules:

* ``count_matrix``: symmetric ``[P, P, L]`` int64 routing counts.
* ``recv_x / recv_sf / recv_w``: destination receive layout buffers.
* ``returned``: per-source routed output rows written by combine.
* ``flags``: symmetric epoch signal slots (64-byte aligned, one slot per
  (stage, peer)).

Every rank must construct and destroy the buffer collectively in the same
order.  Symmetric allocations are made once and reused across epochs; the
monotonic epoch stored in the signal slots means no per-call signal reset is
needed.
"""

from __future__ import annotations

import os

import triton
import triton.language as tl

from .config import (
    ACLSHMEM_MAX_LOCAL_SIZE,
    COMM_CV_ROWS,
    MAX_SHARED_EXPERTS,
    PIPE_EXTRA_SLOTS,
    PIPE_RELAY_SLOTS,
    TritonPlanConfig,
)

# One 64-byte cache-line slot per signal.  int32 matches the verified
# Ascend950 ``dl.notify`` / ``dl.wait`` path in the tutorials.
SIGNAL_DTYPE = "int32"
SIGNAL_STRIDE = 16
STAGE_METADATA = 0
STAGE_DISPATCH = 1
STAGE_COMBINE = 2
NUM_STAGES = 3


@triton.jit
def _zero_signals_kernel(ptr, num_elements, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(ptr + offsets, 0, mask=offsets < num_elements)


def _ash_ip_port() -> str:
    port = os.environ.get("ASH_MASTER_PORT", "8666")
    address = os.environ.get("ASH_MASTER_ADDR") or os.environ.get("MASTER_ADDR", "127.0.0.1")
    if ":" in address:
        return f"tcp6://[{address}]:{port}"
    return f"tcp://{address}:{port}"


def _nbytes(shape, dtype) -> int:
    count = 1
    for dim in shape:
        count *= int(dim)
    if str(dtype).endswith("float8_e4m3fn"):
        return count
    import torch

    return count * torch.empty((), dtype=dtype).element_size()


class TritonSymmBuffer:
    """Own the ACLSHMEM session, symmetric routing/comms buffers and epochs."""

    def __init__(self, group, cfg: TritonPlanConfig, *, engine: str = "udma"):
        import torch

        self.cfg = cfg
        self._destroyed = False
        self._symmetric = []
        self.epoch = 0

        if engine.lower() != "udma":
            raise ValueError("TritonSymmBuffer v0 supports only the UDMA engine")
        self.engine = engine.lower()

        if group is not None and hasattr(group, "size") and hasattr(group, "rank"):
            try:
                self.world_size = int(group.size())
                self.rank = int(group.rank())
            except TypeError:
                import torch.distributed as dist

                self.world_size = int(dist.get_world_size(group))
                self.rank = int(dist.get_rank(group))
        else:
            raise TypeError("group must be an initialized torch.distributed ProcessGroup")
        if int(cfg.P) != self.world_size:
            raise ValueError(f"config P={cfg.P} differs from world_size={self.world_size}")

        self.local_rank = int(os.environ.get("LOCAL_RANK", self.rank))
        self.device = torch.device(f"npu:{self.local_rank}")

        self.hidden = int(cfg.H)
        self.sf_cols = self.hidden // 32
        self.local_experts = int(cfg.L)
        self.topk = int(cfg.K)
        self.batch_capacity = int(cfg.B_cap)
        self.returned_rows = self.batch_capacity * self.topk
        self.max_recv_rows = self.world_size * self.batch_capacity * min(self.topk, self.local_experts)
        self.recv_sf_cols = self.sf_cols

        # Signal tensor layout (64-byte slots):
        #   [0, 3P)                    stage epoch flags (metadata/dispatch/combine)
        #   [3P, 4P)                   phase0 start slots, indexed by source rank
        #   [4P, 5P)                   phase1 finished slots, indexed by expert rank
        #   [5P]                       persistent device epoch generation
        #   [5P+1, 5P+1+P*max_cv)      per-peer per-CV Dispatch ready
        #   [.., ..+P*max_cv)          per-peer per-CV Combine ready
        self.max_comm_cvs = (self.batch_capacity * self.topk + COMM_CV_ROWS - 1) // COMM_CV_ROWS
        self.num_flag_slots = (
            NUM_STAGES * self.world_size
            + 2 * self.world_size
            + 1
            + 2 * self.world_size * self.max_comm_cvs
        )
        flag_elements = self.num_flag_slots * SIGNAL_STRIDE
        flag_dtype = torch.int32
        self.max_mblocks = (self.max_recv_rows + 63) // 64 + self.local_experts
        self.max_shared_mblocks = MAX_SHARED_EXPERTS * (
            (int(cfg.B_cap) + 31) // 32
        )
        pack_ready_slots = int(cfg.num_experts) * ((self.hidden + 1023) // 1024)
        pipe_extra_slots = (
            PIPE_EXTRA_SLOTS
            + pack_ready_slots
            + int(cfg.num_experts)
            + 2 * self.world_size
            + 2 * PIPE_RELAY_SLOTS
        )

        shapes = [
            ("count_matrix", (self.world_size, self.world_size, self.local_experts), torch.int64),
            ("recv_x", (self.max_recv_rows, self.hidden), torch.float8_e4m3fn),
            ("recv_sf", (self.max_recv_rows, self.recv_sf_cols), torch.uint8),
            ("recv_w", (self.max_recv_rows,), torch.float32),
            ("returned", (self.returned_rows, self.hidden), torch.bfloat16),
            ("flags", (flag_elements,), flag_dtype),
            (
                "pipe_flags",
                (
                    (
                        2 * self.max_mblocks
                        + 2 * self.max_shared_mblocks
                        + pipe_extra_slots
                    )
                    * SIGNAL_STRIDE,
                ),
                flag_dtype,
            ),
        ]
        required = sum(_nbytes(shape, dtype) for _, shape, dtype in shapes)
        report = cfg.capacity_report()
        if int(report["symmetric_required_bytes"]) != required:
            raise AssertionError(
                "buffer geometry and capacity report disagree: "
                f"{required} != {report['symmetric_required_bytes']}"
            )
        if not report["symmetric_ok"]:
            # Keep the explicit symmetric-only error so callers see the ACLSHMEM cap.
            raise ValueError(
                f"TritonSymmBuffer requires {report['symmetric_heap_bytes'] / 2**30:.2f} GiB "
                f"symmetric heap, exceeding the {ACLSHMEM_MAX_LOCAL_SIZE / 2**30:.0f} GiB ACLSHMEM cap"
            )
        heap_bytes = int(report["symmetric_heap_bytes"])
        self.heap_bytes = heap_bytes
        self.capacity_report = report

        import shmem as ash

        if ash.set_conf_store_tls(False, "") != 0:
            raise RuntimeError("aclshmem set_conf_store_tls failed")
        engine_enum = ash.OpEngineType.UDMA
        try:
            status = ash.aclshmemx_set_qp_num(engine_enum, 1)
            if status != 0:
                raise RuntimeError(f"aclshmemx_set_qp_num(UDMA, 1) failed: {status}")
        except AttributeError:
            pass
        attributes = ash.InitAttr()
        attributes.my_rank = self.rank
        attributes.n_ranks = self.world_size
        attributes.local_mem_size = heap_bytes
        attributes.ip_port = _ash_ip_port()
        attributes.option_attr.data_op_engine_type = engine_enum
        if ash.aclshmem_init(attributes) != 0:
            raise RuntimeError("aclshmem_init failed")
        self._initialized = True
        try:
            for name, shape, dtype in shapes:
                tensor = ash.aclshmem_create_tensor(shape, dtype=dtype, device_id=self.local_rank)
                setattr(self, name, tensor)
                self._symmetric.append(tensor)
            torch.npu.synchronize()
            self._zero_flags()
            torch.npu.synchronize()
        except Exception:
            self.destroy()
            raise

    def _zero_flags(self):
        block = 512
        for tensor in (self.flags, self.pipe_flags):
            elements = int(tensor.numel())
            if elements == 0:
                continue
            _zero_signals_kernel[(triton.cdiv(elements, block),)](
                tensor, elements, BLOCK=block
            )

    def next_epoch(self) -> int:
        if self._destroyed:
            raise RuntimeError("TritonSymmBuffer has been destroyed")
        self.epoch += 1
        if self.epoch >= 2**31 - 1:
            raise OverflowError("signal epoch overflow; recreate the buffer")
        return int(self.epoch)

    def flag_offset(self, stage: int, peer: int) -> int:
        """Element offset of the signal slot for (stage, peer)."""
        if stage not in (STAGE_METADATA, STAGE_DISPATCH, STAGE_COMBINE):
            raise ValueError(f"unknown signal stage {stage}")
        if not 0 <= int(peer) < self.world_size:
            raise ValueError(f"peer must be in [0,{self.world_size}), got {peer}")
        return (int(stage) * self.world_size + int(peer)) * SIGNAL_STRIDE

    def check_geometry(self, cfg: TritonPlanConfig):
        if (
            int(cfg.P) != self.world_size
            or int(cfg.L) != self.local_experts
            or int(cfg.H) != self.hidden
            or int(cfg.K) != self.topk
            or int(cfg.B_cap) > self.batch_capacity
        ):
            raise ValueError(
                f"module config geometry (P={cfg.P},L={cfg.L},H={cfg.H},K={cfg.K},B_cap={cfg.B_cap}) "
                f"does not match buffer (P={self.world_size},L={self.local_experts},"
                f"H={self.hidden},K={self.topk},B_cap={self.batch_capacity})"
            )

    def destroy(self):
        if getattr(self, "_destroyed", True):
            return
        import torch

        try:
            torch.npu.synchronize()
        except Exception:
            pass
        if getattr(self, "_initialized", False):
            try:
                import shmem as ash

                for tensor in reversed(self._symmetric):
                    try:
                        ash.aclshmem_free_tensor(tensor)
                    except Exception:
                        pass
                self._symmetric = []
                ash.aclshmem_finalize()
            finally:
                self._initialized = False
        self._destroyed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.destroy()
        return False
