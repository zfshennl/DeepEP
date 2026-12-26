# Copyright (c) 2026, DeepEP contributors
"""M2 distributed module tests for the Triton W8A8 MegaMoE path.

Run with four cards (or eight) through torchrun; this is a standalone script
that initializes ACLSHMEM exactly once per process and reuses one symmetric
buffer for every case:

    ASCEND_RT_VISIBLE_DEVICES=3,5,6,7 \\
    ASH_MASTER_PORT=29666 \\
    torchrun --standalone --nproc_per_node=4 \\
        experiments/megamoe/tests/test_megamoe_triton_comm.py

Set ``TRITON_COMM_STAGE=metadata|dispatch|combine|pipeline|all`` to run a
subset while debugging.  The multi-module pipeline exercised here is the M2
debug scaffold; the final product must be the single fused kernel (M2.5/M3).
"""

from __future__ import annotations

import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
PY_PKG = ROOT / "experiments/megamoe/python"
if str(PY_PKG) not in sys.path:
    sys.path.insert(0, str(PY_PKG))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import torch_npu  # noqa: E402, F401

from deep_ep_experimental.megamoe.golden import compare  # noqa: E402
from deep_ep_experimental.megamoe.reference import (  # noqa: E402
    bf16,
    dequantize_input,
    error_metrics as golden_error_metrics,
    expert_forward,
    make_weights,
    quantize_input,
    unpack_weight,
)
from deep_ep_experimental.megamoe_triton import (  # noqa: E402
    STAGE_COMBINE,
    STAGE_DISPATCH,
    STAGE_METADATA,
    CombineModule,
    DispatchModule,
    MetadataModule,
    PreparedWeights,
    TritonMegaMoEPlan,
    TritonPlanConfig,
    TritonSymmBuffer,
    plan_metadata_outputs,
    plan_receive_layout,
    prepare_weights_triton,
)
from deep_ep_experimental.megamoe_triton.layout import build_count_matrix  # noqa: E402
from deep_ep_experimental.megamoe_triton.reference import shared_expert_forward  # noqa: E402


HIDDEN = 1024
INTERMEDIATE = 256
TOPK = 2
BATCH_CAP = 96
ROUTED_SEED = 2001
SHARED_SEED = 100001


def _routes(rank: int, world: int, local_experts: int, batch: int, topk: int, mode: str, seed: int):
    rng = np.random.default_rng(seed + rank)
    total_experts = world * local_experts
    if mode == "random":
        return np.stack(
            [rng.choice(total_experts, topk, replace=False) for _ in range(batch)]
        ).astype(np.int64)
    if mode == "skewed":
        base = np.arange(topk, dtype=np.int64)
        return np.tile(base, (batch, 1))
    if mode == "local":
        if local_experts < topk:
            return None
        choices = [rank * local_experts + i for i in range(local_experts)]
        return np.stack(
            [rng.choice(choices, topk, replace=False) for _ in range(batch)]
        ).astype(np.int64)
    if mode == "remote":
        choices = [
            e
            for e in range(total_experts)
            if not (rank * local_experts <= e < (rank + 1) * local_experts)
        ]
        if len(choices) < topk:
            return None
        return np.stack(
            [rng.choice(choices, topk, replace=False) for _ in range(batch)]
        ).astype(np.int64)
    raise ValueError(mode)


def _check_array(name, got, expected, rank):
    got_np = got.detach().cpu().numpy() if isinstance(got, torch.Tensor) else np.asarray(got)
    expected = np.asarray(expected)
    if got_np.shape != expected.shape:
        raise AssertionError(
            f"[rank {rank}] {name} shape {got_np.shape} != expected {expected.shape}"
        )
    if got_np.dtype != expected.dtype:
        raise AssertionError(
            f"[rank {rank}] {name} dtype {got_np.dtype} != expected {expected.dtype}"
        )
    if not np.array_equal(got_np, expected):
        diff = np.argwhere(got_np != expected)[0]
        idx = tuple(int(v) for v in diff)
        raise AssertionError(
            f"[rank {rank}] {name} mismatch at {idx}: got {got_np[idx]} expected {expected[idx]}"
        )


def _flag_value(buffer, stage: int, slot_peer: int) -> int:
    offset = buffer.flag_offset(stage, slot_peer)
    return int(buffer.flags[offset].item())


def _check_flags(buffer, stage: int, epoch: int, rank: int, world: int):
    torch.npu.synchronize()
    for peer in range(world):
        value = _flag_value(buffer, stage, peer)
        if peer == rank:
            if value != 0:
                raise AssertionError(
                    f"[rank {rank}] stage {stage} self flag slot unexpectedly {value}"
                )
        elif value != epoch:
            raise AssertionError(
                f"[rank {rank}] stage {stage} peer {peer} flag {value} != epoch {epoch}"
            )


def _gather(value):
    out = [None] * dist.get_world_size()
    dist.all_gather_object(out, value)
    return out


def _device_topk(routes: np.ndarray, device, dtype=torch.int64):
    return torch.from_numpy(np.ascontiguousarray(routes)).to(device=device, dtype=dtype)


# ---------------------------------------------------------------------------
# Metadata module tests
# ---------------------------------------------------------------------------
def test_metadata(rank, world, local_experts, buffer):
    cfg = buffer.cfg
    module = MetadataModule(cfg, buffer)
    cases = [
        ("random_b17", 17, 2, "random", 11, torch.int64),
        ("skewed_b17_i32", 17, 2, "skewed", 12, torch.int32),
        ("single_b1", 1, 2, "random", 13, torch.int64),
        ("local_b5", 5, 2, "local", 14, torch.int64),
        ("remote_b5", 5, 2, "remote", 15, torch.int64),
    ]
    if local_experts < 2:
        cases = [c for c in cases if c[3] not in ("local", "remote")]
    debug = os.environ.get("TRITON_COMM_DEBUG") == "1"
    for name, batch, topk, mode, seed, dtype in cases:
        routes = _routes(rank, world, local_experts, batch, topk, mode, seed)
        if routes is None:
            continue
        if debug:
            print(f"[meta {name}] rank {rank} gather", flush=True)
        all_routes = _gather(routes)
        golden = plan_metadata_outputs(all_routes, rank, local_experts)
        if debug:
            print(f"[meta {name}] rank {rank} run", flush=True)
        result = module.run(_device_topk(routes, buffer.device, dtype=dtype))
        torch.npu.synchronize()
        if debug:
            print(f"[meta {name}] rank {rank} run done", flush=True)

        _check_array("count_matrix", buffer.count_matrix, golden["count_matrix"], rank)
        for field in (
            "recv_counts",
            "expert_offsets",
            "source_offsets",
            "bucket_offsets",
            "send_counts",
            "send_dest_offsets",
            "all_bucket_offsets",
            "scatter_map",
            "route_pos",
            "bucket_routes",
            "expert_counts",
        ):
            _check_array(f"{name}.{field}", getattr(result, field), golden[field], rank)
        if result.total_recv_rows != int(golden["expert_offsets"][-1]):
            raise AssertionError("total_recv_rows mismatch")
        _check_flags(buffer, STAGE_METADATA, result.epoch, rank, world)
        prev_epoch = result.epoch

        # Repeated invocation must advance the epoch and reproduce outputs.
        if debug:
            print(f"[meta {name}] rank {rank} repeat", flush=True)
        result2 = module.run(_device_topk(routes, buffer.device, dtype=dtype))
        torch.npu.synchronize()
        if debug:
            print(f"[meta {name}] rank {rank} repeat done", flush=True)
        if result2.epoch <= prev_epoch:
            raise AssertionError("metadata epoch did not increase")
        _check_array(f"{name}.repeat.scatter_map", result2.scatter_map, golden["scatter_map"], rank)
        _check_array(f"{name}.repeat.expert_offsets", result2.expert_offsets, golden["expert_offsets"], rank)
        _check_flags(buffer, STAGE_METADATA, result2.epoch, rank, world)
        dist.barrier()
    if rank == 0:
        print("[M2 metadata] PASS", flush=True)


# ---------------------------------------------------------------------------
# Dispatch module tests
# ---------------------------------------------------------------------------
def _expected_dispatch(all_routes, all_x_codes, all_x_scale, all_route_w, rank, local_experts, topk, use_w):
    world = len(all_routes)
    golden = plan_metadata_outputs(all_routes, rank, local_experts)
    total = int(golden["expert_offsets"][-1])
    hidden = all_x_codes[0].shape[1]
    expected_x = np.zeros((total, hidden), dtype=np.uint8)
    expected_sf = np.zeros((total, hidden // 32), dtype=np.uint8)
    expected_w = np.zeros((total,), dtype=np.float32)
    cursor = np.zeros((world, local_experts), dtype=np.int64)
    for source in range(world):
        routes = all_routes[source]
        flat = routes.reshape(-1)
        for slot, expert in enumerate(flat):
            dst = int(expert) // local_experts
            if dst != rank:
                continue
            le = int(expert) % local_experts
            row = int(golden["source_offsets"][le, source] + cursor[source, le])
            cursor[source, le] += 1
            token = slot // topk
            expected_x[row] = all_x_codes[source][token]
            expected_sf[row] = all_x_scale[source][token]
            if use_w:
                expected_w[row] = all_route_w[source].reshape(-1)[slot]
    return golden, expected_x, expected_sf, expected_w


def test_dispatch(rank, world, local_experts, buffer):
    cfg = buffer.cfg
    metadata_module = MetadataModule(cfg, buffer)
    dispatch_module = DispatchModule(cfg, buffer)
    hidden = int(cfg.H)
    cases = [
        ("random_b17_routew", 17, "random", 21, True),
        ("random_b1", 1, "random", 22, False),
        ("skewed_b17", 17, "skewed", 23, False),
        ("local_b5", 5, "local", 24, False),
        ("remote_b5", 5, "remote", 25, False),
    ]
    if local_experts < 2:
        cases = [c for c in cases if c[2] not in ("local", "remote")]
    for name, batch, mode, seed, use_w in cases:
        routes = _routes(rank, world, local_experts, batch, TOPK, mode, seed)
        if routes is None:
            continue
        rng = np.random.default_rng(seed + 100 + rank)
        x_bf = bf16(rng.normal(0, 0.2, (batch, hidden)).astype(np.float32))
        x_codes, x_scale = quantize_input(x_bf)
        weights = rng.normal(0, 1, (batch, TOPK)).astype(np.float32) if use_w else None

        all_routes = _gather(routes)
        all_x_codes = _gather(x_codes)
        all_x_scale = _gather(x_scale)
        all_w = _gather(weights) if use_w else None

        topk_dev = _device_topk(routes, buffer.device)
        metadata = metadata_module.run(topk_dev)
        x_dev = torch.from_numpy(np.ascontiguousarray(x_codes)).to(buffer.device).view(torch.float8_e4m3fn)
        sf_dev = torch.from_numpy(np.ascontiguousarray(x_scale)).to(buffer.device)
        w_dev = torch.from_numpy(np.ascontiguousarray(weights)).to(buffer.device) if use_w else None
        result = dispatch_module.run(x_dev, sf_dev, metadata, route_w=w_dev)
        torch.npu.synchronize()

        golden, expected_x, expected_sf, expected_w = _expected_dispatch(
            all_routes, all_x_codes, all_x_scale, all_w, rank, local_experts, TOPK, use_w
        )
        _check_array(f"{name}.recv_x", result.recv_x.view(torch.uint8), expected_x, rank)
        _check_array(f"{name}.recv_sf", result.recv_sf, expected_sf, rank)
        if use_w:
            _check_array(f"{name}.recv_w", result.recv_w, expected_w, rank)
        else:
            if result.recv_w is not None:
                raise AssertionError("recv_w should be None when route_w is unused")
        if result.recv_x.shape[0] != int(golden["expert_offsets"][-1]):
            raise AssertionError("dispatch total rows mismatch")
        _check_flags(buffer, STAGE_DISPATCH, result.epoch, rank, world)
        dist.barrier()
    if rank == 0:
        print("[M2 dispatch] PASS", flush=True)


# ---------------------------------------------------------------------------
# Combine module tests
# ---------------------------------------------------------------------------
def test_combine(rank, world, local_experts, buffer):
    cfg = buffer.cfg
    metadata_module = MetadataModule(cfg, buffer)
    combine_module = CombineModule(cfg, buffer)
    hidden = int(cfg.H)
    cases = [
        ("random_b17", 17, "random", 31),
        ("skewed_b17", 17, "skewed", 32),
        ("single_b1", 1, "random", 33),
        ("local_b5", 5, "local", 34),
        ("remote_b5", 5, "remote", 35),
    ]
    if local_experts < 2:
        cases = [c for c in cases if c[2] not in ("local", "remote")]
    for name, batch, mode, seed in cases:
        routes = _routes(rank, world, local_experts, batch, TOPK, mode, seed)
        if routes is None:
            continue
        all_routes = _gather(routes)
        matrix = build_count_matrix(all_routes, world, local_experts)
        metadata = metadata_module.run(_device_topk(routes, buffer.device))
        total = metadata.total_recv_rows
        rng = np.random.default_rng(seed + 200 + rank)
        gmm2_cpu = torch.from_numpy(
            rng.normal(0, 0.5, (total, hidden)).astype(np.float32)
        ).to(torch.bfloat16)
        gmm2_bits = gmm2_cpu.view(torch.int16).numpy().copy()
        all_gmm2_bits = _gather(gmm2_bits)
        gmm2_dev = gmm2_cpu.to(buffer.device)
        result = combine_module.run(gmm2_dev, metadata)
        torch.npu.synchronize()

        own_golden = plan_metadata_outputs(all_routes, rank, local_experts)
        total_out = batch * TOPK
        expected_bits = np.zeros((total_out, hidden), dtype=np.int16)
        for slot, expert in enumerate(routes.reshape(-1)):
            expert = int(expert)
            dst = expert // local_experts
            le = expert % local_experts
            returned_row = int(own_golden["scatter_map"][slot])
            route_pos = int(own_golden["route_pos"][slot])
            recv_dst = plan_receive_layout(matrix, dst)
            dst_row = int(recv_dst.source_offsets[le, rank] + route_pos)
            expected_bits[returned_row] = all_gmm2_bits[dst][dst_row]
        _check_array(
            f"{name}.returned",
            result.returned.view(torch.int16),
            expected_bits,
            rank,
        )
        _check_flags(buffer, STAGE_COMBINE, result.epoch, rank, world)
        dist.barrier()
    if rank == 0:
        print("[M2 combine] PASS", flush=True)


# ---------------------------------------------------------------------------
# Full debug pipeline tests
# ---------------------------------------------------------------------------
class _PipelineFixtures:
    def __init__(self, rank, world, local_experts):
        self.rank = rank
        self.world = world
        self.local_experts = local_experts
        self._routed_raw = {}
        self._routed_unpacked = {}
        self._routed_w4_raw = {}
        self._routed_w4_unpacked = {}
        self._shared_raw = {}
        self._shared_unpacked = {}

    def routed_raw_for(self, hidden, intermediate):
        key = (hidden, intermediate)
        if key not in self._routed_raw:
            self._routed_raw[key] = [
                make_weights(
                    self.local_experts,
                    hidden,
                    intermediate,
                    ROUTED_SEED + owner,
                    native_fp8=True,
                )
                for owner in range(self.world)
            ]
            self._routed_unpacked[key] = [
                (
                    np.stack(
                        [
                            unpack_weight((raw1[0][e], raw1[1][e]), fp8=True)
                            for e in range(self.local_experts)
                        ]
                    ),
                    np.stack(
                        [
                            unpack_weight((raw2[0][e], raw2[1][e]), fp8=True)
                            for e in range(self.local_experts)
                        ]
                    ),
                )
                for raw1, raw2 in self._routed_raw[key]
            ]
        return self._routed_raw[key], self._routed_unpacked[key]

    def routed_w4_raw_for(self, hidden, intermediate):
        key = (hidden, intermediate)
        if key not in self._routed_w4_raw:
            self._routed_w4_raw[key] = [
                make_weights(
                    self.local_experts,
                    hidden,
                    intermediate,
                    ROUTED_SEED + owner,
                    native_fp8=False,
                )
                for owner in range(self.world)
            ]
            self._routed_w4_unpacked[key] = [
                (
                    np.stack(
                        [
                            unpack_weight((raw1[0][e], raw1[1][e]), fp8=False)
                            for e in range(self.local_experts)
                        ]
                    ),
                    np.stack(
                        [
                            unpack_weight((raw2[0][e], raw2[1][e]), fp8=False)
                            for e in range(self.local_experts)
                        ]
                    ),
                )
                for raw1, raw2 in self._routed_w4_raw[key]
            ]
        return self._routed_w4_raw[key], self._routed_w4_unpacked[key]

    def shared_raw_for(self, rank, hidden, intermediate, shared_experts):
        key = (rank, hidden, intermediate, shared_experts)
        if key not in self._shared_raw:
            raw1, raw2 = make_weights(
                shared_experts,
                hidden,
                intermediate,
                SHARED_SEED + rank,
                native_fp8=True,
            )
            self._shared_raw[key] = (raw1, raw2)
            self._shared_unpacked[key] = (
                np.stack(
                    [
                        unpack_weight((raw1[0][s], raw1[1][s]), fp8=True)
                        for s in range(shared_experts)
                    ]
                ),
                np.stack(
                    [
                        unpack_weight((raw2[0][s], raw2[1][s]), fp8=True)
                        for s in range(shared_experts)
                    ]
                ),
            )
        return self._shared_raw[key], self._shared_unpacked[key]


def _prepare_device_weights(
    rank, world, local_experts, hidden, intermediate, cfg, fixtures,
    *, routed_format="fp8", shared_format="fp8",
):
    if routed_format == "fp4_packed":
        routed_raw, _ = fixtures.routed_w4_raw_for(hidden, intermediate)
    else:
        routed_raw, _ = fixtures.routed_raw_for(hidden, intermediate)
    local_raw1, local_raw2 = routed_raw[rank]
    kwargs = dict(
        l1_weights=(
            torch.from_numpy(local_raw1[0].copy()),
            torch.from_numpy(local_raw1[1].copy()),
        ),
        l2_weights=(
            torch.from_numpy(local_raw2[0].copy()),
            torch.from_numpy(local_raw2[1].copy()),
        ),
        routed_format=routed_format,
        shared_format=shared_format,
    )
    if int(cfg.S) > 0:
        shared_raw, _ = fixtures.shared_raw_for(rank, hidden, int(cfg.shared_intermediate), int(cfg.S))
        kwargs["shared_l1_weights"] = (
            torch.from_numpy(shared_raw[0][0].copy()),
            torch.from_numpy(shared_raw[0][1].copy()),
        )
        kwargs["shared_l2_weights"] = (
            torch.from_numpy(shared_raw[1][0].copy()),
            torch.from_numpy(shared_raw[1][1].copy()),
        )
    prepared = prepare_weights_triton(**kwargs)
    device = torch.device(f"npu:{int(os.environ.get('LOCAL_RANK', rank))}")
    fields = {}
    for name in (
        "w1_data",
        "w1_scale",
        "w2_data",
        "w2_scale",
        "shared_w1_data",
        "shared_w1_scale",
        "shared_w2_data",
        "shared_w2_scale",
    ):
        value = getattr(prepared, name)
        fields[name] = None if value is None else value.to(device)
    out = PreparedWeights(
        format=prepared.format,
        routed_format=prepared.routed_format,
        shared_format=prepared.shared_format,
        **fields,
    )
    return out


def _pipeline_cpu_golden(
    x_deq,
    routes,
    weights,
    rank,
    world,
    local_experts,
    hidden,
    cfg,
    fixtures,
    *,
    routed_format="fp8",
):
    batch, topk = routes.shape
    if routed_format == "fp4_packed":
        _, routed_unpacked = fixtures.routed_w4_raw_for(hidden, int(cfg.I))
    else:
        _, routed_unpacked = fixtures.routed_raw_for(hidden, int(cfg.I))
    slot_values = np.zeros((batch, topk, hidden), dtype=np.float32)
    for owner in range(world):
        for le in range(local_experts):
            global_expert = owner * local_experts + le
            token_idx, k_idx = np.where(routes == global_expert)
            if token_idx.size == 0:
                continue
            w1 = routed_unpacked[owner][0][le]
            w2 = routed_unpacked[owner][1][le]
            route_arg = (
                weights[token_idx, k_idx]
                if int(cfg.topk_weights_type) == 1
                else None
            )
            result = expert_forward(
                x_deq[token_idx], w1, w2, cfg.activation_clamp, route_arg
            )
            if int(cfg.topk_weights_type) == 0:
                result = result * weights[token_idx, k_idx][:, None]
            slot_values[token_idx, k_idx] = result
    acc = np.zeros((batch, hidden), dtype=np.float32)
    for k in range(topk):
        acc += slot_values[:, k, :]
    if int(cfg.S) > 0:
        _, shared_unpacked = fixtures.shared_raw_for(
            rank, hidden, int(cfg.shared_intermediate), int(cfg.S)
        )
        shared = shared_expert_forward(
            x_deq, shared_unpacked[0], shared_unpacked[1], cfg.activation_clamp
        )
        for s in range(int(cfg.S)):
            acc += shared[s]
    return bf16(acc)


def test_pipeline(rank, world, local_experts, buffer, fixtures):
    hidden = HIDDEN
    intermediate = INTERMEDIATE
    topk = TOPK
    cases = [
        dict(
            name="s0_bf16_b17",
            batch=17,
            S=0,
            I_s=None,
            clamp=None,
            kind="bf16",
            topk_type=0,
            routing="random",
            seed=41,
            id_dtype=torch.int64,
        ),
        dict(
            name="s1_fp8_b1_clamp0",
            batch=1,
            S=1,
            I_s=256,
            clamp=0.0,
            kind="fp8",
            topk_type=0,
            routing="random",
            seed=42,
            id_dtype=torch.int32,
        ),
        dict(
            name="s2_fp8_b96_clamp10_is384",
            batch=96,
            S=2,
            I_s=384,
            clamp=10.0,
            kind="fp8",
            topk_type=0,
            routing="random",
            seed=43,
            id_dtype=torch.int64,
        ),
        dict(
            name="s1_fp8_b5_type1_is128",
            batch=5,
            S=1,
            I_s=128,
            clamp=None,
            kind="fp8",
            topk_type=1,
            routing="random",
            seed=44,
            id_dtype=torch.int64,
        ),
    ]
    seen = set()
    for case in cases:
        cfg = TritonPlanConfig(
            P=world,
            L=local_experts,
            H=hidden,
            I=intermediate,
            K=topk,
            E=world * local_experts,
            S=case["S"],
            B_cap=BATCH_CAP,
            shared_intermediate_hidden=case["I_s"],
            activation_clamp=case["clamp"],
            topk_weights_type=case["topk_type"],
        )
        if case["name"] in seen:
            raise AssertionError("duplicate case")
        seen.add(case["name"])
        batch = case["batch"]
        routes = _routes(
            rank,
            world,
            local_experts,
            batch,
            topk,
            case["routing"],
            case["seed"],
        )
        all_routes = _gather(routes)
        rng = np.random.default_rng(case["seed"] + 300 + rank)
        x_bf = bf16(rng.normal(0, 0.2, (batch, hidden)).astype(np.float32))
        if case["kind"] == "bf16":
            x_codes, x_scale = quantize_input(x_bf)
            x_deq = dequantize_input(x_codes, x_scale)
            x_dev = torch.from_numpy(np.ascontiguousarray(x_bf)).to(buffer.device).to(torch.bfloat16)
            x_sf_dev = None
        else:
            x_codes, x_scale = quantize_input(x_bf)
            x_deq = dequantize_input(x_codes, x_scale)
            x_dev = torch.from_numpy(np.ascontiguousarray(x_codes)).to(buffer.device).view(torch.float8_e4m3fn)
            x_sf_dev = torch.from_numpy(np.ascontiguousarray(x_scale)).to(buffer.device)
        weights = rng.normal(0, 1, (batch, topk)).astype(np.float32)
        if batch > 0:
            weights[0, 0] = 0.0
        weights_dev = torch.from_numpy(np.ascontiguousarray(weights)).to(buffer.device)
        topk_dev = _device_topk(routes, buffer.device, dtype=case["id_dtype"])

        prepared = _prepare_device_weights(
            rank, world, local_experts, hidden, intermediate, cfg, fixtures
        )
        plan = TritonMegaMoEPlan(cfg, prepared, buffer=buffer)
        out = plan.forward(x_dev, x_sf_dev, topk_idx=topk_dev, topk_weights=weights_dev)
        torch.npu.synchronize()
        got = out.float().cpu().numpy()

        expected_counts = np.zeros((local_experts,), dtype=np.int32)
        for source_routes in all_routes:
            for le in range(local_experts):
                expected_counts[le] += int(
                    np.sum(source_routes == rank * local_experts + le)
                )
        expected = _pipeline_cpu_golden(
            x_deq,
            routes,
            weights,
            rank,
            world,
            local_experts,
            hidden,
            cfg,
            fixtures,
        )
        metrics = golden_error_metrics(got, expected)
        if not compare(got, expected)["passed"]:
            raise AssertionError(
                f"[rank {rank}] {case['name']} compare failed: {metrics}"
            )
        if metrics["relative_rmse"] is None or metrics["relative_rmse"] >= 0.05:
            raise AssertionError(
                f"[rank {rank}] {case['name']} rel_rmse={metrics['relative_rmse']} metrics={metrics}"
            )

        # Repeated invocation with stats accumulation.
        stats = torch.zeros((local_experts,), dtype=torch.int32, device=buffer.device)
        out2 = torch.empty_like(out)
        plan.forward(
            x_dev,
            x_sf_dev,
            out=out2,
            topk_idx=topk_dev,
            topk_weights=weights_dev,
            cumulative_stats=stats,
        )
        torch.npu.synchronize()
        if not torch.equal(out.view(torch.int16), out2.view(torch.int16)):
            raise AssertionError(
                f"[rank {rank}] {case['name']} repeated forward changed output"
            )
        _check_array(
            f"{case['name']}.stats",
            stats,
            expected_counts,
            rank,
        )
        dist.barrier()
        if rank == 0:
            print(
                f"[M2 pipeline {case['name']}] rank0 rel_rmse={metrics['relative_rmse']:.6f} PASS",
                flush=True,
            )
    if rank == 0:
        print("[M2 pipeline] PASS", flush=True)


def main():
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    stage = os.environ.get("TRITON_COMM_STAGE", "all")
    torch.npu.set_device(local_rank)
    if not dist.is_initialized():
        dist.init_process_group(backend="gloo", rank=rank, world_size=world)
    local_experts = max(1, 8 // world) if world <= 8 else 2
    if 8 % world:
        local_experts = 2
    cfg = TritonPlanConfig(
        P=world,
        L=local_experts,
        H=HIDDEN,
        I=INTERMEDIATE,
        K=TOPK,
        E=world * local_experts,
        S=0,
        B_cap=BATCH_CAP,
    )
    fixtures = _PipelineFixtures(rank, world, local_experts)
    buffer = TritonSymmBuffer(dist.group.WORLD, cfg)
    try:
        if rank == 0:
            print(
                f"[M2] world={world} local_experts={local_experts} stage={stage} "
                f"heap={buffer.heap_bytes} dev={buffer.device}",
                flush=True,
            )
        if stage in ("all", "metadata"):
            test_metadata(rank, world, local_experts, buffer)
        if stage in ("all", "dispatch"):
            test_dispatch(rank, world, local_experts, buffer)
        if stage in ("all", "combine"):
            test_combine(rank, world, local_experts, buffer)
        if stage in ("all", "pipeline"):
            test_pipeline(rank, world, local_experts, buffer, fixtures)
        dist.barrier()
        if rank == 0:
            print(f"[M2] ALL PASS world={world} stage={stage}", flush=True)
    finally:
        try:
            dist.barrier()
        except Exception:
            pass
        buffer.destroy()
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
