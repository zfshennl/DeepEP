# Copyright (c) 2026, DeepEP contributors
"""CPU-only contract tests for the shared W8A8 MegaMoE Triton package."""

import numpy as np
import pytest
import torch

from deep_ep_experimental.megamoe.reference import bf16, make_weights, unpack_weight
from deep_ep_experimental.megamoe_triton import (
    SharedModule,
    TritonPlanConfig,
    build_count_matrix,
    gmm2,
    gmm_swiglu_quant,
    plan_metadata_outputs,
    plan_receive_layout,
    plan_routing,
    plan_source_layout,
    prepare_weights_triton,
)
from deep_ep_experimental.megamoe_triton.reference import shared_expert_forward, shared_finalize


def _scale_tensor(scale, kind, squeeze):
    """Build the three raw scale representations from make_weights' uint8 bytes."""
    arr = np.ascontiguousarray(scale[0] if squeeze else scale)
    if squeeze:
        arr = arr.reshape(arr.shape[0], -1)
    else:
        arr = arr.reshape(arr.shape[0], arr.shape[1], -1)
    t = torch.from_numpy(arr.copy())
    if kind == "u8":
        return t
    if kind == "i16":
        return t.view(torch.int16)
    if kind == "i32":
        return t.view(torch.int32)
    raise AssertionError(kind)


def test_config_validation_and_aliases():
    cfg = TritonPlanConfig(P=4, L=2, H=1024, I=256, K=2, S=1, B_cap=96, shared_intermediate_hidden=512)
    assert cfg.hidden == 1024
    assert cfg.num_experts == 8
    assert cfg.num_shared_experts == 1
    assert cfg.shared_intermediate == 512
    assert cfg.clamp_disabled
    assert cfg.clamp_limit > 1e38
    assert cfg.validate_shared_batch(96) == 96
    assert TritonPlanConfig(H=1024, S=0).num_shared_experts == 0
    assert TritonPlanConfig(H=1024, S=1, activation_clamp=0).clamp_limit == 0.0
    assert TritonPlanConfig(E=8, P=4, L=2, H=1024).num_experts == 8

    invalid = [
        dict(P=0, H=1024),
        dict(L=129, H=1024),
        dict(H=1000),
        dict(H=1024, I=192),
        dict(P=4, L=2, E=7, H=1024),
        dict(P=4, L=2, E=8, H=1024, K=9),
        dict(H=1024, S=9),
        dict(H=1024, B_cap=0),
        dict(H=1024, mma_type="fp8xfp4"),
        dict(H=1024, shared_intermediate_hidden=100),
        dict(H=1024, activation_clamp=-1.0),
        dict(H=1024, activation_clamp=float("nan")),
        dict(H=1024, topk_weights_type=2),
    ]
    for kwargs in invalid:
        with pytest.raises((ValueError, TypeError)):
            TritonPlanConfig(**kwargs)


@pytest.mark.parametrize("squeeze", [True, False])
@pytest.mark.parametrize("scale_kind", ["u8", "i16", "i32"])
def test_prepare_shared_weights_layout_and_oracle(squeeze, scale_kind):
    hidden, intermediate, seed = 256, 128, 17
    experts = 1 if squeeze else 2
    raw1, raw2 = make_weights(experts, hidden, intermediate, seed, native_fp8=True)
    data1 = raw1[0][0] if squeeze else raw1[0]
    data2 = raw2[0][0] if squeeze else raw2[0]
    prepared = prepare_weights_triton(
        shared_l1_weights=(torch.from_numpy(data1.copy()), _scale_tensor(raw1[1], scale_kind, squeeze)),
        shared_l2_weights=(torch.from_numpy(data2.copy()), _scale_tensor(raw2[1], scale_kind, squeeze)),
    )
    assert prepared.format == "fp8"
    assert prepared.has_shared and not prepared.has_routed
    assert tuple(prepared.shared_w1_data.shape) == (experts, hidden, 2 * intermediate)
    assert prepared.shared_w1_data.dtype == torch.float8_e4m3fn
    assert tuple(prepared.shared_w2_data.shape) == (experts, intermediate, hidden)
    assert tuple(prepared.shared_w1_scale.shape) == (experts, 2 * intermediate, hidden // 32)
    assert tuple(prepared.shared_w2_scale.shape) == (experts, hidden, intermediate // 32)
    assert prepared.shared_w1_scale.dtype == torch.uint8
    assert prepared.shared_w1_data.is_contiguous() and prepared.shared_w1_scale.is_contiguous()
    assert prepared.shared_w2_data.is_contiguous() and prepared.shared_w2_scale.is_contiguous()

    # Byte-level transpose and scale reshape checks.
    exp_w1 = (raw1[0][0].transpose(1, 0)[None] if squeeze else raw1[0].transpose(0, 2, 1))
    exp_w2 = (raw2[0][0].transpose(1, 0)[None] if squeeze else raw2[0].transpose(0, 2, 1))
    np.testing.assert_array_equal(
        prepared.shared_w1_data.view(torch.uint8).numpy(),
        np.ascontiguousarray(exp_w1).reshape(experts, hidden, 2 * intermediate),
    )
    np.testing.assert_array_equal(
        prepared.shared_w1_scale.numpy(),
        np.ascontiguousarray(raw1[1]).reshape(experts, 2 * intermediate, hidden // 32),
    )
    np.testing.assert_array_equal(
        prepared.shared_w2_data.view(torch.uint8).numpy(),
        np.ascontiguousarray(exp_w2).reshape(experts, intermediate, hidden),
    )
    np.testing.assert_array_equal(
        prepared.shared_w2_scale.numpy(),
        np.ascontiguousarray(raw2[1]).reshape(experts, hidden, intermediate // 32),
    )

    # Reconstruct reference layout and compare dequantized values with the oracle.
    w1_back = prepared.shared_w1_data.view(torch.uint8).numpy().transpose(0, 2, 1)
    w2_back = prepared.shared_w2_data.view(torch.uint8).numpy().transpose(0, 2, 1)
    s1_back = prepared.shared_w1_scale.numpy().reshape(experts, 2 * intermediate, hidden // 64, 2)
    s2_back = prepared.shared_w2_scale.numpy().reshape(experts, hidden, intermediate // 64, 2)
    expected_w1, expected_w2 = unpack_weight(raw1, fp8=True), unpack_weight(raw2, fp8=True)
    np.testing.assert_array_equal(unpack_weight((w1_back, s1_back), fp8=True), expected_w1)
    np.testing.assert_array_equal(unpack_weight((w2_back, s2_back), fp8=True), expected_w2)

    # Matrix-multiply semantics: x @ W1.T and a @ W2.T match the raw weights.
    rng = np.random.default_rng(seed + 3)
    x = rng.normal(size=(2, hidden)).astype(np.float32)
    got_first = x @ expected_w1[0].T
    ref_first = x @ unpack_weight((raw1[0][0], raw1[1][0]), fp8=True).T
    np.testing.assert_allclose(got_first, ref_first, atol=1e-6)
    a = rng.normal(size=(3, intermediate)).astype(np.float32)
    np.testing.assert_allclose(a @ expected_w2[0].T, a @ unpack_weight((raw2[0][0], raw2[1][0]), fp8=True).T, atol=1e-6)


def test_prepare_routed_and_shared_together_and_unpacking():
    hidden, intermediate, routed, shared = 128, 128, 2, 2
    raw_r1, raw_r2 = make_weights(routed, hidden, intermediate, 3, native_fp8=True)
    raw_s1, raw_s2 = make_weights(shared, hidden, intermediate, 4, native_fp8=True)
    prepared = prepare_weights_triton(
        (torch.from_numpy(raw_r1[0]), torch.from_numpy(raw_r1[1])),
        (torch.from_numpy(raw_r2[0]), torch.from_numpy(raw_r2[1])),
        (torch.from_numpy(raw_s1[0]), torch.from_numpy(raw_s1[1])),
        (torch.from_numpy(raw_s2[0]), torch.from_numpy(raw_s2[1])),
    )
    assert prepared.has_routed and prepared.has_shared
    assert prepared.num_routed == routed and prepared.num_shared == shared
    assert tuple(prepared.w1_data.shape) == (routed, hidden, 2 * intermediate)
    assert tuple(prepared.w2_data.shape) == (routed, intermediate, hidden)
    assert tuple(prepared.shared_w1_data.shape) == (shared, hidden, 2 * intermediate)
    w1, w2, sw1, sw2 = prepared
    assert tuple(w1.data.shape) == (routed, hidden, 2 * intermediate)
    assert tuple(sw1.scale.shape) == (shared, 2 * intermediate, hidden // 32)
    # Numpy input is accepted and produces owned torch CPU outputs.
    np_prepared = prepare_weights_triton(
        shared_l1_weights=(raw_s1[0][0].copy(), raw_s1[1][0].copy()),
        shared_l2_weights=(raw_s2[0][0].copy(), raw_s2[1][0].copy()),
    )
    np.testing.assert_array_equal(
        np_prepared.shared_w1_data.view(torch.uint8).numpy(),
        raw_s1[0][0].transpose(1, 0)[None],
    )


def test_prepare_weights_rejects_bad_shapes_and_formats():
    valid_w = torch.zeros((256, 128), dtype=torch.uint8)
    valid_s = torch.zeros((256, 4), dtype=torch.uint8)
    valid_w2 = torch.zeros((128, 128), dtype=torch.uint8)
    valid_s2 = torch.zeros((128, 4), dtype=torch.uint8)
    cases = [
        # K not 64-aligned
        dict(
            shared_l1_weights=(torch.zeros((256, 96), dtype=torch.uint8), torch.zeros((256, 3), dtype=torch.uint8)),
            shared_l2_weights=(torch.zeros((96, 128), dtype=torch.uint8), torch.zeros((96, 4), dtype=torch.uint8)),
        ),
        # wrong scale byte count
        dict(
            shared_l1_weights=(valid_w, torch.zeros((256, 6), dtype=torch.uint8)),
            shared_l2_weights=(valid_w2, valid_s2),
        ),
        # float scale would be a numeric conversion
        dict(
            shared_l1_weights=(valid_w, torch.zeros((256, 4), dtype=torch.float32)),
            shared_l2_weights=(valid_w2, valid_s2),
        ),
        # mismatched GMM1/GMM2
        dict(
            shared_l1_weights=(valid_w, valid_s),
            shared_l2_weights=(torch.zeros((256, 128), dtype=torch.uint8), torch.zeros((128, 4), dtype=torch.uint8)),
        ),
        # only one half of a pair
        dict(shared_l1_weights=(valid_w, valid_s), shared_l2_weights=None),
        # routed requires I % 128
        dict(
            l1_weights=(torch.zeros((1, 192, 64), dtype=torch.uint8), torch.zeros((1, 192, 2), dtype=torch.uint8)),
            l2_weights=(torch.zeros((1, 64, 96), dtype=torch.uint8), torch.zeros((1, 64, 3), dtype=torch.uint8)),
        ),
    ]
    for kwargs in cases:
        with pytest.raises((ValueError, TypeError)):
            prepare_weights_triton(**kwargs)
    with pytest.raises(NotImplementedError):
        prepare_weights_triton(
            shared_l1_weights=(valid_w, valid_s),
            shared_l2_weights=(valid_w2, valid_s2),
            format="fp4_expanded_fp8",
        )
    with pytest.raises(ValueError):
        prepare_weights_triton(shared_l1_weights=(valid_w, valid_s), shared_l2_weights=(valid_w2, valid_s2), format="bad")
    with pytest.raises(ValueError):
        prepare_weights_triton()


def test_m0_shapes_and_group_list_validation_without_device():
    hidden, intermediate, experts = 64, 64, 2
    weight = torch.empty((experts, hidden, 2 * intermediate), dtype=torch.float8_e4m3fn)
    weight_scale = torch.empty((experts, 2 * intermediate, hidden // 32), dtype=torch.uint8)
    x = torch.empty((0, hidden), dtype=torch.float8_e4m3fn)
    x_scale = torch.empty((0, hidden // 32), dtype=torch.uint8)
    group_list = torch.zeros(experts, dtype=torch.int64)
    y, y_scale = gmm_swiglu_quant(x, x_scale, weight, weight_scale, group_list)
    assert tuple(y.shape) == (0, intermediate) and y.dtype == torch.float8_e4m3fn
    assert tuple(y_scale.shape) == (0, (intermediate + 31) // 32)
    assert y_scale.ndim == 2 and y_scale.dtype == torch.uint8

    weight2 = torch.empty((experts, intermediate, hidden), dtype=torch.float8_e4m3fn)
    weight2_scale = torch.empty((experts, hidden, intermediate // 32), dtype=torch.uint8)
    z = gmm2(
        torch.empty((0, intermediate), dtype=torch.float8_e4m3fn),
        torch.empty((0, intermediate // 32), dtype=torch.uint8),
        weight2,
        weight2_scale,
        group_list,
    )
    assert tuple(z.shape) == (0, hidden) and z.dtype == torch.bfloat16

    # Validation happens before any device launch.
    x1 = torch.empty((4, hidden), dtype=torch.float8_e4m3fn)
    xs1 = torch.empty((4, hidden // 32), dtype=torch.uint8)
    bad_lists = [
        torch.tensor([0, 3], dtype=torch.int64),  # last != rows
        torch.tensor([2, 1], dtype=torch.int64),  # not monotonic
        torch.tensor([-1, 4], dtype=torch.int64),  # negative
        torch.tensor([0, 4], dtype=torch.int32),  # wrong dtype
        torch.tensor([0, 2, 4], dtype=torch.int64),  # wrong length
    ]
    for bad in bad_lists:
        with pytest.raises((ValueError, TypeError)):
            gmm_swiglu_quant(x1, xs1, weight, weight_scale, bad)
    with pytest.raises(ValueError):
        gmm_swiglu_quant(torch.empty((4, hidden + 32), dtype=torch.float8_e4m3fn), xs1, weight, weight_scale, group_list)


def test_layout_planner_invariants():
    world, local, batch, topk = 4, 2, 7, 2
    rng = np.random.default_rng(12)
    routes = []
    for _ in range(world):
        rows = []
        for _ in range(batch):
            rows.append(rng.choice(world * local, topk, replace=False))
        routes.append(np.asarray(rows, dtype=np.int64))
    count_matrix = build_count_matrix(routes, world, local)
    assert count_matrix.shape == (world, world, local)
    assert int(count_matrix.sum()) == world * batch * topk
    _, source_layouts, receive = plan_routing(routes, world, local, dest_rank=1)
    for source, layout in enumerate(source_layouts):
        assert layout.total_rows == batch * topk
        np.testing.assert_array_equal(layout.counts, count_matrix[source])
        assert int(layout.counts.sum()) == batch * topk
        np.testing.assert_array_equal(np.sort(layout.scatter_map), np.arange(batch * topk))
        np.testing.assert_array_equal(layout.bucket_routes[layout.scatter_map], np.arange(batch * topk))
        np.testing.assert_array_equal(layout.bucket_bounds[:-1], layout.bucket_offsets.ravel())
        assert layout.bucket_bounds[-1] == batch * topk
    expected_counts = count_matrix[:, 1, :]
    np.testing.assert_array_equal(receive.counts, expected_counts)
    assert receive.total_rows == int(expected_counts.sum())
    np.testing.assert_array_equal(receive.expert_offsets[-1], receive.total_rows)
    np.testing.assert_array_equal(np.diff(receive.expert_offsets), expected_counts.sum(axis=0))
    for le in range(local):
        for source in range(world):
            assert receive.source_offsets[le, source] == receive.expert_offsets[le] + expected_counts[:source, le].sum()
    assert plan_source_layout(np.zeros((0, topk), dtype=np.int64), world, local).total_rows == 0
    bad = np.zeros((world, world + 1, local), dtype=np.int64)
    with pytest.raises(ValueError):
        plan_receive_layout(bad, 0)
    with pytest.raises(ValueError):
        plan_source_layout(np.array([[0, 0]]), world, local)
    with pytest.raises(ValueError):
        plan_source_layout(np.array([[-1, 1]]), world, local)


def test_shared_s0_cpu_shape_and_reference_helpers():
    cfg = TritonPlanConfig(H=64, I=128, S=0, B_cap=4)
    x = torch.empty((2, 64), dtype=torch.float8_e4m3fn)
    x_sf = torch.empty((2, 2), dtype=torch.uint8)
    out_y = torch.ones((2, 64), dtype=torch.bfloat16)
    out = SharedModule(cfg).run(x, x_sf, out_y=out_y)
    assert tuple(out.shape) == (0, 2, 64) and out.dtype == torch.bfloat16
    assert not out_y.abs().any().item()

    rng = np.random.default_rng(5)
    x_bf = bf16(rng.normal(size=(2, 64)).astype(np.float32) * 0.2)
    # Reference helpers preserve per-expert BF16 output and single final rounding.
    w1 = rng.normal(size=(2, 128, 64)).astype(np.float32) * 0.05
    w2 = rng.normal(size=(2, 64, 64)).astype(np.float32) * 0.05
    # Use small integer weights so the reference path does not allocate huge arrays.
    shared = shared_expert_forward(x_bf, w1, w2, None)
    assert shared.shape == (2, 2, 64) and shared.dtype == np.float32
    summed = shared_finalize(shared)
    assert summed.shape == (2, 64)
    np.testing.assert_array_equal(summed, bf16(shared[0] + shared[1]))


def test_metadata_planner_outputs_match_layout_golden():
    world, local, batch, topk = 4, 2, 7, 2
    rng = np.random.default_rng(23)
    routes = [
        np.stack([rng.choice(world * local, topk, replace=False) for _ in range(batch)])
        for _ in range(world)
    ]
    matrix = build_count_matrix(routes, world, local)
    for rank in range(world):
        golden = plan_metadata_outputs(routes, rank, local)
        source = plan_source_layout(routes[rank], world, local)
        receive = plan_receive_layout(matrix, rank)
        np.testing.assert_array_equal(golden["count_matrix"], matrix)
        np.testing.assert_array_equal(golden["recv_counts"], receive.counts)
        np.testing.assert_array_equal(golden["expert_offsets"], receive.expert_offsets)
        np.testing.assert_array_equal(golden["source_offsets"], receive.source_offsets)
        np.testing.assert_array_equal(golden["bucket_offsets"], source.bucket_offsets)
        np.testing.assert_array_equal(golden["send_counts"], source.counts)
        np.testing.assert_array_equal(golden["scatter_map"], source.scatter_map)
        np.testing.assert_array_equal(golden["route_pos"], source.route_pos)
        np.testing.assert_array_equal(golden["bucket_routes"], source.bucket_routes)
        np.testing.assert_array_equal(
            golden["expert_counts"], np.diff(receive.expert_offsets)
        )
        for src in range(world):
            src_layout = plan_source_layout(routes[src], world, local)
            np.testing.assert_array_equal(
                golden["all_bucket_offsets"][src], src_layout.bucket_offsets.ravel()
            )
        for dst in range(world):
            dst_receive = plan_receive_layout(matrix, dst)
            np.testing.assert_array_equal(
                golden["send_dest_offsets"][dst], dst_receive.source_offsets[:, rank]
            )

    # Skewed routing leaves empty destination ranks with zero receive rows.
    skewed = [np.tile(np.array([0, 1], dtype=np.int64), (3, 1)) for _ in range(world)]
    empty_rank = plan_metadata_outputs(skewed, world - 1, local)
    assert int(empty_rank["expert_offsets"][-1]) == 0
    assert empty_rank["scatter_map"].shape == (6,)
    np.testing.assert_array_equal(empty_rank["recv_counts"], 0)
    np.testing.assert_array_equal(empty_rank["source_offsets"], 0)

    # B=0 keeps all tables well-shaped and zero-valued.
    empty_routes = [np.zeros((0, topk), dtype=np.int64) for _ in range(world)]
    zero = plan_metadata_outputs(empty_routes, 0, local)
    assert zero["scatter_map"].size == 0
    np.testing.assert_array_equal(zero["expert_offsets"], 0)
    np.testing.assert_array_equal(zero["all_bucket_offsets"], 0)
