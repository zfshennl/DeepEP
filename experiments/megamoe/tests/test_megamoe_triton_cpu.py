# Copyright (c) 2026, DeepEP contributors
"""CPU-only contract tests for the shared W8A8 MegaMoE Triton package."""

import numpy as np
import pytest
import torch

from deep_ep_experimental.megamoe.reference import (
    bf16,
    expand_fp4_to_fp8,
    make_weights,
    unpack_weight,
)
from deep_ep_experimental.megamoe_triton import (
    FinalizeModule,
    FusedWorkerConfig,
    PreparedWeights,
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
    scaled = TritonPlanConfig(H=1024, routed_scaling_factor=1.5)
    assert scaled.routed_scaling_factor == 1.5
    assert TritonPlanConfig(H=1024).routed_scaling_factor == 1.0
    assert TritonPlanConfig(H=1024).low_latency is True
    assert TritonPlanConfig(H=1024, low_latency=False).low_latency is False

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
        dict(H=1024, routed_scaling_factor=-0.1),
        dict(H=1024, routed_scaling_factor=float("nan")),
        dict(H=1024, routed_scaling_factor=float("inf")),
        dict(H=1024, routed_scaling_factor=True),
        dict(H=1024, low_latency=1),
    ]
    for kwargs in invalid:
        with pytest.raises((ValueError, TypeError)):
            TritonPlanConfig(**kwargs)


def test_fused_worker_config_layouts():
    default = FusedWorkerConfig().resolve(P=4, grid=32)
    assert default.scatter_workers == 64
    assert default.pack_workers == 60  # 32 AIV0 + 28 AIV1 (pid < P excluded)
    assert default.route_table_workers == 8
    assert default.self_copy_workers == 28
    assert default.finalize_skip_remote_owners is True
    assert (
        default.scatter_aiv0_block_start,
        default.scatter_aiv1_block_start,
        default.pack_aiv0_block_start,
        default.pack_aiv1_block_start,
    ) == (0, 0, 0, 4)

    report_s1 = FusedWorkerConfig.report_aligned(P=4, grid=32, S=1).resolve(P=4, grid=32)
    assert report_s1.scatter_include_aiv0 and not report_s1.scatter_include_aiv1
    assert report_s1.scatter_workers == 32
    assert not report_s1.pack_include_aiv0 and report_s1.pack_include_aiv1
    assert report_s1.pack_workers == 28
    assert report_s1.route_table_workers == 8
    assert report_s1.self_copy_workers == 3
    assert report_s1.finalize_skip_remote_owners is False
    assert FusedWorkerConfig.report_aligned(P=4, grid=32, S=0).resolve(
        P=4, grid=32
    ).finalize_skip_remote_owners is True

    custom = FusedWorkerConfig(
        scatter_include_aiv1=False,
        scatter_aiv0_block_start=4,
        pack_include_aiv0=False,
        pack_aiv1_block_start=0,
        route_table_workers=4,
        self_copy_workers=0,
        finalize_skip_remote_owners=False,
    ).resolve(P=4, grid=32)
    assert custom.scatter_workers == 28
    assert custom.pack_workers == 32
    assert custom.route_table_workers == 4
    assert custom.self_copy_workers == 0
    assert custom.finalize_skip_remote_owners is False

    for kwargs in (
        dict(scatter_include_aiv0=False, scatter_include_aiv1=False),
        dict(scatter_include_aiv1=False, scatter_include_aiv0_block_start=32),
        dict(pack_include_aiv0=False, pack_include_aiv1=False),
        dict(route_table_workers=0),
        dict(route_table_workers=9),
        dict(self_copy_workers=-1),
        dict(self_copy_workers=29),
        dict(finalize_skip_remote_owners=1),
    ):
        with pytest.raises((ValueError, TypeError)):
            FusedWorkerConfig(**kwargs).resolve(P=4, grid=32)


def test_dsv41_config_and_target_plans():
    import json
    from pathlib import Path

    config_path = (
        Path(__file__).resolve().parents[1]
        / "python/deep_ep_experimental/megamoe/configs/deepseek_v4_1.json"
    )
    config = json.loads(config_path.read_text(encoding="utf-8"))
    model = config["model"]
    assert model == {
        "hidden": 5120,
        "intermediate_hidden": 2304,
        "num_experts": 384,
        "num_topk": 6,
        "num_shared_experts": 1,
    }
    assert config["activation_clamp"] == 10
    assert model.get("topk_weights_type", 0) == 0

    base = dict(
        H=model["hidden"],
        I=model["intermediate_hidden"],
        K=model["num_topk"],
        E=model["num_experts"],
        S=model["num_shared_experts"],
        shared_intermediate_hidden=model["intermediate_hidden"],
        activation_clamp=config["activation_clamp"],
    )
    ep32 = TritonPlanConfig(
        P=32, L=12, B_cap=4096, routed_scaling_factor=1.5, **base
    )
    assert ep32.activation_clamp == 10
    assert ep32.topk_weights_type == 0
    assert ep32.routed_scaling_factor == 1.5
    assert ep32.validate_capacity()["fits"]
    ep16 = TritonPlanConfig(P=16, L=24, B_cap=4096, **base)
    assert ep16.validate_capacity()["fits"]

    # Optional DSpark draft MoE geometry (E=128, K=3) reuses the same operator.
    dspark = TritonPlanConfig(
        P=16, L=8, E=128, K=3, B_cap=4096, **{
            k: v for k, v in base.items() if k not in ("K", "E")
        },
    )
    assert dspark.num_experts == 128 and dspark.K == 3
    assert dspark.validate_capacity()["fits"]


def test_finalize_routed_scaling_factor_contract():
    cfg = TritonPlanConfig(
        H=64, I=128, S=1, activation_clamp=10.0, routed_scaling_factor=1.5
    )
    module = FinalizeModule(cfg)
    assert module.topk_weights_type == 0
    assert module.routed_scaling_factor == 1.5
    assert FinalizeModule(cfg, routed_scaling_factor=1.0).routed_scaling_factor == 1.0
    for bad in (-1.0, float("nan"), float("inf"), True, "bad"):
        with pytest.raises((ValueError, TypeError)):
            FinalizeModule(routed_scaling_factor=bad)
    with pytest.raises((ValueError, TypeError)):
        module.run(routed_scaling_factor=-1.0)


def test_capacity_reports_and_target_shape_limits():
    gib = 2**30
    ep32 = TritonPlanConfig(
        P=32, L=13, H=5120, I=2304, K=6, E=416, S=1, B_cap=96,
        activation_clamp=10.0,
    )
    report = ep32.validate_capacity()
    assert report["max_recv_rows"] == 32 * 96 * min(6, 13)
    assert report["recv_x_bytes"] == 18432 * 5120
    assert report["symmetric_required_bytes"] / gib < 0.11
    assert report["symmetric_heap_bytes"] <= 40 * gib
    assert report["local_ok"] and report["symmetric_ok"] and report["fits"]
    # S=1 shared workspace uses the independent I_s padding-safe storage only.
    assert report["shared_out_bytes"] == 1 * 96 * 5120 * 2

    v4_p16 = TritonPlanConfig(P=16, L=24, H=7168, I=3072, K=6, E=384, S=0, B_cap=4096)
    r16 = v4_p16.validate_capacity()
    assert abs(r16["symmetric_required_bytes"] / gib - 3.04) < 0.01
    assert r16["shared_out_bytes"] == 0 and r16["shared_gate_up_bytes"] == 0

    v4_p32 = TritonPlanConfig(P=32, L=12, H=7168, I=3072, K=6, E=384, S=0, B_cap=4096)
    r32 = v4_p32.validate_capacity()
    assert abs(r32["symmetric_required_bytes"] / gib - 5.75) < 0.01
    assert r32["local_total_bytes"] < 40 * gib
    v4_p32_s1 = TritonPlanConfig(
        P=32, L=12, H=7168, I=3072, K=6, E=384, S=1, B_cap=4096
    )
    r32s1 = v4_p32_s1.validate_capacity()
    assert r32s1["fits"] and r32s1["shared_weight_bytes"] > 0
    assert r32s1["local_total_bytes"] > r32["local_total_bytes"]

    # P32 B16384 v4_pro overflows local budget (42 GiB routed output alone);
    # DSV4.1 reuses gate_up and gmm2_out rows so B=8192/12288/16384 all fit.
    big_v4 = TritonPlanConfig(P=32, L=12, H=7168, I=3072, K=6, E=384, S=0, B_cap=16384)
    big_report = big_v4.capacity_report()
    assert big_report["symmetric_ok"] and not big_report["local_ok"]
    assert big_report["gmm2_out_bytes"] > 40 * gib
    with pytest.raises(ValueError, match="local workspace"):
        big_v4.validate_capacity()
    for batch_cap in (8192, 12288, 16384):
        big_v41 = TritonPlanConfig(
            P=32, L=12, H=5120, I=2304, K=6, E=384, S=1, B_cap=batch_cap
        )
        big41 = big_v41.validate_capacity()
        assert big41["symmetric_ok"] and big41["local_ok"] and big41["fits"]
        assert big41["routed_out_bytes"] == max(
            big41["gate_up_bytes"], big41["gmm2_out_bytes"]
        )
        assert big41["local_total_bytes"] < 40 * gib

    # Oversized symmetric heap is rejected independently of local workspace.
    huge = TritonPlanConfig(P=128, L=12, H=7168, I=3072, K=6, E=1536, S=0, B_cap=8192)
    huge_report = huge.capacity_report()
    assert not huge_report["symmetric_ok"]
    with pytest.raises(ValueError, match="symmetric heap"):
        huge.validate_capacity()

    # Alternative budgets are honoured for diagnostics.
    big_v41 = TritonPlanConfig(P=32, L=12, H=5120, I=2304, K=6, E=384, S=1, B_cap=16384)
    relaxed = big_v41.capacity_report(local_budget_bytes=128 * gib)
    assert relaxed["local_ok"] and relaxed["fits"]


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


def test_prepare_fp4_expanded_fp8_provider_matches_reference_bytes():
    hidden, intermediate, routed, shared = 128, 128, 2, 2
    raw_r1, raw_r2 = make_weights(routed, hidden, intermediate, 5, native_fp8=False)
    raw_s1, raw_s2 = make_weights(shared, hidden, intermediate, 6, native_fp8=False)
    prepared = prepare_weights_triton(
        (torch.from_numpy(raw_r1[0]), torch.from_numpy(raw_r1[1])),
        (torch.from_numpy(raw_r2[0]), torch.from_numpy(raw_r2[1])),
        (torch.from_numpy(raw_s1[0]), torch.from_numpy(raw_s1[1])),
        (torch.from_numpy(raw_s2[0]), torch.from_numpy(raw_s2[1])),
        format="fp4_expanded_fp8",
    )
    assert prepared.format == "fp4_expanded_fp8"
    assert prepared.has_routed and prepared.has_shared
    pairs = [
        (raw_r1, prepared.w1_data, prepared.w1_scale, routed, hidden, 2 * intermediate),
        (raw_r2, prepared.w2_data, prepared.w2_scale, routed, intermediate, hidden),
        (raw_s1, prepared.shared_w1_data, prepared.shared_w1_scale, shared, hidden, 2 * intermediate),
        (raw_s2, prepared.shared_w2_data, prepared.shared_w2_scale, shared, hidden, intermediate),
    ]
    for raw, data, scale, experts, k_dim, n_dim in pairs:
        expanded_data, expanded_scale = expand_fp4_to_fp8(raw)
        assert tuple(data.shape) == (experts, k_dim, n_dim)
        assert tuple(scale.shape) == (experts, n_dim, k_dim // 32)
        np.testing.assert_array_equal(
            data.view(torch.uint8).numpy(),
            np.ascontiguousarray(expanded_data.transpose(0, 2, 1)),
        )
        np.testing.assert_array_equal(
            scale.numpy(), expanded_scale.reshape(experts, n_dim, k_dim // 32)
        )
        got_deq = unpack_weight(
            (
                data.view(torch.uint8).numpy().transpose(0, 2, 1),
                scale.numpy().reshape(experts, n_dim, k_dim // 64, 2),
            ),
            fp8=True,
        )
        ref_deq = unpack_weight(raw, fp8=False)
        np.testing.assert_array_equal(got_deq, ref_deq)

    # 2D packed shared single-expert form is normalized to S=1.
    two_d = prepare_weights_triton(
        shared_l1_weights=(torch.from_numpy(raw_s1[0][0].copy()), torch.from_numpy(raw_s1[1][0].copy())),
        shared_l2_weights=(torch.from_numpy(raw_s2[0][0].copy()), torch.from_numpy(raw_s2[1][0].copy())),
        format="fp4_expanded_fp8",
    )
    assert tuple(two_d.shared_w1_data.shape) == (1, hidden, 2 * intermediate)
    np.testing.assert_array_equal(
        two_d.shared_w1_data.view(torch.uint8).numpy()[0],
        np.ascontiguousarray(expand_fp4_to_fp8((raw_s1[0][0], raw_s1[1][0]))[0].transpose(1, 0)),
    )
    with pytest.raises(TypeError):
        prepare_weights_triton(
            shared_l1_weights=(
                torch.zeros((2 * intermediate, hidden), dtype=torch.float8_e4m3fn),
                torch.zeros((2 * intermediate, hidden // 32), dtype=torch.uint8),
            ),
            shared_l2_weights=(
                torch.zeros((hidden, intermediate), dtype=torch.float8_e4m3fn),
                torch.zeros((hidden, intermediate // 32), dtype=torch.uint8),
            ),
            format="fp4_expanded_fp8",
        )


def test_prepare_mixed_routed_fp4_shared_fp8():
    hidden, intermediate, routed, shared = 256, 128, 2, 1
    raw_r1, raw_r2 = make_weights(routed, hidden, intermediate, 91, native_fp8=False)
    raw_s1, raw_s2 = make_weights(shared, hidden, intermediate, 92, native_fp8=True)
    kwargs = dict(
        l1_weights=(torch.from_numpy(raw_r1[0].copy()), torch.from_numpy(raw_r1[1].copy())),
        l2_weights=(torch.from_numpy(raw_r2[0].copy()), torch.from_numpy(raw_r2[1].copy())),
        shared_l1_weights=(torch.from_numpy(raw_s1[0].copy()), torch.from_numpy(raw_s1[1].copy())),
        shared_l2_weights=(torch.from_numpy(raw_s2[0].copy()), torch.from_numpy(raw_s2[1].copy())),
    )
    prepared = prepare_weights_triton(
        **kwargs,
        routed_format="fp4_expanded_fp8",
        shared_format="fp8",
    )
    assert prepared.format == "mixed"
    assert prepared.routed_format == "fp4_expanded_fp8"
    assert prepared.shared_format == "fp8"
    assert prepared.is_mixed and prepared.has_routed and prepared.has_shared
    assert prepared.validate() is prepared
    assert prepared.w1_data.dtype == torch.float8_e4m3fn
    assert prepared.shared_w1_data.dtype == torch.float8_e4m3fn

    exp_r1, _ = expand_fp4_to_fp8(raw_r1)
    exp_r2, _ = expand_fp4_to_fp8(raw_r2)
    np.testing.assert_array_equal(
        prepared.w1_data.view(torch.uint8).numpy(),
        np.ascontiguousarray(exp_r1.transpose(0, 2, 1)),
    )
    np.testing.assert_array_equal(
        prepared.w2_data.view(torch.uint8).numpy(),
        np.ascontiguousarray(exp_r2.transpose(0, 2, 1)),
    )
    np.testing.assert_array_equal(
        prepared.shared_w1_data.view(torch.uint8).numpy(),
        np.ascontiguousarray(raw_s1[0].transpose(0, 2, 1)),
    )
    np.testing.assert_array_equal(
        prepared.shared_w2_data.view(torch.uint8).numpy(),
        np.ascontiguousarray(raw_s2[0].transpose(0, 2, 1)),
    )

    # A single base format plus a shared override is equivalent.
    prepared2 = prepare_weights_triton(
        **kwargs, format="fp4_expanded_fp8", shared_format="fp8"
    )
    assert prepared2.routed_format == "fp4_expanded_fp8"
    assert prepared2.shared_format == "fp8"
    assert prepared2.format == "mixed"

    # Helpers that reconstruct with only the aggregate format remain valid.
    fields = {
        name: getattr(prepared, name)
        for name in (
            "w1_data", "w1_scale", "w2_data", "w2_scale",
            "shared_w1_data", "shared_w1_scale", "shared_w2_data", "shared_w2_scale",
        )
    }
    PreparedWeights(format=prepared.format, **fields).validate()
    with pytest.raises(ValueError):
        prepare_weights_triton(**kwargs, routed_format="bad", shared_format="fp8")


def test_prepare_dsv41_mixed_target_scale_layout():
    hidden, intermediate = 5120, 2304
    routed1 = (
        torch.zeros((1, 2 * intermediate, hidden // 2), dtype=torch.uint8),
        torch.zeros((1, 2 * intermediate, hidden // 32), dtype=torch.uint8),
    )
    routed2 = (
        torch.zeros((1, hidden, intermediate // 2), dtype=torch.uint8),
        torch.zeros((1, hidden, intermediate // 32), dtype=torch.uint8),
    )
    shared1 = (
        torch.zeros((2 * intermediate, hidden), dtype=torch.uint8),
        torch.zeros((2 * intermediate, hidden // 32), dtype=torch.uint8),
    )
    shared2 = (
        torch.zeros((hidden, intermediate), dtype=torch.uint8),
        torch.zeros((hidden, intermediate // 32), dtype=torch.uint8),
    )
    prepared = prepare_weights_triton(
        routed1,
        routed2,
        shared1,
        shared2,
        routed_format="fp4_expanded_fp8",
        shared_format="fp8",
    )
    assert tuple(prepared.w1_data.shape) == (1, hidden, 2 * intermediate)
    assert tuple(prepared.w2_data.shape) == (1, intermediate, hidden)
    assert tuple(prepared.shared_w1_data.shape) == (1, hidden, 2 * intermediate)
    assert tuple(prepared.shared_w2_data.shape) == (1, intermediate, hidden)
    assert tuple(prepared.w1_scale.shape) == (1, 2 * intermediate, hidden // 32)
    assert tuple(prepared.w2_scale.shape) == (1, hidden, intermediate // 32)
    assert tuple(prepared.shared_w1_scale.shape) == (1, 2 * intermediate, hidden // 32)
    assert tuple(prepared.shared_w2_scale.shape) == (1, hidden, intermediate // 32)
    assert hidden // 32 == 160 and intermediate // 32 == 72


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


def test_timing_slot_schema_and_decoder():
    from deep_ep_experimental.megamoe_triton.timing import (
        TRITON_TIMING_ROW_STRIDE,
        TRITON_TIMING_SLOT_NAMES,
        TRITON_TIMING_SLOTS,
        decode_timing,
        summarize_timing,
    )

    assert TRITON_TIMING_SLOTS == len(TRITON_TIMING_SLOT_NAMES) == 40
    assert TRITON_TIMING_ROW_STRIDE >= TRITON_TIMING_SLOTS
    assert TRITON_TIMING_ROW_STRIDE % 16 == 0
    slot = {name: index for index, name in enumerate(TRITON_TIMING_SLOT_NAMES)}
    raw = np.zeros((3 * 2, TRITON_TIMING_ROW_STRIDE), dtype=np.int64)
    # Engine 0 (AIC, block 0): entry=1000, wait_dispatch 1100..1120,
    # routed_gmm1 1050..1200, exit=2000.
    raw[0, slot["entry"]] = 1000
    raw[0, slot["routed_gmm1_start"]] = 1050
    raw[0, slot["wait_dispatch_start"]] = 1100
    raw[0, slot["wait_dispatch_done"]] = 1120
    raw[0, slot["routed_gmm1_done"]] = 1200
    raw[0, slot["exit"]] = 2000
    # Engine 1 (AIV0, block 0): dispatch 1010..1090, exit=1800.
    raw[1, slot["entry"]] = 1000
    raw[1, slot["dispatch_start"]] = 1010
    raw[1, slot["dispatch_done"]] = 1050
    raw[1, slot["exit"]] = 1800
    decoded = decode_timing(raw, rank=3, grid=2)
    assert decoded["rank"] == 3 and decoded["grid"] == 2
    assert decoded["engine_count"] == 6
    assert decoded["origin_tick"] == 1000 and decoded["last_tick"] == 2000
    assert abs(decoded["envelope_us"] - 1.0) < 1e-12
    aic = decoded["engines"][0]
    assert aic["core_type"] == "AIC" and aic["block"] == 0
    assert aic["intervals"]["wait_dispatch"]["duration_ticks"] == 20
    assert aic["intervals"]["routed_gmm1"]["duration_ticks"] == 150
    assert aic["span_ticks"] == 1000
    summary = summarize_timing(decoded)
    assert summary["rank"] == 3
    assert summary["engine_spans_us"]["AIC"]["count"] == 1
    assert summary["intervals_us"]["AIC"]["wait_dispatch"]["max_us"] == 0.02
    bad = raw.copy()
    bad[1, slot["dispatch_done"]] = 1001
    with pytest.raises(ValueError, match="precedes start"):
        decode_timing(bad, rank=0, grid=2)


def test_prepare_fp4_packed_native_weight4bitnz_and_scale_bias():
    hidden, intermediate, routed, shared = 256, 128, 2, 1
    raw_r1, raw_r2 = make_weights(routed, hidden, intermediate, 71, native_fp8=False)
    raw_s1, raw_s2 = make_weights(shared, hidden, intermediate, 72, native_fp8=True)
    prepared = prepare_weights_triton(
        l1_weights=(torch.from_numpy(raw_r1[0].copy()), torch.from_numpy(raw_r1[1].copy())),
        l2_weights=(torch.from_numpy(raw_r2[0].copy()), torch.from_numpy(raw_r2[1].copy())),
        shared_l1_weights=(torch.from_numpy(raw_s1[0].copy()), torch.from_numpy(raw_s1[1].copy())),
        shared_l2_weights=(torch.from_numpy(raw_s2[0].copy()), torch.from_numpy(raw_s2[1].copy())),
        routed_format="fp4_packed",
        shared_format="fp8",
    )
    assert prepared.format == "mixed"
    assert prepared.routed_format == "fp4_packed"
    assert prepared.shared_format == "fp8"
    assert prepared.hidden == hidden
    assert prepared.intermediate == intermediate
    assert prepared.validate() is prepared
    assert prepared.w1_data.dtype == torch.uint8
    assert tuple(prepared.w1_data.shape) == (
        routed, hidden // 32, (2 * intermediate) // 16, 16, 16
    )
    assert tuple(prepared.w2_data.shape) == (
        routed, intermediate // 32, hidden // 16, 16, 16
    )
    assert tuple(prepared.w1_scale.shape) == (routed, 2 * intermediate, hidden // 32)
    assert tuple(prepared.w2_scale.shape) == (routed, hidden, intermediate // 32)
    assert prepared.w1_data.is_contiguous() and prepared.w2_data.is_contiguous()
    assert prepared.w1_scale.dtype == torch.uint8 and prepared.w2_scale.dtype == torch.uint8

    # Routed GMM1 uses AscendC _interleave_gate_up_128 N order before packing.
    r1_interleaved = (
        torch.from_numpy(raw_r1[0])
        .reshape(routed, 2, (2 * intermediate) // 256, 128, hidden // 2)
        .transpose(1, 2)
        .contiguous()
        .reshape(routed, 2 * intermediate, hidden // 2)
    )
    expected1 = (
        r1_interleaved
        .reshape(routed, 2 * intermediate // 16, 16, hidden // 32, 16)
        .permute(0, 3, 1, 2, 4)
        .contiguous()
    )
    expected2 = (
        torch.from_numpy(raw_r2[0])
        .reshape(routed, hidden // 16, 16, intermediate // 32, 16)
        .permute(0, 3, 1, 2, 4)
        .contiguous()
    )
    np.testing.assert_array_equal(prepared.w1_data.numpy(), expected1.numpy())
    np.testing.assert_array_equal(prepared.w2_data.numpy(), expected2.numpy())
    r1_scale_interleaved = (
        torch.from_numpy(raw_r1[1])
        .reshape(routed, 2, (2 * intermediate) // 256, 128, hidden // 32)
        .transpose(1, 2)
        .contiguous()
        .reshape(routed, 2 * intermediate, hidden // 32)
    )
    np.testing.assert_array_equal(
        prepared.w1_scale.numpy(),
        np.minimum(r1_scale_interleaved.numpy().astype(np.int16) + 6, 254).astype(np.uint8),
    )
    np.testing.assert_array_equal(
        prepared.w2_scale.numpy(),
        np.minimum(raw_r2[1].reshape(routed, hidden, intermediate // 32).astype(np.int16) + 6, 254).astype(np.uint8),
    )
    # Shared FP8 bytes remain untouched.
    np.testing.assert_array_equal(
        prepared.shared_w1_data.view(torch.uint8).numpy(),
        np.ascontiguousarray(raw_s1[0].transpose(0, 2, 1)),
    )
    np.testing.assert_array_equal(
        prepared.shared_w1_scale.numpy(),
        np.ascontiguousarray(raw_s1[1]).reshape(shared, 2 * intermediate, hidden // 32),
    )

    # The packed layout can be inverted back to the exact raw packed bytes.
    back1 = (
        prepared.w1_data.permute(0, 2, 3, 1, 4)
        .contiguous()
        .reshape(routed, intermediate * 2, hidden // 2)
    )
    back2 = (
        prepared.w2_data.permute(0, 2, 3, 1, 4)
        .contiguous()
        .reshape(routed, hidden, intermediate // 2)
    )
    np.testing.assert_array_equal(back1.numpy(), r1_interleaved.numpy())
    np.testing.assert_array_equal(back2.numpy(), raw_r2[0])

    # 2D shared native packing normalizes to S=1 as well.
    two_d = prepare_weights_triton(
        shared_l1_weights=(
            torch.from_numpy(raw_r1[0][0].copy()),
            torch.from_numpy(raw_r1[1][0].copy()),
        ),
        shared_l2_weights=(
            torch.from_numpy(raw_r2[0][0].copy()),
            torch.from_numpy(raw_r2[1][0].copy()),
        ),
        format="fp4_packed",
    )
    assert tuple(two_d.shared_w1_data.shape) == (
        1, hidden // 32, (2 * intermediate) // 16, 16, 16
    )
    assert two_d.shared_intermediate == intermediate
    np.testing.assert_array_equal(
        two_d.shared_w1_data[0].numpy(), expected1[0].numpy()
    )


def test_prepare_fp4_packed_scale_bias_saturates_and_preserves_nan():
    hidden, intermediate = 128, 128
    # Hidden=128, K/32=4 scale bytes; fill with boundary values.
    raw_w1 = torch.zeros((1, 2 * intermediate, hidden // 2), dtype=torch.uint8)
    raw_w2 = torch.zeros((1, hidden, intermediate // 2), dtype=torch.uint8)
    scale1 = torch.full((1, 2 * intermediate, hidden // 32), 250, dtype=torch.uint8)
    scale2 = torch.full((1, hidden, intermediate // 32), 255, dtype=torch.uint8)
    scale1[0, 0, 0] = 255
    scale1[0, 0, 1] = 249
    prepared = prepare_weights_triton(
        l1_weights=(raw_w1, scale1),
        l2_weights=(raw_w2, scale2),
        format="fp4_packed",
    )
    scale1_interleaved = (
        scale1.reshape(1, 2, (2 * intermediate) // 256, 128, hidden // 32)
        .transpose(1, 2)
        .contiguous()
        .reshape(1, 2 * intermediate, hidden // 32)
    )
    expected1 = torch.full_like(scale1_interleaved, 254)
    # scale1[0,0,0] (gate row0,k0) maps to interleaved row0,k0; [0,0,1] maps row0,k1
    expected1[0, 0, 0] = 255
    expected1[0, 0, 1] = 254
    assert torch.equal(prepared.w1_scale, expected1)
    assert torch.equal(prepared.w2_scale, torch.full_like(scale2, 255))

    with pytest.raises(TypeError):
        prepare_weights_triton(
            l1_weights=(
                torch.zeros((1, 2 * intermediate, hidden), dtype=torch.float8_e4m3fn),
                scale1,
            ),
            l2_weights=(raw_w2, scale2),
            format="fp4_packed",
        )
    with pytest.raises(ValueError):
        prepare_weights_triton(
            l1_weights=(
                torch.zeros((1, 2 * intermediate, (hidden - 16) // 2), dtype=torch.uint8),
                scale1[:, :, : (hidden - 16) // 32],
            ),
            l2_weights=(raw_w2, scale2),
            format="fp4_packed",
        )
