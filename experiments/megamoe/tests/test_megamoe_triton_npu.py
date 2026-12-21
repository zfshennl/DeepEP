# Copyright (c) 2026, DeepEP contributors
"""Single-card Ascend NPU module tests for the shared W8A8 MegaMoE Triton path."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
torch_npu = pytest.importorskip("torch_npu")

if not torch_npu.npu.is_available():
    pytest.skip("requires one visible Ascend NPU", allow_module_level=True)

from deep_ep_experimental.megamoe.golden import compare  # noqa: E402
from deep_ep_experimental.megamoe.reference import (  # noqa: E402
    bf16,
    dequantize_input,
    error_metrics,
    make_weights,
    quantize_input,
    unpack_weight,
)
from deep_ep_experimental.megamoe_triton import (  # noqa: E402
    FinalizeModule,
    Gmm2Module,
    GmmSwigluQuantModule,
    InputQuantModule,
    SharedModule,
    TritonMegaMoEPlan,
    TritonPlanConfig,
    gmm2,
    gmm_swiglu_quant,
    input_quant,
    prepare_weights_triton,
)
from deep_ep_experimental.megamoe_triton.reference import (  # noqa: E402
    shared_expert_forward,
    shared_finalize,
)


@pytest.fixture(scope="module", autouse=True)
def _device():
    torch.npu.set_device(0)


def _to_device(array, dtype=None):
    tensor = torch.from_numpy(np.ascontiguousarray(array))
    if dtype is not None:
        tensor = tensor.to(dtype)
    return tensor.to("npu:0")


def _prepare_shared_device(experts, hidden, intermediate, seed, *, squeeze=False):
    raw1, raw2 = make_weights(experts, hidden, intermediate, seed, native_fp8=True)
    if squeeze:
        assert experts == 1
        l1 = (_to_device(raw1[0][0]).view(torch.float8_e4m3fn), _to_device(raw1[1][0]))
        l2 = (_to_device(raw2[0][0]).view(torch.float8_e4m3fn), _to_device(raw2[1][0]))
    else:
        l1 = (_to_device(raw1[0]).view(torch.float8_e4m3fn), _to_device(raw1[1]))
        l2 = (_to_device(raw2[0]).view(torch.float8_e4m3fn), _to_device(raw2[1]))
    prepared = prepare_weights_triton(shared_l1_weights=l1, shared_l2_weights=l2)
    return raw1, raw2, prepared


def _reference_shared(raw1, raw2, x_deq, clamp):
    experts = raw1[0].shape[0]
    w1 = np.stack([unpack_weight((raw1[0][s], raw1[1][s]), fp8=True) for s in range(experts)])
    w2 = np.stack([unpack_weight((raw2[0][s], raw2[1][s]), fp8=True) for s in range(experts)])
    shared = shared_expert_forward(x_deq, w1, w2, clamp)
    return shared, shared_finalize(shared)


def test_input_quant_bf16_matches_reference_bitwise():
    for batch, hidden in [(0, 64), (1, 32), (3, 96), (17, 1024)]:
        rng = np.random.default_rng(3)
        x_bf = bf16(rng.normal(0, 0.2, (batch, hidden)).astype(np.float32))
        if batch:
            x_bf[0, :32] = 0.0
        x = _to_device(x_bf, torch.bfloat16)
        y, y_sf = input_quant(x)
        torch.npu.synchronize()
        assert tuple(y.shape) == (batch, hidden) and y.dtype == torch.float8_e4m3fn
        assert tuple(y_sf.shape) == (batch, hidden // 32) and y_sf.dtype == torch.uint8
        if batch:
            ref_codes, ref_scale = quantize_input(x_bf)
            np.testing.assert_array_equal(y_sf.cpu().numpy(), ref_scale)
            np.testing.assert_array_equal(y.view(torch.uint8).cpu().numpy(), ref_codes)
            assert y_sf.cpu().numpy()[0, 0] == 0
        else:
            assert y.numel() == 0 and y_sf.numel() == 0

    # Module wrapper exposes the same contract.
    x_bf = bf16(np.random.default_rng(1).normal(size=(5, 128)).astype(np.float32))
    y, y_sf = InputQuantModule().run(_to_device(x_bf, torch.bfloat16))
    torch.npu.synchronize()
    ref_codes, ref_scale = quantize_input(x_bf)
    np.testing.assert_array_equal(y_sf.cpu().numpy(), ref_scale)
    np.testing.assert_array_equal(y.view(torch.uint8).cpu().numpy(), ref_codes)


@pytest.mark.parametrize("clamp", [None, 0.0, 10.0])
def test_gmm_swiglu_quant_and_gmm2_grouped(clamp):
    hidden, intermediate, seed = 512, 128, 11
    counts = [5, 0, 7]  # includes an empty expert group
    experts = len(counts)
    raw1, raw2 = make_weights(experts, hidden, intermediate, seed, native_fp8=True)
    prepared = prepare_weights_triton(
        (torch.from_numpy(raw1[0]), torch.from_numpy(raw1[1])),
        (torch.from_numpy(raw2[0]), torch.from_numpy(raw2[1])),
    )
    w1, w1_scale = prepared.w1_data.to("npu:0"), prepared.w1_scale.to("npu:0")
    w2, w2_scale = prepared.w2_data.to("npu:0"), prepared.w2_scale.to("npu:0")
    rows = sum(counts)
    rng = np.random.default_rng(seed + 1)
    x_bf = bf16(rng.normal(0, 0.2, (rows, hidden)).astype(np.float32))
    x_codes, x_scale = quantize_input(x_bf)
    x = _to_device(x_codes).view(torch.float8_e4m3fn)
    x_sf = _to_device(x_scale)
    group_list = torch.tensor([5, 5, 12], dtype=torch.int64, device="npu:0")
    route = torch.from_numpy(rng.normal(0, 1, (rows,)).astype(np.float32)).to("npu:0")
    route[0] = 0.0

    y, y_scale = gmm_swiglu_quant(
        x, x_sf, w1, w1_scale, group_list, route_w=route, activation_clamp=clamp, early_route_weight=True
    )
    torch.npu.synchronize()
    assert tuple(y.shape) == (rows, intermediate) and y.dtype == torch.float8_e4m3fn
    assert tuple(y_scale.shape) == (rows, intermediate // 32) and y_scale.ndim == 2
    x_deq = dequantize_input(x_codes, x_scale)
    start = 0
    for g, count in enumerate(counts):
        if not count:
            continue
        w1_ref = unpack_weight((raw1[0][g], raw1[1][g]), fp8=True)
        first = bf16(x_deq[start : start + count] @ w1_ref.T)
        gate, up = np.split(first, 2, axis=-1)
        if clamp is not None:
            gate = np.minimum(gate, clamp)
            up = np.clip(up, -clamp, clamp)
        activated = gate / (1 + np.exp(np.clip(-gate, -80, 80))) * up
        activated = activated * route.cpu().numpy()[start : start + count, None]
        activated = bf16(activated)
        ref_codes, ref_scale = quantize_input(activated)
        np.testing.assert_array_equal(y_scale.cpu().numpy()[start : start + count], ref_scale)
        deq_got = dequantize_input(y.view(torch.uint8).cpu().numpy()[start : start + count], y_scale.cpu().numpy()[start : start + count])
        deq_ref = dequantize_input(ref_codes, ref_scale)
        bound = np.abs(deq_ref).max() * 0.03 + 1e-4
        assert np.abs(deq_got - deq_ref).max() <= bound
        start += count

    # Use Gmm2Module with a single-group list for each expert slice.
    z = gmm2(y, y_scale, w2, w2_scale, group_list)
    torch.npu.synchronize()
    assert tuple(z.shape) == (rows, hidden) and z.dtype == torch.bfloat16
    start = 0
    for g, count in enumerate(counts):
        if not count:
            continue
        act_deq = dequantize_input(
            y.view(torch.uint8).cpu().numpy()[start : start + count],
            y_scale.cpu().numpy()[start : start + count],
        )
        w2_ref = unpack_weight((raw2[0][g], raw2[1][g]), fp8=True)
        expected = bf16(act_deq @ w2_ref.T)
        got = z[start : start + count].float().cpu().numpy()
        assert compare(got, expected)["passed"], (g, error_metrics(got, expected))
        assert error_metrics(got, expected)["relative_rmse"] < 0.05
        # Module-level wrapper matches bitwise for an expert slice.
        if count:
            module_z = Gmm2Module().run(
                y[start : start + count].contiguous(),
                y_scale[start : start + count].contiguous(),
                w2[g : g + 1].contiguous(),
                w2_scale[g : g + 1].contiguous(),
                torch.tensor([count], dtype=torch.int64, device="npu:0"),
            )
            torch.npu.synchronize()
            assert torch.equal(module_z.view(torch.int16), z[start : start + count].view(torch.int16))
        start += count

    # M=0 output shape (2D scale, not the old 3D bug).
    empty = torch.empty((0, hidden), dtype=torch.float8_e4m3fn, device="npu:0")
    empty_sf = torch.empty((0, hidden // 32), dtype=torch.uint8, device="npu:0")
    zero_gl = torch.zeros(experts, dtype=torch.int64, device="npu:0")
    y0, ys0 = gmm_swiglu_quant(empty, empty_sf, w1, w1_scale, zero_gl)
    assert tuple(y0.shape) == (0, intermediate) and tuple(ys0.shape) == (0, intermediate // 32) and ys0.ndim == 2
    z0 = gmm2(
        torch.empty((0, intermediate), dtype=torch.float8_e4m3fn, device="npu:0"),
        torch.empty((0, intermediate // 32), dtype=torch.uint8, device="npu:0"),
        w2,
        w2_scale,
        zero_gl,
    )
    assert tuple(z0.shape) == (0, hidden) and z0.dtype == torch.bfloat16

    # GmmSwigluQuantModule constructor aliases used by the plan scaffold.
    module = GmmSwigluQuantModule(None, clamp=clamp, early_weight=True)
    ym, ysm = module.run(
        x,
        x_sf,
        w1,
        w1_scale,
        expert_offsets=group_list,
        route_w=route,
        validate_group_list=False,
    )
    torch.npu.synchronize()
    assert torch.equal(ym.view(torch.uint8), y.view(torch.uint8))
    assert torch.equal(ysm, y_scale)


@pytest.mark.parametrize(
    "batch,hidden,intermediate,experts,clamp,squeeze,bf16_input",
    [
        (17, 1024, 256, 1, None, False, False),
        (1, 1024, 256, 1, 0.0, True, True),
        (96, 1024, 384, 2, 10.0, False, False),
        (5, 256, 128, 2, None, True, False),
        (17, 1024, 256, 1, 10.0, False, True),
    ],
)
def test_shared_w8a8_module_single_fused_kernel(
    batch, hidden, intermediate, experts, clamp, squeeze, bf16_input
):
    seed = 77
    raw1, raw2, prepared = _prepare_shared_device(
        experts, hidden, intermediate, seed, squeeze=(squeeze and experts == 1)
    )
    cfg = TritonPlanConfig(
        P=1,
        L=1,
        H=hidden,
        I=128,
        K=1,
        S=experts,
        B_cap=96,
        shared_intermediate_hidden=intermediate,
        activation_clamp=clamp,
    )
    rng = np.random.default_rng(seed + 1)
    x_bf = bf16(rng.normal(0, 0.2, (batch, hidden)).astype(np.float32))
    x_codes, x_scale = quantize_input(x_bf)
    if bf16_input:
        x = _to_device(x_bf, torch.bfloat16)
        x_sf = None
    else:
        x = _to_device(x_codes).view(torch.float8_e4m3fn)
        x_sf = _to_device(x_scale)

    shared_out = torch.empty((experts, batch, hidden), dtype=torch.bfloat16, device="npu:0")
    out_y = torch.empty((batch, hidden), dtype=torch.bfloat16, device="npu:0")
    module = SharedModule(cfg)
    result = module.run(x, x_sf, prepared.shared_w1, prepared.shared_w2, out=shared_out, out_y=out_y)
    torch.npu.synchronize()
    assert result.data_ptr() == shared_out.data_ptr()
    assert result.dtype == torch.bfloat16 and tuple(result.shape) == (experts, batch, hidden)

    # Bitwise repeatability across repeated calls.
    out_y2 = torch.empty_like(out_y)
    module.run(x, x_sf, prepared.shared_w1, prepared.shared_w2, out_y=out_y2)
    torch.npu.synchronize()
    assert torch.equal(out_y.view(torch.int16), out_y2.view(torch.int16))

    # Reference oracle uses the same quantized input.
    x_deq = dequantize_input(x_codes, x_scale)
    ref_shared, ref_y = _reference_shared(raw1, raw2, x_deq, clamp)
    got_shared = shared_out.float().cpu().numpy()
    got_y = out_y.float().cpu().numpy()
    assert compare(got_shared.transpose(1, 0, 2).reshape(batch, -1), ref_shared.transpose(1, 0, 2).reshape(batch, -1))["passed"]
    assert compare(got_y, ref_y)["passed"]
    assert error_metrics(got_y, ref_y)["relative_rmse"] < 0.03

    # Finalize on the same per-expert BF16 outputs reproduces the fused y bitwise.
    finalized = torch.empty_like(out_y)
    FinalizeModule().run(shared_out=shared_out, out=finalized)
    torch.npu.synchronize()
    assert torch.equal(finalized.view(torch.int16), out_y.view(torch.int16))

    # The plan wrapper launches the same single fused kernel and returns y.
    plan = TritonMegaMoEPlan(cfg, prepared)
    plan_y = plan.forward(x, x_sf)
    torch.npu.synchronize()
    assert torch.equal(plan_y.view(torch.int16), out_y.view(torch.int16))


def test_shared_module_edge_shapes_packed_scales_and_s0():
    # H=64, I_s=64, packed int16 input scales, and zero batch.
    hidden, intermediate = 64, 64
    raw1, raw2 = make_weights(2, hidden, intermediate, 31, native_fp8=True)
    w1 = _to_device(raw1[0].transpose(0, 2, 1)).view(torch.float8_e4m3fn)
    w1_scale = _to_device(raw1[1].reshape(2, 2 * intermediate, hidden // 32))
    w2 = _to_device(raw2[0].transpose(0, 2, 1)).view(torch.float8_e4m3fn)
    w2_scale = _to_device(raw2[1].reshape(2, hidden, intermediate // 32))
    batch = 3
    x_bf = bf16(np.random.default_rng(32).normal(0, 0.2, (batch, hidden)).astype(np.float32))
    x_codes, x_scale = quantize_input(x_bf)
    x = _to_device(x_codes).view(torch.float8_e4m3fn)
    packed_scale = _to_device(np.ascontiguousarray(x_scale).view(np.int16))
    cfg = TritonPlanConfig(H=hidden, I=128, S=2, B_cap=96, shared_intermediate_hidden=intermediate, activation_clamp=10.0)
    out_y = torch.empty((batch, hidden), dtype=torch.bfloat16, device="npu:0")
    shared = SharedModule(cfg).run(x, packed_scale, (w1, w1_scale), (w2, w2_scale), out_y=out_y)
    torch.npu.synchronize()
    x_deq = dequantize_input(x_codes, x_scale)
    ref_shared, ref_y = _reference_shared(raw1, raw2, x_deq, 10.0)
    assert compare(shared.float().cpu().numpy().transpose(1, 2, 0), ref_shared.transpose(1, 2, 0))["passed"]
    assert compare(out_y.float().cpu().numpy(), ref_y)["passed"]

    # B=0 returns correctly shaped empty shared output without launching a kernel.
    empty_x = torch.empty((0, hidden), dtype=torch.float8_e4m3fn, device="npu:0")
    empty_sf = torch.empty((0, hidden // 32), dtype=torch.uint8, device="npu:0")
    empty_out = SharedModule(cfg).run(empty_x, empty_sf, (w1, w1_scale), (w2, w2_scale))
    assert tuple(empty_out.shape) == (2, 0, hidden)

    # S=0 compatibility.
    cfg0 = TritonPlanConfig(H=hidden, I=128, S=0, B_cap=8)
    s0_x = torch.empty((2, hidden), dtype=torch.float8_e4m3fn, device="npu:0")
    s0_sf = torch.empty((2, hidden // 32), dtype=torch.uint8, device="npu:0")
    s0_y = torch.ones((2, hidden), dtype=torch.bfloat16, device="npu:0")
    s0_out = SharedModule(cfg0).run(s0_x, s0_sf, out_y=s0_y)
    torch.npu.synchronize()
    assert tuple(s0_out.shape) == (0, 2, hidden)
    assert not s0_y.abs().any().item()


def test_finalize_type0_type1_negative_weights_and_stats():
    batch, hidden, topk, experts = 17, 1024, 2, 2
    rng = np.random.default_rng(9)
    rows = batch * topk + 3
    returned = _to_device(bf16(rng.normal(0, 0.5, (rows, hidden)).astype(np.float32)), torch.bfloat16)
    shared = _to_device(bf16(rng.normal(0, 0.5, (experts, batch, hidden)).astype(np.float32)), torch.bfloat16)
    scatter = torch.randint(0, rows, (batch, topk), dtype=torch.int64, device="npu:0")
    weights_np = rng.normal(0, 1, (batch, topk)).astype(np.float32)
    weights_np[0, 0] = 0.0
    weights_np[1, 1] = -weights_np[1, 0]
    weights = _to_device(weights_np)
    ret_np = returned.float().cpu().numpy()
    shared_np = shared.float().cpu().numpy()
    scatter_np = scatter.cpu().numpy()
    for topk_type in (0, 1):
        out = torch.empty((batch, hidden), dtype=torch.bfloat16, device="npu:0")
        FinalizeModule(topk_weights_type=topk_type).run(
            returned, scatter, weights, shared, out=out
        )
        torch.npu.synchronize()
        acc = np.zeros((batch, hidden), dtype=np.float32)
        for b in range(batch):
            for k in range(topk):
                value = ret_np[scatter_np[b, k]]
                if topk_type == 0:
                    value = value * weights_np[b, k]
                acc[b] += value
        acc += shared_np.sum(axis=0)
        expected = bf16(acc)
        np.testing.assert_array_equal(out.float().cpu().numpy(), expected)
        assert compare(out.float().cpu().numpy(), expected)["passed"]

    # Shared-only finalize with cumulative stats accumulation.
    stats = torch.full((4,), 7, dtype=torch.int32, device="npu:0")
    counts = torch.tensor([1, 2, 3, 4], dtype=torch.int64, device="npu:0")
    out = torch.empty((batch, hidden), dtype=torch.bfloat16, device="npu:0")
    FinalizeModule().run(shared_out=shared, out=out, cumulative_stats=stats, counts=counts)
    torch.npu.synchronize()
    expected = bf16(shared_np.sum(axis=0))
    np.testing.assert_array_equal(out.float().cpu().numpy(), expected)
    np.testing.assert_array_equal(stats.cpu().numpy(), np.array([8, 9, 10, 11], dtype=np.int32))


def test_finalize_routed_scaling_factor_only_scales_routed():
    batch, hidden, topk, experts = 11, 256, 2, 2
    rng = np.random.default_rng(19)
    rows = batch * topk + 4
    returned = _to_device(
        bf16(rng.normal(0, 0.5, (rows, hidden)).astype(np.float32)), torch.bfloat16
    )
    shared = _to_device(
        bf16(rng.normal(0, 0.5, (experts, batch, hidden)).astype(np.float32)),
        torch.bfloat16,
    )
    scatter = torch.randint(0, rows, (batch, topk), dtype=torch.int64, device="npu:0")
    base_weights_np = rng.normal(0, 1, (batch, topk)).astype(np.float32)
    base_weights_np[0, 0] = 0.0
    ret_np = returned.float().cpu().numpy()
    shared_np = shared.float().cpu().numpy()
    scatter_np = scatter.cpu().numpy()
    factor = 1.5
    for topk_type in (0, 1):
        for folded in (True, False):
            weights_np = (
                base_weights_np * np.float32(factor)
                if folded
                else base_weights_np.copy()
            )
            weights = _to_device(weights_np)
            cfg = TritonPlanConfig(
                H=hidden,
                I=128,
                S=experts,
                routed_scaling_factor=1.0 if folded else factor,
            )
            out = torch.empty((batch, hidden), dtype=torch.bfloat16, device="npu:0")
            FinalizeModule(cfg, topk_weights_type=topk_type).run(
                returned, scatter, weights, shared, out=out
            )
            torch.npu.synchronize()
            routed = np.zeros((batch, hidden), dtype=np.float32)
            for b in range(batch):
                for k in range(topk):
                    value = ret_np[scatter_np[b, k]]
                    if topk_type == 0:
                        value = value * weights_np[b, k]
                    routed[b] += value
            if not folded:
                routed = routed * np.float32(factor)
            expected = bf16(routed + shared_np.sum(axis=0))
            np.testing.assert_array_equal(out.float().cpu().numpy(), expected)

    # Forward-time override is host-only and uses the same routed-only rule.
    out = torch.empty((batch, hidden), dtype=torch.bfloat16, device="npu:0")
    FinalizeModule(routed_scaling_factor=1.0).run(
        returned,
        scatter,
        _to_device(base_weights_np),
        shared,
        out=out,
        routed_scaling_factor=factor,
    )
    torch.npu.synchronize()
    routed = np.zeros((batch, hidden), dtype=np.float32)
    for b in range(batch):
        for k in range(topk):
            routed[b] += ret_np[scatter_np[b, k]] * base_weights_np[b, k]
    np.testing.assert_array_equal(
        out.float().cpu().numpy(),
        bf16(routed * np.float32(factor) + shared_np.sum(axis=0)),
    )


def test_fp4_expanded_fp8_weights_run_existing_w8a8_kernel():
    hidden, intermediate, batch, seed = 256, 128, 3, 501
    raw1, raw2 = make_weights(1, hidden, intermediate, seed, native_fp8=False)
    prepared = prepare_weights_triton(
        shared_l1_weights=(torch.from_numpy(raw1[0][0].copy()), torch.from_numpy(raw1[1][0].copy())),
        shared_l2_weights=(torch.from_numpy(raw2[0][0].copy()), torch.from_numpy(raw2[1][0].copy())),
        format="fp4_expanded_fp8",
    )
    assert prepared.format == "fp4_expanded_fp8"
    cfg = TritonPlanConfig(
        H=hidden, I=128, S=1, B_cap=8, shared_intermediate_hidden=intermediate,
        activation_clamp=10.0,
    )
    rng = np.random.default_rng(seed + 1)
    x_bf = bf16(rng.normal(0, 0.2, (batch, hidden)).astype(np.float32))
    x_codes, x_scale = quantize_input(x_bf)
    x = _to_device(x_codes).view(torch.float8_e4m3fn)
    x_sf = _to_device(x_scale)
    out_y = torch.empty((batch, hidden), dtype=torch.bfloat16, device="npu:0")
    SharedModule(cfg).run(
        x,
        x_sf,
        (
            prepared.shared_w1_data.to("npu:0"),
            prepared.shared_w1_scale.to("npu:0"),
        ),
        (
            prepared.shared_w2_data.to("npu:0"),
            prepared.shared_w2_scale.to("npu:0"),
        ),
        out_y=out_y,
    )
    torch.npu.synchronize()
    x_deq = dequantize_input(x_codes, x_scale)
    w1 = unpack_weight((raw1[0][0], raw1[1][0]), fp8=False)
    w2 = unpack_weight((raw2[0][0], raw2[1][0]), fp8=False)
    ref = shared_finalize(shared_expert_forward(x_deq, w1[None], w2[None], 10.0))
    got = out_y.float().cpu().numpy()
    assert compare(got, ref)["passed"]
    assert error_metrics(got, ref)["relative_rmse"] < 0.03
