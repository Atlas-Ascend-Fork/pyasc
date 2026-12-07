# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import pytest
import torch
import torch.nn.functional as F

from asc.runtime import config
from qwen4_35b_a3b.model.experts import routed_forward
from qwen4_35b_a3b.kernels.layers.group_norm import group_norm
from qwen4_35b_a3b.kernels.moe.swiglu import swiglu


@pytest.fixture(scope="module", autouse=True)
def setup_npu():
    torch.npu.set_device(0)
    config.set_platform(config.Backend.NPU, device_id=0)


@pytest.mark.parametrize("rows", [0, 1, 37, 128])
@pytest.mark.parametrize("packed", [True, False])
def test_swiglu(rows, packed):
    rng = torch.Generator().manual_seed(9)
    x = torch.randn(rows, 1024, generator=rng).bfloat16()
    g, u = x.chunk(2, -1)
    expected = F.silu(g) * u
    if packed:
        gate, up = x.npu().chunk(2, -1)
    else:
        gate, up = g.contiguous().npu(), u.contiguous().npu()
    torch.testing.assert_close(swiglu(gate, up).cpu(), expected, atol=0.008, rtol=0.008)


@pytest.mark.parametrize("tokens", [1, 16, 19, 64, 512, 1024, 4096])
def test_residual_stream_norm(tokens):
    rng = torch.Generator().manual_seed(47)
    x = torch.randn(tokens, 8192, generator=rng).bfloat16()
    x[:, :2048] = 0
    weights = 1.0 + torch.randn(8192, generator=rng).bfloat16().float()
    groups = x.float().view(tokens, 4, 2048)
    normalized = groups * torch.rsqrt(groups.square().mean(-1, keepdim=True) + 1e-6)
    expected = (normalized.reshape_as(x) * weights).bfloat16()
    device_x, device_weights = x.npu(), weights.npu()
    device_groups = device_x.float().view(tokens, 4, 2048)
    device_normalized = device_groups * torch.rsqrt(device_groups.pow(2).mean(-1, keepdim=True) + 1e-6)
    device_expected = (device_normalized.reshape_as(device_x) * device_weights).bfloat16()
    actual = group_norm(device_x, device_weights, 1e-6)
    torch.testing.assert_close(actual, device_expected, rtol=0, atol=0)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0.008, atol=0.008)


@pytest.mark.parametrize("tokens", [1, 17])
def test_routed_experts(tokens):
    from types import SimpleNamespace

    rng = torch.Generator().manual_seed(23)
    hidden, experts, topk = 128, 16, 8

    def weights(*shape):
        return (torch.randn(*shape, generator=rng) * 0.05).bfloat16()

    x = weights(tokens, hidden)
    gate_up, down = weights(experts, 1024, hidden), weights(experts, hidden, 512)
    # Include shared destinations, uneven groups, and experts with zero assignments.
    scores, ids = torch.randn(tokens, experts - 3, generator=rng).topk(topk)
    scores = scores.softmax(-1).bfloat16()
    expected = torch.zeros_like(x)
    for token in range(tokens):
        for slot in ids[token].argsort():
            expert = ids[token, slot]
            g, u = F.linear(x[token], gate_up[expert]).chunk(2)
            result = F.linear(F.silu(g) * u, down[expert])
            expected[token] += scores[token, slot] * result
    module = SimpleNamespace(num_experts=experts, gate_up_proj=gate_up.npu(), down_proj=down.npu())
    actual = routed_forward(module, x.npu(), ids.npu(), scores.npu())
    torch.testing.assert_close(actual.cpu(), expected, atol=2e-5, rtol=0.02)


@pytest.mark.parametrize("tokens", [1, 17])
def test_shared_projection(tokens):
    from types import SimpleNamespace
    from qwen4_35b_a3b.model.experts import shared_forward

    torch.manual_seed(47)
    gate = torch.nn.Linear(2048, 512, bias=False, dtype=torch.bfloat16).npu()
    up = torch.nn.Linear(2048, 512, bias=False, dtype=torch.bfloat16).npu()
    down = torch.nn.Linear(512, 2048, bias=False, dtype=torch.bfloat16).npu()
    x = torch.randn(tokens, 2048, dtype=torch.bfloat16).npu()
    with torch.inference_mode():
        expected = down(swiglu(gate(x), up(x)))
        fused = SimpleNamespace(pyasc_gate_up=torch.cat((gate.weight, up.weight)), down_proj=down)
        torch.testing.assert_close(shared_forward(fused, x), expected, rtol=0.016, atol=0.002)


@pytest.mark.parametrize("tokens", [1, 4, 65, 1024])
def test_shared_and_router_input_projection(tokens):
    from qwen4_35b_a3b.kernels.moe.expert_router import select_experts
    from qwen4_35b_a3b.kernels.linear.routed_projection import project_shared

    torch.manual_seed(82 + tokens)
    x = torch.randn(tokens, 2048, device="npu", dtype=torch.bfloat16)
    w = torch.randn(1296, 2048, device="npu", dtype=torch.bfloat16) * 0.025
    packed = project_shared(x, w)
    torch.testing.assert_close(packed, F.linear(x, w), rtol=0, atol=0)
    logits = packed[:, 1024:1280]
    for scores in (logits, logits.round()):
        weights, ids = select_experts(scores, True)
        p, expected_ids = scores.softmax(-1, dtype=torch.float32).topk(8)
        expected = (p / p.sum(-1, keepdim=True)).bfloat16()
        selected, order = ids.sort(-1)
        reference, ref_order = expected_ids.sort(-1)
        torch.testing.assert_close(selected, reference, rtol=0, atol=0)
        torch.testing.assert_close(weights.gather(1, order), expected.gather(1, ref_order), rtol=0, atol=0)


def test_warmed_launch_with_cross_stream_storage_reuse():
    from qwen4_35b_a3b.kernels.runtime.launch import prepare_submission

    prepare_submission()
    writer, reader = torch.npu.Stream(), torch.npu.Stream()
    with torch.npu.stream(writer):
        row = torch.full((65, 1024), 1.25, device="npu", dtype=torch.bfloat16)
        ready = torch.npu.Event()
        ready.record(writer)
    with torch.npu.stream(reader):
        reader.wait_event(ready)
        for _ in range(2):
            result = swiglu(*row.chunk(2, dim=1))
    del row
    with torch.npu.stream(writer):
        for _ in range(100):
            torch.empty((65, 1024), device="npu", dtype=torch.bfloat16).fill_(-9)
    reader.synchronize()
    v = torch.tensor(1.25, dtype=torch.bfloat16)
    torch.testing.assert_close(result.cpu(), torch.full_like(result.cpu(), F.silu(v) * v), rtol=0, atol=0)


@pytest.mark.parametrize("tokens", [1, 4, 65, 1024])
def test_combined_shared_expert_gate(tokens):
    from qwen4_35b_a3b.kernels.moe.routed_combine import combine_assignments

    torch.manual_seed(35)
    rows = torch.randn(tokens * 8, 2048, device="npu", dtype=torch.bfloat16)
    prob, ids = torch.randn(tokens, 256, device="npu").softmax(-1).topk(8)
    weights = prob.bfloat16()
    shared = torch.randn_like(rows[:tokens])
    gates = torch.randn(tokens, 1296, device="npu", dtype=torch.bfloat16)[:, 1280:]
    expected = combine_assignments(rows, weights, ids) + shared * gates[:, :1].sigmoid()
    actual = combine_assignments(rows, weights, ids, shared=shared, gate=gates)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("fan,n,k", [(8, 1024, 2048), (1, 2048, 512)])
def test_direct_cube_routes(fan, n, k):
    from qwen4_35b_a3b.kernels.linear.routed_projection import project_routes

    torch.manual_seed(93)
    # An unsorted slot list exercises both input sharing and indirect expert weights.
    ids = torch.tensor([[12, 3, 1, 4, 9, 15, 7, 0]], device="npu")
    weight = torch.randn(16, n, k, dtype=torch.bfloat16, device="npu")
    x = torch.randn(8 // fan, k, dtype=torch.bfloat16, device="npu")
    for current in (ids, ids.flip(-1)):
        actual = project_routes(x, weight, current, fan)
        for route, expert in enumerate(current[0].tolist()):
            expected = F.linear(x[route // fan], weight[expert])
            torch.testing.assert_close(actual[route], expected, rtol=0, atol=0)


@pytest.mark.parametrize("tokens", [1, 2, 3, 4])
def test_joint_decode_experts(tokens):
    from qwen4_35b_a3b.kernels.linear.routed_projection import project_routes, project_shared

    torch.manual_seed(213)
    ids = torch.randint(0, 12, (tokens, 8), dtype=torch.int64, device="npu")
    ids[:, 0] = ids[:, 1]
    shared = torch.randn(tokens, 1296, dtype=torch.bfloat16, device="npu")
    gate, up = torch.randn(8 * tokens, 1024, dtype=torch.bfloat16, device="npu").chunk(2, dim=-1)
    weight = torch.randn(12, 2048, 512, dtype=torch.bfloat16, device="npu")
    shared_weight = torch.randn_like(weight[0])
    active = swiglu(gate, up, shared=shared)
    result = project_routes(active, weight, ids, 1, shared=shared_weight)
    routed = project_routes(swiglu(gate, up), weight, ids, 1)
    separate = project_shared(swiglu(shared[:, :512], shared[:, 512:1024]), shared_weight)
    torch.testing.assert_close(result[:ids.numel()], routed, rtol=0, atol=0)
    torch.testing.assert_close(result[ids.numel():], separate, rtol=0, atol=0)


@pytest.mark.parametrize("tokens", [17, 32, 65, 1024])
def test_expert_dispatch_and_combine(tokens):
    from qwen4_35b_a3b.kernels.moe.routed_combine import combine_assignments
    from qwen4_35b_a3b.kernels.moe.routed_dispatch import dispatch

    rng = torch.Generator().manual_seed(107)
    ids = torch.randint(0, 203, (tokens, 8), generator=rng)
    ids[:, 1] = ids[:, 0]
    x = torch.randn(tokens, 2048, generator=rng).bfloat16()
    weights = torch.randn(tokens, 8, generator=rng).bfloat16()
    selected = ids.npu()
    packed, inverse, ends = dispatch(x.npu(), selected)
    order = ids.flatten().argsort(stable=True)
    torch.testing.assert_close(inverse.cpu(), order.argsort().int(), atol=0, rtol=0)
    torch.testing.assert_close(ends[:256].cpu(), ids.flatten().bincount(minlength=256).cumsum(0).int())
    torch.testing.assert_close(packed.cpu(), x[order // 8], atol=0, rtol=0)

    # Independent values per slot expose row permutation mistakes even for repeated IDs.
    rows = torch.randn(tokens * 8, 2048, generator=rng).bfloat16()
    ranked = ids.argsort(dim=-1, stable=True)
    expected = torch.zeros_like(x)
    per_token = torch.arange(tokens)
    for slot in ranked.T:
        expected += rows[per_token * 8 + slot] * weights[per_token, slot, None]
    for values, mapping in ((rows, None), (rows[order], inverse)):
        actual = combine_assignments(values.npu(), weights.npu(), selected, mapping)
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("tokens", [13, 27, 50, 55, 111, 141, 153, 156, 181, 197, 221, 235, 410, 527, 1234])
def test_irregular_group_norm(tokens):
    torch.manual_seed(59 + tokens)
    x = torch.randn(tokens, 8192, device="npu", dtype=torch.bfloat16)
    scales = 1.0 + torch.randn(8192, device="npu", dtype=torch.bfloat16).float()
    rows = x.float().view(tokens, 4, 2048)
    normalized = rows * torch.rsqrt(rows.square().mean(-1, keepdim=True) + 1e-6)
    expected = (normalized.reshape_as(x) * scales).bfloat16()
    torch.testing.assert_close(group_norm(x, scales, 1e-6), expected, rtol=0, atol=0)
