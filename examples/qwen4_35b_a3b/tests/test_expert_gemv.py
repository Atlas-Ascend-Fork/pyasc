# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import pytest
import torch
import torch.nn.functional as F

from asc.runtime import config


@pytest.fixture(scope="module", autouse=True)
def setup_npu():
    torch.npu.set_device(0)
    config.set_platform(config.Backend.NPU, device_id=0)


@pytest.mark.parametrize("shared,tokens,fan,n,k",
                         [(False, rows, 8, 1024, 2048) for rows in range(1, 9)] + [(shared, rows, 1, 2048, 512)
                                                                                   for rows in (1, 8)
                                                                                   for shared in (False, True)])
def test_expert_routes_matches_project_routes(tokens, fan, n, k, shared):
    from qwen4_35b_a3b.kernels.linear.routed_projection import project_routes
    from qwen4_35b_a3b.kernels.moe.expert_gemv import expert_routes

    torch.manual_seed(313 + tokens)
    # Duplicate ids per token (the joint shared path) and unsorted slots.
    ids = torch.randint(0, 12, (tokens, 8), dtype=torch.int64, device="npu")
    ids[:, 0] = ids[:, 1]
    rows_x = (9 * tokens + fan - 1) // fan if shared else 8 * tokens // fan
    x = torch.randn(rows_x, k, device="npu", dtype=torch.bfloat16)
    weight = torch.randn(12, n, k, dtype=torch.bfloat16, device="npu") * 0.05
    shared_weight = torch.randn(n, k, dtype=torch.bfloat16, device="npu") * 0.05 if shared else None
    actual = expert_routes(x, weight, ids, fan, shared=shared_weight)
    expected = project_routes(x, weight, ids, fan, shared=shared_weight)
    assert actual.shape == expected.shape
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("fan,n,k", [(8, 1024, 2048), (1, 2048, 512)])
def test_expert_routes_close_to_fp32(fan, n, k):
    tokens = 8
    from qwen4_35b_a3b.kernels.moe.expert_gemv import expert_routes

    torch.manual_seed(404 + tokens * 10 + fan)
    ids = torch.randint(0, 16, (tokens, 8), dtype=torch.int64, device="npu")
    x = torch.randn(8 * tokens // fan, k, device="npu", dtype=torch.bfloat16)
    weight = torch.randn(16, n, k, dtype=torch.bfloat16, device="npu") * 0.05
    actual = expert_routes(x, weight, ids, fan)
    expected = torch.stack([x[r // fan].float() @ weight[ids[r // 8, r % 8]].float().t()
                            for r in range(8 * tokens)]).bfloat16()
    torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0.004, atol=0.004)


def test_expert_routes_large_batch_falls_back():
    from qwen4_35b_a3b.kernels.linear.routed_projection import project_routes
    from qwen4_35b_a3b.kernels.moe.expert_gemv import expert_routes

    torch.manual_seed(909)
    ids = torch.randint(0, 12, (17, 8), dtype=torch.int64, device="npu")
    x = torch.randn(17, 2048, device="npu", dtype=torch.bfloat16)
    weight = torch.randn(12, 1024, 2048, dtype=torch.bfloat16, device="npu") * 0.05
    actual = expert_routes(x, weight, ids, 8)
    expected = project_routes(x, weight, ids, 8)
    assert torch.equal(actual, expected)


def test_expert_routes_independent_x_rows_per_route():
    """fan=1 uses a distinct activation row per slot; shuffled ids must stay put."""
    from qwen4_35b_a3b.kernels.moe.expert_gemv import expert_routes

    torch.manual_seed(77)
    ids = torch.tensor([[7, 2, 9, 0, 11, 4, 6, 1]], device="npu")
    x = torch.randn(8, 512, device="npu", dtype=torch.bfloat16)
    weight = torch.randn(12, 2048, 512, dtype=torch.bfloat16, device="npu") * 0.05
    actual = expert_routes(x, weight, ids, 1)
    expected = torch.stack([F.linear(x[r], weight[ids[0, r]]) for r in range(8)])
    torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0.004, atol=0.004)


@pytest.mark.parametrize("batch,experts", [(4, 32), (7, 12), (8, 1), (8, 64), (9, 1), (12, 12), (16, 128)])
def test_grouped_decode_preserves_route_order_and_shared_rows(batch, experts):
    from qwen4_35b_a3b.kernels.moe.decode_experts import grouped_decode
    from qwen4_35b_a3b.kernels.moe.expert_gemv import expert_routes
    from qwen4_35b_a3b.kernels.moe.routed_combine import combine_assignments
    from qwen4_35b_a3b.kernels.moe.swiglu import swiglu

    torch.manual_seed(227 + experts)
    args = dict(device="npu", dtype=torch.bfloat16)
    x = torch.randn(batch, 2048, **args)
    gate_up = torch.randn(experts, 1024, 2048, **args) * 0.05
    down = torch.randn(experts, 2048, 512, **args) * 0.05
    shared = torch.randn(2048, 512, **args) * 0.05
    projected = torch.randn(batch, 1281, **args)
    weights = torch.randn(batch, 8, **args)
    slots = (batch, 8)
    ids = torch.randperm(experts).reshape(slots) if experts == batch * 8 else torch.randint(experts, slots)
    ids = ids.to(x.device)
    storage = x.new_full((batch + 2, 2048), -117.)
    actual = grouped_decode(x, ids, weights, gate_up, down, shared, projected, storage[1:-1])
    packed = expert_routes(x, gate_up, ids, 8)
    active = swiglu(*packed.chunk(2, dim=-1), shared=projected)
    result = expert_routes(active, down, ids, 1, shared=shared)
    expected = combine_assignments(result[:ids.numel()], weights, ids, shared=result[ids.numel():],
                                   gate=projected[:, 1280:])
    assert actual.data_ptr() == storage[1:-1].data_ptr()
    assert torch.equal(actual, expected)
    assert (storage[[0, -1]] == -117.).all()


@pytest.mark.parametrize("batch", [4, 16])
def test_grouped_decode_replay_reads_current_routes(batch):
    from qwen4_35b_a3b.kernels.moe.decode_experts import grouped_decode

    torch.manual_seed(413)
    args = dict(device="npu", dtype=torch.bfloat16)
    experts = batch * 8
    x = torch.randn(batch, 2048, **args)
    weights = torch.randn(batch, 8, **args)
    gate = torch.randn(experts, 1024, 2048, **args)
    down = torch.randn(experts, 2048, 512, **args)
    shared = torch.randn(2048, 512, **args)
    projected = torch.randn(batch, 1296, **args)
    ids = torch.arange(experts, device=x.device).view(batch, 8)
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        grouped_decode(x, ids, weights, gate, down, shared, projected)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream, capture_error_mode="thread_local"):
        actual = grouped_decode(x, ids, weights, gate, down, shared, projected)
    torch.npu.current_stream().wait_stream(stream)
    for routes in (torch.zeros_like(ids), torch.randint_like(ids, high=8), torch.randperm(experts, device=x.device)):
        ids.copy_(routes.view_as(ids))
        graph.replay()
        expected = grouped_decode(x, ids, weights, gate, down, shared, projected)
        assert torch.equal(actual, expected)
