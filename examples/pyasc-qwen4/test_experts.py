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
from experts import routed_forward
from group_norm import group_norm
from swiglu import swiglu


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


@pytest.mark.parametrize("tokens", [1, 19])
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
