# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
import pytest
import torch
from asc.runtime import config
from transformers.models.qwen4_moe.modeling_qwen4_moe import torch_chunk_gated_delta_rule, torch_recurrent_gated_delta_rule

from pyasc_qwen4.paged_delta import run_requests


@pytest.fixture(autouse=True)
def setup_npu():
    torch.npu.set_device(0)
    config.set_platform(config.Backend.NPU, device_id=0)
    torch.manual_seed(961)


def sample(length):
    raw = (torch.randint(-8, 9, (length, 8192)) / 8).bfloat16().npu()
    g = -torch.rand(length, 32).npu()
    beta = torch.rand(length, 32).bfloat16().npu()
    return raw, g, beta


def weights():
    return torch.tensor([0.5, -0.25, 0.125, 1.0]).bfloat16().npu()[:, None].expand(4, 8192).contiguous()


def reference(raw, g, beta, tail, state):
    length = len(raw)
    window = torch.cat((tail, raw))
    filtered = sum(window[i:i + length].float() * w.float() for i, w in enumerate(weights()))
    x = torch.nn.functional.silu(filtered.bfloat16().float()).bfloat16()
    q, k, v = (t.reshape(1, length, -1, 128) for t in x.split((2048, 2048, 4096), -1))
    rule = torch_recurrent_gated_delta_rule if length == 1 else torch_chunk_gated_delta_rule
    y, state = rule(q, k, v, g[None], beta[None], initial_state=state, use_qk_l2norm_in_kernel=True,
                    output_final_state=True)
    return y[0], window[-3:], state


def test_two_decode_slots_reordered():
    raw, g, beta = sample(2)
    initial = torch.randn(5, 32, 128, 128).npu()
    histories = sample(15)[0].view(5, 3, 8192)
    slots = [3, 1]
    expected = [
        reference(raw[i:i + 1], g[i:i + 1], beta[i:i + 1], histories[s], initial[s].transpose(-1, -2)[None])
        for i, s in enumerate(slots)
    ]
    for order in ([0, 1], [1, 0]):
        state, conv = initial.clone(), histories.clone()
        output = raw.new_empty((2, 32, 128))
        run_requests(raw[order], g[order], beta[order], weights(), output, conv, state, [0, 1, 2],
                     [slots[i] for i in order], [True, True], decode=True)
        for row, i in enumerate(order):
            y, tail, h = expected[i]
            torch.testing.assert_close(output[row], y[0], atol=0, rtol=0)
            torch.testing.assert_close(conv[slots[i]], tail, atol=0, rtol=0)
            torch.testing.assert_close(state[slots[i]], h[0].transpose(-1, -2), atol=1e-6, rtol=1e-6)
        assert torch.equal(state[[0, 2, 4]], initial[[0, 2, 4]])
        assert torch.equal(conv[[0, 2, 4]], histories[[0, 2, 4]])


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_chunk_states_outputs_and_prefix_restore(dtype):
    raw, g, beta = sample(133)
    state = torch.full((5, 32, 128, 128), 7., device="npu", dtype=dtype)
    conv = raw.new_full((5, 3, 8192), 3)
    output = raw.new_empty((133, 32, 128))
    reference_state = None
    tail = torch.zeros_like(conv[1])
    for i, (lo, hi) in enumerate(((0, 64), (64, 128), (128, 133))):
        args = raw[lo:hi], g[lo:hi], beta[lo:hi]
        run_requests(*args, weights(), output[lo:hi], conv, state, [0, hi - lo], [1], [i > 0])
        expected, tail, reference_state = reference(*args, tail, reference_state)
        reference_state = reference_state.to(dtype).float()
        torch.testing.assert_close(output[lo:hi], expected, atol=0, rtol=0)
        torch.testing.assert_close(state[1], reference_state[0].transpose(-1, -2).to(dtype), atol=1e-6, rtol=1e-6)
        assert torch.equal(conv[1], tail)
    for boundary in (64, 128):
        cold = torch.empty_like(output)
        run_requests(raw, g, beta, weights(), cold, conv, state, [0, 133], [2], [False], checkpoints=[(boundary, 3)])
        assert torch.equal(conv[3], raw[boundary - 3:boundary])
        final = state[2].clone()
        run_requests(raw[boundary:], g[boundary:], beta[boundary:], weights(), output[boundary:], conv, state,
                     [0, 133 - boundary], [3], [True])
        assert torch.equal(output[boundary:], cold[boundary:])
        assert torch.equal(state[3], final) and torch.equal(conv[3], conv[2])
