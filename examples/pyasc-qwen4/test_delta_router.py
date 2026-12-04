# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
from types import SimpleNamespace

import pytest
import torch
from asc.runtime import config
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextTopKRouter,
    torch_chunk_gated_delta_rule,
    torch_recurrent_gated_delta_rule,
)

from deltanet import chunk_prefill, recurrence
from router import router_forward
from pyasc_qwen4.delta_norm import gated_norm, l2norm128
from delta_solve import solve_triangular
from delta_gates import delta_gates
from deltanet import sum_keys


@pytest.fixture(scope="module", autouse=True)
def setup_npu():
    torch.npu.set_device(0)
    config.set_platform(config.Backend.NPU, device_id=0)


def test_solve_and_model_size_key_reduction():
    torch.manual_seed(53)
    a = torch.randn(3, 64, 64, device="npu") * 0.03
    b = torch.randn(3, 64, 128, device="npu")
    ref = torch.linalg.solve_triangular(a, b, upper=False, unitriangular=True)
    torch.testing.assert_close(solve_triangular(a, b), ref, rtol=0, atol=0)
    for batch in (1, 2):
        terms = torch.randn(batch, 32, 128, 128, device="npu")
        torch.testing.assert_close(sum_keys(terms), terms.sum(-2).unsqueeze(1), rtol=0, atol=0)


@pytest.mark.parametrize("activation", ["sigmoid", "silu"])
def test_gated_norm(activation):
    torch.manual_seed(12)
    x = torch.randn(2, 23, 128, device="npu").bfloat16()
    x[0, 0].zero_()
    gate = torch.randn_like(x)
    weight = torch.randn(128, device="npu").bfloat16()
    norm = SimpleNamespace(weight=weight, activation=activation, variance_epsilon=1e-6)
    normalized = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + norm.variance_epsilon)
    gate_fn = torch.sigmoid if activation == "sigmoid" else torch.nn.functional.silu
    expected = ((weight * normalized.bfloat16()) * gate_fn(gate.float())).bfloat16()
    torch.testing.assert_close(gated_norm(norm, x, gate), expected, rtol=0.008, atol=1e-5)


def test_decay_and_update_gates():
    torch.manual_seed(127)
    a = (torch.randn(2, 129, 32, device="npu") * 20).bfloat16()
    b = torch.randn_like(a)
    rate = -torch.rand(32, device="npu") * 7
    bias = torch.randn_like(rate)
    g, beta = delta_gates(a, b, bias, rate)
    torch.testing.assert_close(g, rate * torch.nn.functional.softplus(a.float() + bias), rtol=0, atol=0)
    torch.testing.assert_close(beta, b.sigmoid(), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_qk_l2norm(dtype):
    from transformers.models.qwen4_moe.modeling_qwen4_moe import l2norm
    torch.manual_seed(75)
    x = torch.randn(2, 65, 16, 128, device="npu").to(dtype)
    x[:, 0].zero_()
    x = x.transpose(1, 2)
    torch.testing.assert_close(l2norm128(x), l2norm(x.float()), rtol=0, atol=0)


def test_delta_prefill_then_decode():
    torch.manual_seed(48)

    def rand(*shape):
        return torch.randn(*shape).bfloat16().npu()

    q, k = (rand(2, 8, 2, 128) for _ in range(2))
    v = rand(2, 8, 4, 128)
    g, beta = -rand(2, 8, 4).float().abs(), rand(2, 8, 4).sigmoid()
    actual_state = reference_state = None
    for lo, hi, ref in ((0, 7, torch_chunk_gated_delta_rule), (7, 8, torch_recurrent_gated_delta_rule)):
        args = [t[:, lo:hi] for t in (q, k, v, g, beta)]
        compute = chunk_prefill if lo == 0 else recurrence
        actual, actual_state = compute(*args, actual_state)
        expected, reference_state = ref(*args, initial_state=reference_state, use_qk_l2norm_in_kernel=True,
                                        output_final_state=True)
        torch.testing.assert_close(actual, expected, atol=0.0003, rtol=0.009)
        torch.testing.assert_close(actual_state, reference_state, atol=1e-5, rtol=1e-4)


def test_chunk_boundary_with_initial_state():
    torch.manual_seed(52)

    def sample(heads):
        return torch.randn(1, 67, heads, 128).bfloat16().npu()

    q, k, v = sample(2), sample(2), sample(4)
    g = -torch.rand(1, 67, 4).npu()
    beta = torch.rand_like(g).bfloat16()
    state = torch.randn(1, 4, 128, 128).npu()
    out, final = chunk_prefill(q, k, v, g, beta, state)
    ref, expected = torch_chunk_gated_delta_rule(q, k, v, g, beta, initial_state=state, output_final_state=True,
                                                 use_qk_l2norm_in_kernel=True)
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
    torch.testing.assert_close(final, expected, rtol=1e-6, atol=1e-6)


def test_moe_top8():
    torch.manual_seed(23)
    model = SimpleNamespace(top_k=8, num_experts=256, norm_topk_prob=True, hidden_dim=2048,
                            weight=(torch.randn(256, 2048) * 0.02).bfloat16().npu())
    x = torch.randn(17, 2048).bfloat16().npu()
    actual = router_forward(model, x)
    expected = Qwen4MoeTextTopKRouter.forward(model, x)
    torch.testing.assert_close(actual[0], expected[0], atol=0.002, rtol=0.008)
    torch.testing.assert_close(actual[1], expected[1], atol=0.001, rtol=0.008)
    torch.testing.assert_close(actual[2], expected[2], atol=0, rtol=0)


def test_causal_conv_cached():
    from causal_conv import causal_conv
    from transformers.cache_utils import LinearAttentionLayer
    from transformers.models.qwen4_moe.modeling_qwen4_moe import causal_conv1d_fn
    torch.manual_seed(81)
    x = torch.randn(2, 13, 512).bfloat16().npu()
    w = torch.randn(512, 1, 4).bfloat16().npu()
    layer = LinearAttentionLayer()

    def update(x, idx, **kwargs):
        return layer.update_conv_state(x, **kwargs)

    cache = SimpleNamespace(update_conv_state=update)
    ref = causal_conv1d_fn(x.transpose(1, 2), w[:, 0], activation="silu").transpose(1, 2)
    for lo, hi in [(0, 2), (2, 12), (12, 13)]:
        actual = causal_conv(x[:, lo:hi], w, cache, 0)
        torch.testing.assert_close(actual, ref[:, lo:hi], rtol=0.008, atol=0.002)


@pytest.mark.parametrize("consumer", ["key", "gate", "index"])
def test_normalization_submits_inverse_before_pyasc(monkeypatch, consumer):
    import qsa_indexer
    from pyasc_qwen4 import delta_norm

    x = torch.linspace(-1, 1, 2048, device="npu").bfloat16().reshape(16, 128)
    scale = torch.ones(128, device="npu")
    operation, args = {
        "key": (delta_norm.l2norm128, (x, )),
        "gate": (delta_norm.gated_norm128, (x, x, scale.bfloat16(), 1e-6, "sigmoid")),
        "index": (qsa_indexer.index_norm, (x, scale, 1e-6)),
    }[consumer]
    expected = operation(*args)
    real_stream = torch.npu.current_stream(x.device)
    original = delta_norm.inverse_norm
    pending = []

    def deferred_inverse(*args):
        value = original(*args)
        storage = torch.zeros_like(value)
        pending.append((storage, value))
        return storage

    class Stream:

        @property
        def npu_stream(self):
            # Make host submission deterministic. Device reads use the real storage.
            while pending:
                target, value = pending.pop()
                target.copy_(value)
            return real_stream.npu_stream

    monkeypatch.setattr(torch.npu, "current_stream", lambda device=None: Stream())
    monkeypatch.setattr(delta_norm, "inverse_norm", deferred_inverse)
    monkeypatch.setattr(qsa_indexer, "inverse_norm", deferred_inverse)
    actual = operation(*args)
    assert not pending
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
