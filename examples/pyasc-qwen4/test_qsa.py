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
from transformers.cache_utils import DynamicLayer
from transformers.models.qwen4_moe.modeling_qwen4_moe import apply_rotary_pos_emb, eager_attention_forward

from pyasc_qwen4.embedding import embedding
from pyasc_qwen4.projection import projection
from qsa import attention, rotate, update_cache
from pyasc_qwen4.qsa_softmax import probabilities


@pytest.mark.parametrize("width", [37, 65, 257, 2078, 4101])
def test_bf16_qsa_probabilities(width):
    torch.manual_seed(73)
    scores = torch.randn(96, width, dtype=torch.bfloat16).npu()
    scores[:, 1::5] = torch.finfo(scores.dtype).min
    reference = scores.softmax(-1, dtype=torch.float32).bfloat16()
    torch.testing.assert_close(probabilities(scores), reference, atol=0, rtol=0)


@pytest.fixture(scope="module", autouse=True)
def setup_npu():
    torch.npu.set_device(0)
    config.set_platform(config.Backend.NPU, device_id=0)


def test_lookup_projection():
    x = torch.randn(37, 2048, device="npu", dtype=torch.bfloat16)
    ids = torch.tensor([[0, 36, 3], [1, 1, 8]], device="npu")
    torch.testing.assert_close(embedding(x, ids), x[ids], rtol=0, atol=0)
    w = torch.randn(512, 2048, device="npu", dtype=torch.bfloat16)
    torch.testing.assert_close(projection(x, w), x @ w.T, rtol=0.008, atol=0.015)


def test_ngram_lookup_across_slabs(monkeypatch):
    import pyasc_qwen4.embedding as lookup_module
    monkeypatch.setattr(lookup_module, "MAX_SLAB_ELEMENTS", 8 * 128)
    table = torch.randn(37, 128, device="npu", dtype=torch.bfloat16)
    ids = torch.tensor([[36, 0, 16, 8, 7, 9, 32, 8, 1]], device="npu")
    torch.testing.assert_close(embedding(table, ids), table[ids], atol=0, rtol=0)


def test_partial_rope_and_cache():
    q = torch.randn(2, 7, 16, 256, device="npu", dtype=torch.bfloat16)
    theta = torch.randn(1, 7, 64, device="npu", dtype=torch.bfloat16)
    cos, sin = theta.cos(), theta.sin()
    torch.testing.assert_close(rotate(q, cos, sin), apply_rotary_pos_emb(q.transpose(1, 2), cos=cos, sin=sin), rtol=0,
                               atol=0)
    k = q[:, :, :2].transpose(1, 2)
    v = k.flip(-1)
    cache = SimpleNamespace(layers=[DynamicLayer()], offloading=False)
    for start, stop in ((0, 3), (3, 6), (6, 7)):
        kc, vc = update_cache(cache, k[:, :, start:stop], v[:, :, start:stop], 0, {})
        torch.testing.assert_close(kc, k[:, :, :stop], rtol=0, atol=0)
        torch.testing.assert_close(vc, v[:, :, :stop], rtol=0, atol=0)


@pytest.mark.parametrize("nq,nk", [(5, 19), (1, 37)])
def test_sparse_attention(nq, nk):

    def sample(heads, length):
        return torch.randn(2, heads, length, 256, device="npu", dtype=torch.bfloat16)

    q, k, v = sample(16, nq), sample(2, nk), sample(2, nk)
    mask = torch.zeros(2, 1, nq, nk, device="npu", dtype=q.dtype)
    mask[..., 1::3] = torch.finfo(q.dtype).min
    ref, p = eager_attention_forward(SimpleNamespace(num_key_value_groups=8, training=False), q, k, v, mask, 1 / 16)
    out, prob = attention(q, k, v, mask, 1 / 16)
    torch.testing.assert_close(prob, p, rtol=0.015, atol=0.001)
    torch.testing.assert_close(out, ref, rtol=0.015, atol=0.008)
