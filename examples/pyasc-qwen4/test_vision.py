# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Regression tests for the 950PR visual forward's rounding and frame boundaries."""
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from asc.runtime import config
from transformers.models.qwen4_moe.modeling_qwen4_moe import apply_rotary_pos_emb_vision

from pyasc_qwen4.vision import biased_projection, frame_attention, gelu, norm_forward
from pyasc_qwen4.vision_position import phase_table, rotary_factors, rotate_qk


@pytest.fixture(scope="module", autouse=True)
def setup_npu():
    torch.npu.set_device(0)
    config.set_platform(config.Backend.NPU, device_id=0)


@pytest.mark.parametrize("rows,n,k", [(256, 1152, 4304), (468, 1152, 4304), (117, 2048, 4608), (64, 4608, 4608)])
def test_biased_vision_projection(rows, n, k):
    torch.manual_seed(73)
    x = torch.randn(rows, k, dtype=torch.bfloat16).npu()
    w = torch.randn(n, k, dtype=torch.bfloat16).npu()
    b = torch.randn(n, dtype=torch.bfloat16).npu()
    torch.testing.assert_close(biased_projection(x, w, b), F.linear(x, w, b), rtol=0, atol=0)


def test_vision_layer_norm_and_activations():
    torch.manual_seed(81)
    x = torch.randn(256, 1152, dtype=torch.bfloat16).npu()
    norm = torch.nn.LayerNorm(1152, eps=1e-6, device=x.device, dtype=x.dtype)
    with torch.no_grad():
        norm.weight.normal_()
        norm.bias.normal_()
        torch.testing.assert_close(norm_forward(norm, x), norm(x), rtol=0, atol=0)
        for approximate in (False, True):
            expected = F.gelu(x, approximate="tanh" if approximate else "none")
            torch.testing.assert_close(gelu(x, approximate), expected, rtol=0, atol=0)


def test_axial_rope_and_attention_across_query_tiles():
    torch.manual_seed(104)
    n = 308
    qkv = torch.randn(n, 3, 16, 72, dtype=torch.bfloat16).npu()
    pos = torch.stack((torch.arange(n) // 22, torch.arange(n) % 22), dim=1).npu()
    rotary = SimpleNamespace(inv_freq=(10000**(-torch.arange(18).float() / 18)).npu())
    rotary.pyasc_phases = phase_table(rotary, 8)
    q, k = rotate_qk(qkv, rotary_factors(rotary, pos))
    theta = (pos.float()[:, :, None] * rotary.inv_freq).flatten(1).repeat(1, 2)
    q_ref, k_ref = apply_rotary_pos_emb_vision(qkv[:, 0], qkv[:, 1], theta.cos(), theta.sin())
    torch.testing.assert_close(q, q_ref, rtol=0, atol=0)
    torch.testing.assert_close(k, k_ref, rtol=0, atol=0)
    scale = 72**-0.5
    scores = (q_ref.transpose(0, 1) @ k_ref.permute(1, 2, 0)) * scale
    prob = scores.softmax(-1, dtype=torch.float32).bfloat16()
    expected = (prob @ qkv[:, 2].transpose(0, 1)).transpose(0, 1)
    torch.testing.assert_close(frame_attention(q, k, qkv[:, 2], scale), expected, rtol=0, atol=0)
