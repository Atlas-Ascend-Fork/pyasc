# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import pytest
import torch
from types import SimpleNamespace
from asc.runtime import config
from transformers.models.qwen4_moe.modeling_qwen4_moe import apply_rotary_pos_emb_vision
from transformers.vision_utils import get_vision_interpolation_indices_and_weights, get_vision_position_ids

from qwen4_35b_a3b.kernels.attention.qsa_softmax import masked_softmax
from qwen4_35b_a3b.kernels.vision.vision_gelu import gelu_table, vision_gelu
from qwen4_35b_a3b.kernels.vision.vision_norm import normalize
from qwen4_35b_a3b.kernels.vision.vision_position import add_positions, axial_table
from qwen4_35b_a3b.kernels.linear.vision_projection import cast_patches
from qwen4_35b_a3b.kernels.vision.vision_rope import pack_visual_heads
from qwen4_35b_a3b.kernels.vision.vision_softmax import vision_softmax
from qwen4_35b_a3b.kernels.vision.vision import _attend


@pytest.mark.parametrize("segments,length", [(1, 4), (2, 100), (1, 256), (2, 260)])
def test_segmented_visual_attention(segments, length):
    config.set_platform(config.Backend.NPU, device_id=0)
    torch.manual_seed(211 + length)
    x = torch.randn(segments * length, 3456, device="npu", dtype=torch.bfloat16)
    phase = torch.randn(segments * length, 72, device="npu")
    cos, sin = phase.cos(), phase.sin()
    q, k, v = x.view(-1, 3, 16, 72).unbind(1)
    q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)
    ref = [a.view(segments, length, 16, 72).transpose(1, 2) for a in (q, k, v)]
    for actual, expected in zip(pack_visual_heads(x, cos, sin, segments, length), ref, strict=True):
        torch.testing.assert_close(actual[:, :, :length, :72], expected, atol=0, rtol=0)
        assert not torch.count_nonzero(actual[:, :, length:])
        assert not torch.count_nonzero(actual[..., 72:])
    q, k, v = ref
    scale = 72**-0.5
    scores = torch.matmul(q, k.transpose(-1, -2)) * scale
    probability = scores.float().softmax(-1).to(x.dtype)
    expected = torch.matmul(probability, v).transpose(1, 2).reshape(-1, 1152)
    torch.testing.assert_close(_attend(x, cos, sin, segments, length, scale), expected, rtol=0.008, atol=0.002)


@pytest.mark.parametrize("keys", [4, 64, 100, 128, 192, 235, 256, 260, 513, 1024, 1032])
def test_vision_softmax_matches_single_row_kernel(keys):
    config.set_platform(config.Backend.NPU, device_id=0)
    torch.manual_seed(39 + keys)
    scores = torch.randn(2, 16, 17, keys, dtype=torch.bfloat16, device="npu") * 8
    scale = 72**-0.5
    torch.testing.assert_close(vision_softmax(scores, scale), masked_softmax(scores, None, scale), atol=0, rtol=0)


@pytest.mark.parametrize("keys", [100, 235, 260, 513, 1025, 2049])
def test_visual_softmax_ignores_physical_padding(keys):
    config.set_platform(config.Backend.NPU, device_id=0)
    pitch = ((keys + 15) // 16) * 16
    scores = torch.randn(2, 16, 17, pitch, dtype=torch.bfloat16, device="npu")
    scores[..., keys:] = 1000
    expected = masked_softmax(scores[..., :keys].contiguous(), None, 72**-0.5)
    actual = vision_softmax(scores, 72**-0.5, valid_keys=keys)
    torch.testing.assert_close(actual[..., :keys], expected, atol=0, rtol=0)
    assert not torch.count_nonzero(actual[..., keys:])


@pytest.mark.parametrize("length", [8200, 32772])
def test_long_visual_row_softmax(length):
    config.set_platform(config.Backend.NPU, device_id=0)
    torch.manual_seed(892)
    pitch = (length + 15) // 16 * 16
    scores = torch.randn(1, 16, 4, pitch, device="npu", dtype=torch.bfloat16)
    scale = 72**-0.5
    output = vision_softmax(scores, scale, valid_keys=length)
    expected = torch.softmax((scores[..., :length] * scale).float(), dim=-1).bfloat16()
    torch.testing.assert_close(output[..., :length], expected, rtol=0.008, atol=0)
    assert not torch.count_nonzero(output[..., length:])


def test_large_image_softmax_matches_eager_rounding():
    config.set_platform(config.Backend.NPU, device_id=0)
    torch.manual_seed(8464)
    # A 1472-square image has 92 by 92 patches in one attention segment.
    scores = torch.randn(1, 16, 64, 8464, device="npu", dtype=torch.bfloat16) * 8
    scale = 72**-0.5
    expected = torch.softmax((scores * scale).float(), dim=-1).bfloat16()
    torch.testing.assert_close(vision_softmax(scores, scale), expected, rtol=0, atol=0)


def test_large_frame_head_offsets():
    config.set_platform(config.Backend.NPU, device_id=0)
    length = 8200
    packed = torch.randn(length, 3456, device="npu", dtype=torch.bfloat16)
    cos = torch.ones(length, 72, device="npu")
    sin = torch.zeros_like(cos)
    expected = packed.view(length, 3, 16, 72).permute(1, 2, 0, 3)
    for x, target in zip(pack_visual_heads(packed, cos, sin, 1, length), expected.unbind(), strict=True):
        torch.testing.assert_close(x[0, :, :length, :72], target, rtol=0, atol=0)
        assert not torch.count_nonzero(x[0, :, length:])


def test_patch_cast_rounds_to_bfloat16():
    config.set_platform(config.Backend.NPU, device_id=0)
    pixels = torch.randn(235, 1536, device="npu")
    torch.testing.assert_close(cast_patches(pixels, torch.bfloat16), pixels.bfloat16(), rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["none", "tanh"])
def test_visual_gelu_all_bf16_patterns(mode):
    config.set_platform(config.Backend.NPU, device_id=0)
    activation = torch.nn.GELU(approximate=mode)
    x = torch.arange(-32768, 32768, dtype=torch.int32).to(torch.int16).view(torch.bfloat16).npu()
    activation.register_buffer("pyasc_table", gelu_table(x, mode))
    assert torch.equal(vision_gelu(activation, x).view(torch.int16), activation(x).view(torch.int16))


@pytest.mark.parametrize("rows,fused", [(1, False), (235, True), (512, False), (1024, True)])
def test_visual_norm_with_residual(rows, fused):
    config.set_platform(config.Backend.NPU, device_id=0)
    torch.manual_seed(43 + rows)
    x = torch.randn(rows, 1152, dtype=torch.bfloat16, device="npu")
    norm = torch.nn.LayerNorm(1152, eps=1e-6, device=x.device, dtype=x.dtype)
    with torch.no_grad():
        norm.weight.normal_()
        norm.bias.normal_()
    norm.register_buffer("pyasc_gamma", norm.weight.detach().float())
    norm.register_buffer("pyasc_beta", norm.bias.detach().float())
    delta = torch.randn_like(x) if fused else None
    residual, actual = normalize(norm, x, delta)
    expected = x + delta if fused else x
    torch.testing.assert_close(residual, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual, norm(expected), rtol=0, atol=0)


@pytest.mark.parametrize("grids", [[[1, 2, 2]], [[1, 24, 40]], [[2, 16, 16], [1, 12, 20]]])
def test_patch_positions_and_axial_angles(grids):
    config.set_platform(config.Backend.NPU, device_id=0)
    torch.manual_seed(955)
    grid = torch.tensor(grids, device="npu")
    indices, weights = get_vision_interpolation_indices_and_weights(grid, 48, align_corners=True, spatial_merge_size=2)
    embedding = torch.randn(2304, 1152, dtype=torch.bfloat16, device=grid.device)
    patches = torch.randn(len(indices), 1152, dtype=embedding.dtype, device=grid.device)
    expected = patches + (embedding[indices] * weights[:, :, None]).sum(1).bfloat16()
    freq = torch.randn(18, device=grid.device)
    phase = (get_vision_position_ids(grid, 2)[..., None].float() * freq).flatten(1)
    table = axial_table(SimpleNamespace(inv_freq=freq, attention_scaling=1.0), 48)
    values, (cos, sin) = add_positions(patches, embedding, table, grids)
    torch.testing.assert_close(values, expected, rtol=0, atol=0)
    torch.testing.assert_close(cos, phase.cos().repeat(1, 2), rtol=0, atol=0)
    torch.testing.assert_close(sin, phase.sin().repeat(1, 2), rtol=0, atol=0)
