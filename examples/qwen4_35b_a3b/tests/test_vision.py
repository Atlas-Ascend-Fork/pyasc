# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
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
from qwen4_35b_a3b.kernels.linear.vision_scores import visual_scores
from qwen4_35b_a3b.kernels.vision.vision_rope import pack_visual_heads
from qwen4_35b_a3b.kernels.vision.vision_softmax import vision_softmax
from qwen4_35b_a3b.kernels.vision.vision import _attend
from qwen4_35b_a3b.kernels.vision.vision_context import pack_value_tiles, visual_context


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


@pytest.mark.parametrize("heads,length,start", [(16, 4, 0), (16, 128, 0), (32, 196, 0), (16, 235, 0), (16, 256, 0),
                                                (16, 257, 256), (64, 384, 0), (64, 384, 256), (16, 511, 256)])
def test_visual_scores_use_physical_head_stride(heads, length, start):
    config.set_platform(config.Backend.NPU, device_id=0)
    torch.manual_seed(153 + length)
    pitch = (length + 15) // 16 * 16
    q = torch.randn(heads, pitch, 128, dtype=torch.bfloat16, device="npu")[:, start:min(start + 256, length)]
    k = torch.randn(heads, pitch, 128, dtype=torch.bfloat16, device="npu")
    expected = torch.bmm(q, k.transpose(1, 2))
    torch.testing.assert_close(visual_scores(q, k), expected, rtol=0, atol=0)


@pytest.mark.parametrize("pitch,rows", [(2048, 1), (2320, 137), (8096, 145), (8464, 272)])
def test_visual_score_panels_keep_head_stride_and_drain_partial_keys(pitch, rows):
    config.set_platform(config.Backend.NPU, device_id=0)
    q, k = (torch.randn(4, pitch, 128, device="npu", dtype=torch.bfloat16) for _ in range(2))
    q[..., 72:] = 0
    k[..., 72:] = 0
    window = q[:, -rows:]
    expected = torch.bmm(window, k.transpose(1, 2))
    for query in (window, window.contiguous()):
        scores = visual_scores(query, k, channels=72)
        assert scores.size(-1) == (pitch + 255) // 256 * 256
        torch.testing.assert_close(scores[..., :pitch], expected, atol=0, rtol=0)


def test_visual_scores_accept_unpadded_strided_inputs():
    config.set_platform(config.Backend.NPU, device_id=0)
    q, k = (torch.randn(3, 128, rows, device="npu", dtype=torch.bfloat16).transpose(1, 2) for rows in (29, 531))
    torch.testing.assert_close(visual_scores(q, k), torch.bmm(q, k.transpose(1, 2)), atol=0, rtol=0)


@pytest.mark.parametrize("segments,length,start,rows", [(1, 129, 128, 1), (2, 384, 256, 128), (1, 8464, 8448, 16),
                                                        (1, 65536, 65532, 4)])
def test_visual_context_writes_only_requested_rows_and_channels(segments, length, start, rows):
    config.set_platform(config.Backend.NPU, device_id=0)
    pitch = (length + 15) // 16 * 16
    heads = segments * 16
    torch.manual_seed(length)
    values = torch.randn(heads, pitch, 128, device="npu", dtype=torch.bfloat16)
    keys = (torch.arange(heads * rows).reshape(heads, rows) * 1031 + pitch - 1) % length
    probs = torch.zeros(heads, rows, pitch, dtype=torch.bfloat16)
    probs.scatter_(2, keys.unsqueeze(-1), 1.)
    expected = values[torch.arange(heads).npu()[:, None], keys.npu(), :72]
    storage = values.new_full((segments * length * 1152 + 32, ), -123.)
    output = storage[16:-16].view(-1, 1152)
    visual_context(probs.npu(), values, output, length, start)
    output = output.view(segments, length, 16, 72)
    expected = expected.view(segments, 16, rows, 72).transpose(1, 2)
    torch.testing.assert_close(output[:, start:start + rows], expected, atol=0, rtol=0)
    assert (output[:, :start] == -123.).all() and (output[:, start + rows:] == -123.).all()
    assert (storage[:16] == -123.).all() and (storage[-16:] == -123.).all()


@pytest.mark.parametrize("length,first_head", [(1024, 4), (1025, 14), (2049, 20)])
def test_prepacked_visual_values_preserve_order_across_frames(length, first_head):
    config.set_platform(config.Backend.NPU, device_id=0)
    torch.manual_seed(length)
    qkv = torch.randn(2 * length, 3456, device="npu", dtype=torch.bfloat16)
    tiles = pack_value_tiles(qkv, 2, length)
    pitch = tiles.shape[1] * 16
    dense = tiles.transpose(2, 3).reshape(32, pitch, 80)
    values = qkv[:, 2304:].reshape(2, length, 16, 72).transpose(1, 2).reshape(32, length, 72)
    torch.testing.assert_close(dense[:, :length, :72], values, rtol=0, atol=0)
    assert not dense[:, length:].count_nonzero() and not dense[..., 72:].count_nonzero()
    rows, heads = 3, 4
    keys = (torch.arange(heads * rows).view(heads, rows) * 197 + length - 1) % length
    score_stride = (pitch + 255) // 256 * 256
    probs = torch.zeros(heads, rows, score_stride, dtype=qkv.dtype)
    probs.scatter_(2, keys.unsqueeze(-1), 1.)
    output = qkv.new_full((2 * length, 1152), -111.)
    visual_context(probs.npu(), tiles[first_head:first_head + heads], output, length, length - rows,
                   first_head=first_head)
    actual = output.view(2, length, 16, 72).transpose(1, 2).reshape(32, length, 72)
    expected = values.new_full(actual.shape, -111.)
    selected = torch.arange(first_head, first_head + heads, device=values.device)
    expected[first_head:first_head + heads, -rows:] = values[selected[:, None], keys.to(values.device)]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("keys", [4, 64, 100, 128, 192, 235, 256, 260, 513, 1024, 1032])
def test_vision_softmax_matches_single_row_kernel(keys):
    config.set_platform(config.Backend.NPU, device_id=0)
    torch.manual_seed(39 + keys)
    scores = torch.randn(2, 16, 17, keys, dtype=torch.bfloat16, device="npu") * 8
    scale = 72**-0.5
    torch.testing.assert_close(vision_softmax(scores, scale), masked_softmax(scores, None, scale), atol=0, rtol=0)


@pytest.mark.parametrize("rows,keys,pitch", [(16, 193, 208), (3, 193, 209), (113, 1033, 1056), (2, 16401, 16416)])
def test_private_visual_scores_can_be_overwritten(rows, keys, pitch):
    config.set_platform(config.Backend.NPU, device_id=0)
    original = torch.randn(1, 1, rows, pitch, device="npu", dtype=torch.bfloat16)
    scores = original.clone()
    expected = vision_softmax(scores, 72**-0.5, valid_keys=keys)
    assert torch.equal(scores, original)
    out = vision_softmax(scores, 72**-0.5, valid_keys=keys, inplace=True)
    assert out.data_ptr() == scores.data_ptr()
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    assert not out[..., keys:].count_nonzero()


@pytest.mark.parametrize("rows", [1, 55, 56, 57, 113])
def test_pipelined_visual_rows_drain_both_banks(rows):
    config.set_platform(config.Backend.NPU, device_id=0)
    scores = torch.randn(1, 1, rows, 1056, device="npu", dtype=torch.bfloat16)
    scores[..., 1041:] = 1000
    expected = masked_softmax(scores[..., :1041].contiguous(), None, 72**-0.5)
    actual = vision_softmax(scores, 72**-0.5, valid_keys=1041)
    torch.testing.assert_close(actual[..., :1041], expected, atol=0, rtol=0)
    assert not torch.count_nonzero(actual[..., 1041:])


@pytest.mark.parametrize("keys", [100, 235, 260, 513, 1025, 2049, 8464, 16384, 16385])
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
