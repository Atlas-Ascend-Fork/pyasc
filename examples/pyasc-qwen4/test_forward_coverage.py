# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Regression checks for the normal multimodal entry points on Ascend 950PR."""
from types import SimpleNamespace

import pytest
import itertools
import torch
from asc.runtime import config
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeModel

from pyasc_qwen4.chunk_decay import decay_factors
from pyasc_qwen4.conv_cube import cube_filters, cube_history
from pyasc_qwen4.multimodal import insert_features, rope_index
from pyasc_qwen4.selection_mask import additive_mask
from pyasc_qwen4.vision_position import phase_table, rotary_factors


@pytest.fixture(scope="module", autouse=True)
def setup_npu():
    torch.npu.set_device(0)
    config.set_platform(config.Backend.NPU, device_id=0)


def test_mixed_modalities_padding_and_cache_delta():
    types = torch.tensor([[0, 0, 1, 1, 1, 1, 0, 2, 2, 0, 2, 2, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]],
                         device="npu")
    images = types.new_tensor([[1, 4, 4]])
    videos = types.new_tensor([[2, 2, 4]])
    ref = SimpleNamespace(config=SimpleNamespace(vision_config=SimpleNamespace(spatial_merge_size=2)))
    ref.get_vision_position_ids = Qwen4MoeModel.get_vision_position_ids.__get__(ref)
    for mask in (None, types.new_tensor([[0] + [1] * 12, [1] * 8 + [0] * 5])):
        args = (ref, types, types.int(), images, videos, mask)
        actual = rope_index(*args)
        expected = Qwen4MoeModel.get_rope_index(*args)
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_visual_rows_and_mismatch():
    ids = torch.tensor([[7, 1, 7], [1, 7, 1]], device="npu")
    text = torch.randn(2, 3, 2048, device="npu", dtype=torch.bfloat16)
    visual = torch.randn(3, 2048, device="npu", dtype=text.dtype)
    actual = insert_features(ids, text, visual.split([1, 2]), 7)
    torch.testing.assert_close(actual, text.masked_scatter((ids == 7).unsqueeze(-1), visual), atol=0, rtol=0)
    with pytest.raises(ValueError, match="placeholders"):
        insert_features(ids, text, [visual[:2]], 7)


def test_vision_phase_bank_processor_limit_and_explicit_oversize_grid():
    rotary = SimpleNamespace(inv_freq=(10000**(-torch.arange(18).float() / 18)).npu())
    limit = 49152
    bank = rotary.pyasc_phases = phase_table(rotary, limit)
    for coord in (47, 48, limit - 1, limit):
        pos = torch.tensor([[coord, 1]], device="npu")
        c, s = rotary_factors(rotary, pos)
        angles = (pos.float()[:, :, None] * rotary.inv_freq).flatten(1)
        torch.testing.assert_close(c[:, :36], angles.cos(), atol=0, rtol=0)
        torch.testing.assert_close(s[:, :36], angles.sin(), atol=0, rtol=0)
        assert (rotary.pyasc_phases is bank) == (coord < limit)


@pytest.mark.parametrize(("rows", "width"), [(144, 2048), (400, 2048), (492, 2048), (8192, 2048), (1968, 256)])
def test_fp32_moment_matches_request_geometry(rows, width):
    from pyasc_qwen4.mean_rows import row_sums
    x = torch.randn(rows, width, device="npu").bfloat16()
    actual = row_sums(x)[:, 0] / width
    torch.testing.assert_close(actual, x.float().square().mean(-1), rtol=0, atol=0)


def test_residual_mean_keeps_bf16_ties_at_widely_different_exponents():
    from pyasc_qwen4.gates import mix_streams
    from pyasc_qwen4.vision_kernels import launch_rows
    torch.manual_seed(8)
    x = (torch.randn(36, 4, 2048) * torch.exp2(torch.randint(-45, 35, (36, 4, 2048)).float())).bfloat16().npu()
    out = x.new_empty((36, 2048))
    launch_rows(mix_streams, 36 * 8, x, torch.ones_like(x), out)
    torch.testing.assert_close(out, x.mean(1), rtol=0, atol=0)


def test_vision_grid_matches_bilinear_interpolation_for_concatenated_frames():
    from pyasc_qwen4.vision_grid import frame_layout, grid_features
    from transformers.vision_utils import get_vision_interpolation_indices_and_weights, get_vision_position_ids
    grid = torch.tensor([[1, 58, 6], [2, 8, 10]], device="npu")
    indices, weights, positions = grid_features(grid, 508, 48, 2)
    ix, wt = get_vision_interpolation_indices_and_weights(grid, 48, align_corners=True, spatial_merge_size=2)
    assert indices.equal(ix) and weights.equal(wt) and positions.equal(get_vision_position_ids(grid, 2))
    bounds, extent, area = frame_layout(grid, 508)
    assert bounds.tolist() == [0, 348, 428, 508] and (extent, area) == (58, 348)
    with pytest.raises(ValueError):
        frame_layout(grid, 507)


def test_large_phase_reduction_preserves_fp32_quadrants():
    from pyasc_qwen4.vision_position import fill_phase_tiles
    from pyasc_qwen4.vision_kernels import launch_rows
    freq = (10000**(-torch.arange(18).float() / 18)).npu()
    base = 126000
    table = freq.new_empty((base + 16, 2, 24))
    launch_rows(fill_phase_tiles, 1, freq, table, base, 16)
    angles = torch.arange(base, base + 16, device="npu").float()[:, None] * freq
    assert table[base:, 0, :18].equal(angles.cos())
    assert table[base:, 1, :18].equal(angles.sin())


def test_positions_for_left_padding_and_continuation_without_mask():
    from pyasc_qwen4.generation_position import initial_positions, update_positions
    model = SimpleNamespace(model=SimpleNamespace(rope_deltas=None), pyasc_update_kwargs=lambda out, kw, enc, n: kw)
    ids = torch.tensor([[0, 1, 1], [0, 0, 1]], device="npu")
    pos = initial_positions(model, ids, {"attention_mask": ids})
    expected = torch.tensor([[0, 0, 1], [0, 0, 0]], device=ids.device).expand(4, -1, -1)
    assert pos.equal(expected)
    updated = update_positions(model, {}, {"position_ids": pos}, num_new_tokens=2)["position_ids"]
    assert updated.equal(torch.cat((expected, expected[..., -1:] + 1, expected[..., -1:] + 2), -1))
    model.model.rope_deltas = ids.new_tensor([[1], [3]])
    cache = SimpleNamespace(get_seq_length=lambda: 4)
    cached = initial_positions(model, ids[:, :1], {"cache": cache})
    assert cached.equal(torch.arange(5, device=ids.device)[None, None] + model.model.rope_deltas)


def test_exact_chunk_decay():
    torch.manual_seed(23)
    g = -torch.rand(2, 32, 6, 64, device="npu")
    forward, backward, pair = decay_factors(g)
    prefix = g.cumsum(-1)
    mask = torch.ones(64, 64, dtype=torch.bool, device=g.device).triu(1)
    expected = (prefix.unsqueeze(-1) - prefix.unsqueeze(-2)).masked_fill(mask, -torch.inf).exp()
    for a, b in ((forward, prefix.exp()), (backward, (prefix[..., -1:] - prefix).exp()), (pair, expected)):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_depthwise_cube_rounding_boundary():
    # A real prefill activation is within one FP32 ULP of a BF16 midpoint.
    values = torch.tensor([-17448, -17207, 16034, 16208], dtype=torch.int16).view(torch.bfloat16)
    taps = torch.tensor([-17903, 14719, 15223, 15813], dtype=torch.int16).view(torch.bfloat16)
    x = torch.zeros(1, 64, 256, dtype=torch.bfloat16)
    weight = torch.zeros(256, 1, 4, dtype=x.dtype)
    for channel, order in enumerate(itertools.permutations(range(4))):
        x[0, 40:44, channel] = values[list(order)]
        weight[channel, 0] = taps[list(order)]
    x, weight = x.npu(), weight.npu()
    ref = torch.nn.functional.conv1d(x.transpose(1, 2), weight, padding=3, groups=256)
    expected = torch.nn.functional.silu(ref[:, :, :64]).transpose(1, 2)
    torch.testing.assert_close(cube_history(x, cube_filters(weight), 64, 1), expected, rtol=0, atol=0)


@pytest.mark.parametrize("length", [1, 129, 4101])
def test_selection_mask_ignores_missing_and_repeated_slots(length):
    from transformers.masking_utils import build_selection_mask
    ids = torch.randint(-3, length + 3, (2, 3, 2051), device="npu")
    selected = build_selection_mask(ids, length).unsqueeze(1)
    expected = torch.where(selected, 0.0, torch.finfo(torch.bfloat16).min).bfloat16()
    torch.testing.assert_close(additive_mask(ids, length), expected, atol=0, rtol=0)
