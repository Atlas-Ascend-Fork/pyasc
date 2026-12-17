# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import pytest
import torch
from asc.runtime import config
from transformers.models.qwen4_moe.modeling_qwen4_moe import l2norm

from qwen4_35b_a3b.kernels.deltanet.chunk_qk import pack_qk
from qwen4_35b_a3b.kernels.layers.text_input import gather_text


@pytest.mark.parametrize("batch,length,normalize", [(1, 1, True), (4, 63, False), (2, 235, True)])
@pytest.mark.parametrize("channels_last", [False, True])
def test_chunk_qk_layout_and_normalization(batch, length, normalize, channels_last):
    config.set_platform(config.Backend.NPU, device_id=0)
    shape = (batch, length, 8192) if channels_last else (batch, 8192, length)
    values = torch.randn(shape, dtype=torch.bfloat16, device="npu")
    if not channels_last:
        values = values.transpose(1, 2)
    query, key = [x.unflatten(-1, (16, 128)) for x in values.split((2048, 2048, 4096), -1)[:2]]
    expected = [x.repeat_interleave(2, dim=2).transpose(1, 2).float().contiguous() for x in (query, key)]
    if normalize:
        expected = [l2norm(x, dim=-1, eps=1e-6) for x in expected]
    expected[0] *= 128**-0.5
    torch.testing.assert_close(pack_qk(query, key, normalize), tuple(expected), rtol=0, atol=0)


@pytest.mark.parametrize("batch,length,pad", [(3, 1, 0), (2, 65, 17), (1, 235, 7)])
def test_text_input_table_and_padding(batch, length, pad):
    config.set_platform(config.Backend.NPU, device_id=0)
    weight = torch.randn(512, 2048, dtype=torch.bfloat16, device="npu")
    table = torch.randn(512, 128, dtype=weight.dtype, device=weight.device)
    tokens = torch.randint(0, 512, (batch, length), device=weight.device)
    positions = torch.randint(0, 512, (batch, length + 3), device=weight.device)[:, :length]
    mask = None
    if pad:
        mask = torch.ones_like(tokens, dtype=torch.int32)
        mask[0, :pad] = 0
    result = gather_text(weight, tokens, positions, mask, table, 7)
    ids = tokens if mask is None else torch.where(mask.bool(), tokens, 7)
    torch.testing.assert_close(result, (weight[tokens].repeat(1, 1, 4), table[positions].chunk(2, -1), ids), rtol=0,
                               atol=0)


@pytest.mark.parametrize("width", [64, 4160, 248320])
def test_greedy_tokens_respects_ties_and_nonfinite_logits(width):
    from qwen4_35b_a3b.kernels.sampling.greedy import greedy_tokens

    config.set_platform(config.Backend.NPU, device_id=0)
    torch.manual_seed(835)
    scores = torch.randn(6, width, device="npu", dtype=torch.bfloat16)
    scores[0, 1] = scores[0, -1] = 100
    scores[1].fill_(-float("inf"))
    scores[2, -2] = float("inf")
    scores[3, 7] = scores[3, -1] = float("nan")
    scores[4, 2] = float("inf")
    scores[4, -1] = float("nan")
    torch.testing.assert_close(greedy_tokens(scores), scores.argmax(-1), atol=0, rtol=0)


@pytest.mark.parametrize("width", [64, 4097, 8192])
def test_greedy_history_keeps_each_finished_row_padded(width):
    from qwen4_35b_a3b.kernels.sampling.greedy import greedy_tokens

    config.set_platform(config.Backend.NPU, device_id=0)
    row = torch.arange(3, device="npu")
    scores = torch.zeros(3, width, device="npu", dtype=torch.bfloat16)
    history = torch.empty(3, 4, device="npu", dtype=torch.int64)
    flags = torch.empty_like(row)
    expected = [[3, 0, 0, 0], [9, 4, 0, 0], [0, 0, 5, 3]]
    for step, winners in enumerate(((3, 9, 0), (2, 4, 0), (1, 6, 5), (7, 8, 3))):
        scores.zero_()
        scores[row, list(winners)] = 1
        result = greedy_tokens(scores, history, step, flags, (3, 4), 0)
        assert result.tolist() == [ids[step] for ids in expected]
    assert history.tolist() == expected


@pytest.mark.parametrize("width,steps", [(1, 2), (127, 1), (130, 11), (4096, 128)])
def test_token_positions_and_exclusive_counts(width, steps):
    from qwen4_35b_a3b.kernels.layers.token_positions import token_positions

    config.set_platform(config.Backend.NPU, device_id=0)
    tokens = torch.zeros(3, width, device="npu", dtype=torch.long)
    for left, shift in ((None, None), ([0, width // 2, width], [-2, 0, 1])):
        pads = None if left is None else tokens.new_tensor(left).int()
        delta = None if shift is None else tokens.new_tensor(shift)[:, None]
        counts, positions = token_positions(tokens, width + steps, pads, delta)
        mask = torch.arange(width + steps, device=tokens.device)[None] >= (0 if pads is None else pads[:, None])
        prefix = torch.nn.functional.pad(mask.expand(3, -1).long().cumsum(-1), (1, 0))
        pos = (prefix[:, 1:] - 1).masked_fill(~mask, 0)
        torch.testing.assert_close((counts, positions), (prefix, pos if delta is None else pos + delta))


@pytest.mark.parametrize("mask", [[0, 1, 1], [1, 0, 1]])
@pytest.mark.parametrize("dtype", [torch.float32, torch.uint8])
def test_binary_padding_masks_reach_pyasc_prefill(monkeypatch, mask, dtype):
    from types import SimpleNamespace
    from transformers import Qwen4MoeTextConfig
    from qwen4_35b_a3b.kernels.layers import text_input
    from qwen4_35b_a3b.model.inference import generate_tokens

    class PrefillReached(Exception):
        pass

    def check_mask(text, tokens, positions, masks, cache):
        assert masks["linear_attention"].dtype == torch.int32
        assert masks["linear_attention"].tolist() == [mask]
        raise PrefillReached

    config.set_platform(config.Backend.NPU, device_id=0)
    monkeypatch.setattr(text_input, "text_forward", check_mask)
    tokens = torch.ones(1, len(mask), device="npu", dtype=torch.int64)
    text = SimpleNamespace(config=Qwen4MoeTextConfig(eos_token_id=7), pyasc_text_rope=tokens.new_empty((32, 128)))
    model = SimpleNamespace(model=SimpleNamespace(language_model=text),
                            lm_head=SimpleNamespace(weight=tokens.new_empty(1, dtype=torch.bfloat16)),
                            generation_config=SimpleNamespace(eos_token_id=None, pad_token_id=None))
    with pytest.raises(PrefillReached):
        generate_tokens(model, {"input_ids": tokens, "attention_mask": tokens.new_tensor([mask], dtype=dtype)}, 1)
