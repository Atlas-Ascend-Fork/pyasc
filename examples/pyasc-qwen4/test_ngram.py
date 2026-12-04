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
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextNGramEmbedding, _build_layer_multipliers

from pyasc_qwen4.ngram import batch_hash_ids, hash_ids


@pytest.mark.parametrize("packed", [False, True])
def test_hash_ids(packed):
    torch.npu.set_device(0)
    config.set_platform(config.Backend.NPU, device_id=0)
    eos = 248044
    h = torch.tensor([[1, 2, 3, eos, 4, 5, 6, 7, 8], [eos, eos, 248319, 0, 1, 2, 3, eos, eos]]).npu()
    seq = torch.tensor([[0, 1, 1, 1, 2, 2, 2], [1, 1, 2, 2, 2, 2, 2]]).npu() if packed else None
    mult = _build_layer_multipliers(248320, 3, 0, 42).npu()
    sizes = torch.arange(10000001, 10000033, 2, device="npu")
    offsets = sizes.cumsum(0) - sizes
    actual = hash_ids(h, mult, sizes, offsets, eos, seq)
    fake = SimpleNamespace(eos_token_id=eos)
    shifts = [Qwen4MoeTextNGramEmbedding._shift_right_ignore_eos(fake, h, i, seq_idx=seq) for i in range(3)]
    pair = (shifts[0] * mult[0]) ^ (shifts[1] * mult[1])
    triple = pair ^ (shifts[2] * mult[2])
    expected = torch.cat((pair.unsqueeze(-1) % sizes[:8] + offsets[:8], triple.unsqueeze(-1) % sizes[8:] + offsets[8:]),
                         dim=-1)
    torch.testing.assert_close(actual, expected[:, 2:], rtol=0, atol=0)


def test_scheduler_batch_reorder_and_reuse():
    torch.npu.set_device(0)
    config.set_platform(config.Backend.NPU, device_id=0)
    eos = 248044
    mult = _build_layer_multipliers(248320, 3, 0, 1234).npu()
    sizes = torch.arange(10000001, 10000033, 2, device="npu")
    offsets = sizes.cumsum(0) - sizes
    steps = [
        [([eos, eos], [10, 11, 12]), ([eos, eos], [20])],
        [([eos, 20], [21]), ([eos, eos], [30, eos, 31, 32]), ([11, 12], [13])],
        [([31, 32], [33]), ([eos, eos], [10, 11, 12])],
    ]
    for requests in steps:
        ids = torch.tensor([i for _, chunk in requests for i in chunk], dtype=torch.int32, device="npu")
        starts = torch.tensor([0] + [len(chunk) for _, chunk in requests], device="npu").cumsum(0).int()
        ctx = torch.tensor([prev for prev, _ in requests], device="npu")
        expected = torch.cat([
            hash_ids(torch.tensor([prev + chunk], device="npu"), mult, sizes, offsets, eos)[0]
            for prev, chunk in requests
        ])
        torch.testing.assert_close(batch_hash_ids(ids, starts, ctx, mult, sizes, offsets, eos), expected, rtol=0,
                                   atol=0)
