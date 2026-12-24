# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Check causal boundaries and shuffled physical KV pages for mixed prefill."""
import pytest
import torch
import torch_npu  # noqa: F401

import asc.runtime.config as config
from adapters.vllm_plugin.ragged_graph import build_plan
from kernels.attention.ragged_tiles import ragged_attention


@pytest.mark.parametrize(
    "counts,lengths",
    [([1, 511, 1024], [48, 1024, 1024]), ([6, 99, 104], [1024, 349, 266]), ([129, 7], [129, 391])],
)
def test_ragged_attention_matches_paged_reference(counts, lengths):
    config.set_platform(config.Backend.NPU, config.Platform("Ascend910B4"))
    rng = torch.Generator().manual_seed(918)
    decodes = int(counts[0] == 1)
    reserved = 32
    rows = sum(counts[decodes:]) + reserved
    qcap, kcap = rows + 2048, 2 * rows + 4608
    key, value = torch.randn(2, 80, 128, 8, 128, dtype=torch.bfloat16, generator=rng)
    table = torch.stack([torch.randperm(80, generator=rng)[:36] for _ in range(64)]).int()
    query = torch.randn(rows, 32, 128, dtype=torch.bfloat16, generator=rng)

    def pack(tensor):
        return tensor.reshape(80, 128, 8, 8, 16).permute(0, 2, 3, 1, 4).contiguous().npu()

    def indices(data):
        return torch.tensor(data, dtype=torch.int32, device="npu")

    tiles, tasks, bounds, scatter = build_plan(counts, lengths, decodes, reserved, rows, qcap, kcap)
    descriptors = indices([len(tiles)] + [v for tile in tiles for v in tile])
    plan = descriptors, indices(tasks), indices(bounds), indices(scatter), qcap, kcap
    result = torch.zeros(rows, 4096, dtype=query.dtype, device="npu")
    ragged_attention(query.npu(), pack(key), pack(value), table.npu(), plan, result)
    result = result.cpu().view(rows, 32, 128)
    offset = reserved
    for owner, (count, length) in enumerate(zip(counts[decodes:], lengths[decodes:]), reserved):
        pages = table[owner, :(length + 127) // 128].long()
        k, v = (t[pages].flatten(0, 1)[:length].transpose(0, 1).repeat_interleave(4, 0).float() for t in (key, value))
        mask = torch.arange(length)[None, :] <= length - count + torch.arange(count)[:, None]
        expected = torch.nn.functional.scaled_dot_product_attention(
            query[offset:offset + count].transpose(0, 1).float(), k, v, attn_mask=mask).transpose(0, 1)
        torch.testing.assert_close(result[offset:offset + count].float(), expected, atol=0.015, rtol=0.02)
        offset += count


def test_build_plan_rejects_kv_span_exceeding_uint16_dma_stride():
    assert build_plan([4096], [8192], 0, 0, 4096, 6144, 11264) is not None
    assert build_plan([4096], [8704], 0, 0, 4096, 6144, 11264) is None
