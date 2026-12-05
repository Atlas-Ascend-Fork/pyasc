# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""A short multi-row admission must agree with a longer causal prefill."""

from types import SimpleNamespace

import asc.runtime.config as config
import pytest
import torch
import torch_npu  # noqa: F401 - registers the NPU backend with PyTorch

from adapters.vllm_plugin.attention_backend import PyAscAttentionBackend


@pytest.mark.parametrize("prefix,short,long,mask_tail", [(0, 4, 128, False), (16, 17, 195, False), (0, 47, 128, True)])
def test_short_prefill_preserves_shared_rows(prefix, short, long, mask_tail):
    config.set_platform(config.Backend.NPU, config.Platform("Ascend910B4"))
    random = torch.Generator().manual_seed(580)

    def values(*shape):
        return torch.randn(shape, generator=random).bfloat16().npu()

    pages = (prefix + long + 127) // 128
    table = torch.randperm(pages, generator=random).int().npu().view(1, pages)
    cache = values(2, pages, 128, 8, 128)
    packed, qw, kw, rope = values(long, 6144), values(128), values(128), values(prefix + long, 128)

    def first_rows(count):
        positions = torch.arange(prefix, prefix + count, device="npu")
        slots = table[0, positions // 128].long() * 128 + positions % 128
        if mask_tail:
            slots[short:] = -1
        meta = SimpleNamespace(num_actual_tokens=count, max_query_len=count, num_prefills=1,
                               actual_seq_lengths_q=[count], seq_lens_list=[prefix + count], slot_mapping=slots,
                               block_tables=table)
        kv = cache.clone()
        output = packed.new_empty(count, 4096)
        PyAscAttentionBackend.forward_packed(packed[:count], positions, qw, kw, rope, kv, meta, output)
        logical = torch.arange(prefix + short, device="npu")
        token_major = kv.view(2, pages, 8, 8, 128, 16).permute(0, 1, 4, 2, 3, 5)
        shared_kv = token_major[:, table[0, logical // 128].long(), logical % 128]
        return output[:short], kv if mask_tail else shared_kv

    short_out, short_kv = first_rows(short)
    long_out, long_kv = first_rows(long)
    assert torch.equal(short_kv, long_kv)
    assert torch.equal(short_out, long_out)


def test_verified_decode_keeps_single_row_attention_splits_on_wide_tables():
    config.set_platform(config.Backend.NPU, config.Platform("Ascend910B4"))
    rng = torch.Generator().manual_seed(751)

    def values(*shape):
        return torch.randn(shape, dtype=torch.bfloat16, generator=rng).npu()

    pages = 65
    table = torch.randperm(pages, generator=rng).int().npu().view(1, -1)
    pos = torch.arange(8192, 8195, device="npu")
    slots = table[0, pos // 128].long() * 128 + pos % 128
    packed = values(3, 6144)
    qw, kw, rope = values(128), values(128), values(pages * 128, 128)
    cache = values(2, pages, 128, 8, 128)
    expected_kv = cache.clone()

    def decode(rows, kv, verified):
        count = len(pos[rows])
        meta = SimpleNamespace(num_actual_tokens=count, max_query_len=1, num_prefills=0, slot_mapping=slots[rows],
                               block_tables=table.expand(count, -1).contiguous())
        output = packed.new_empty(count, 4096)
        PyAscAttentionBackend.forward_packed(packed[rows], pos[rows], qw, kw, rope, kv, meta, output,
                                             one_row_partitions=verified)
        return output

    expected = torch.cat([decode(slice(i, i + 1), expected_kv, False) for i in range(3)])
    assert torch.equal(decode(slice(None), cache, True), expected)
    assert torch.equal(cache, expected_kv)
