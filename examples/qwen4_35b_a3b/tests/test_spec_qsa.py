# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Causality, group compression rollback and step-0 index sharing on NPU."""

from types import SimpleNamespace

import pytest
import torch
from asc.runtime import config

from qwen4_35b_a3b.kernels.attention.paged_decode import paged_qsa_decode
from qwen4_35b_a3b.kernels.attention.paged_verify import paged_qsa_verify
from qwen4_35b_a3b.kernels.attention.qsa_mask import select_mask
from qwen4_35b_a3b.vllm_plugin.paged_qsa import AttentionPages, _index_cache, _page_spans, _paged_backend


@pytest.fixture(scope="module", autouse=True)
def setup_npu():
    config.set_platform(config.Backend.NPU, device_id=0)
    torch.manual_seed(118)


def _bf(*shape):
    return torch.randn(shape, device="npu", dtype=torch.bfloat16)


def _ids(x):
    return torch.tensor(x, device="npu", dtype=torch.int32)


def test_draft_spans():
    pages = AttentionPages(_ids([[2], [4], [3], [0]]), _ids([0, 4, 6, 7, 7]), _ids([13, 101, 1, 0]), 4, 7,
                           _ids([265, 266, 267, 268, 611, 612, 384]))
    assert _page_spans(pages) == ((0, 4, 9), (4, 6, 99), (6, 7, 0))


def test_live_builder_buffers():
    from vllm_ascend.models.qwen4_exp.qsa import AscendQSABackend

    cls = _paged_backend(AscendQSABackend).get_builder_cls()
    builder = cls.__new__(cls)
    common = SimpleNamespace(query_start_loc=_ids([0, 1, 2]), seq_lens=_ids([8, 3]), num_actual_tokens=2, num_reqs=2,
                             block_table_tensor=_ids([[2], [0]]), slot_mapping=_ids([263, -1]))
    pages = builder.build(0, common)
    from vllm_ascend.attention.attention_v1 import AscendAttentionState

    pages.attn_state = AscendAttentionState.DecodeOnly
    assert _page_spans(pages) == ((0, 1, 7), (1, 1, 0))
    remapped = builder.update_block_table(pages, _ids([[3], [4]]), _ids([392, 515]))
    common.seq_lens.copy_(_ids([9, 4]))
    builder.update_draft_decode_metadata(remapped)
    assert _page_spans(remapped) == ((0, 1, 8), (1, 2, 3))
    assert remapped.attn_state is AscendAttentionState.DecodeOnly
    assert remapped.block_table.tolist() == [[3], [4]]
    assert pages.block_table.tolist() == [[2], [0]]


@pytest.mark.parametrize("start", list(range(8, 16)) + [2047, 2048, 2049])
@pytest.mark.parametrize("q,a", [(q, a) for q in range(2, 5) for a in range(1, q + 1)] + [(1, 1)])
def test_ring_rollback(start, q, a):
    capacity = 8 if q > 1 else 4
    table = AttentionPages(_ids([[2, 1, 3, 4, 5]]))
    cache = _bf(3, capacity, 1, 140)
    raw = SimpleNamespace(key_cache=cache[..., :128], rope_position_cache=cache[..., 128:].view(torch.int64))
    bank = SimpleNamespace(kv_cache=_bf(6, 128, 1, 128))
    idx = SimpleNamespace(raw_key_cache=raw, compressed_key_cache=bank,
                          rotary_emb=SimpleNamespace(pyasc_frequencies=_bf(4096, 64)),
                          k_layernorm=SimpleNamespace(pyasc_scale=torch.ones(128, device="npu"), variance_epsilon=1e-6))
    end = start + a + 4
    key = _bf(end, 192)[:, :128]
    pos = torch.arange(end).repeat(3, 1).npu()
    pos[1] += 2
    pos[2] += 3

    def append(offset, keys, coords):
        _index_cache(idx, table, table, 0, offset, keys, coords)

    append(0, key, pos)
    expected = bank.kv_cache.clone()
    bank.kv_cache.zero_()
    cache.zero_()
    append(0, key[:start], pos[:, :start])
    append(start, torch.cat([key[start:start + a], _bf(q - a, 128)]), pos[:, start:start + q])
    append(start + a, key[start + a:], pos[:, start + a:])
    for i in range(end - min(a + 4, capacity), end):
        torch.testing.assert_close(raw.key_cache[2, i % capacity, 0].cpu(), key[i].cpu(), rtol=0, atol=0)
        torch.testing.assert_close(raw.rope_position_cache[2, i % capacity, 0].cpu(), pos[:, i].cpu())
    for r, p in enumerate(table.block_table[0].tolist()):
        length = min(128, end // 4 - r * 128)
        if length > 0:
            torch.testing.assert_close(bank.kv_cache[p, :length].cpu(), expected[p, :length].cpu(), rtol=0, atol=0)


@pytest.mark.parametrize("n", [2, 3, 4])
@pytest.mark.parametrize("start", [
    0,
    63,
    126,
    127,
    254,
    511,
    1023,
    2044,
    2046,
    2047,
    2048,
    2049,
    2050,
    2051,
    2052,
    4095,
    8191,
    8192,
    16380,
    16385,
])
def test_causal_pages(start, n):
    total = start + n
    count = (total + 127) // 128
    pages = torch.randperm(count, dtype=torch.int32).npu()
    k, v = _bf(2, count, 128, 2, 256)
    q = _bf(1, 16, n, 256)
    groups = torch.empty((n, 514), dtype=torch.int32, device="npu")
    prefix = min(n, max(0, 2048 - start))
    scores = torch.randn(1, n - prefix, total // 4, device="npu") if prefix < n else None
    target = paged_qsa_verify(q, k, v, pages, start, scores)
    got = paged_qsa_verify(q, k, v, pages, start, scores, groups=groups)
    if scores is not None:
        reuse = paged_qsa_verify(q, k, v, pages, start, groups=groups, reuse=True)
        torch.testing.assert_close(got.cpu(), reuse.cpu(), rtol=0, atol=0)
    for j in range(n):
        length = start + j + 1
        mask = None
        if j >= prefix:
            row = scores[:, j - prefix:j - prefix + 1, :length // 4]
            mask = select_mask(row, length, query_start=length - 1)[:, None]
        ref = paged_qsa_decode(q[:, :, j:j + 1], k, v, pages[None], mask, length)
        if total <= 16384:
            torch.testing.assert_close(target[:, j:j + 1].cpu(), ref.cpu(), rtol=0, atol=0)
        torch.testing.assert_close(got[:, j:j + 1].cpu(), ref.cpu(), atol=0.002, rtol=0.01)


@pytest.mark.parametrize("width", [1, 2, 3, 4])
def test_batched_verification_boundaries(width):
    from qwen4_35b_a3b.kernels.attention.paged_verify import verify_lengths

    starts = [0, 62, 127, 254, 510, 1023, 1998]
    ends = _ids([i + width for i in starts])
    pos, lengths, begin, groups = verify_lengths(ends, width)
    assert begin.tolist() == starts
    assert groups.tolist() == [(i + width) // 4 for i in starts]
    assert pos.tolist() == [i + t for i in starts for t in range(width)]
    assert lengths.tolist() == [i + 1 for i in pos.tolist()]
    n = len(pos)
    q = _bf(n, 16, 1, 256)
    pages = _ids([list(range(16))] * n)
    k, v = _bf(2, 16, 128, 2, 256)
    out = paged_qsa_decode(q, k, v, pages, None, lengths, max_length=2048)
    for i, length in enumerate(lengths.tolist()):
        ref = paged_qsa_decode(q[i:i + 1], k, v, pages[i:i + 1], None, length)
        torch.testing.assert_close(out[i:i + 1].cpu(), ref.cpu(), rtol=0, atol=0)


@pytest.mark.parametrize("boundary", [256, 512, 1024, 2048])
def test_decode_reduction_independent_of_longer_neighbor(boundary):
    # A one-step head start moves the batch into the next power-of-two bucket.
    # The shorter requests must keep the same FP32 reduction as isolated decode.
    from qwen4_35b_a3b.kernels.attention.qsa_softmax import masked_softmax

    pitch = boundary + 16
    scores = _bf(64, 16, 1, pitch)
    lengths = _ids([boundary] * 63 + [boundary + 1])
    mixed = masked_softmax(scores, None, 1 / 16, lengths, max_keys=boundary + 1)
    alone = masked_softmax(scores[:-1], None, 1 / 16, boundary)
    torch.testing.assert_close(mixed[:-1].cpu(), alone.cpu(), atol=0, rtol=0)
