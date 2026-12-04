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
from transformers.cache_utils import DynamicCache, DynamicCompressedLayer
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextQSAIndexer,
    prepare_compression_groups,
    select_compression_indices,
)

from pyasc_qwen4.qsa_index import group_scores, sparse_indices
from pyasc_qwen4.paged_qsa import paged_attention, select_paged_groups
from qsa_indexer import compress, indexer_forward


@pytest.fixture(scope="module", autouse=True)
def setup_npu():
    torch.npu.set_device(0)
    config.set_platform(config.Backend.NPU, device_id=0)


def test_group_window():
    torch.manual_seed(72)
    x = torch.randn(2, 9, 256, device="npu", dtype=torch.bfloat16)
    counts = torch.tensor([[0, 0, 1, 2, 2, 3, 4, 5, 6, 7], [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]], device="npu")
    previous = None
    for start, stop in ((0, 5), (5, 9)):
        mask = counts[:, :stop + 1]
        groups, tail, pooled = compress(x[:, start:stop].contiguous(), mask.int().contiguous(), mask, previous)
        ref, ref_tail = prepare_compression_groups(x[:, start:stop], mask, 4, previous)
        torch.testing.assert_close(groups, ref, atol=0, rtol=0)
        torch.testing.assert_close(tail, ref_tail, atol=0, rtol=0)
        previous = tail
        torch.testing.assert_close(pooled, ref[..., :128].float().mean(2).bfloat16(), atol=0, rtol=0)


@pytest.mark.parametrize("n", [1, 19, 529, 1051])
def test_sparse_selection(n):
    torch.manual_seed(110)
    q = torch.randn(2, 4, 4, 128, device="npu", dtype=torch.bfloat16)
    k = torch.randn(2, n, 128, device="npu", dtype=torch.bfloat16)
    # Include a tie across the 512-group cutoff, and two different cache lengths.
    k[1].zero_()
    mask = torch.arange(4 * n + 1, device="npu").expand(2, -1).clone()
    mask[1, -2:] = mask[1, -3:-2].clone()
    score_ref = (q.float() @ k.float().transpose(-1, -2).unsqueeze(1)).relu().sum(-2) / (128**0.5)
    torch.testing.assert_close(group_scores(q, k)[..., :n], score_ref, atol=0, rtol=0)
    ref = select_compression_indices(score_ref, mask, budget=2048, group_size=4)
    actual = sparse_indices(q, k, mask)
    # The attention mask consumes a set. The backend can reorder equal scores.
    torch.testing.assert_close(actual.sort(-1).values, ref.sort(-1).values, atol=0, rtol=0)


def test_indexer_prefill_and_cached_decode():
    torch.manual_seed(60)
    cfg = SimpleNamespace(indexer_n_heads=4, indexer_kv_heads=1, indexer_head_dim=128, indexer_budget=2048,
                          indexer_compress_ratio=4, hidden_size=128, rms_norm_eps=1e-6)
    layer = Qwen4MoeTextQSAIndexer(cfg, 0).bfloat16().npu().eval()
    layer.pyasc_q_scale = 1.0 + layer.q_layernorm.weight.float()
    layer.pyasc_k_scale = 1.0 + layer.k_layernorm.weight.float()
    native, custom = (DynamicCache() for _ in range(2))
    for cache in (native, custom):
        cache.layers.append(DynamicCompressedLayer())
    h = torch.randn(1, 15, 128, device="npu", dtype=torch.bfloat16)
    angles = torch.randn(1, 15, 64, device="npu", dtype=torch.bfloat16)
    with torch.inference_mode():
        for lo, hi in ((0, 9), (9, 10), (10, 14), (14, 15)):
            x = h[:, lo:hi]
            pos = (angles[:, lo:hi].cos(), angles[:, lo:hi].sin())
            mask = torch.arange(hi + 1, device="npu")[None]
            ref = layer(x, pos, mask, native)
            actual = indexer_forward(layer, x, pos, mask, custom)
            torch.testing.assert_close(actual.sort(-1).values, ref.sort(-1).values, atol=0, rtol=0)
            torch.testing.assert_close(custom.get_compression_tail(0), native.get_compression_tail(0), atol=0, rtol=0)
            torch.testing.assert_close(custom.layers[0].compressed_states["indexer"],
                                       native.layers[0].compressed_states["indexer"], atol=0, rtol=0)


def test_packed_compression_boundaries():
    torch.manual_seed(64)
    counts = torch.tensor([-4, -3, -2, -1, 0, 1, 2, 3, 5, 6, 7, 8, 9], device="npu")
    x = torch.randn(1, 8, 256, device="npu", dtype=torch.bfloat16)
    groups, tail, _ = compress(x, counts[None].int(), counts, None)
    ref, ref_tail = prepare_compression_groups(x, counts, 4)
    assert groups.equal(ref) and tail.equal(ref_tail)
    q = x[:, :, None, :128].expand(-1, -1, 4, -1)
    k = groups[:, :, 0, :128]
    ref_scores = (q.float() @ k.float().transpose(-1, -2).unsqueeze(1)).relu().sum(-2) / (128**0.5)
    expected = select_compression_indices(ref_scores, counts, 2048, 4)
    assert sparse_indices(q, k, counts).sort(-1).values.equal(expected.sort(-1).values)


def test_paged_mixed_decode_and_prefill():
    torch.manual_seed(112)
    # Request 0 decodes with a permuted long-context page table, request 1 prefills.
    lengths = [4101, 5]
    spans = [1, 5]
    page_size = 128
    table = torch.stack([torch.arange(32, -1, -1), torch.arange(33, 66)]).int().npu()
    start = torch.tensor([0, 1, 6], device="npu", dtype=torch.int32)
    reqs = torch.tensor([0] + [1] * 5, device="npu", dtype=torch.int32)
    pos = torch.tensor([4100, 0, 1, 2, 3, 4], device="npu", dtype=torch.int32)
    seq = torch.tensor(lengths, device="npu", dtype=torch.int32)
    random = lambda *shape: torch.randn(*shape, device="npu", dtype=torch.bfloat16)
    raw_q, ckeys = random(6, 4, 128), random(66, page_size, 1, 128)
    meta = SimpleNamespace(num_actual_tokens=6, query_start_loc=start, seq_lens=seq, block_table=table)
    ix = SimpleNamespace(compressed_key_cache=SimpleNamespace(kv_cache=ckeys), token_topk=2048, compress_ratio=4,
                         output_width=2051)
    out = torch.empty(6, 2051, device="npu", dtype=torch.int32)
    assert select_paged_groups(ix, raw_q, meta, out) is out
    keys, values = random(66, page_size, 2, 256), random(66, page_size, 2, 256)
    q = random(6, 16, 256)
    layer = SimpleNamespace(topk_indices_buffer=out)
    result = torch.empty_like(q)
    paged_attention(None, layer, q, (keys, values), meta, result, token_to_req=reqs, logical_positions=pos,
                    seq_lens=seq)
    prefix = 0
    for r, (n, span) in enumerate(zip(lengths, spans)):
        ck = ckeys[table[r].long()].reshape(-1, 128)[:n // 4]
        scores = (raw_q[prefix:prefix + span].float() @ ck.float().T).relu().sum(1)[None] / (128**.5)
        ref = select_compression_indices(scores, torch.arange(n + 1, device="npu")[None], 2048, 4)[0]
        group = out[prefix:prefix + span, :512].long()
        expanded = (group.unsqueeze(-1) * 4 + torch.arange(4, device="npu")).clamp_min(-1).flatten(1)
        expanded = torch.cat((expanded, out[prefix:prefix + span, 512:515]), 1)
        assert expanded.sort(-1).values.equal(ref.long().sort(-1).values)
        for j in range(span):
            ids = ref[j][ref[j] >= 0].sort().values.long()
            page = table[r, ids // page_size].long()
            k = keys[page, ids % page_size].repeat_interleave(8, 1).transpose(0, 1)
            v = values[page, ids % page_size].repeat_interleave(8, 1).transpose(0, 1)
            logits = q[prefix + j, :, None] @ k.transpose(-1, -2)
            expected = ((logits / 16).softmax(-1, dtype=torch.float32).bfloat16() @ v).squeeze(1)
            torch.testing.assert_close(result[prefix + j], expected, atol=.004, rtol=.016)
        prefix += span
