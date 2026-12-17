# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Exercise engine cache layouts independently of a vLLM installation."""

import weakref

import pytest
import torch
from asc.runtime import config
from qwen4_35b_a3b.kernels.attention.packed_rope import packed_angles
from qwen4_35b_a3b.kernels.attention.paged_rows import batch_page_rows, page_rows
from qwen4_35b_a3b.kernels.deltanet.paged_recurrent import state_rows, decode_conv
from qwen4_35b_a3b.kernels.deltanet.delta_conv import cached_conv
from qwen4_35b_a3b.kernels.deltanet.conv_window import paged_window
from qwen4_35b_a3b.kernels.runtime.decode_graph import copy_state_pages, replay_tail
from qwen4_35b_a3b.kernels.deltanet.recurrent import recurrent
from qwen4_35b_a3b.kernels.layers.embedding import expand_streams, lexical_history, token_rows
from qwen4_35b_a3b.kernels.layers.ple_gate import add_residual
from qwen4_35b_a3b.kernels.attention.index_cache import join_index_rows
from qwen4_35b_a3b.kernels.deltanet.sequence_conv import convolve_sequence
from qwen4_35b_a3b.kernels.deltanet.sequence_cube import diagonal_taps
from qwen4_35b_a3b.kernels.attention.qsa_product import attention_product
from qwen4_35b_a3b.kernels.attention.qsa_forward import cube_attention
from qwen4_35b_a3b.kernels.linear.routed_projection import _plan
from qwen4_35b_a3b.kernels.vision.media_input import merge_packed_media
from qwen4_35b_a3b.kernels.linear.vision_projection import normalize_pixels, product
from qwen4_35b_a3b.vllm_plugin.paged_delta import run_requests


@pytest.fixture(scope="module", autouse=True)
def setup_npu():
    torch.npu.set_device(0)
    config.set_platform(config.Backend.NPU, device_id=0)


@pytest.mark.parametrize("dtype,width", [(torch.bfloat16, 512), (torch.int64, 3)])
def test_scattered_pages(dtype, width):
    bank = torch.empty_strided((5, 8, 1, width), (8 * (width + 16) + 64, width + 16, width, 1), device="npu",
                               dtype=dtype)
    pages = torch.tensor([3, 1, 4], dtype=torch.int32, device="npu")
    values = torch.arange(19 * width, dtype=torch.int64).reshape(19, 1, width).to(dtype).npu()
    page_rows(bank, pages, 3, 19, values)
    torch.testing.assert_close(page_rows(bank, pages, 3, 19).cpu(), values.cpu(), atol=0, rtol=0)
    page_rows(bank, pages, 7, 3, values[:3], circular=True)
    torch.testing.assert_close(page_rows(bank, pages, 7, 3, circular=True).cpu(), values[:3].cpu(), atol=0, rtol=0)


@pytest.mark.parametrize("length", [1, 16, 17, 65, 1025])
def test_batched_decode_pages(length):
    from qwen4_35b_a3b.kernels.attention.paged_decode import append_decode_kv

    gen = torch.Generator().manual_seed(42)
    batch, page_size = 3, 32
    count = (length + page_size - 1) // page_size
    mapping = torch.randperm(batch * count, generator=gen).reshape(batch, count)
    shape = (batch * count, page_size, 2, 256)
    new = torch.randn(batch, 4, 256, generator=gen, dtype=torch.bfloat16).npu()
    caches = []
    reference = []
    for tensor in (new[:, :2], new[:, 2:]):
        src = torch.randn(shape, generator=gen, dtype=torch.bfloat16)
        cache = torch.empty_strided(shape, (page_size * 544 + 64, 544, 256, 1), device="npu", dtype=src.dtype)
        cache.copy_(src)
        src[mapping[:, -1], (length - 1) % page_size] = tensor.cpu()
        reference.append(src)
        caches.append(cache)
    append_decode_kv(*caches, mapping.int().npu(), new[:, :2], new[:, 2:], length - 1)
    for cache, expected in zip(caches, reference, strict=True):
        torch.testing.assert_close(cache.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("page_size,count,width,widen", [(8, 18, 128, True), (48, 197, 128, True),
                                                         (128, 501, 512, False)])
def test_strided_page_reads(page_size, count, width, widen):
    gen = torch.Generator().manual_seed(7)
    rows = torch.randn((6, page_size, width), dtype=torch.bfloat16, generator=gen)
    stride = width + 32
    bank = torch.empty_strided(rows.shape, (page_size * stride + 32, stride, 1), dtype=rows.dtype, device="npu")
    bank.copy_(rows)
    pages = torch.tensor([3, 1, 4, 0, 5, 2], dtype=torch.int32)
    got = page_rows(bank, pages.npu(), 3, count, widen=widen)
    expected = rows[pages.long()].flatten(0, 1)[3:3 + count]
    torch.testing.assert_close(got.cpu(), expected.float() if widen else expected, atol=0, rtol=0)


def test_compact_qsa_requires_cache_coverage():
    from qwen4_35b_a3b.kernels.attention.sparse_cube import supports_compact_qsa

    start = 32769
    query = torch.empty((1, 16, 5, 256), device="meta", dtype=torch.bfloat16)
    end = start + query.size(2)
    logical = query.new_empty((1, 2, end, 256))
    assert supports_compact_qsa(query, logical, logical, start, 1 / 16)
    short = logical[:, :, :-1]
    assert not supports_compact_qsa(query, short, short, start, 1 / 16)

    cache = query.new_empty(((end + 127) // 128, 128, 2, 256))
    pages = torch.empty(cache.size(0), device="meta", dtype=torch.int32)
    assert supports_compact_qsa(query, cache, cache, start, 1 / 16, pages)
    assert not supports_compact_qsa(query, cache, cache, start, 1 / 16, pages[:-1])
    assert not supports_compact_qsa(query, cache, cache, start, 1 / 16, pages.float())


@pytest.mark.parametrize("queries,start", [(5, 32769), (33, 32769), (56, 16385)])
def test_compact_qsa_reads_only_selected_logical_and_paged_keys(queries, start):
    from qwen4_35b_a3b.kernels.attention.qsa_mask import select_mask
    from qwen4_35b_a3b.kernels.attention.sparse_cube import compact_qsa

    torch.manual_seed(207)
    page_size = 32
    length = start + queries
    page_count = (length + page_size - 1) // page_size
    pages = torch.randperm(page_count, dtype=torch.int32, device="npu")
    caches = []
    logical = []
    for _ in range(2):
        storage = torch.randn((page_count, page_size, 544), device="npu", dtype=torch.bfloat16)
        cache = storage[..., :512].view(page_count, page_size, 2, 256)
        caches.append(cache)
        logical.append(cache[pages.long()].reshape(-1, 2, 256)[:length].transpose(0, 1)[None])
    query = torch.randn((1, 16, queries + 2, 256), dtype=torch.bfloat16, device="npu")[:, :, 1:-1]
    scores = torch.randn((1, queries, length // 4), device="npu")
    dense_mask = select_mask(scores, length, query_start=start)[:, None]
    reference, _ = cube_attention(query, *logical, dense_mask, 1 / 16, 16, contiguous_output=False)
    compact = compact_qsa(query, *logical, scores, start)
    paged = compact_qsa(query, *caches, scores, start, pages)
    torch.testing.assert_close(paged, compact, rtol=0, atol=0)
    torch.testing.assert_close(compact, reference, rtol=1e-2, atol=2e-3)
    cos = torch.nn.functional.cosine_similarity(compact.float().flatten(), reference.float().flatten(), dim=0)
    assert cos.item() >= 0.9999


@pytest.mark.parametrize("batch,axes,cached", [(4, 0, False), (1, 1, False), (1, 1, True), (1, 3, True)])
def test_partial_index_group_with_strided_rows(batch, axes, cached):
    old = torch.randn(batch, 3, 192, dtype=torch.bfloat16).npu()[:, :, 32:160]
    keys = torch.randn(batch, 7, 256, dtype=torch.bfloat16).npu()[:, :, 128:]
    pos = torch.arange(axes * 14, dtype=torch.int32).reshape(axes, 14).npu()[:, ::2] if axes else None
    prior = torch.arange(9).reshape(3, 3).npu().T if cached else None
    joined, positions = join_index_rows(old, keys, pos, prior, start=41)
    torch.testing.assert_close(joined.cpu(), torch.cat((old.cpu(), keys.cpu()), dim=1), atol=0, rtol=0)
    if axes:
        prefix = prior.cpu() if cached else torch.arange(38, 41).expand(3, 3)
        expected = torch.cat((prefix, pos.cpu().expand(3, -1)), dim=1)
        torch.testing.assert_close(positions.cpu(), expected, atol=0, rtol=0)
    else:
        assert positions is None


@pytest.mark.parametrize("positions", [False, True])
def test_batched_strided_writes(positions):
    mapping = torch.tensor([[3, 1], [2, 0]], dtype=torch.int32).npu()
    if positions:
        cache = torch.zeros(4, 16, 3, dtype=torch.int64, device="npu")
        rows = torch.arange(3 * 2 * 5, device="npu", dtype=torch.int64).view(3, 2, 5).permute(1, 2, 0)
    else:
        cache = torch.zeros(4, 16, 2, 256, dtype=torch.bfloat16, device="npu")
        rows = torch.randn(2, 2, 5, 256, dtype=torch.bfloat16).npu().transpose(1, 2)
    batch_page_rows(cache, mapping, 14, 5, rows)
    got = batch_page_rows(cache, mapping, 14, 5)
    torch.testing.assert_close(got.cpu(), rows.cpu(), rtol=0, atol=0)


@pytest.mark.parametrize("axes", [1, 3])
def test_packed_rotary_angles(axes):
    generator = torch.Generator().manual_seed(212)
    table = torch.randn(100, 64, generator=generator, dtype=torch.bfloat16)
    pos = torch.randint(100, (axes, 12), generator=generator)
    result = packed_angles(table.npu(), pos.npu()[:, ::2])
    lanes = torch.arange(32)
    selected = pos[:, ::2].T[:, lanes % axes]
    for out, start in zip(result, (0, 32), strict=True):
        gold = table[selected, lanes + start].repeat(1, 2)
        torch.testing.assert_close(out[0].cpu(), gold, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_recurrent_slots(dtype):
    generator = torch.Generator().manual_seed(212)
    slots = torch.tensor([2, 1], dtype=torch.int32).npu()
    gold = torch.randn(3, 32, 128, 128, dtype=dtype, generator=generator)
    storage = torch.empty_strided(gold.shape, (540672, 16384, 128, 1), dtype=dtype, device="npu")
    storage.copy_(gold)
    actual = state_rows(storage, slots)
    torch.testing.assert_close(actual.cpu(), gold[[2, 1]].transpose(-1, -2).float(), rtol=0, atol=0)
    values = actual.mul(0.75)
    state_rows(storage, slots, values)
    gold[[2, 1]] = values.cpu().transpose(-1, -2).to(dtype)
    torch.testing.assert_close(storage.cpu(), gold, rtol=0, atol=0)


def test_decode_state_with_reordered_slots():
    generator = torch.Generator().manual_seed(431)
    raw = torch.randn(5, 3, 8192, generator=generator, dtype=torch.bfloat16)
    weights = torch.randn(8192, 1, 4, generator=generator, dtype=torch.bfloat16).npu()
    slots = torch.tensor([3, 1], dtype=torch.int32)
    x = torch.randn(2, 8192, generator=generator, dtype=torch.bfloat16).npu()
    prior = torch.cat((torch.zeros_like(raw[:2, :1]), raw[slots.long()]), dim=1).transpose(1, 2).contiguous().npu()
    golden = cached_conv(x, prior, weights)
    store = raw.npu()
    actual = decode_conv(x, store, slots.npu(), weights[:, 0].T.contiguous())
    torch.testing.assert_close(actual.cpu(), golden.cpu(), rtol=0, atol=0)
    raw[slots.long()] = torch.cat((raw[slots.long(), 1:], x.cpu()[:, None]), dim=1)
    torch.testing.assert_close(store.cpu(), raw, rtol=0, atol=0)


def test_dilated_paged_decode():
    gen = torch.Generator().manual_seed(112)
    history = torch.randn(4, 9, 8192, dtype=torch.bfloat16, generator=gen)
    x = torch.randn(2, 8192, dtype=torch.bfloat16, generator=gen).npu()
    taps = torch.randn(4, 8192, dtype=torch.bfloat16, generator=gen).npu()
    slots = torch.tensor([3, 1], dtype=torch.int32)
    window = torch.cat((history[slots.long()], x.cpu()[:, None]), dim=1)
    expected = convolve_sequence(window.npu().transpose(1, 2), taps, 1, 3)[:, :, 0]
    pages = history.npu()
    actual = decode_conv(x, pages, slots.npu(), taps, 3)
    torch.testing.assert_close(actual.cpu(), expected.cpu(), atol=0, rtol=0)
    history[slots.long()] = window[:, 1:]
    torch.testing.assert_close(pages.cpu(), history, atol=0, rtol=0)


@pytest.mark.parametrize("n", [1, 4, 8])
@pytest.mark.parametrize("dilation", [1, 3])
def test_paged_conv_residual(n, dilation):
    rng = torch.Generator().manual_seed(941 + n)

    def tensor(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16, generator=rng).npu()

    width, history = 8192, 3 * dilation
    old = tensor(n + 2, history + 1, width)
    new = old.clone()
    base = tensor(n, width + 16)[:, :width]
    gated, taps = tensor(n, width), tensor(4, width)
    for offset in (1, 0, 2):
        slots = (torch.arange(n - 1, -1, -1, dtype=torch.int32) + offset).npu()
        x = tensor(n, width)
        conv = decode_conv(x, old[:, 1:], slots, taps, dilation)
        expected = add_residual(base, gated, conv)
        actual = decode_conv(x, new[:, 1:], slots, taps, dilation, residual=(base, gated))
        assert torch.equal(actual, expected)
        assert torch.equal(new, old)


@pytest.mark.parametrize("live", [0, 3, 17])
def test_packed_lexical_history(live):
    history = torch.arange(19 * 9, dtype=torch.int32).view(19, 9)
    ends = torch.arange(19, dtype=torch.int32) % 10
    order = torch.arange(18, -1, -1, dtype=torch.int32)
    result = torch.empty(19, 2, device="npu", dtype=torch.int32)
    lexical_history(history.npu(), ends.npu(), order.npu(), live, result, 248000)
    expected = torch.full((19, 2), 248000, dtype=torch.int32)
    for i, slot in enumerate(order[:live]):
        n = min(2, int(ends[slot]))
        if n:
            expected[i, -n:] = history[slot, ends[slot] - n:ends[slot]]
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.uint8, torch.float32, torch.bfloat16])
def test_checkpoint_pixel_normalization(dtype):
    raw = torch.arange(256, dtype=torch.int32).repeat(18).reshape(3, 1536).to(dtype)
    expected = ((raw.float() - 127.5) / 127.5).bfloat16()
    torch.testing.assert_close(normalize_pixels(raw.npu()).cpu(), expected, atol=0, rtol=0)


@pytest.mark.parametrize("halo,warm", [(3, False), (3, True), (9, False), (9, True)])
@pytest.mark.parametrize("length", [1, 7, 17])
def test_prefill_history_from_page(halo, warm, length):
    g = torch.Generator().manual_seed(33)
    x = torch.randn(length, 12288, dtype=torch.bfloat16, generator=g)[:, :8192]
    past = torch.randn(halo, 8192, dtype=torch.bfloat16, generator=g)
    cache = past.npu()
    got = paged_window(x.npu(), cache, warm, update=True)
    expected = torch.cat((past if warm else torch.zeros_like(past), x))
    torch.testing.assert_close(got.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(cache.cpu(), expected[-halo:], rtol=0, atol=0)


@pytest.mark.parametrize("offset", [2, 5])
def test_prefill_checkpoint_writes_the_matching_convolution_history(offset):
    gen = torch.Generator().manual_seed(43)
    x = torch.randn(5, 8192, dtype=torch.bfloat16, generator=gen)
    bank = torch.randn(4, 5, 8192, dtype=torch.bfloat16, generator=gen)
    expected = bank.clone()
    window = torch.cat((bank[1, :3], x))
    expected[1, :3] = window[-3:]
    expected[3, :3] = window[offset:offset + 3]
    cache = bank.npu()
    state = torch.zeros(4, 32, 128, 128, dtype=torch.bfloat16, device="npu")
    taps = diagonal_taps(torch.randn(8192, 4, dtype=torch.bfloat16, generator=gen).npu())
    g = -torch.rand(5, 32, generator=gen).npu()
    beta = torch.rand(5, 32, dtype=torch.bfloat16, generator=gen).npu()
    output = beta.new_empty((5, 32, 128))
    run_requests(x.npu(), g, beta, taps, output, cache, state, [0, 5], [1], [True],
                 device_slots=torch.tensor([1], dtype=torch.int32, device="npu"), checkpoints=[(offset, 3)],
                 checkpoint_slots=torch.tensor([3], dtype=torch.int32, device="npu"))
    torch.testing.assert_close(cache.cpu(), expected, rtol=0, atol=0)


def test_four_stream_input():
    weights = torch.randn(19, 2048, dtype=torch.bfloat16)
    ids = torch.tensor([4, 12, 18, 4])
    expected = weights[ids].repeat(1, 4)
    for got in (token_rows(weights.npu(), ids.npu(), 4), expand_streams(weights[ids].npu())):
        torch.testing.assert_close(got.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("slot_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("batch", [2, 3, 8, 16])
def test_decode_graph_replays_the_current_pages_once(slot_dtype, batch):
    layer = torch.nn.Module()
    gen = torch.Generator().manual_seed(109)
    pages = torch.randn(batch + 4, 3, 8192, dtype=torch.bfloat16, generator=gen).npu()
    reference = pages.clone()
    taps = torch.randn(4, 8192, dtype=torch.bfloat16, generator=gen).npu()

    def step(_, hidden, update, gates, slots):
        return decode_conv(hidden.view(batch, 8192), pages, slots, taps)

    for _ in range(3):
        x = torch.randn(batch, 8192, dtype=torch.bfloat16, generator=gen).npu()
        update = x.new_zeros((batch, 2048))
        gates = x.new_zeros((batch, 4))
        ids = torch.randperm(len(pages), generator=gen)[:batch].to(slot_dtype)
        slots = torch.stack((ids, torch.zeros_like(ids)), dim=1).npu()[:, 0]
        expected = decode_conv(x, reference, slots, taps)
        got = replay_tail(layer, step, x, update, gates, slots=slots, state_pages=(pages, ))
        torch.testing.assert_close(got.cpu(), expected.cpu(), rtol=0, atol=0)
        torch.testing.assert_close(pages.cpu(), reference.cpu(), rtol=0, atol=0)


def test_decode_graph_retains_evicted_cube_tiling():
    layer = torch.nn.Module()
    weight = torch.randn(1, 64, 2048, dtype=torch.bfloat16).npu()
    base = weight.new_zeros((1, 8192))
    gate = weight.new_zeros((1, 4))
    descriptors = []

    def step(_, hidden, update, gates):
        stream = torch.npu.current_stream(update.device)
        _, blob = _plan(64, 2048, 16, 28, update.device, stream.stream_id, biased=False, transpose_b=True)
        descriptors.append(weakref.ref(blob))
        return product(update[None], weight)

    for value in (1, 2):
        x = weight.new_full((1, 2048), value)
        got = replay_tail(layer, step, base, x, gate)
        torch.testing.assert_close(got.cpu(), product(x[None], weight).cpu(), rtol=0, atol=0)
        _plan.cache_clear()
        assert descriptors[-1]() is not None


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_graph_state_backup_preserves_other_pages(dtype):
    bank = torch.randn(7, 4, 2112, dtype=dtype).npu()
    page = bank[:, :3, :2057]
    original = bank.cpu()
    slots = torch.tensor([5, 1, 3], dtype=torch.int32).npu()
    saved = copy_state_pages(page, slots)
    page.fill_(0)
    copy_state_pages(page, slots, saved)
    expected = original.clone()
    expected[:, :3, :2057] = 0
    expected[[5, 1, 3], :3, :2057] = original[[5, 1, 3], :3, :2057]
    torch.testing.assert_close(bank.cpu(), expected, atol=0, rtol=0)


@pytest.mark.parametrize("length", [17, 257, 1024, 4097])
def test_qsa_cube_reads_token_major_pages(length):
    g = torch.Generator().manual_seed(29)
    pitch = (length + 15) // 16 * 16
    kv = torch.randn(length, 2, 256, dtype=torch.bfloat16, generator=g).npu().transpose(0, 1)
    for scores, width in ((True, 256), (False, pitch)):
        x = torch.randn(4, 3, width + 16, dtype=torch.bfloat16, generator=g).npu()[:, :, :width]
        expected = attention_product(x.contiguous(), kv.contiguous(), scores=scores)
        actual = attention_product(x, kv, scores=scores)
        end = length if scores else 256
        torch.testing.assert_close(actual[..., :end].cpu(), expected[..., :end].cpu(), rtol=0, atol=0)


@pytest.mark.parametrize("batch,length", [(1, 17), (1, 257), (2, 31)])
def test_qsa_reads_packed_request_heads(batch, length):
    gen = torch.Generator().manual_seed(91)
    q = torch.randn(batch, 16, length + 23, 256, dtype=torch.bfloat16, generator=gen).npu()[:, :, 11:11 + length]
    k, v = (torch.randn(batch, 2, length + 7, 256, dtype=torch.bfloat16, generator=gen).npu() for _ in range(2))
    expected = cube_attention(q.contiguous(), k, v, None, 1 / 16, 2 * batch)
    actual = cube_attention(q, k, v, None, 1 / 16, 2 * batch)
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a.cpu(), b.cpu(), rtol=0, atol=0)


@pytest.mark.parametrize("mask_device", ["cpu", "npu"])
def test_multimodal_placements_across_tiles(mask_device):
    g = torch.Generator().manual_seed(9)
    ids = torch.randint(19, (331, ), generator=g)
    mask = torch.arange(len(ids)) % 5 == 2
    table = torch.randn(19, 2048, dtype=torch.bfloat16, generator=g)
    patches = torch.randn(int(mask.sum()), 2048, dtype=torch.bfloat16, generator=g)
    expected = table[ids]
    expected[mask] = patches
    ids[mask] = -1
    result = merge_packed_media(table.npu(), ids.npu(), mask.to(mask_device), [p.npu() for p in patches.split(23)])
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_fused_paged_recurrence(dtype):
    gen = torch.Generator().manual_seed(256)
    slots = torch.tensor([3, 0, 1, 0], dtype=torch.int32).npu()[::2]
    gold = torch.randn(5, 32, 128, 128, dtype=dtype, generator=gen)
    store = torch.empty_strided(gold.shape, (540672, 16384, 128, 1), dtype=dtype, device="npu")
    store.copy_(gold)
    q, k, v = [torch.randn(2, 1, h, 128, dtype=torch.bfloat16, generator=gen).npu() for h in (16, 16, 32)]
    g = -torch.rand(2, 1, 32, generator=gen).npu()
    beta = torch.rand(2, 1, 32, generator=gen, dtype=torch.bfloat16).npu()
    prior = state_rows(store, slots)
    expected, updated = recurrent(q, k, v, g, beta, prior)
    out = torch.empty_like(v)
    recurrent(q, k, v, g, beta, store, slots=slots, out=out)
    torch.testing.assert_close(out.cpu(), expected.cpu(), rtol=1e-3, atol=1e-3)
    gold[[3, 1]] = updated.cpu().transpose(-1, -2).to(dtype)
    tol = 1e-5 if dtype == torch.float32 else 1e-2
    torch.testing.assert_close(store.cpu(), gold, rtol=tol, atol=tol)


@pytest.mark.parametrize("length", [17, 257, 1024])
def test_paged_qsa_decode_matches_reference(length):
    from qwen4_35b_a3b.kernels.attention.paged_decode import append_decode_kv, paged_qsa_decode

    gen = torch.Generator().manual_seed(314 + length)
    batch, page_size = 4, 32
    count = (length + page_size - 1) // page_size
    pages = torch.randperm(batch * count, generator=gen).reshape(batch, count).int().npu()
    q = torch.randn((batch, 16, 1, 256), dtype=torch.bfloat16, generator=gen).npu()
    new_k = torch.randn((batch, 2, 256), dtype=torch.bfloat16, generator=gen).npu()
    new_v = torch.randn((batch, 2, 256), dtype=torch.bfloat16, generator=gen).npu()
    kcache = torch.randn((batch * count, page_size, 2, 256), dtype=torch.bfloat16, generator=gen).npu() * 0.1
    vcache = torch.randn((batch * count, page_size, 2, 256), dtype=torch.bfloat16, generator=gen).npu() * 0.1
    kcache_ref = kcache.clone()
    vcache_ref = vcache.clone()
    # Build the dense reference independently of the paged append kernel.
    for cache, new in ((kcache_ref, new_k), (vcache_ref, new_v)):
        cache[pages[:, -1].long(), (length - 1) % page_size] = new
    keys, values = (cache[pages.long()].reshape(batch, -1, 2, 256)[:, :length].transpose(1, 2)
                    for cache in (kcache_ref, vcache_ref))
    expected, _ = cube_attention(q, keys, values, None, 1 / 16, 2 * batch, contiguous_output=False)
    append_decode_kv(kcache, vcache, pages, new_k, new_v, length - 1)
    actual = paged_qsa_decode(q, kcache, vcache, pages, None, length)
    torch.testing.assert_close(kcache.cpu(), kcache_ref.cpu(), rtol=0, atol=0)
    torch.testing.assert_close(vcache.cpu(), vcache_ref.cpu(), rtol=0, atol=0)
    torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)


def test_paged_qsa_decode_varlen_matches_reference():
    from qwen4_35b_a3b.kernels.attention.paged_decode import append_decode_kv, paged_qsa_decode

    gen = torch.Generator().manual_seed(2718)
    lengths = [17, 64, 129, 257, 512, 777, 1024, 1537]
    batch, page_size, max_len = len(lengths), 128, max(lengths)
    count = (max_len + page_size - 1) // page_size
    pages = torch.randperm(batch * count, generator=gen).reshape(batch, count).int().npu()
    q = torch.randn((batch, 16, 1, 256), dtype=torch.bfloat16, generator=gen).npu() * 0.1
    new_k = torch.randn((batch, 2, 256), dtype=torch.bfloat16, generator=gen).npu() * 0.1
    new_v = torch.randn((batch, 2, 256), dtype=torch.bfloat16, generator=gen).npu() * 0.1
    kcache = torch.randn((batch * count, page_size, 2, 256), dtype=torch.bfloat16, generator=gen).npu() * 0.1
    vcache = torch.randn((batch * count, page_size, 2, 256), dtype=torch.bfloat16, generator=gen).npu() * 0.1
    starts_t = torch.tensor([n - 1 for n in lengths], dtype=torch.int32, device="npu")
    append_decode_kv(kcache, vcache, pages, new_k, new_v, starts_t)
    actual = paged_qsa_decode(q, kcache, vcache, pages, None, starts_t + 1, max_length=max_len)
    for row, length in enumerate(lengths):
        keys = page_rows(kcache, pages[row], 0, length).transpose(0, 1)[None]
        values = page_rows(vcache, pages[row], 0, length).transpose(0, 1)[None]
        expected, _ = cube_attention(q[row:row + 1], keys, values, None, 1 / 16, 2, contiguous_output=False)
        torch.testing.assert_close(actual[row:row + 1].cpu(), expected.cpu(), rtol=0, atol=0)


def test_paged_qsa_decode_varlen_sparse_matches_reference():
    from qwen4_35b_a3b.kernels.attention.index_score import index_scores
    from qwen4_35b_a3b.kernels.attention.paged_decode import append_decode_kv, paged_qsa_decode
    from qwen4_35b_a3b.kernels.attention.qsa_mask import select_mask

    gen = torch.Generator().manual_seed(31415)
    lengths = [512, 2048, 2049, 4097, 6145]
    batch, page_size, max_len = len(lengths), 128, max(lengths)
    count = (max_len + page_size - 1) // page_size
    pages = torch.randperm(batch * count, generator=gen).reshape(batch, count).int().npu()
    comp_page_size = 32
    comp_max = max_len // 4
    comp_count = (comp_max + comp_page_size - 1) // comp_page_size
    comp_pages = torch.randperm(batch * comp_count, generator=gen).reshape(batch, comp_count).int()
    # Poison unallocated tail slots to prove varlen bank read never touches them.
    for row, length in enumerate(lengths):
        used = ((length // 4) + comp_page_size - 1) // comp_page_size
        comp_pages[row, used:] = -999999
    comp_pages = comp_pages.npu()
    q = torch.randn((batch, 16, 1, 256), dtype=torch.bfloat16, generator=gen).npu() * 0.1
    new_k = torch.randn((batch, 2, 256), dtype=torch.bfloat16, generator=gen).npu() * 0.1
    new_v = torch.randn((batch, 2, 256), dtype=torch.bfloat16, generator=gen).npu() * 0.1
    kcache = torch.randn((batch * count, page_size, 2, 256), dtype=torch.bfloat16, generator=gen).npu() * 0.1
    vcache = torch.randn((batch * count, page_size, 2, 256), dtype=torch.bfloat16, generator=gen).npu() * 0.1
    comp_cache = torch.randn((batch * comp_count, comp_page_size, 1, 128), dtype=torch.bfloat16, generator=gen).npu()
    queries = torch.randn((batch, 1, 4, 128), dtype=torch.float32, generator=gen).npu()
    starts_t = torch.tensor([n - 1 for n in lengths], dtype=torch.int32, device="npu")
    lengths_t = starts_t + 1
    append_decode_kv(kcache, vcache, pages, new_k, new_v, starts_t)
    bank = batch_page_rows(comp_cache, comp_pages, 0, comp_max, widen=True,
                           lengths=lengths_t // 4).reshape(batch, -1, 128)
    mask = select_mask(index_scores(queries, bank), max_len, query_start=starts_t)[:, None]
    actual = paged_qsa_decode(q, kcache, vcache, pages, mask, lengths_t, max_length=max_len)
    for row, length in enumerate(lengths):
        ref_mask = None
        if length > 2048:
            ref_bank = page_rows(comp_cache, comp_pages[row], 0, length // 4, widen=True).reshape(1, -1, 128)
            ref_mask = select_mask(index_scores(queries[row:row + 1], ref_bank), length, query_start=length - 1)[:,
                                                                                                                 None]
        expected = paged_qsa_decode(q[row:row + 1], kcache, vcache, pages[row:row + 1], ref_mask, length)
        torch.testing.assert_close(actual[row:row + 1].cpu(), expected.cpu(), rtol=0, atol=0)


@pytest.mark.parametrize("groups,kv_groups,rows,keys,strided_q", [
    (2, 2, 256, 256, False),
    (16, 2, 33, 257, True),
    (16, 2, 256, 1024, False),
])
def test_qsa_qk_cube_matches_reference_across_gqa_and_strided(groups, kv_groups, rows, keys, strided_q):
    from qwen4_35b_a3b.kernels.attention.qsa_product import attention_product

    torch.manual_seed(4111 + rows + keys)
    if strided_q:
        q = (torch.randn((groups, rows, 512), dtype=torch.bfloat16, device="npu") * 0.1)[..., :256]
    else:
        q = torch.randn((groups, rows, 256), dtype=torch.bfloat16, device="npu") * 0.1
    k = torch.randn((kv_groups, keys, 256), dtype=torch.bfloat16, device="npu") * 0.1
    got = attention_product(q, k, scores=True)[..., :keys]
    k_rep = k.repeat_interleave(groups // kv_groups, dim=0)
    ref = torch.bmm(q.float(), k_rep.float().transpose(1, 2)).to(torch.bfloat16)
    torch.testing.assert_close(got, ref, rtol=1e-2, atol=8e-3)


def test_gather_decode_starts_and_bucketed_replay_batch32():
    from qwen4_35b_a3b.kernels.attention.paged_decode import gather_decode_starts

    computed = torch.tensor([11, 2050, 4096, 77, 513, 1024], dtype=torch.int32, device="npu")
    mapping = torch.tensor([5, 2, 0, 4], dtype=torch.int32, device="npu")
    starts_t, lengths_t, comp_t = gather_decode_starts(computed, mapping, 4)
    expected_starts = computed[mapping.long()]
    torch.testing.assert_close(starts_t, expected_starts, rtol=0, atol=0)
    torch.testing.assert_close(lengths_t, expected_starts + 1, rtol=0, atol=0)
    torch.testing.assert_close(comp_t, (expected_starts + 1) // 4, rtol=0, atol=0)

    layer = torch.nn.Module()
    gen = torch.Generator().manual_seed(909)
    batch = 32
    pages = torch.randn(batch + 4, 3, 8192, dtype=torch.bfloat16, generator=gen).npu()
    reference = pages.clone()
    taps = torch.randn(4, 8192, dtype=torch.bfloat16, generator=gen).npu()

    def step(_, hidden, update, gates, slots):
        return decode_conv(hidden.view(batch, 8192), pages, slots, taps)

    for _ in range(3):
        x = torch.randn(batch, 8192, dtype=torch.bfloat16, generator=gen).npu()
        update = x.new_zeros((batch, 2048))
        gates = x.new_zeros((batch, 4))
        slots = torch.randperm(len(pages), generator=gen)[:batch].int().npu()
        expected = decode_conv(x, reference, slots, taps)
        got = replay_tail(layer, step, x, update, gates, slots=slots, state_pages=(pages, ))
        torch.testing.assert_close(got.cpu(), expected.cpu(), rtol=0, atol=0)
        torch.testing.assert_close(pages.cpu(), reference.cpu(), rtol=0, atol=0)


@pytest.mark.parametrize("warm", [False, True])
def test_run_requests_batched_equal_length_matches_serial(warm):
    torch.manual_seed(1777 + int(warm))
    batch, length = 3, 70
    full = torch.randn((batch * length, 12288), dtype=torch.bfloat16, device="npu") * 0.1
    mixed = full[:, :8192]
    g = -torch.rand((batch * length, 32), dtype=torch.float32, device="npu") * 0.2
    beta = torch.rand((batch * length, 32), dtype=torch.bfloat16, device="npu") * 0.2
    taps = torch.randn((4, 8192), dtype=torch.bfloat16, device="npu") * 0.1
    conv_bat = torch.randn((6, 3, 8192), dtype=torch.bfloat16, device="npu") * 0.1
    ssm_bat = torch.randn((6, 32, 128, 128), dtype=torch.bfloat16, device="npu") * 0.05
    conv_ser = conv_bat.clone()
    ssm_ser = ssm_bat.clone()
    out_bat = torch.empty((batch * length, 32, 128), dtype=torch.bfloat16, device="npu")
    out_ser = torch.empty_like(out_bat)
    starts = [0, length, 2 * length, 3 * length]
    slots = [4, 2, 5]
    dev_slots = torch.tensor(slots, dtype=torch.int32, device="npu")
    run_requests(mixed, g, beta, taps, out_bat, conv_bat, ssm_bat, starts, slots, [warm] * batch,
                 device_slots=dev_slots)
    for i in range(batch):
        lo, hi = starts[i], starts[i + 1]
        run_requests(mixed[lo:hi], g[lo:hi], beta[lo:hi], taps, out_ser[lo:hi], conv_ser, ssm_ser, [0, length],
                     [slots[i]], [warm], device_slots=dev_slots[i:i + 1])
    torch.testing.assert_close(out_bat, out_ser, rtol=1e-2, atol=2e-3)
    torch.testing.assert_close(conv_bat, conv_ser, rtol=0, atol=0)
    torch.testing.assert_close(ssm_bat, ssm_ser, rtol=1e-2, atol=2e-3)


@pytest.mark.parametrize("actual", [35, 48, 53, 64])
def test_bucketed_replay_batch48_64_with_int64_slots(actual):
    layer = torch.nn.Module()
    gen = torch.Generator().manual_seed(1907 + actual)
    cap = 72
    pages = tuple(torch.randn(cap, 3, 8192, dtype=torch.bfloat16, generator=gen).npu() for _ in range(3))
    refs = tuple(p.clone() for p in pages)
    taps = torch.randn(4, 8192, dtype=torch.bfloat16, generator=gen).npu()

    def step(_, hidden, slots):
        h = hidden.view(-1, 8192)
        for i in range(3):
            h = decode_conv(h, pages[i], slots[i], taps)
        return h

    for _ in range(2):
        x = torch.randn(actual, 8192, dtype=torch.bfloat16, generator=gen).npu()
        slots = tuple(torch.randperm(cap, generator=gen)[:actual].to(torch.int64).npu() for _ in range(3))
        expected = x
        for i in range(3):
            expected = decode_conv(expected, refs[i], slots[i], taps)
        got = replay_tail(layer, step, x, slots=slots, state_pages=pages, bucketed=True)
        torch.testing.assert_close(got.cpu(), expected.cpu(), rtol=0, atol=0)
        for p, r in zip(pages, refs, strict=True):
            torch.testing.assert_close(p.cpu(), r.cpu(), rtol=0, atol=0)


@pytest.mark.parametrize("batch,length,columns", [(1, 1, 1025), (16, 1, 1025), (3, 17, 4097), (1, 56, 8193)])
def test_bf16_index_scores_matches_fp32(batch, length, columns):
    from qwen4_35b_a3b.kernels.attention.index_score import index_scores

    torch.manual_seed(808 + batch + length + columns)
    q = torch.randn((batch, length, 4, 128), dtype=torch.bfloat16, device="npu")
    k = torch.randn((batch, columns, 128), dtype=torch.bfloat16, device="npu")
    got = index_scores(q, k)
    ref = index_scores(q.float(), k.float())
    torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5)
    top_got = got.topk(512, dim=-1).indices.sort(dim=-1).values
    top_ref = ref.topk(512, dim=-1).indices.sort(dim=-1).values
    torch.testing.assert_close(top_got, top_ref, rtol=0, atol=0)


def test_compact_qsa_partial_final_tile_matches_reference():
    from qwen4_35b_a3b.kernels.attention.qsa_forward import sparse_window_context
    from qwen4_35b_a3b.kernels.attention.qsa_mask import select_mask
    from qwen4_35b_a3b.kernels.attention.sparse_cube import compact_qsa

    start, rows, page_size = 16384, 224, 128
    total = start + rows
    num_pages = (total + page_size - 1) // page_size + 4
    kcache = torch.full((num_pages, page_size, 2, 256), float("nan"), dtype=torch.bfloat16, device="npu")
    vcache = torch.full((num_pages, page_size, 2, 256), float("nan"), dtype=torch.bfloat16, device="npu")
    pages = torch.randperm(num_pages, dtype=torch.int32, device="npu")
    torch.manual_seed(919)
    k_lin = torch.randn((total, 2, 256), dtype=torch.bfloat16, device="npu") * 0.2
    v_lin = torch.randn((total, 2, 256), dtype=torch.bfloat16, device="npu") * 0.2
    page_rows(kcache, pages, 0, total, k_lin)
    page_rows(vcache, pages, 0, total, v_lin)
    q = torch.randn((1, 16, rows, 256), dtype=torch.bfloat16, device="npu") * 0.2
    sc = torch.randn((1, rows, total // 4), dtype=torch.float32, device="npu") * 0.1
    sc[:, :, :64] += 5.0
    sc[:, :, total // 4 - 336:] += 5.0
    got = compact_qsa(q, kcache, vcache, sc, start, pages=pages)
    assert not torch.isnan(got).any()
    mask = select_mask(sc, total, query_start=start)
    k_ref, v_ref = k_lin.transpose(0, 1)[None].contiguous(), v_lin.transpose(0, 1)[None].contiguous()
    for a in range(0, rows, 32):
        b = min(a + 32, rows)
        ref = sparse_window_context(q[:, :, a:b], k_ref, v_ref, mask[:, None, a:b], 1 / 16, total)
        torch.testing.assert_close(got[:, a:b], ref, rtol=1e-2, atol=2e-3)
        cos = torch.nn.functional.cosine_similarity(got[:, a:b].float().flatten(), ref.float().flatten(), dim=0)
        assert cos.item() >= 0.9999


@pytest.mark.parametrize("varlen", [False, True])
def test_decode_rotate_and_append_matches_reference(varlen):
    from qwen4_35b_a3b.kernels.attention.paged_decode import append_decode_kv, decode_rotate_and_append
    from qwen4_35b_a3b.kernels.attention.rotary import rotate_qk

    torch.manual_seed(1024 + int(varlen))
    batch, page_size = (8, 128) if varlen else (4, 128)
    packed = torch.randn((batch, 9856), dtype=torch.bfloat16, device="npu") * 0.2
    cos = torch.randn((batch, 1, 64), dtype=torch.bfloat16, device="npu") * 0.2
    sin = torch.randn((batch, 1, 64), dtype=torch.bfloat16, device="npu") * 0.2
    scales = (torch.randn(256, dtype=torch.float32, device="npu"), torch.randn(256, dtype=torch.float32, device="npu"))
    pages = torch.randperm(batch * 16, dtype=torch.int32, device="npu").reshape(batch, 16)
    kcache_ref = torch.randn((batch * 16, page_size, 2, 256), dtype=torch.bfloat16, device="npu") * 0.1
    vcache_ref = torch.randn((batch * 16, page_size, 2, 256), dtype=torch.bfloat16, device="npu") * 0.1
    kcache_got = kcache_ref.clone()
    vcache_got = vcache_ref.clone()
    start = torch.tensor([17, 127, 128, 255, 512, 777, 1023, 1536], dtype=torch.int32, device="npu") if varlen else 513

    qg, key, val, _, _ = packed.split((8192, 512, 512, 512, 128), dim=-1)
    q_in, _ = qg.view(-1, 16, 512).chunk(2, dim=-1)
    q_ref, k_ref = rotate_qk(q_in[:, None], key.view(-1, 1, 2, 256), cos, sin, scales, 1e-6)
    append_decode_kv(kcache_ref, vcache_ref, pages, k_ref[:, :, 0], val.view(batch, 2, 256), start)
    q_got = decode_rotate_and_append(packed, cos, sin, scales, kcache_got, vcache_got, pages, start, 1e-6)
    torch.testing.assert_close(q_got.cpu(), q_ref.cpu(), rtol=0, atol=0)
    torch.testing.assert_close(kcache_got.cpu(), kcache_ref.cpu(), rtol=0, atol=0)
    torch.testing.assert_close(vcache_got.cpu(), vcache_ref.cpu(), rtol=0, atol=0)
