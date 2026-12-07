# Copyright (c) 2026 The PyAsc Contributors.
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
from qwen4_35b_a3b.kernels.attention.paged_rows import batch_page_rows, decode_kv, page_rows
from qwen4_35b_a3b.kernels.deltanet.paged_recurrent import state_rows, decode_conv
from qwen4_35b_a3b.kernels.deltanet.delta_conv import cached_conv
from qwen4_35b_a3b.kernels.deltanet.conv_window import paged_window
from qwen4_35b_a3b.kernels.runtime.decode_graph import copy_state_pages, replay_tail
from qwen4_35b_a3b.kernels.deltanet.recurrent import recurrent
from qwen4_35b_a3b.kernels.layers.embedding import expand_streams, lexical_history, token_rows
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
        reference.append((src, src[mapping].reshape(batch, -1, 2, 256)[:, :length].transpose(1, 2)))
        caches.append(cache)
    actual = decode_kv(*caches, mapping.int().npu(), new[:, :2], new[:, 2:], length)
    for out, cache, (pages, expected) in zip(actual, caches, reference, strict=True):
        torch.testing.assert_close(cache.cpu(), pages, rtol=0, atol=0)
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


def test_compressed_index_pages_read_fp32():
    gen = torch.Generator().manual_seed(7)
    values = torch.randn((5, 8, 128), dtype=torch.bfloat16, generator=gen)
    bank = torch.empty_strided(values.shape, (8 * 160 + 32, 160, 1), dtype=values.dtype, device="npu")
    bank.copy_(values)
    pages = torch.tensor([3, 1, 4], dtype=torch.int32)
    got = page_rows(bank, pages.npu(), 3, 18, widen=True)
    torch.testing.assert_close(got.cpu(), values[pages.long()].flatten(0, 1)[3:21].float(), atol=0, rtol=0)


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
def test_decode_graph_replays_the_current_pages_once(slot_dtype):
    layer = torch.nn.Module()
    gen = torch.Generator().manual_seed(109)
    pages = torch.randn(6, 3, 8192, dtype=torch.bfloat16, generator=gen).npu()
    reference = pages.clone()
    taps = torch.randn(4, 8192, dtype=torch.bfloat16, generator=gen).npu()

    def step(_, hidden, update, gates, slots):
        return decode_conv(hidden.view(2, 8192), pages, slots, taps)

    for ids in ((3, 1), (1, 4), (5, 3)):
        x = torch.randn(2, 8192, dtype=torch.bfloat16, generator=gen).npu()
        update = x.new_zeros((2, 2048))
        gates = x.new_zeros((2, 4))
        slots = torch.tensor([ids[0], 0, ids[1], 0], dtype=slot_dtype).npu()[::2]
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
    torch.testing.assert_close(out.cpu(), expected.cpu(), rtol=0, atol=0)
    gold[[3, 1]] = updated.cpu().transpose(-1, -2).to(dtype)
    torch.testing.assert_close(store.cpu(), gold, rtol=0, atol=0)
