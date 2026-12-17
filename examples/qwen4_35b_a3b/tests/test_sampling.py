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

from qwen4_35b_a3b.kernels.sampling.penalty_history import initialize_penalty_history
from qwen4_35b_a3b.kernels.sampling.sampling import categorical_tokens, sampling_logits
from qwen4_35b_a3b.kernels.sampling.sampling_filter import filter_logits


def philox(seed, offset):
    mask = (1 << 32) - 1
    lo, hi = seed & mask, (seed >> 32) & mask
    a, b, c, d = offset & mask, 0, 0, 0
    for _ in range(10):
        left, right = a * 0xD2511F53, c * 0xCD9E8D57
        a, b = (right >> 32) ^ b ^ lo, right & mask
        c, d = (left >> 32) ^ d ^ hi, left & mask
        lo, hi = (lo + 0x9E3779B9) & mask, (hi + 0xBB67AE85) & mask
    return a


@pytest.mark.parametrize("width", [2065, 248320])
def test_sampling_with_reordered_requests(width):
    config.set_platform(config.Backend.NPU, device_id=0)
    gen = torch.Generator().manual_seed(131)
    x = torch.randn(4, width, dtype=torch.bfloat16, generator=gen)
    mapping = torch.tensor([2, 0, 3, 1], dtype=torch.int32)
    temp = torch.tensor([0.7, 0., 1., 1.3])
    seeds = torch.tensor([-3, 4, 1921, 43291])
    pos = torch.tensor([12, 56, 78, 413])
    rep, freq, pres = torch.tensor([1.2, 1., .9, 1.3]), torch.tensor([.4, 0, -.2, .1]), torch.tensor([.7, -.3, 0., .4])
    counts = torch.randint(0, 4, (4, width), dtype=torch.int32, generator=gen)
    prompt = torch.randint(-(1 << 31), (1 << 31) - 1, (4, (width + 31) // 32), dtype=torch.int32, generator=gen)
    ids = torch.arange(width)
    seen = ((prompt[mapping][:, ids // 32] >> (ids % 32)) & 1).bool() | (counts[mapping] > 0)
    scale = torch.where(seen, rep[mapping, None], 1.)
    expected = x.float() * torch.where(x > 0, scale.reciprocal(), scale)
    expected -= freq[mapping, None] * counts[mapping]
    expected -= pres[mapping, None] * (counts[mapping] > 0)
    expected /= temp[mapping, None].masked_fill(temp[mapping, None] == 0, 1.)
    scores = sampling_logits(x.npu(), mapping.npu(), temp.npu(),
                             tuple(t.npu() for t in (rep, freq, pres, prompt, counts)))
    torch.testing.assert_close(scores.cpu(), expected, atol=1e-5, rtol=1e-5)
    tokens = categorical_tokens(scores, mapping.npu(), temp.npu(), seeds.npu(), pos.npu())
    tokens = tokens.tolist()
    for row, slot in enumerate(mapping.tolist()):
        if temp[slot] == 0:
            assert tokens[row] == expected[row].argmax().item()
            continue
        bits = philox(philox(seeds[slot].item(), pos[row].item()), 0)
        uniform = (bits if bits < 1 << 31 else 0xffffffff - bits) * 4.6566127342e-10
        cdf = expected[row].double().softmax(0).cumsum(0)
        token = tokens[row]
        assert 0 <= token < width
        # The device draws against FP32 mass reductions. A threshold within a few ULPs
        # of an interval boundary can select its neighbour under the FP64 reference.
        tolerance = 2 * torch.finfo(torch.float32).eps
        assert (cdf[token - 1].item() if token else 0.0) - tolerance <= uniform <= cdf[token].item() + tolerance


@pytest.mark.parametrize("small_k", [False, True])
@pytest.mark.parametrize("width", [5197, 248320])
def test_nucleus_keeps_exact_tied_token_ids(width, small_k):
    config.set_platform(config.Backend.NPU, device_id=0)
    x = torch.randn(4, width, generator=torch.Generator().manual_seed(152), dtype=torch.bfloat16).float()
    x[2].fill_(0.)
    x[2, 11::103] = 3.
    x[3].fill_(-float("inf"))
    x[3, :8] = 2.
    slots = torch.tensor([2, 0, 3, 1], dtype=torch.int32)
    k = torch.tensor([32 if small_k else width, 3, 20, 1], dtype=torch.int32)
    p = torch.tensor([.81, .5, .95, .19])
    min_p = torch.tensor([.04, 0., .1, 0.])
    result = filter_logits(x.npu(), slots.npu(), k.npu(), p.npu(), min_p.npu(), small_k=small_k).cpu()
    for i, slot in enumerate(slots.tolist()):
        values, indices = x[i].sort(stable=True)
        masses = (values.double() - values.max()).exp()
        masses[(values < values[-k[slot]]) | (masses < min_p[slot])] = 0
        keep = (masses > 0) & (masses.cumsum(0) > (1 - p[slot].double()) * masses.sum())
        reference = torch.full_like(values, -float("inf"))
        reference[indices[keep]] = values[keep]
        torch.testing.assert_close(result[i], reference, atol=0, rtol=0)


def test_sampling_seed_and_position_on_uniform_logits():
    config.set_platform(config.Backend.NPU, device_id=0)
    width = 4096
    scores = torch.zeros((4, width), dtype=torch.float32, device="npu")
    slots = torch.tensor([1, 2, 0, 1], dtype=torch.int32, device="npu")
    temperatures = torch.ones(3, device="npu")
    seeds = torch.tensor([-37, 1921, 1 << 40], device="npu")
    positions = torch.tensor([51, 51, 12, 52], device="npu")
    wanted = []
    for slot, pos in zip(slots.tolist(), positions.tolist()):
        word = philox(philox(seeds[slot].item(), pos), 0)
        uniform = (word if word < 1 << 31 else 0xffffffff - word) * 4.6566127342e-10
        wanted.append(int(uniform * width))
    for _ in range(2):
        assert categorical_tokens(scores, slots, temperatures, seeds, positions).tolist() == wanted


def test_penalty_history_with_resumed_and_reused_slots():
    config.set_platform(config.Backend.NPU, device_id=0)
    width = 248320
    tokens = torch.randint(0, width, (4, 1033), dtype=torch.int32, generator=torch.Generator().manual_seed(12))
    tokens[2, ::8] = 31
    tokens[2, 800:815] = 4096
    tokens[2, 815:818] = width - 1
    slots = torch.tensor([2, 0, 3])
    prompt_len, total = torch.tensor([0, 0, 755, 27]), torch.tensor([0, 0, 1027, 27])
    bits = torch.full((4, (width + 31) // 32), -1, dtype=torch.int32, device="npu")
    counts = torch.full((4, width), -1, dtype=torch.int32, device="npu")
    initialize_penalty_history(slots.npu(), tokens.npu(), prompt_len.int().npu(), total.int().npu(), bits, counts)
    bits, counts = bits.cpu(), counts.cpu()
    ids = torch.arange(width)
    for row in slots.tolist():
        present = ((bits[row, ids // 32] >> (ids % 32)) & 1).bool()
        expected = torch.zeros(width, dtype=torch.bool)
        expected[tokens[row, :prompt_len[row]]] = True
        assert torch.equal(present, expected)
        assert torch.equal(counts[row], tokens[row, prompt_len[row]:total[row]].long().bincount(minlength=width))
    assert (bits[1] == -1).all() and (counts[1] == -1).all()


@pytest.mark.parametrize("restore", [False, True])
def test_bias_allowed_tokens_and_min_tokens(restore):
    from qwen4_35b_a3b.kernels.sampling.constraints import biased_logits

    config.set_platform(config.Backend.NPU, device_id=0)
    width = 4127
    x = torch.randn(4, width, generator=torch.Generator().manual_seed(39)).bfloat16()
    x[0, 2051] = -torch.inf
    mapping = torch.tensor([2, 0, 1, 2], dtype=torch.int32)
    positions = torch.tensor([5, 2, 5, 7])
    allow = torch.tensor([[2, 2051, 4099], [0, 0, 0], [4099, 2051, 4099]], dtype=torch.int32)
    bias = torch.tensor([[1, 2051], [4099, 2], [4099, 2]], dtype=torch.int32)
    values = torch.tensor([[20., 0.125], [1., -3.], [-0.25, 7.]])
    stops = torch.tensor([[2], [1], [4099]], dtype=torch.int32)
    counts = torch.tensor([3, 0, 3], dtype=torch.int32)
    lengths = torch.tensor([5, 1, 8], dtype=torch.int32)
    flags = torch.tensor([0, 0, int(restore)], dtype=torch.int32)
    expected = x.float()
    for row, slot in enumerate(mapping.tolist()):
        if counts[slot]:
            expected[row].fill_(-torch.inf)
            expected[row, allow[slot].long()] = x[row, allow[slot].long()].float()
        expected[row, bias[slot].long()] += values[slot]
        if positions[row] + 1 < lengths[slot]:
            stop = stops[slot].long()
            saved = expected[row, stop].clone()
            expected[row, stop] = -torch.inf
            if flags[slot] and expected[row].max() == -torch.inf:
                expected[row, stop] = saved
    result = biased_logits(x.npu(), mapping.npu(), positions.npu(), (counts.npu(), allow.npu()),
                           (torch.full_like(counts, 2).npu(), bias.npu(), values.npu()),
                           (lengths.npu(), torch.ones_like(counts).npu(), stops.npu()), flags.npu(),
                           check_restore=restore)
    torch.testing.assert_close(result.cpu(), expected, atol=0, rtol=0)


def test_large_sorted_constraints_cross_tile_boundaries():
    from qwen4_35b_a3b.kernels.sampling.constraints import biased_logits

    config.set_platform(config.Backend.NPU, device_id=0)
    width = 8193
    x = torch.arange(width, dtype=torch.float32).repeat(2, 1).bfloat16()
    ids = torch.arange(1024, dtype=torch.int32).repeat(2, 1) * 8
    ids[:, -3:] = torch.tensor([8191, 8192, 8192])
    bias_ids = torch.arange(1024, dtype=torch.int32).repeat(2, 1) * 7
    bias_ids[:, -1] = 8192
    bias = torch.linspace(-5, 5, 1024).repeat(2, 1)
    counts = torch.tensor([64, 1024], dtype=torch.int32)
    slots = torch.tensor([1, 0], dtype=torch.int32)
    zeros = torch.zeros_like(slots).npu()
    result = biased_logits(x.npu(), slots.npu(), zeros.long(), (counts.npu(), ids.npu()),
                           (counts.npu(), bias_ids.npu(), bias.npu()), (zeros, zeros, ids.npu()), zeros,
                           check_restore=False, ordered=True)
    expected = torch.full_like(x, -torch.inf, dtype=torch.float32)
    for row, slot in enumerate(slots.tolist()):
        n = counts[slot]
        allowed = ids[slot, :n].long()
        expected[row, allowed] = x[row, allowed].float()
        expected[row, bias_ids[slot, :n].long()] += bias[slot, :n]
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)


def test_bad_word_prefix_uses_only_generated_tokens():
    from qwen4_35b_a3b.kernels.sampling.constraints import mask_bad_words

    config.set_platform(config.Backend.NPU, device_id=0)
    scores = torch.zeros(3, 4101, device="npu")
    rows = torch.tensor([2, 1, 0], dtype=torch.int32)
    tokens = torch.tensor([[1, 5, 6], [1, 5, 6], [5, 6, 1]], dtype=torch.int32)
    words = torch.tensor([[5, 6, 4100, 10, 6, 10]] * 3, dtype=torch.int32)
    offsets = torch.tensor([[0, 3, 4, 6]] * 3, dtype=torch.int32)
    mask_bad_words(scores, rows.npu(), words.npu(), offsets.npu(),
                   torch.tensor([3, 3, 0], dtype=torch.int32, device="npu"), tokens.npu(),
                   torch.tensor([1, 2, 0], dtype=torch.int32, device="npu"),
                   torch.full((3, ), 3, dtype=torch.int32, device="npu"))
    expected = torch.zeros_like(scores, device="cpu")
    expected[1, 10] = expected[2, 10] = expected[2, 4100] = -torch.inf
    torch.testing.assert_close(scores.cpu(), expected, rtol=0, atol=0)


def test_thinking_budget_resumes_and_finishes_marker():
    from qwen4_35b_a3b.kernels.sampling.constraints import enforce_thinking_budget

    config.set_platform(config.Backend.NPU, device_id=0)

    def device(values):
        return torch.tensor(values, dtype=torch.int32, device="npu")

    markers = (device([1, 2]), device([8, 9]), device([7, 8, 9]))
    history = device([[3, 1, 2, 4, 7, 8, 9], [3, 4, 5, 6, 7, 8, 9]])
    cache = (device([-1, -1]), device([-1, -1]), device([0, 0]))
    for length, forced in [(3, None), (4, 7), (5, 8), (6, 9), (7, None), (4, 7)]:
        scores = torch.zeros(2, 33, device="npu")
        enforce_thinking_budget(scores, device([1, 0]), device([1, -1]), history, device([length, 7]), cache, markers,
                                torch.tensor([0.5, 1.0], device="npu"))
        expected = torch.zeros_like(scores, device="cpu")
        if forced is not None:
            expected[1, forced] = 2.e9
        torch.testing.assert_close(scores.cpu(), expected, atol=0, rtol=0)
