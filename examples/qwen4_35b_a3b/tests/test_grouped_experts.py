# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Tests for the flat-task grouped expert projection ``expert_grouped`` and its dispatch."""

import math

import pytest
import torch

from asc.runtime import config
from qwen4_35b_a3b.kernels.linear import routed_projection
from qwen4_35b_a3b.kernels.linear.routed_projection import project_grouped
from qwen4_35b_a3b.kernels.moe.grouped_experts import expert_grouped
from qwen4_35b_a3b.kernels.moe.routed_dispatch import dispatch
from qwen4_35b_a3b.kernels.moe.tiled_gate_up import tiled_gate_up


@pytest.fixture(scope="module", autouse=True)
def setup_npu():
    torch.npu.set_device(0)
    config.set_platform(config.Backend.NPU, device_id=0)


def make_ids(tokens, seed, heavy=()):
    gen = torch.Generator().manual_seed(seed)
    if heavy:
        prob = torch.zeros(256)
        prob[list(heavy)] = 9.0
        prob += 1.0
        return torch.multinomial(prob / prob.sum(), tokens * 8, replacement=True, generator=gen).view(tokens, 8)
    return torch.randint(256, (tokens, 8), generator=gen)


def float_reference(packed, weights, ends):
    out = torch.zeros(packed.size(0), weights.size(1), dtype=torch.float32)
    prev = 0
    for expert in range(weights.size(0)):
        last = int(ends[expert])
        if last > prev:
            out[prev:last] = packed[prev:last].float().cpu() @ weights[expert].float().cpu().t()
        prev = last
    return out


def within_one_ulp(out, ref, slack):
    """One BF16 ulp of each reference element plus a slack that covers the accumulation noise.

    Where the reference cancels to near zero the absolute error of a BF16 Cube kernel is set by
    the accumulation noise, not by the element's own ulp, so the slack is ``slack`` (a float in
    the scale of the reference) plus one ulp of the largest reference element.
    """
    err = (out.float().cpu() - ref).abs()
    aref = ref.abs().clamp_min(1e-30)
    step = torch.exp2(torch.floor(torch.log2(aref)) - 7.0)
    scale = max(ref.abs().max().item(), 1e-30)
    atol = 2.0**(math.floor(math.log2(scale)) - 7.0)
    return bool((err <= step + atol + slack).all())


@pytest.mark.parametrize("tokens,seed,heavy", [(3, 0, ()),
                                               (37, 5, ()),  # 296 rows, empty experts and experts with a single row
                                               (64, 7, (7, 200)),  # skewed: 512 rows, one expert holds many rows
                                               (64, 9, (0, )),  # expert 0 loaded, experts 1.. many empty
                                               ])
def test_expert_grouped_matches_old_and_reference(tokens, seed, heavy):
    torch.manual_seed(seed)
    n, k = 256, 128
    weights = (torch.randn(256, n, k) * 0.05).bfloat16().npu()
    x_tokens = (torch.randn(tokens, k) * 0.5).bfloat16().npu()
    ids = make_ids(tokens, seed, heavy).npu()
    packed, inverse, ends = dispatch(x_tokens, ids)
    rows = packed.size(0)
    counts = ends[:256].cpu().diff()
    assert counts.min() >= 0 and int(ends[255]) == rows

    new = expert_grouped(packed, weights, ends)
    old = project_grouped(packed, weights, ends, 2)
    torch.npu.synchronize()
    ref = float_reference(packed, weights, ends)
    slack = 4.0 * 2.0**-7 * float(packed.float().abs().max()) * float(weights.float().abs().max())
    assert within_one_ulp(new, ref, slack), "new kernel deviates more than one BF16 ulp from the FP32 reference"
    assert within_one_ulp(old, ref, slack), "old kernel deviates more than one BF16 ulp from the FP32 reference"
    assert torch.equal(new, old), "expert_grouped is not bit-exact with project_grouped"


def test_expert_grouped_multi_tile_columns():
    heavy = (3, 17, 99, 200)
    torch.manual_seed(23)
    n, k = 512, 256
    weights = (torch.randn(256, n, k) * 0.05).bfloat16().npu()
    x_tokens = (torch.randn(129, k) * 0.5).bfloat16().npu()
    ids = make_ids(129, 23, heavy).npu()
    packed, inverse, ends = dispatch(x_tokens, ids)
    new = expert_grouped(packed, weights, ends)
    old = project_grouped(packed, weights, ends, 4)
    torch.npu.synchronize()
    ref = float_reference(packed, weights, ends)
    slack = 4.0 * 2.0**-7 * float(packed.float().abs().max()) * float(weights.float().abs().max())
    assert within_one_ulp(new, ref, slack)
    assert torch.equal(new, old)


@pytest.mark.parametrize("tokens", [1024, 1025])
def test_project_grouped_dispatches_the_flat_kernel(tokens):
    torch.manual_seed(29)
    weights = (torch.randn(256, 512, 256) * 0.05).bfloat16().npu()
    x_tokens = (torch.randn(tokens, 256) * 0.5).bfloat16().npu()
    packed, inverse, ends = dispatch(x_tokens, make_ids(tokens, 29).npu())
    flat = expert_grouped(packed, weights, ends)
    assert torch.equal(routed_projection.project_grouped(packed, weights, ends, 2), flat)
    monkey_limit = routed_projection._FLAT_GROUPED_MAX_ROWS
    try:
        routed_projection._FLAT_GROUPED_MAX_ROWS = 0
        split = routed_projection.project_grouped(packed, weights, ends, 2)
    finally:
        routed_projection._FLAT_GROUPED_MAX_ROWS = monkey_limit
    assert torch.equal(split, flat)


def test_expert_grouped_empty_input():
    weights = (torch.randn(256, 256, 128) * 0.05).bfloat16().npu()
    x = torch.zeros(0, 128, dtype=torch.bfloat16).npu()
    ends = torch.zeros(257, dtype=torch.int32).npu()
    out = expert_grouped(x, weights, ends)
    assert out.shape == (0, 256)


@pytest.mark.parametrize("rows", [4096, 65536])
def test_tiled_gate_up_handles_skew_and_single_row_tails(rows):
    torch.manual_seed(213)
    counts = torch.zeros(256, dtype=torch.int32)
    counts[[0, 4, 19, 203]] = torch.tensor([1, 127, 128, 129], dtype=torch.int32)
    counts[-1] = rows - int(counts.sum())
    ends = counts.cumsum(0, dtype=torch.int32).npu()
    x = torch.randn(rows, 128, dtype=torch.bfloat16, device="npu")
    weights = torch.randn(256, 256, 128, dtype=x.dtype, device=x.device)
    actual = tiled_gate_up(x, weights, ends)
    first = 0
    for expert in (0, 4, 19, 203, 255):
        stop = first + int(counts[expert])
        expected = x[first:stop] @ weights[expert].T
        torch.testing.assert_close(actual[first:stop], expected, atol=0, rtol=0)
        first = stop
