# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""The multi-row kernels of the per-layer embedding reproduce the one-row kernels bit-exactly."""

from types import SimpleNamespace

import pytest
import torch
from asc.runtime import config
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextNGramEmbedding

from qwen4_35b_a3b.kernels.deltanet import sequence_conv as conv
from qwen4_35b_a3b.kernels.layers import embedding, ple_gate


@pytest.fixture(scope="module", autouse=True)
def setup_npu():
    config.set_platform(config.Backend.NPU, device_id=0)


def one_row(call, *args, **kwargs):
    """Run ``call`` with the one-row kernels that the wrappers select for decode-sized inputs."""
    limits = ple_gate._ROW_KERNEL_MAX_ROWS, embedding._ROW_KERNEL_MAX_ROWS, conv._ROW_KERNEL_MAX_TILES
    ple_gate._ROW_KERNEL_MAX_ROWS = embedding._ROW_KERNEL_MAX_ROWS = conv._ROW_KERNEL_MAX_TILES = 1 << 30
    try:
        return call(*args, **kwargs)
    finally:
        ple_gate._ROW_KERNEL_MAX_ROWS, embedding._ROW_KERNEL_MAX_ROWS, conv._ROW_KERNEL_MAX_TILES = limits


def same(expected, actual):
    assert all(torch.equal(a, b) for a, b in zip(expected, actual))


@pytest.mark.parametrize("tokens,masked", [(1, False), (2, False), (4, False), (8, False), (9, False), (4, True)])
def test_normalized_gate_matches_separate_kernels(tokens, masked):
    torch.manual_seed(41 + tokens)
    query = torch.randn(tokens, 8192, device="npu", dtype=torch.bfloat16)
    key, value = torch.randn(tokens, 10240, device="npu", dtype=torch.bfloat16).split((8192, 2048), dim=-1)
    qnorm, knorm, conv = [
        SimpleNamespace(pyasc_scale=torch.randn(8192, device="npu"), eps=eps) for eps in (1e-6, 1e-5, 1e-6)
    ]
    table = ple_gate.gate_table(query.device)
    mask = torch.arange(tokens, device="npu") % 2 == 0 if masked else None
    q = ple_gate.group_norm(query, qnorm.pyasc_scale, qnorm.eps)
    k = ple_gate.group_norm(key, knorm.pyasc_scale, knorm.eps)
    expected = ple_gate.gate_values(q, k, value, table, conv, mask.long() if masked else None)
    same(expected, ple_gate.normalized_gate_values(query, key, value, table, qnorm, knorm, conv, mask))


# One token count per reduction family above the row-kernel threshold, masked on two of them.
GATE_TOKENS = [(113, False), (135, False), (141, False), (184, False), (197, False), (1234, False), (141, True),
               (184, True)]


@pytest.mark.parametrize("tokens,masked", GATE_TOKENS)
def test_gate_values_matches_one_row_kernel(tokens, masked):
    torch.manual_seed(683 + tokens)
    query, key = (torch.randn(tokens, 8192, dtype=torch.bfloat16, device="npu") for _ in range(2))
    # A row pitch larger than the row, as the value projection of a strided buffer would have.
    value = torch.randn(tokens, 4096, dtype=torch.bfloat16, device="npu")[:, :2048]
    norm = SimpleNamespace(pyasc_scale=torch.randn(8192, device="npu"), eps=1e-6)
    table = ple_gate.gate_table(query.device)
    mask = (torch.arange(tokens, device="npu") % 5 != 0).long() if masked else None
    expected = one_row(ple_gate.gate_values, query, key, value, table, norm, mask)
    same(expected, ple_gate.gate_values(query, key, value, table, norm, mask))


@pytest.mark.parametrize("tokens", [9, 65, 257, 1024])
def test_add_residual_matches_one_row_kernel(tokens):
    torch.manual_seed(11 + tokens)
    base, gated, convolved = (torch.randn(tokens, 8192, dtype=torch.bfloat16, device="npu") for _ in range(3))
    expected = one_row(ple_gate.add_residual, base, gated, convolved)
    assert torch.equal(expected, ple_gate.add_residual(base, gated, convolved))


@pytest.mark.parametrize("batch,length,cached,packed", [(1, 257, True, True), (2, 1024, False, True),
                                                        (1, 2049, False, False), (1, 65540, False, False)])
def test_ngram_rows_matches_one_row_kernel(batch, length, cached, packed):
    torch.manual_seed(76)
    cfg = SimpleNamespace(ngram_size=3, heads_per_ngram=8, vocab_size=512, ngram_vocab_size_base=101, seed=17,
                          eos_token_id=5, make_ngram_vocab_size_divisible_by=512)
    layer = Qwen4MoeTextNGramEmbedding(cfg, 2048, 2).to(device="npu", dtype=torch.bfloat16)
    ids = torch.randint(0, 512, (batch, length), device="npu")
    ids[:, -1] = cfg.eos_token_id
    segments = torch.arange(length, device="npu").expand(batch, length) // 3 if packed else None
    ctx = torch.randint(0, 512, (batch * 2, ), device="npu") if cached else None
    history = lambda: torch.full((batch, 2), -1, dtype=torch.int64, device="npu")
    expected, actual = history(), history()
    assert torch.equal(one_row(embedding.ngram_rows, layer, ids, ctx, segments, expected),
                       embedding.ngram_rows(layer, ids, ctx, segments, actual))
    assert torch.equal(expected, actual)


@pytest.mark.parametrize("batch,length,kept,dilation", [(1, 64, 64, 1), (1, 300, 300, 3), (1, 513, 512, 3),
                                                        (2, 238, 235, 3), (1, 1024, 1024, 1)])
def test_convolve_sequence_matches_one_tile_kernel(batch, length, kept, dilation):
    torch.manual_seed(141)
    x = torch.randn(batch, 8192, length, device="npu", dtype=torch.bfloat16)
    taps = torch.randn(4, 8192, device="npu", dtype=torch.bfloat16)
    expected = one_row(conv.convolve_sequence, x, taps, kept, dilation)
    assert torch.equal(expected, conv.convolve_sequence(x, taps, kept, dilation))
