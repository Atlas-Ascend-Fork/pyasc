# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""PLE hashes include previous tokens across decoding calls and stop at EOS or packed boundaries."""

from types import SimpleNamespace

import pytest
import torch
from asc.runtime import config
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextNGramEmbedding

from qwen4_35b_a3b.kernels.layers.embedding import ngram_embedding


class Context:

    def __init__(self):
        self.tail = None

    def get_conv_state(self, layer_idx, state_idx):
        return self.tail

    def update_conv_state(self, ids, layer_idx, state_idx, conv_kernel_size):
        history = ids if self.tail is None else torch.cat((self.tail, ids), dim=1)
        self.tail = history[:, -conv_kernel_size:].clone()


@pytest.mark.parametrize("length,packed", [(1, False), (17, True), (257, False)])
def test_ple_cache_and_embeddings(length, packed):
    config.set_platform(config.Backend.NPU, device_id=0)
    cfg = SimpleNamespace(ngram_size=3, heads_per_ngram=8, vocab_size=512, ngram_vocab_size_base=101, seed=17,
                          eos_token_id=5, make_ngram_vocab_size_divisible_by=512)
    layer = Qwen4MoeTextNGramEmbedding(cfg, 2048, 2).to(device="npu", dtype=torch.bfloat16)
    generator = torch.Generator().manual_seed(76)
    native, fused = Context(), Context()
    for count in (length, 1, 3):
        ids = torch.randint(0, 512, (2, count), generator=generator)
        ids[0, -1] = cfg.eos_token_id
        ids = ids.npu()
        segments = torch.arange(count, device="npu").expand_as(ids) // 3 if packed else None
        expected = layer(ids, native, seq_idx=segments)
        actual = ngram_embedding(layer, ids, fused, seq_idx=segments)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(fused.tail, native.tail, rtol=0, atol=0)
