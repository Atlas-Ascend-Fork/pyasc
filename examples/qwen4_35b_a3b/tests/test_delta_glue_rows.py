# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""The multi-tile `pack_qk` reproduces the one-tile kernel bit-exactly."""

import pytest
import torch

from asc.runtime import config
from qwen4_35b_a3b.kernels.deltanet import chunk_qk
from qwen4_35b_a3b.kernels.runtime.launch import launch


@pytest.fixture(scope="module", autouse=True)
def setup_npu():
    config.set_platform(config.Backend.NPU, device_id=0)


def tile_pack_qk(query, key, normalize, *, pad_to_chunk=False):
    """`pack_qk` with the one-tile kernel, which the wrapper only selects for small inputs."""
    q, k = chunk_qk._source(query), chunk_qk._source(key)
    batch, length = q.shape[:2]
    padded = (length + 63) // 64 * 64 if pad_to_chunk else length
    out_q = q.new_empty((batch, 32, padded, 128), dtype=torch.float32)
    out_k = torch.empty_like(out_q)
    blocks = batch * 16 * ((padded + 31) // 32)
    strides = (2048, 2048) if batch * length == 1 else (q.stride(1), k.stride(1))
    for first in range(0, blocks, 65535):
        launch(chunk_qk._pack_qk, min(blocks - first, 65535), (q, k, out_q, out_k), ((*strides, normalize), ),
               dimensions=(length, padded, first))
    return out_q, out_k


@pytest.mark.parametrize("batch,length", [(4, 300), (1, 1100), (1, 4096)])
@pytest.mark.parametrize("normalize", [False, True])
def test_pack_qk_matches_tile_kernel(batch, length, normalize):
    torch.manual_seed(batch * 1000 + length)
    query = torch.randn(batch, length, 16, 128, device="npu").bfloat16()
    key = torch.randn(batch, length, 16, 128, device="npu").bfloat16()
    for padded in (False, True):
        expected = tile_pack_qk(query, key, normalize, pad_to_chunk=padded)
        actual = chunk_qk.pack_qk(query, key, normalize, pad_to_chunk=padded)
        assert all(torch.equal(a, b) for a, b in zip(expected, actual))
