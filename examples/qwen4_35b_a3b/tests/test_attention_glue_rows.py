# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""The multi-token attention and indexer kernels reproduce the block-per-item kernels bit-exactly."""

import pytest
import torch

from asc.runtime import config
from qwen4_35b_a3b.kernels.attention import qsa_gate, rotary


@pytest.fixture(scope="module", autouse=True)
def setup_npu():
    config.set_platform(config.Backend.NPU, device_id=0)


def row_kernel(monkeypatch, call, *args, **kwargs):
    """Run ``call`` with the block-per-item kernels that the wrappers select for decode-sized inputs."""
    with monkeypatch.context() as forced:
        forced.setattr(rotary, "_ROW_KERNEL_MAX_TOKENS", 1 << 30)
        forced.setattr(qsa_gate, "_ROW_KERNEL_MAX_TOKENS", 1 << 30)
        return call(*args, **kwargs)


def packed_heads(batch, length):
    """Query and key heads with the strides of the fused q/k/v projection (head stride 512)."""
    torch.manual_seed(54 + length)
    opts = {"device": "npu", "dtype": torch.bfloat16}
    packed = torch.randn(batch, length, 9216, **opts)
    query = packed[..., :8192].unflatten(-1, (16, 512))[..., :256]
    key = packed[..., 8192:8704].unflatten(-1, (2, 256))
    angle = torch.randn(1, length, 64, **opts)
    scales = tuple(1 + torch.randn(256, **opts).float() for _ in range(2))
    return query, key, angle.cos(), angle.sin(), scales


@pytest.mark.parametrize("batch,length,contiguous,normalized", [(1, 9, False, True), (1, 1024, False, True),
                                                                (1, 1024, True, True), (1, 1024, False, False),
                                                                (2, 235, False, True)])
def test_rotate_qk_matches_block_per_item(monkeypatch, batch, length, contiguous, normalized):
    query, key, cos, sin, scales = packed_heads(batch, length)
    if contiguous:
        query, key = query.contiguous(), key.contiguous()
    scales = scales if normalized else None
    expected = row_kernel(monkeypatch, rotary.rotate_qk, query, key, cos, sin, scales, 1e-6)
    actual = rotary.rotate_qk(query, key, cos, sin, scales, 1e-6)
    assert all(torch.equal(a, b) for a, b in zip(expected, actual))


@pytest.mark.parametrize("batch,length,pool,fp32", [(1, 9, False, False), (2, 257, False, False),
                                                    (1, 1025, False, True), (1, 9, True, False), (1, 1025, True, True)])
def test_index_heads_matches_block_per_item(monkeypatch, batch, length, pool, fp32):
    torch.manual_seed(817 + length)
    packed = torch.randn(batch, length, 4, 256, dtype=torch.bfloat16, device="npu")
    x = packed[..., :128]
    cos, sin = packed[:, :, 0, 128:192], packed[:, :, 0, 192:]
    scale = 1.0 + torch.randn(128, device=x.device, dtype=x.dtype).float()
    expected = row_kernel(monkeypatch, rotary.index_heads, x, cos, sin, scale, 1e-6, pool=pool, fp32=fp32)
    actual = rotary.index_heads(x, cos, sin, scale, 1e-6, pool=pool, fp32=fp32)
    assert torch.equal(expected, actual)


@pytest.mark.parametrize("batch,length,contiguous", [(1, 9, False), (1, 1024, False), (2, 235, True)])
def test_output_gate_matches_block_per_item(monkeypatch, batch, length, contiguous):
    torch.manual_seed(30 + length)
    packed = torch.randn(batch, length, 9216, device="npu", dtype=torch.bfloat16)
    gate = packed[..., :8192].unflatten(-1, (16, 512))[..., 256:]
    context = torch.randn(batch, 16, length, 256, device="npu", dtype=torch.bfloat16).transpose(1, 2)
    if contiguous:
        context = context.contiguous()
    expected = row_kernel(monkeypatch, qsa_gate.gate_output, context, gate)
    assert torch.equal(expected, qsa_gate.gate_output(context, gate))
