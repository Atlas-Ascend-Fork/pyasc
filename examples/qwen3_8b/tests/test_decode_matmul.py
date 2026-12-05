# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import asc.runtime.config as config
import pytest
import torch
import torch_npu  # noqa: F401 - registers the NPU backend with PyTorch

from kernels.gemm.decode_gemv import decode_matmul


@pytest.mark.parametrize("rows", [1, 17, 64])
def test_decode_matmul(rows):
    config.set_platform(config.Backend.NPU, config.Platform("Ascend910B4"))
    rng = torch.Generator().manual_seed(81)
    x = torch.randn(rows, 4096, generator=rng).bfloat16()
    w = (torch.randn(6144, 4096, generator=rng) / 64).bfloat16()
    result = decode_matmul(x.npu(), w.npu()).cpu()
    torch.testing.assert_close(result, (x.float() @ w.float().T).bfloat16(), atol=0.016, rtol=0.008)


def test_captured_split_k():
    from asc.runtime.launcher import torch_npu_graph_capture

    config.set_platform(config.Backend.NPU, config.Platform("Ascend910B4"))
    x = torch.randn(2, 4096, dtype=torch.bfloat16).npu()
    w = (torch.randn(128, 4096) / 64).bfloat16().npu()
    decode_matmul(x, w)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph), torch_npu_graph_capture():
        y = decode_matmul(x, w)
    x.neg_()
    graph.replay()
    torch.testing.assert_close(y.cpu(), (x.cpu().float() @ w.cpu().float().T).bfloat16(), atol=0.016, rtol=0.008)


def test_verified_down_projection_preserves_single_row_reduction():
    from kernels.gemm.prefill_matmul import pack_nz

    config.set_platform(config.Backend.NPU, config.Platform("Ascend910B4"))
    rng = torch.Generator().manual_seed(391)
    x = torch.randn(32, 12288, generator=rng, dtype=torch.bfloat16).npu()
    w = pack_nz(torch.randn(4096, 12288, generator=rng, dtype=torch.bfloat16)).npu()
    expected = torch.cat([decode_matmul(row, w, nz=True) for row in x.split(1)])
    for rows in (7, 16, 32):
        actual = decode_matmul(x[:rows], w, nz=True, one_row_partitions=True)
        assert torch.equal(actual, expected[:rows])
