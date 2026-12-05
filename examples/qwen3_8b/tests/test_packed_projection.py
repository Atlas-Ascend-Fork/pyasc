# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import asc.runtime.config as config
import torch
import torch_npu  # noqa: F401 - registers the NPU backend with PyTorch
import pytest

from kernels.gemm.decode_gemv import decode_matmul
from kernels.gemm.prefill_matmul import pack_nz, prefill_matmul
from kernels.activation.fused_swiglu import fused_swiglu


def test_packed_projection():
    config.set_platform(config.Backend.NPU, config.Platform("Ascend910B4"))
    rng = torch.Generator().manual_seed(19)
    w = (torch.randn(6144, 4096, generator=rng) / 64).bfloat16()
    packed = pack_nz(w).npu()
    for rows, fn in [(1, decode_matmul), (4, decode_matmul), (17, decode_matmul), (129, prefill_matmul)]:
        x = torch.randn(rows, 4096, generator=rng).bfloat16()
        y = fn(x.npu(), packed, nz=True)
        torch.testing.assert_close(y.cpu(), (x.float() @ w.float().T).bfloat16(), atol=0.016, rtol=0.008)


def test_padded_mlp_keeps_activation_in_nz():
    from adapters.vllm_plugin.torch_ops import mlp

    config.set_platform(config.Backend.NPU, config.Platform("Ascend910B4"))
    x = torch.randn(129, 4096, device="npu", dtype=torch.bfloat16)
    gate_up = x.new_empty(24576, 4096).normal_().mul_(1 / 64)
    down = x.new_empty(4096, 12288).normal_().mul_(1 / 110)
    # The operators consume the same physical NZ weights in both paths.
    gates = prefill_matmul(x, gate_up, nz=True)
    reference = prefill_matmul(fused_swiglu(gates), down, nz=True)
    torch.testing.assert_close(mlp(x, gate_up, down), reference, atol=0.016, rtol=0.008)


@pytest.mark.parametrize("n,k", [(24576, 4096), (6144, 4096), (4096, 4096), (4096, 12288)])
def test_decode_projection_column_blocks(n, k):
    config.set_platform(config.Backend.NPU, config.Platform("Ascend910B4"))
    rng = torch.Generator().manual_seed(53)
    weight = torch.randn(n, k, dtype=torch.bfloat16, generator=rng).mul_(k**-0.5)
    packed = pack_nz(weight).npu()
    # Cover both ends of each output block, including the gate/up boundary.
    width = {24576: 64, 6144: 384}.get(n, 256)
    columns = torch.arange(0, len(weight), width)
    columns = torch.stack((columns, columns + width - 1), dim=1).flatten()
    for rows in (1, 2, 4, 7, 8, 15, 16, 17, 31, 32, 33):
        x = torch.randn(rows, k, dtype=torch.bfloat16, generator=rng)
        result = decode_matmul(x.npu(), packed, nz=True).cpu()
        expected = (x.float() @ weight[columns].float().T).bfloat16()
        torch.testing.assert_close(result[:, columns], expected, atol=0.016, rtol=0.008)


def test_attention_output_projection_accepts_token_major_and_packed_inputs():
    config.set_platform(config.Backend.NPU, config.Platform("Ascend910B4"))
    rng = torch.Generator().manual_seed(107)
    weight = pack_nz(torch.randn(4096, 4096, dtype=torch.bfloat16, generator=rng)).npu()
    for rows in (128, 241, 256):
        x = torch.randn(rows, 4096, dtype=torch.bfloat16, generator=rng).npu()
        aligned = torch.nn.functional.pad(x, (0, 0, 0, -rows % 16))
        expected = prefill_matmul(pack_nz(aligned), weight, nz=True, packed_input=True)[:rows]
        result = prefill_matmul(x, weight, nz=True)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
