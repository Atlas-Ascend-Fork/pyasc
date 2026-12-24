# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
import asc.runtime.config as config
import pytest
import torch

from adapters.vllm_plugin.torch_ops import mlp, panel_project
from kernels.gemm.panel_projection import PANEL_CONFIG, pack_weight
from kernels.gemm.prefill_matmul import pack_nz


@pytest.mark.parametrize("outputs", [6144, 24576])
def test_decode_panel_column_boundaries(outputs):
    config.set_platform(config.Backend.NPU, config.Platform("Ascend910B4"))
    generator = torch.Generator().manual_seed(71)
    w = torch.randn(outputs, 4096, dtype=torch.bfloat16, generator=generator).mul_(1 / 64)
    panel, width, _, _ = PANEL_CONFIG[outputs]
    packed = pack_weight(w, panel).npu()
    starts = torch.arange(0, outputs, width)
    columns = torch.stack((starts, starts + width - 1), dim=1).flatten()
    reference_weight = w[columns].float()
    for rows in (1, 7, 16, 17, 31, 32, 33):
        x = torch.randn(rows, 4096, dtype=torch.bfloat16, generator=generator)
        result = panel_project(x.npu(), packed).cpu()
        expected = (x.float() @ reference_weight.T).bfloat16()
        torch.testing.assert_close(result[:, columns], expected, atol=0.016, rtol=0.008)


def test_panel_mlp_matches_canonical_mlp_with_padding():
    config.set_platform(config.Backend.NPU, config.Platform("Ascend910B4"))
    generator = torch.Generator().manual_seed(93)
    x = torch.randn(129, 4096, dtype=torch.bfloat16, generator=generator).npu()
    gate = torch.randn(24576, 4096, dtype=torch.bfloat16, generator=generator).mul_(1 / 64)
    down = torch.randn(4096, 12288, dtype=torch.bfloat16, generator=generator).mul_(12288**-0.5)
    down_nz = pack_nz(down).npu()
    expected = mlp(x, pack_nz(gate).npu(), down_nz)
    result = mlp(x, pack_weight(gate, PANEL_CONFIG[24576][0]).npu(), down_nz, panel_gate=True)
    torch.testing.assert_close(result, expected, atol=0.016, rtol=0.008)


@pytest.mark.parametrize("outputs", [6144, 24576])
def test_irregular_panel_projection_matches_full_nz(outputs):
    from kernels.gemm.panel_projection import project, serving_projection

    config.set_platform(config.Backend.NPU, config.Platform("Ascend910B4"))
    rng = torch.Generator().manual_seed(163)
    panel = PANEL_CONFIG[outputs][0]
    w = pack_weight(torch.randn(outputs, 4096, dtype=torch.bfloat16, generator=rng), panel).npu()
    for rows in (47, 129, 513):
        x = torch.randn(rows, 4096, dtype=torch.bfloat16, generator=rng).npu()
        expected = project(x, w, panel, 0, packed_input=False, packed_output=False)
        assert torch.equal(serving_projection(x, w), expected)
