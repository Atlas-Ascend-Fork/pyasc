# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
from types import SimpleNamespace

import asc.runtime.config as config
import torch

from adapters.vllm_plugin.oot_ops import PyAscPanelHeadMethod
from kernels.gemm.group_head import head, pack_head


def test_autoregressive_head_projects_each_current_hidden_row():
    config.set_platform(config.Backend.NPU, config.Platform("Ascend910B4"))
    gen = torch.Generator().manual_seed(617)
    x = torch.randn(32, 4096, dtype=torch.bfloat16, generator=gen).npu()
    weight = pack_head(torch.randn(1024, 4096, dtype=torch.bfloat16, generator=gen)).npu()
    logits = head(x, weight)
    assert torch.equal(logits, torch.cat([head(row, weight) for row in x.split(1)]))

    # The serving head accepts the Qwen vocabulary. Repeat a known checkpoint
    # panel so every output column can be checked against a small FP32 reference.
    panel = torch.randn(128, 4096, dtype=torch.bfloat16, generator=gen) / 64
    packed = pack_head(panel).npu().repeat(151936 // 128, 1)
    layer = SimpleNamespace(weight=packed)
    method = PyAscPanelHeadMethod()
    for index in (0, 1, 31, 0):
        row = x[index:index + 1]
        result = method.apply(layer, row).reshape(-1, 128).cpu()
        expected = (row.cpu().float() @ panel.float().T).bfloat16()
        torch.testing.assert_close(result, expected.expand_as(result), atol=0.016, rtol=0.008)
