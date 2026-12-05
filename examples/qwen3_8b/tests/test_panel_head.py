# Copyright (c) 2026 The PyAsc Contributors.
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


def test_verification_logits_follow_matching_hidden_rows():
    config.set_platform(config.Backend.NPU, config.Platform("Ascend910B4"))
    gen = torch.Generator().manual_seed(617)
    x = torch.randn(32, 4096, dtype=torch.bfloat16, generator=gen).npu()
    weight = pack_head(torch.randn(1024, 4096, dtype=torch.bfloat16, generator=gen)).npu()
    layer = SimpleNamespace(weight=weight)
    logits = head(x, weight)
    assert torch.equal(logits, torch.cat([head(row, weight) for row in x.split(1)]))

    method = PyAscPanelHeadMethod()
    method.verified = (x, logits, 0)
    for index in range(3):
        result = method.apply(layer, x[index:index + 1].clone())
        assert torch.equal(result, logits[index:index + 1])
        assert method.verified[2] == index + 1
    # Same shape, different hidden row after rejection. Project it normally.
    assert torch.equal(method.apply(layer, x[-1:]), head(x[-1:], weight))
    assert method.verified is None
