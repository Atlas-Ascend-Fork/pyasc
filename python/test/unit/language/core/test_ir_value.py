# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""IR tests for runtime scalar arithmetic."""

import asc
from asc.language.core.utils import global_builder
from asc.runtime import config


def setup_function():
    config.set_platform(config.Backend.Model, check=False)


def test_runtime_float_negation_can_be_used_by_adds(mock_launcher_run):

    @asc.jit
    def kernel() -> None:
        source = asc.LocalTensor(dtype=asc.float32, pos=asc.TPosition.VECIN, addr=0, tile_size=256)
        output = asc.LocalTensor(dtype=asc.float32, pos=asc.TPosition.VECOUT, addr=0, tile_size=256)
        maximum = source.get_value(0)
        asc.adds(output, source, -maximum, count=256)

    kernel[1](always_compile=True)
    module = str(global_builder.get_ir_module())
    assert "arith.negf" in module
    assert "ascendc.adds_l2" in module
    assert mock_launcher_run.call_count == 1
