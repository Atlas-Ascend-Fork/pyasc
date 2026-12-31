# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Tests for problem 5: Tensor / Pointer protocol on host and JIT paths."""

from __future__ import annotations

import asc
from asc.language.core.dtype import half
from asc.experimental.te._te_trace import TeTrace
from asc.experimental.te._te_values import TeTensor

te = asc.experimental.te


def test_host_tensor_and_pointer_protocol():
    l1 = te.make_tensor(
        te.make_l1_mem_ptr("l1", "half"),
        te.make_nz_layout(128, 64, dtype="half"),
    )
    assert te.is_tensor(l1)
    assert te.is_pointer(l1.data)
    assert l1.data.engine_name == "L1"
    assert not te.is_tensor((128, 64))
    assert l1.shape == ((16, 8), (16, 4))
    assert l1.dtype == "half"
    assert l1.engine_name == "L1"
    assert te.is_layout(l1.layout)


def test_jit_tensor_exposes_shape_stride_and_layout():
    tr = TeTrace("k", [half], helpers=None, arg_names=["a"])
    try:
        (a, ) = tr.kernel_args()
        from asc.language.core.ir_value import GlobalAddress

        ptr = tr.te_make_pointer(GlobalAddress(handle=a, dtype=half), te.AddressSpace.gm, half)
        host_lay = te.make_nz_layout(128, 64, dtype="half")
        lay = tr.te_make_layout(host_lay)
        tensor = tr.te_make_tensor(ptr, lay)
        assert isinstance(tensor, TeTensor)
        assert te.is_tensor(tensor)
        assert te.is_pointer(ptr)
        assert tensor.dtype == "half"
        assert tensor.shape == host_lay.shape
        assert tensor.stride == host_lay.stride
        assert te.is_layout(tensor.layout)
        assert tensor.layout.pattern == lay.pattern
    finally:
        tr.close()


def test_jit_plain_layout_shape_materializes_from_mlir_attr():
    tr = TeTrace("k", [half], helpers=None, arg_names=["a"])
    try:
        host_lay = te.make_layout((16, 16), stride=(16, 1))
        lay = tr.te_make_layout(host_lay)
        assert lay.shape == (16, 16)
        assert lay.stride == (16, 1)
    finally:
        tr.close()
