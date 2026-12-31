# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Tests for problem 3: IntTuple / Layout query protocol."""

from __future__ import annotations

import asc
from asc.experimental.te._te_values import TeTuple

te = asc.experimental.te


def test_size_and_crd2idx_on_layout():
    layout = te.make_layout((5, 4), stride=(4, 1))
    assert te.size(layout) == 20
    assert te.crd2idx((2, 3), layout) == 11
    assert te.crd2idx((2, 3), (5, 4), (4, 1)) == 11
    assert layout(2, 3) == layout((2, 3)) == 11
    assert te.idx2crd(11, layout) == (2, 3)


def test_cosize_and_capacity_on_layout():
    layout = te.make_layout((5, 4), stride=(4, 1))
    assert te.cosize(layout) == 20
    assert te.capacity(layout) == 20
    assert layout.cosize == 20
    assert layout.capacity == 20

    overlap = te.make_layout((4, 4), stride=(1, 1))
    assert te.cosize(overlap) == 7
    assert te.capacity(overlap) == 4
    assert overlap.cosize == te.cosize(overlap) == 7
    assert overlap.capacity == te.capacity(overlap) == 4


def test_local_tensor_capacity_uses_layout_capacity():
    tile = te.make_tensor(
        te.make_l1_mem_ptr("l1", "half"),
        te.make_layout((4, 4), stride=(1, 1)),
    )
    assert tile.capacity() == 4


def test_is_layout_recognizes_host_and_duck_types():
    host = te.make_layout((2, 3), stride=(3, 1))
    assert te.is_layout(host)
    assert te.typing.is_int_tuple_like(TeTuple("Shape", [2, 3]))


def test_make_stride_emits_in_jit():
    from asc.language.core.dtype import half
    from asc.experimental.te._te_trace import trace_te_module

    def k(a: asc.GlobalAddress):
        lay = te.make_layout(te.make_shape(8, 8), stride=te.make_stride(8, 1))
        te.make_tensor(te.make_mem_ptr(a), lay)

    tr = trace_te_module(k, [half], func_name="k")
    try:
        text = tr.finalize()
    finally:
        tr.close()
    assert "te.make_stride" in text
