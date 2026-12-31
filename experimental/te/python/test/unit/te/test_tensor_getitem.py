# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Tests for static and runtime tensor[slice] sugar."""

from __future__ import annotations

import pytest

from asc.experimental import te


def test_host_tensor_getitem_slice_form():
    t = te.make_tensor(te.make_l1_mem_ptr("l1", "half"), te.make_nz_layout(128, 64, dtype="half"))
    tile = t[0:64, 0:64]
    assert isinstance(tile, te.TensorSlice)
    assert tile.slice_shape == (64, 64)
    assert tile.coord == (0, 0)


def test_host_tensor_getitem_coord_shape_form():
    t = te.make_tensor(te.make_l1_mem_ptr("l1", "half"), te.make_nz_layout(128, 64, dtype="half"))
    tile = t[(0, 0), (64, 64)]
    assert tile.slice_shape == (64, 64)


def test_host_tensor_getitem_rejects_scalar_index():
    t = te.make_tensor(te.make_l1_mem_ptr("l1", "half"), te.make_nz_layout(128, 64, dtype="half"))
    with pytest.raises(TypeError):
        t[0]


def test_host_tensor_getitem_rejects_ellipsis():
    t = te.make_tensor(te.make_l1_mem_ptr("l1", "half"), te.make_nz_layout(128, 64, dtype="half"))
    with pytest.raises(te.UnsupportedFeatureError):
        t[..., 0]


def test_host_tensor_getitem_rejects_non_int_slice_bounds():
    t = te.make_tensor(te.make_l1_mem_ptr("l1", "half"), te.make_nz_layout(128, 64, dtype="half"))

    class TraceInt:
        pass

    with pytest.raises(te.UnsupportedFeatureError):
        t[TraceInt():64, 0:64]


def test_host_tensor_getitem_rejects_invalid_static_bounds():
    t = te.make_tensor(te.make_l1_mem_ptr("l1", "half"), te.make_nz_layout(128, 64, dtype="half"))
    with pytest.raises(ValueError, match="start <= stop"):
        t[32:16, 0:64]
    with pytest.raises(ValueError, match="non-negative"):
        t[(0, 0), (-1, 64)]
    with pytest.raises(IndexError, match="exceeds tensor extent"):
        t[120:136, 0:64]


def test_jit_tensor_slice_rejects_invalid_static_bounds():
    import asc
    from asc.language.core.dtype import half
    from asc.experimental.te._te_trace import trace_te_module

    def out_of_bounds(a: asc.GlobalAddress):
        gm = te.make_tensor(te.make_mem_ptr(a), te.make_nd_ext_layout(128, 64))
        gm[200:216, 0:64]

    def negative_coord(a: asc.GlobalAddress):
        gm = te.make_tensor(te.make_mem_ptr(a), te.make_nd_ext_layout(128, 64))
        te.slice_(gm, te.make_coord(-1, 0), te.make_shape(16, 64))

    with pytest.raises(IndexError, match="exceeds tensor extent"):
        trace_te_module(out_of_bounds, [half], func_name="out_of_bounds")
    with pytest.raises(ValueError, match="non-negative"):
        trace_te_module(negative_coord, [half], func_name="negative_coord")


def test_host_tensor_getitem_emits_in_jit():
    import asc
    from asc.language.core.dtype import half
    from asc.experimental.te._te_trace import trace_te_module

    def k(a: asc.GlobalAddress):
        te.make_tensor(te.make_mem_ptr(a), te.make_nd_ext_layout(128, 64))
        te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l1, "half", 0), te.make_nz_layout(64, 64))[0:32, 0:32]

    tr = trace_te_module(k, [half], func_name="k")
    try:
        text = tr.finalize()
    finally:
        tr.close()
    assert "te.slice" in text
