# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host-side CuTe DSL / FlyDSL core-API parity (no TiledCopy / TiledMma).

Mirrors FlyDSL ``examples/notebooks/04_layout.ipynb`` and the layout
construction from ``examples/01-vectorAdd.py``, plus CuTe ``idx2crd`` /
``flatten`` / ``make_identity_layout`` / ``make_ordered_layout`` /
``recast_layout`` / ``logical_product``.
"""

from __future__ import annotations

import pytest

from asc.experimental import te


def test_flydsl_notebook_layout_basics():
    layout = te.make_layout((8, 8), stride=(8, 1))
    assert te.get_shape(layout) == (8, 8)
    assert te.get_stride(layout) == (8, 1)
    assert te.size(layout) == 64
    assert te.cosize(layout) == 64
    assert te.rank(layout.shape) == 2
    assert te.depth(layout.shape) == 1


def test_flydsl_notebook_crd2idx_row_vs_col():
    row = te.make_layout((8, 8), stride=(8, 1))
    identity = te.make_identity_layout(4, 8)
    assert te.crd2idx((2, 3), row) == 19
    assert te.crd2idx((2, 3), identity) == 14
    assert row(2, 3) == 19
    assert identity(2, 3) == 14
    assert te.idx2crd(19, row) == (2, 3)
    assert te.idx2crd(14, identity) == (2, 3)


def test_idx2crd_round_trip_on_compact_layouts():
    layouts = (
        te.make_layout((5, 4), stride=(4, 1)),
        te.make_layout((4, 8)),
        te.make_identity_layout(4, 8),
        te.make_ordered_layout((8, 16), (0, 1)),
        te.make_ordered_layout((8, 16), (1, 0)),
    )
    for layout in layouts:
        for idx in range(te.size(layout)):
            coord = te.idx2crd(idx, layout)
            assert te.crd2idx(coord, layout) == idx


def test_idx2crd_accepts_shape_without_stride():
    assert te.idx2crd(11, (5, 4)) == (2, 3)
    assert te.idx2crd(11, (5, 4), (4, 1)) == (2, 3)


def test_flatten_tuple_and_layout():
    assert te.flatten(((4, 2), 16)) == (4, 2, 16)
    nested = te.make_layout(((4, 2), 16), stride=((32, 16), 1))
    flat = te.flatten(nested)
    assert flat.shape == (4, 2, 16)
    assert flat.stride == (32, 16, 1)
    assert flat.pattern is None


def test_make_identity_layout_is_left_major():
    identity = te.make_identity_layout((4, 8))
    compact = te.make_layout((4, 8))
    assert identity.stride == (1, 4)
    assert compact.stride == (8, 1)
    assert identity != compact


def test_make_ordered_layout_matches_stride_order():
    row = te.make_ordered_layout((8, 16), (0, 1))
    col = te.make_ordered_layout((8, 16), (1, 0))
    assert row.stride == (16, 1)
    assert col.stride == (1, 8)
    with pytest.raises(ValueError):
        te.make_ordered_layout((8, 16), (0, 0))
    with pytest.raises(TypeError):
        te.make_ordered_layout(((4, 2), 16), (0, 1))


def test_flydsl_vector_add_tv_layouts():
    """Layout half of FlyDSL ``01-vectorAdd.py`` (no TiledCopy)."""
    thr = te.make_ordered_layout((8, 16), (1, 0))
    val = te.make_ordered_layout((1, 4), (0, 1))
    assert thr.stride == (1, 8)
    # Shape-1 modes canonicalize to stride 0 (CuTe / te compact).
    assert val.shape == (1, 4) and val.stride == (0, 1)
    identity = te.make_identity_layout(16, 16)
    assert te.crd2idx((2, 3), identity) == 2 + 3 * 16


def test_recast_layout_f16_to_f32_and_back():
    row = te.make_layout((8, 16), stride=(16, 1))
    wide = te.recast_layout(row, te.f16, te.f32)
    assert wide.shape == (8, 8) and wide.stride == (8, 1)
    back = te.recast_layout(wide, te.f32, te.f16)
    assert back.shape == row.shape and back.stride == row.stride
    col = te.make_identity_layout(8, 16)
    wide_col = te.recast_layout(col, te.f16, te.f32)
    assert wide_col.shape == (4, 16) and wide_col.stride == (1, 4)
    with pytest.raises(TypeError):
        te.recast_layout(te.make_nz_layout(16, 16, dtype="half"), te.f16, te.f32)


def test_filter_and_right_inverse_flydsl_cute():
    """FlyDSL ``right_inverse`` + CuTe ``filter`` (notebook 04 / dsl.rst)."""
    broadcast = te.make_layout((8, 1, 4), stride=(1, 0, 8))
    assert te.filter(broadcast).shape == (32, )
    layout = te.make_layout((8, 16, 4), stride=(64, 1, 16))
    inverse = te.right_inverse(layout)
    assert inverse.shape == (64, 8) and inverse.stride == (8, 1)
    identity = te.make_identity_layout(4, 8)
    inverse_id = te.right_inverse(identity)
    assert te.size(inverse_id) == te.size(identity)
    assert inverse_id.shape == (32, ) and inverse_id.stride == (1, )


def test_logical_product_is_unzipped_blocked_product():
    block = te.make_layout((16, 16), stride=(16, 1))
    grid = te.make_layout((2, 2), stride=(2, 1))
    product = te.logical_product(block, grid)
    blocked = te.blocked_product(block, grid)
    assert te.is_layout(product)
    assert te.size(product) == te.size(blocked)
    # blocked_product == zip(logical_product): leaf order differs, size matches.
    assert len(product.shape) == 2
    assert blocked.shape == tuple((product.shape[0][i], product.shape[1][i]) for i in range(2))


def test_logical_product_does_not_emit():
    from asc.experimental.te._dispatch import use_backend

    class Recorder:

        def __init__(self):
            self.calls = []

        def emit(self, operation, *args, **kwargs):
            self.calls.append(operation)
            return args[0] if args else None

    block = te.make_layout((16, 16), stride=(16, 1))
    grid = te.make_layout((2, 2), stride=(2, 1))
    recorder = Recorder()
    with use_backend(recorder):
        assert te.is_layout(te.logical_product(block, grid))
    assert recorder.calls == []
