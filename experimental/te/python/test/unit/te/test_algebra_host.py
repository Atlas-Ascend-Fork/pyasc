# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Tests for problem 8: host-side layout algebra folds."""

from __future__ import annotations

from asc.experimental import te


def test_blocked_product_nz_on_host_without_backend():
    block = te.make_pattern_layout("ND", te.LayoutTrait("half", c0=16), (16, 16), (16, 1))
    grid = te.make_layout((8, 4), stride=(1, 8))
    nz = te.blocked_product(block, grid)
    assert isinstance(nz, te.Layout)
    ref = te.make_nz_layout(128, 64, dtype="half")
    assert nz.shape == ref.shape
    assert nz.stride == ref.stride


def test_blocked_product_zn_on_host_without_backend():
    block = te.make_layout((16, 16), stride=(1, 16))
    grid = te.make_layout((8, 4), stride=(4, 1))
    zn = te.blocked_product(block, grid)
    ref = te.make_zn_layout(128, 64, dtype="half")
    assert zn.shape == ref.shape
    assert zn.stride == ref.stride


def test_blocked_product_l0c_on_host_without_backend():
    block = te.make_layout((16, 16), stride=(16, 1))
    grid = te.make_layout((8, 4), stride=(1, 8))
    l0c = te.blocked_product(block, grid)
    ref = te.make_l0c_layout(128, 64, dtype="float")
    assert l0c.shape == ref.shape
    assert l0c.stride == ref.stride


def test_coalesce_on_host_without_backend():
    layout = te.make_layout((4, 5), stride=(5, 1))
    folded = te.coalesce(layout)
    assert isinstance(folded, te.Layout)


def test_composition_on_host_without_backend():
    outer = te.make_layout((16, 16), stride=(16, 1))
    inner = te.make_layout((2, ), stride=(1, ))
    composed = te.composition(outer, inner)
    assert isinstance(composed, te.Layout)


def test_complement_on_host_without_backend():
    layout = te.make_layout((4, ), stride=(1, ))
    comp = te.complement(layout)
    assert isinstance(comp, te.Layout)


def test_logical_divide_on_host_without_backend():
    layout = te.make_layout((16, 16), stride=(16, 1))
    tile = te.make_layout((4, 4), stride=(4, 1))
    divided = te.logical_divide(layout, tile)
    assert isinstance(divided, te.Layout)


def test_filter_drops_broadcast_modes():
    layout = te.make_layout((8, 1, 4), stride=(1, 0, 8))
    folded = te.filter(layout)
    assert folded.shape == (32, )
    assert folded.stride == (1, )


def test_right_inverse_matches_pycute_example():
    layout = te.make_layout((8, 16, 4), stride=(64, 1, 16))
    inverse = te.right_inverse(layout)
    assert inverse.shape == (64, 8)
    assert inverse.stride == (8, 1)


def test_filter_and_right_inverse_do_not_emit():
    from asc.experimental.te._dispatch import use_backend

    class Recorder:

        def __init__(self):
            self.calls = []

        def emit(self, operation, *args, **kwargs):
            self.calls.append(operation)
            return args[0] if args else None

    layout = te.make_layout((4, 8), stride=(8, 1))
    recorder = Recorder()
    with use_backend(recorder):
        assert te.is_layout(te.filter(layout))
        assert te.is_layout(te.right_inverse(layout))
    assert recorder.calls == []


def test_logical_product_on_host_without_backend():
    block = te.make_layout((16, 16), stride=(16, 1))
    grid = te.make_layout((2, 2), stride=(2, 1))
    product = te.logical_product(block, grid)
    assert isinstance(product, te.Layout)
    assert te.size(product) == te.size(te.blocked_product(block, grid))


def test_algebra_emit_wins_with_backend():
    from asc.experimental.te._dispatch import use_backend

    class Recorder:

        def __init__(self):
            self.calls = []

        def emit(self, operation, *args, **kwargs):
            self.calls.append(operation)
            return args[0] if args else None

    layout = te.make_layout((4, 5), stride=(5, 1))
    recorder = Recorder()
    with use_backend(recorder):
        te.coalesce(layout)
    assert recorder.calls == ["coalesce"]
