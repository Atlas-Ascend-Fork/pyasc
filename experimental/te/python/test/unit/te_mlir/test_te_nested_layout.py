# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Regression: hierarchical (nested) host Layouts must reach the te IR with their mode
grouping intact, not flattened. ``_te_trace.te_make_layout`` previously called
``flat_shape()``/``flat_stride()`` and collapsed e.g. ((2,3),(4,5)) to (2,3,4,5), so the
te algebra (which recurses per top mode) computed on the wrong profile. (P0 #1.)
"""
from asc.experimental.te._te_trace import TeTrace
from asc.experimental.te.layout import make_layout


def _emit_layout_text(layout) -> str:
    tr = TeTrace("k", ["f16"], arg_names=["a"])
    try:
        tr.te_make_layout(layout)
        txt = tr.finalize()  # appends func.return so the module verifies
        assert tr.module.operation.verify()
        return txt
    finally:
        tr.close()


def test_nested_layout_preserves_mode_grouping():
    # ((2,3),(4,5)) must stay a 2-mode nested int_tuple, not flatten to (2,3,4,5).
    txt = _emit_layout_text(make_layout(((2, 3), (4, 5)), stride=((1, 2), (6, 24))))
    assert "#te.int_tuple<[#te.int_tuple<[" in txt, "nested grouping was flattened"
    # the deepest leaves survive (5 only appears if the second top-mode kept its pair)
    assert "#te.int<5, 32, true>" in txt


def test_flat_layout_unchanged():
    # A flat (rank-1-per-mode) layout still emits the flat leaf list (no regression).
    txt = _emit_layout_text(make_layout((4, 8), stride=(8, 1)))
    assert "#te.int<4, 32, true>" in txt and "#te.int<8, 32, true>" in txt
    # no spurious extra nesting level for a flat layout
    assert "#te.int_tuple<[#te.int_tuple<[" not in txt
