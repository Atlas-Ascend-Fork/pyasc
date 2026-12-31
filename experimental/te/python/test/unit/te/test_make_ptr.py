# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Tests for problem 4: unified make_ptr / memory pointer factories."""

from __future__ import annotations

import pytest

import asc
from asc.experimental.te._te_trace import trace_te_module

te = asc.experimental.te


def test_make_ptr_gm_and_local_aliases():
    gm = te.make_ptr("half", engine=te.AddressSpace.gm, name="gm_a")
    assert gm.engine is te.AddressSpace.gm
    assert gm.dtype == "half"

    l1 = te.make_ptr("half", engine=te.AddressSpace.l1, offset=0)
    assert l1.engine is te.AddressSpace.l1
    assert l1.name == "L1:0"


def test_make_mem_ptr_dispatches_address_space_first():
    l1 = te.make_mem_ptr(te.AddressSpace.l1, "half", 128)
    assert l1.engine is te.AddressSpace.l1
    assert l1.name == "L1:128"


def test_make_local_mem_ptr_names_on_chip_buffer():
    ptr = te.make_local_mem_ptr(te.AddressSpace.l1, "half", 128)
    assert ptr.name == "L1:128"


def test_make_l1_mem_ptr_jit_error_names_caller():
    from asc.language.core.dtype import half

    def k(a: asc.GlobalAddress):
        te.make_l1_mem_ptr("l1_a", dtype="half")

    with pytest.raises(TypeError, match="make_l1_mem_ptr\\('l1_a'"):
        trace_te_module(k, [half], func_name="k")


def test_make_mem_ptr_address_space_form_emits_in_jit():
    from asc.language.core.dtype import half

    def k(a: asc.GlobalAddress):
        te.make_tensor(
            te.make_mem_ptr(te.AddressSpace.l1, "half", 0),
            te.make_nd_ext_layout(8, 8),
        )

    tr = trace_te_module(k, [half], func_name="k")
    try:
        text = tr.finalize()
    finally:
        tr.close()
    assert "te.make_pointer" in text or "MakeMemPtr" in text or "#te<address_space L1>" in text
