# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Unit tests for the structured-te value wrappers + TraceInt operator overloads (Phase E / E-1).

These exercise the C1 "metadata-in-types" property: a ``TeTensor`` / ``TePointer`` / ``TeLayout``
wrapper reads engine / dtype / layout back from its ``te`` result type (no hand-stored fields),
and ``TraceInt`` arithmetic emits ``arith.*`` ops on the active trace.
"""
from __future__ import annotations

import pytest
from asc.language.core.dtype import half
from asc.experimental.te import layout as _layout
from asc.experimental.te import memory as _memory
from asc.experimental.te._te_trace import TeTrace
from asc.experimental.te._te_values import TeLayout, TeTensor, TraceBool, TraceInt


def _make_trace():
    return TeTrace("k", [half], helpers=None, arg_names=["a"])


def test_pointer_wrapper_reads_metadata_from_type():
    tr = _make_trace()
    try:
        (a, ) = tr.kernel_args()
        from asc.language.core.ir_value import GlobalAddress
        ptr = tr.te_make_pointer(GlobalAddress(handle=a, dtype=half), _memory.AddressSpace.gm, half)
        # engine / dtype recovered from the !te.ptr type, not a cached field.
        assert ptr.engine is _memory.AddressSpace.gm
        assert ptr.engine_name == "GM"
        assert ptr.dtype == "half"
        assert str(ptr.element_type) == "f16"
    finally:
        tr.close()


def test_tensor_and_layout_wrapper_read_metadata_from_type():
    tr = _make_trace()
    try:
        (a, ) = tr.kernel_args()
        from asc.language.core.ir_value import GlobalAddress
        ptr = tr.te_make_pointer(GlobalAddress(handle=a, dtype=half), _memory.AddressSpace.gm, half)
        host_layout = _layout.make_nz_layout(128, 64, dtype="half")
        lay = tr.te_make_layout(host_layout)
        assert isinstance(lay, TeLayout)
        from asc.experimental.te._te_values import layout_pattern_index
        assert lay.pattern == layout_pattern_index("NZ")
        assert lay.shape == host_layout.shape
        assert len(lay.shape) == 2

        tensor = tr.te_make_tensor(ptr, lay)
        assert isinstance(tensor, TeTensor)
        # engine_name / layout.shape read from the !te.tensor type (materialized to Python tuples).
        assert tensor.engine_name == "GM"
        assert tensor.engine is _memory.AddressSpace.gm
        assert tensor.layout.shape == host_layout.shape
        # no legacy hand-stored slice metadata fields on the structured wrapper.
        assert not hasattr(tensor, "slice_shape")
        assert not hasattr(tensor, "parent")
    finally:
        tr.close()


def test_traceint_arithmetic_emits_arith_ops():
    tr = _make_trace()
    try:
        bidx = tr.get_block_idx()
        assert isinstance(bidx, TraceInt)
        m_iter = bidx % 1  # -> arith.remsi
        n_iter = bidx // 1  # -> arith.divsi
        prod = m_iter * 128  # -> arith.muli
        rprod = 128 * m_iter  # __rmul__ -> arith.muli
        total = prod + n_iter  # -> arith.addi
        diff = total - 1  # -> arith.subi
        is_zero = m_iter == 0  # -> arith.cmpi eq -> TraceBool
        assert isinstance(prod, TraceInt) and isinstance(rprod, TraceInt)
        assert isinstance(total, TraceInt) and isinstance(diff, TraceInt)
        assert isinstance(is_zero, TraceBool)

        txt = str(tr.module)
        for op in ('PyAscTeBlockIdx', "arith.remsi", "arith.divsi", "arith.muli", "arith.addi", "arith.subi",
                   "arith.cmpi"):
            assert op in txt, f"missing {op}"
    finally:
        tr.close()


def test_traceint_ordering_and_reflected_ops_build():
    """Ordered comparisons emit signed cmpi predicates; const-on-left reflected ops build."""
    tr = _make_trace()
    try:
        bidx = tr.get_block_idx()
        lt, le, gt, ge = bidx < 4, bidx <= 4, bidx > 4, bidx >= 4
        assert all(isinstance(x, TraceBool) for x in (lt, le, gt, ge))
        # constant on the left -> reflected operators must build the op (not return NotImplemented).
        rsub = 10 - bidx  # __rsub__  -> subi(10, bidx)
        rfloor = 256 // bidx  # __rfloordiv__ -> divsi(256, bidx)
        rmod = 256 % bidx  # __rmod__  -> remsi(256, bidx)
        radd = 5 + bidx  # __radd__
        rmul = 3 * bidx  # __rmul__
        assert all(isinstance(x, TraceInt) for x in (rsub, rfloor, rmod, radd, rmul))

        txt = str(tr.module)
        # The module stringifies in generic form, so the predicate prints as an int code, not a
        # mnemonic. Assert the four SIGNED predicates (slt=2, sle=3, sgt=4, sge=5 — never the
        # unsigned 6..9) are present; that is exactly what finding #8 (signed, like remsi/divsi) wants.
        assert txt.count("arith.cmpi") == 4
        for code in ("predicate = 2", "predicate = 3", "predicate = 4", "predicate = 5"):
            assert code in txt, f"missing signed cmpi {code}"
    finally:
        tr.close()


def test_traced_value_in_python_bool_context_raises():
    """A traced i32/i1 has no compile-time truth value; using it in if/and/assert must raise."""
    tr = _make_trace()
    try:
        bidx = tr.get_block_idx()
        with pytest.raises(TypeError, match="boolean context"):
            bool(bidx)
        is_zero = bidx == 0  # TraceBool
        assert isinstance(is_zero, TraceBool)
        with pytest.raises(TypeError, match="boolean context"):
            if is_zero:  # noqa: SIM102 - intentionally forces TraceBool.__bool__
                pass
    finally:
        tr.close()


def test_runtime_bool_value_still_flows_via_value():
    """`cmatrix_init=(k_iter == 0)` must lower through .value (no Python bool() call)."""
    from asc.experimental.te.atom import MmadParams

    tr = _make_trace()
    try:
        k_iter = tr.get_block_idx()
        cmatrix = k_iter == 0  # TraceBool, used as a runtime i1 operand (not a Python bool)
        params = MmadParams(16, 16, 16, 0, cmatrix)
        tr.te_make_mmad_params(params)  # must not raise (no bool() on the TraceBool)
        txt = str(tr.module)
        assert "arith.extui" in txt and "te.make_mmad_params" in txt
    finally:
        tr.close()


def test_wrapper_method_without_active_trace_raises_clearly():
    """Structured wrapper methods must fail clearly off-trace, not crash into the legacy path."""
    import asc.experimental.te.jit as tjit
    from asc.language.core.ir_value import GlobalAddress

    tr = _make_trace()
    tjit.set_active_trace(None)  # ensure no active structured trace is installed
    try:
        (a, ) = tr.kernel_args()
        ptr = tr.te_make_pointer(GlobalAddress(handle=a, dtype=half), _memory.AddressSpace.gm, half)
        tensor = tr.te_make_tensor(ptr, tr.te_make_layout(_layout.make_nz_layout(128, 64, dtype="half")))
        with pytest.raises(RuntimeError, match="active @asc.jit trace"):
            tensor.slice(tr.te_make_tuple("coord", [0, 0]), tr.te_make_tuple("shape", [16, 16]))
    finally:
        tjit.set_active_trace(None)
        tr.close()


def test_traced_tensor_has_the_base_tensor_accessors():
    """tensor() / size() / capacity(), as base_tensor declares them."""
    from asc.language.core.ir_value import GlobalAddress

    tr = _make_trace()
    try:
        (a, ) = tr.kernel_args()
        ptr = tr.te_make_pointer(GlobalAddress(handle=a, dtype=half), _memory.AddressSpace.gm, half)
        tensor = tr.te_make_tensor(ptr, _layout.make_nd_ext_layout(4, 8))
        assert tensor.tensor() is tensor
        assert tensor.size() == 32
        assert tensor.capacity() == 32
    finally:
        tr.close()
