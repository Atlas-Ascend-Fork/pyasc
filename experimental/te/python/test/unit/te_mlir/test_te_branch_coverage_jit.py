# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""JIT / structured-trace branch coverage for ``asc.experimental.te``.

Builds a live ``TeTrace`` (needs ``asc._mlir``) and walks error and wrapper
paths that host-only tests cannot reach.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from asc.experimental import te
from asc.experimental.te import _te_trace as trmod
from asc.experimental.te import _te_values as tv
from asc.experimental.te import jit as tjit
from asc.experimental.te._dispatch import use_backend
from asc.experimental.te._te_trace import TeTrace
from asc.language.core.dtype import half
from asc.language.core.ir_value import GlobalAddress


def _trace(arg_dtypes=None, names=None):
    return TeTrace("k", arg_dtypes or [half], helpers=None, arg_names=names or ["a"])


def test_trace_helpers_and_backend_unknown_op():
    backend = tjit.TeTraceBackend()
    with pytest.raises(te.UnsupportedFeatureError, match="does not implement"):
        backend.emit("not_a_real_operation")
    assert tjit.in_jit() is False
    with pytest.raises(RuntimeError, match="structured TeTrace"):
        tjit._require_structured("copy")
    assert tjit.is_jit_tensor(object()) is False
    assert tjit.is_jit_pointer(object()) is False
    assert tjit._route_trait_type({"cpp_type": "mmad_operation"}) == "mmad_trait"
    assert tjit._route_trait_type({"cpp_type": "copy_gm_to_l1"}) == "gm_to_l1_trait"
    assert tjit._route_trait_type({"cpp_type": "other"}) == "other_trait"


def test_trace_init_unknown_dtype_closes():
    with pytest.raises(Exception):
        TeTrace("k", ["not-a-real-dtype"], helpers=None, arg_names=["a"])


def test_const_bool_val_flag_and_dyn_reject():
    tr = _trace()
    try:
        tr.const_bool(True)
        tr.const_bool(False)
        raw = tr.const_i32(3)
        assert tr._val(raw) is raw
        bidx = tr.get_block_idx()
        tr._loop_bound_index(bidx)
        with pytest.raises(ValueError, match="unknown flag"):
            tr.emit_flag("not_a_flag", 0, 0)
        with pytest.raises(te.UnsupportedFeatureError, match="host-only placeholder"):
            tr.te_make_layout(te.make_layout((te.dyn, 8)))
        (a, ) = tr.kernel_args()
        ptr = tr.te_make_pointer(GlobalAddress(handle=a, dtype=half), te.AddressSpace.gm, half)
        assert isinstance(tv.wrap(ptr.value), tv.TePointer)
        lay = tr.te_make_layout(te.make_nd_ext_layout(16, 16))
        assert isinstance(tv.wrap(lay.value), tv.TeLayout)
        tensor = tr.te_make_tensor(ptr, lay)
        assert isinstance(tv.wrap(tensor.value), tv.TeTensor)
        assert tv.wrap(raw).__class__ is tv.TeValueBase
        assert lay.rank >= 1
        assert tensor.layout.rank >= 1
        flat = tr.te_make_layout(te.make_layout((16, 16), stride=(16, 1)))
        assert flat(1, 2) == 18
        assert tensor.layout((0, 0), (0, 1)) == 1
        tjit.set_active_trace(tr)
        try:
            inner = tr.te_make_layout(te.make_layout((2, ), stride=(1, )))
            composed = flat.compose(inner)
            assert isinstance(composed, tv.TeLayout)
            divided = flat.logical_divide(tr.te_make_layout(te.make_layout((2, 2), stride=(2, 1))))
            assert isinstance(divided, tv.TeLayout)
            assert isinstance(flat.coalesce(), tv.TeLayout)
            assert isinstance(flat.complement(), tv.TeLayout)
        finally:
            tjit.set_active_trace(None)
    finally:
        tjit.set_active_trace(None)
        tr.close()


def test_traceint_neg_ne_bool_ops_and_hash():
    tr = _trace()
    try:
        bidx = tr.get_block_idx()
        neg = -bidx
        ne = bidx != 0
        assert isinstance(neg, tv.TraceInt)
        assert isinstance(ne, tv.TraceBool)
        both = ne & (bidx > 0)
        either = ne | (bidx < 0)
        xored = ne ^ True
        inverted = ~ne
        assert all(isinstance(x, tv.TraceBool) for x in (both, either, xored, inverted))
        assert hash(bidx) == id(bidx)
        assert bidx.to_ir() is bidx.value
        assert ne.to_ir() is ne.value
        txt = str(tr.module)
        assert "arith.cmpi" in txt
        assert "arith.andi" in txt or "arith.ori" in txt
    finally:
        tr.close()


def test_copy_trait_and_params_errors_and_async():
    tr = _trace()
    try:
        (a, ) = tr.kernel_args()
        bidx = tr.get_block_idx()
        gm_ptr = tr.te_make_pointer(GlobalAddress(handle=a, dtype=half), te.AddressSpace.gm, half)
        gm = tr.te_make_tensor(gm_ptr, tr.te_make_layout(te.make_nd_ext_layout(16, 16)))
        l1_ptr = tr.te_make_local_pointer(te.AddressSpace.l1, half, 0)
        l1 = tr.te_make_tensor(l1_ptr, tr.te_make_layout(te.make_nz_layout(16, 16, dtype="half")))
        atom = tr.te_make_copy(te.make_copy(te.CopyGM2L1()))
        with pytest.raises(te.UnsupportedFeatureError, match="no Tensor API copy route"):
            tr._copy_trait_attr("NotAnArch", None)
        with pytest.raises(TypeError, match="is not valid"):
            tr._copy_trait_attr("GM2L1", te.FixpipeTrait())
        with pytest.raises(TypeError, match="Unsupported atom params"):
            tr.te_with_params(atom, object())
        bound = tr.te_with_params(atom, te.FixpipeParams(0, False))
        assert isinstance(bound, tv.TeAtom)
        token = tr.te_copy_async(atom, l1, gm, te.FixpipeParams(0, False))
        assert isinstance(token, tv.TeAsyncToken)
        joined = tr.te_join(token, token)
        tr.te_wait(joined)
        assert isinstance(tv.wrap(token.value), tv.TeAsyncToken)
        mmad_atom = tr.te_make_mmad(te.make_mmad(te.MmadOperation()))
        tjit.set_active_trace(tr)
        try:
            assert isinstance(mmad_atom.with_mmad(m=16, n=16, k=16), tv.TeAtom)
            sliced = gm[0:16, 0:16]
            assert isinstance(sliced, tv.TeTensor)
        finally:
            tjit.set_active_trace(None)
        with pytest.raises(TypeError, match="expects a TeTensor"):
            tr.te_print_tensor(object())
        tr.te_print_tensor(gm, dump_size=bidx)
        tr.te_print_tensor(l1, desc=1, dump_size=16)
        tr.te_printf("hi {}", [bidx])
        for _ in tr.te_range(0, 2, 1):
            pass
        for _ in tr.te_range(0, 2):
            pass
        with pytest.raises(TypeError, match="no structured completion handle"):
            tjit._token_handle(SimpleNamespace(_handle=None))
        with pytest.raises(TypeError, match="Layout descriptor"):
            tjit._coerce_te_layout(tr, object())
        with pytest.raises(ValueError, match="GlobalAddress"):
            tjit.make_local_pointer(te.AddressSpace.gm, half, 0)
    finally:
        tjit.set_active_trace(None)
        tr.close()


def test_bind_kernel_arguments_constexpr_and_mismatch():

    def kernel(a, n, flag):
        return a, n, flag

    tr = TeTrace("k", [{"kind": "ptr", "dtype": half}, "i32"], helpers=None, arg_names=["a", "n"])
    try:
        bound = trmod._bind_kernel_arguments(tr, kernel, [half, "i32"], {"flag": 7})
        assert bound[2] == 7
        assert isinstance(bound[1], tv.TraceInt)
    finally:
        tr.close()

    tr2 = TeTrace("k", [half], helpers=None, arg_names=["a"])
    try:

        def too_few(a, extra):
            return a, extra

        with pytest.raises((RuntimeError, IndexError, KeyError)):
            trmod._bind_kernel_arguments(tr2, too_few, [half, half], None)
    finally:
        tr2.close()


def test_trace_te_module_constexpr_filter_and_body_error():

    def boom(a):
        raise RuntimeError("kernel body failed")

    with pytest.raises(RuntimeError, match="kernel body failed"):
        trmod.trace_te_module(boom, [half])

    def specialized(a, flag):
        te.printf("flag {}", flag)

    trace = trmod.trace_te_module(specialized, [half, "i32"], constexprs={"flag": 3})
    try:
        ir = trace.finalize()
        assert "func.func" in ir
    finally:
        trace.close()


def test_algorithm_backend_passthrough_and_memory_jit_errors():

    class Handle:

        def to_ir(self):
            return "ir"

    class Rec:

        def emit(self, operation, *args, **kwargs):
            return Handle()

    with use_backend(Rec()):
        assert te.algorithm._resolve_copy_atom(Handle()) is not None
        atom = te.make_copy(te.CopyGM2L1)
        assert atom is not None
        mmad = te.make_mmad(te.MmadOperation)
        assert mmad is not None
        with pytest.raises(TypeError, match="cannot build a pointer"):
            te.make_mem_ptr("sym", dtype="half")


def test_trace_remaining_emit_and_algebra_paths():
    tr = TeTrace("k", [half], helpers="// te-branch helpers", arg_names=["a"])
    try:
        (a, ) = tr.kernel_args()
        bidx = tr.get_block_idx()

        class HasIr:

            def to_ir(self):
                return tr.const_i32(1)

        assert tr._val(True) is not None
        assert tr._val(3) is not None
        assert tr._val(HasIr()) is not None
        tr.emit_flag("ascendc.set_flag", 0, 0)
        tr.emit_flag("ascendc.wait_flag", 0, bidx)
        tup = tr.te_make_tuple("shape", [16, bidx])
        assert trmod._tuple_has_runtime_leaf(tup) is True
        tr._make_int_tuple_value(tup, "shape")
        trmod._nested_int_tuple_mixed(tr.te_make_tuple("shape", [1, 2]))
        assert tr._tuple_entries(3) == [3]
        gm_ptr = tr.te_make_pointer(GlobalAddress(handle=a, dtype=half), te.AddressSpace.gm, half)
        gm = tr.te_make_tensor(gm_ptr, tr.te_make_layout(te.make_nd_ext_layout(16, 16)))
        l1 = tr.te_make_tensor(tr.te_make_local_pointer(te.AddressSpace.l1, half, 0),
                               tr.te_make_layout(te.make_nz_layout(16, 16, dtype="half")))
        l0a = tr.te_make_tensor(tr.te_make_local_pointer(te.AddressSpace.l0a, half, 0),
                                tr.te_make_layout(te.make_nz_layout(16, 16, dtype="half")))
        l0b = tr.te_make_tensor(tr.te_make_local_pointer(te.AddressSpace.l0b, half, 0),
                                tr.te_make_layout(te.make_zn_layout(16, 16, dtype="half")))
        l0c = tr.te_make_tensor(tr.te_make_local_pointer(te.AddressSpace.l0c, te.f32, 0),
                                tr.te_make_layout(te.make_l0c_layout(16, 16, dtype=te.f32)))
        ub = tr.te_make_tensor(tr.te_make_local_pointer(te.AddressSpace.ub, half, 0),
                               tr.te_make_layout(te.make_nd_ext_layout(16, 16)))
        assert isinstance(tr.te_size(gm), tv.TraceInt)
        assert isinstance(tr.te_size((16, 16)), tv.TraceInt)
        sliced = tr.te_slice(gm, (0, 0), (8, 8))
        dyn_sliced = tr.te_slice(gm, (bidx, 0), (8, 8))
        tup_sliced = tr.te_slice(gm, tr.te_make_tuple("coord", [0, 0]), tr.te_make_tuple("shape", [8, 8]))
        assert all(isinstance(x, tv.TeTensor) for x in (sliced, dyn_sliced, tup_sliced))
        flat = tr.te_make_layout(te.make_layout((16, 16), stride=(16, 1)))
        grid = tr.te_make_layout(te.make_layout((1, 1), stride=(1, 1)))
        assert isinstance(tr.te_blocked_product(flat, grid), tv.TeLayout)
        assert isinstance(tr.te_complement(flat), tv.TeLayout)
        load = tr.te_make_copy(te.make_copy(te.CopyL12L0A(), te.LoadDataTrait()))
        fix = tr.te_make_copy(te.make_copy(te.CopyL0C2GM(), te.FixpipeTrait(enable_relu=True)))
        mmad_atom = tr.te_make_mmad(te.make_mmad(te.MmadOperation(), te.MmadTrait()))
        flag = bidx != 0
        tr.te_make_mmad_params(te.MmadParams(16, 16, 16, 0, flag))
        tr.te_make_mmad_params(te.MmadParams(16, 16, 16, 0, True))
        tr.te_copy(load, l0a, l1)
        tr.te_copy(fix, gm, l0c, te.FixpipeParams(0, False), tr.const_i32(0))
        tr.te_mmad(mmad_atom, l0c, l0a, l0b, params=te.MmadParams(16, 16, 16, 0, True))
        token = tr.te_mmad_async(mmad_atom, l0c, l0a, l0b)
        tr.te_wait(token)
        tr.te_set_l2_cache_hint(gm, te.CacheMode.NORMAL)
        tr.te_printf("%d", [flag])
        for _ in tr.te_range(2):
            pass
        batched = tr.te_make_single_batch_sub_tensor(gm, 0)
        assert isinstance(batched, tv.TeTensor)
        tr.te_print_tensor(gm)
        pretty = te.pretty_str(gm) + te.pretty_str(flat) + te.pretty_str(gm_ptr) + te.pretty_str(bidx)
        assert "?" in pretty or "tensor" in pretty
        tjit.set_active_trace(tr)
        try:
            assert tjit.in_jit() is True
            assert isinstance(tjit.emit_tuple("make_shape", (2, 3)), tv.TeTuple)
            assert isinstance(tjit.emit_size((4, 4)), tv.TraceInt)
            assert isinstance(tjit.emit_layout(te.make_layout((8, 8), stride=(8, 1))), tv.TeLayout)
            host_outer = te.make_layout((16, 16), stride=(16, 1))
            host_inner = te.make_layout((2, ), stride=(1, ))
            assert isinstance(tjit.emit_composition(host_outer, host_inner), tv.TeLayout)
            assert isinstance(tjit.emit_logical_divide(host_outer, te.make_layout((2, 2), stride=(2, 1))), tv.TeLayout)
            assert isinstance(tjit.emit_coalesce(host_outer), tv.TeLayout)
            assert isinstance(tjit.emit_complement(host_outer), tv.TeLayout)
            assert isinstance(tjit.emit_blocked_product(host_outer, te.make_layout((1, 1), stride=(1, 1))), tv.TeLayout)
            assert isinstance(tjit.emit_slice(gm, (0, 0), (8, 8)), tv.TeTensor)
            with pytest.raises(ValueError, match="only valid on a GM"):
                tjit.emit_set_l2_cache_hint(ub, te.CacheMode.NORMAL)
            tjit.emit_set_l2_cache_hint(gm, te.CacheMode.NORMAL)
            wrap_atom = tv.wrap(load.value)
            wrap_tok = tv.wrap(token.value)
            assert isinstance(wrap_atom, tv.TeAtom)
            assert isinstance(wrap_tok, tv.TeAsyncToken)
        finally:
            tjit.set_active_trace(None)
        ir_txt = tr.finalize()
        assert "func.func" in ir_txt
        assert tr.finalize() == ir_txt
    finally:
        tjit.set_active_trace(None)
        tr.close()


def test_bind_dn_ext_and_version_gate(monkeypatch):
    dn = trmod._bind_static_tensor_layout({"pattern": "DN_EXT", "frame_args": (8, 16)})
    assert dn.pattern == te.LayoutPattern.DN_EXT
    dyn = trmod._bind_dynamic_tensor_layout({"pattern": "DN_EXT", "frame_args": (te.dyn, 16)}, (8, ))
    assert dyn.frame_args == (8, 16)

    class Gated:
        name = "ghost"
        mlir_min_version = (20, 1)

    monkeypatch.setattr("asc.experimental.te.dtype.as_dtype", lambda _dtype: Gated())
    with pytest.raises(te.UnsupportedFeatureError, match="upgrade"):
        trmod._reraise_if_version_gated("ghost", "f99", RuntimeError("parse"))
    fake = SimpleNamespace(structured=False)
    tjit.set_active_trace(fake)
    try:
        assert tjit._structured_trace() is None
    finally:
        tjit.set_active_trace(None)


def test_trace_leftover_error_and_token_paths():
    assert trmod._normalize_kernel_spec({"kind": "ptr", "dtype": half}, name=None)["kind"] == "ptr"
    assert trmod._dynamic_extent_count({"kind": "tensor", "dynamic": True, "shape": (te.dyn, 8)}) == 1

    class Ungated:
        name = "half"
        mlir_min_version = None

    import asc.experimental.te.dtype as te_dtype
    original = te_dtype.as_dtype
    te_dtype.as_dtype = lambda _dtype: Ungated()
    try:
        trmod._reraise_if_version_gated("half", "f16", RuntimeError("parse"))
    finally:
        te_dtype.as_dtype = original

    tr = _trace()
    try:
        (a, ) = tr.kernel_args()
        bidx = tr.get_block_idx()
        with pytest.raises(te.UnsupportedFeatureError, match="host-only placeholder"):
            tr._extent_operand(te.dyn, "frame layout")
        tr._reject_dyn_placeholder(tr.te_make_tuple("shape", [1, 2]), "shape")
        with pytest.raises(te.UnsupportedFeatureError, match="host-only placeholder"):
            tr._reject_dyn_placeholder(tr.te_make_tuple("shape", [te.dyn]), "shape")
        gm_ptr = tr.te_make_pointer(GlobalAddress(handle=a, dtype=half), te.AddressSpace.gm, half)
        gm = tr.te_make_tensor(gm_ptr, tr.te_make_layout(te.make_nd_ext_layout(16, 16)))
        l1 = tr.te_make_tensor(tr.te_make_local_pointer(te.AddressSpace.l1, half, 0),
                               tr.te_make_layout(te.make_nz_layout(16, 16, dtype="half")))
        l0a = tr.te_make_tensor(tr.te_make_local_pointer(te.AddressSpace.l0a, half, 0),
                                tr.te_make_layout(te.make_nz_layout(16, 16, dtype="half")))
        atom = tr.te_make_copy(te.make_copy(te.CopyGM2L1()))
        mmad_atom = tr.te_make_mmad(te.make_mmad(te.MmadOperation()))
        params_val = tr.te_make_mmad_params(te.MmadParams(16, 16, 16, 0, True))
        bound = tr.te_with_params(mmad_atom, params_val)
        assert isinstance(bound, tv.TeAtom)
        tr.te_copy_async(atom, l1, gm, tr.const_i32(0))
        l0b = tr.te_make_tensor(tr.te_make_local_pointer(te.AddressSpace.l0b, half, 0),
                                tr.te_make_layout(te.make_zn_layout(16, 16, dtype="half")))
        l0c = tr.te_make_tensor(tr.te_make_local_pointer(te.AddressSpace.l0c, te.f32, 0),
                                tr.te_make_layout(te.make_l0c_layout(16, 16, dtype=te.f32)))
        tr.te_mmad(mmad_atom, l0c, l0a, l0b)
        tjit.set_active_trace(tr)
        try:
            te.print_tensor(gm, dump_size=bidx)
            te.const_expr(3)
            with pytest.raises(TypeError, match="compile-time"):
                te.const_expr(bidx)
        finally:
            tjit.set_active_trace(None)

        def kernel(a, n):
            return a, n

        tr2 = TeTrace("k", [half, "i32", "i32"], helpers=None, arg_names=["a", "n", "extra"])
        try:
            with pytest.raises(RuntimeError, match="unused func args"):
                trmod._bind_kernel_arguments(tr2, kernel, [half, "i32"], None)
        finally:
            tr2.close()

        class DynShape:
            _te_kind = "tensor"
            shape = (bidx, 8)

        tjit.set_active_trace(tr)
        try:
            n = te.core._resolve_dump_size(DynShape(), None)
            assert n is bidx or isinstance(n, tv.TraceInt)
        finally:
            tjit.set_active_trace(None)
        from asc.experimental.te import _te_values as tvmod
        original_dfm = tvmod.dtype_from_mlir
        tvmod.dtype_from_mlir = lambda _elem: SimpleNamespace(cpp=None, name="ghost")
        try:
            with pytest.raises(RuntimeError, match="no AscendC spelling"):
                _ = gm.dtype
            with pytest.raises(RuntimeError, match="no AscendC spelling"):
                _ = gm_ptr.dtype
        finally:
            tvmod.dtype_from_mlir = original_dfm
        # The embedded layout view reads metadata from the tensor's type spelling;
        # a parse failure must surface loudly (never a silent empty shape).
        embedded = gm.layout
        assert embedded.shape == gm.shape

        def _boom(_text):
            raise TypeError("boom")

        original_parse = tvmod._parse_layout_fields
        tvmod._parse_layout_fields = _boom
        try:
            with pytest.raises(TypeError, match="boom"):
                _ = tv.TeTensor(gm.value).layout.shape  # no host cache -> parse error surfaces
        finally:
            tvmod._parse_layout_fields = original_parse
    finally:
        tjit.set_active_trace(None)
        tr.close()


def test_size_and_assume_on_trace_scalar():
    tr = _trace()
    try:
        bidx = tr.get_block_idx()
        tjit.set_active_trace(tr)
        try:
            assert te.assume(bidx, 1) is bidx
            sized = te.size(bidx)
            assert sized is bidx or isinstance(sized, tv.TraceInt)
            te.printf("%d", bidx)
            te.printf("plain {}", 4)
        finally:
            tjit.set_active_trace(None)
    finally:
        tjit.set_active_trace(None)
        tr.close()
