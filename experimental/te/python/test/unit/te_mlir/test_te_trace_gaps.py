# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Branch coverage for ``TeTrace`` helpers and ``TeJITFunction`` codegen edges.

These exercise the error/fallback branches that feature tests only touch on
their happy paths: element-type spellings, enum parse fallback, version-gated
trait re-raise, scalar materialization, C API result types, and codegen
rejection paths.
"""
from types import SimpleNamespace

import pytest

import asc
from asc.experimental import te


def _libpyasc_available() -> bool:
    try:
        from asc._C import ir
        ctx = ir.Context()
        ir.load_dialects(ctx)
        from asc.experimental.te._mlir_ctx import load_te_dialects
        load_te_dialects(ctx)
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not _libpyasc_available(),
    reason="asc._C / libpyasc pybind11 bindings not importable",
)


def _trace(*specs):
    from asc.experimental.te._te_trace import TeTrace

    return TeTrace("k", list(specs), helpers=None, arg_names=["a"] * len(specs))


# ----------------------------------------------------------------------------------
# element type spellings
# ----------------------------------------------------------------------------------
def test_elem_type_from_spelling_covers_all_factories():
    from asc.experimental.te._te_trace import _elem_type_from_spelling

    tr = _trace()
    try:
        b = tr._b
        for spelling, width in (("i4", 4), ("i8", 8), ("i16", 16), ("i32", 32), ("i64", 64)):
            assert str(_elem_type_from_spelling(b, spelling)) == f"i{width}"
        for spelling, width in (("ui8", 8), ("ui16", 16), ("ui32", 32), ("ui64", 64)):
            assert str(_elem_type_from_spelling(b, spelling)) == f"ui{width}"
        assert str(_elem_type_from_spelling(b, "f16")) == "f16"
        assert str(_elem_type_from_spelling(b, "bf16")) == "bf16"
        assert str(_elem_type_from_spelling(b, "f32")) == "f32"
        assert str(_elem_type_from_spelling(b, "f64")) == "f64"
        # dialect-carried spelling falls through to parse_type
        assert str(_elem_type_from_spelling(b, "!te.hif8")) == "!te.hif8"
    finally:
        tr.close()


def test_trace_init_failure_closes_and_raises():
    from asc.experimental.te._te_trace import TeTrace

    with pytest.raises(KeyError, match="no MLIR element"):
        TeTrace("k", [{"kind": "ptr", "dtype": "ghost_dtype"}], helpers=None)


def test_trace_ip_property_names_builder():
    tr = _trace()
    try:
        assert tr._ip is tr._b
    finally:
        tr.close()


# ----------------------------------------------------------------------------------
# enum attribute parsing fallback
# ----------------------------------------------------------------------------------
class _FlakyParseAttr:
    """Builder proxy that rejects the first enum spelling, then delegates."""

    def __init__(self, real):
        self._real = real
        self.calls = 0

    def __getattr__(self, name):
        return getattr(self._real, name)

    def parse_attr(self, text):
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("first spelling rejected")
        # The fallback spelling may not exist on this toolchain; answer a valid
        # attribute so the loop's second-iteration path is what gets covered.
        return self._real.parse_attr("#te<address_space GM>")


class _AlwaysFailingParseAttr:

    def __init__(self, real):
        self._real = real

    def __getattr__(self, name):
        return getattr(self._real, name)

    def parse_attr(self, text):
        raise RuntimeError(f"cannot parse {text!r}")


def test_te_enum_falls_back_to_dotted_spelling():
    tr = _trace()
    try:
        tr._b = _FlakyParseAttr(tr._b)
        attr = tr._te_enum("address_space", "GM")
        assert "GM" in str(attr)
        assert tr._b.calls == 2
    finally:
        tr.close()


def test_te_enum_raises_after_both_spellings_fail():
    tr = _trace()
    try:
        tr._b = _AlwaysFailingParseAttr(tr._b)
        with pytest.raises(RuntimeError, match="cannot parse"):
            tr._te_enum("address_space", "GM")
    finally:
        tr.close()


def test_mlir_elem_type_reraises_ungated_parse_failure(monkeypatch):
    from asc._C import ir
    from asc.experimental.te import _te_trace as trmod

    def _te_less_ctx():
        ctx = ir.Context()
        ir.load_dialects(ctx)  # no te dialect: !te.hif8 cannot parse here
        return ctx

    monkeypatch.setattr(trmod, "_parse_ctx", _te_less_ctx)
    with pytest.raises(RuntimeError, match="failed to parse"):
        trmod.mlir_elem_type("hif8")  # hif8 is not version-gated: bare re-raise


def test_layout_trait_attr_reraises_ungated_parse_failure():
    tr = _trace()
    try:
        tr._parse_attr = lambda _text: (_ for _ in ()).throw(RuntimeError("parse"))
        with pytest.raises(RuntimeError, match="parse"):
            tr._layout_trait_attr(SimpleNamespace(dtype="f16", c0_element=16))
    finally:
        tr.close()


def test_te_range_plants_yield_when_body_has_no_terminator():
    """Defensive branch: a for-style body without a planted terminator gets one."""
    from asc._C import ir

    tr = _trace()
    try:
        body = ir.Block()  # detached and empty: no terminator
        iv = tr._const_index(0)

        class _FakeForOp:

            def get_body(self):
                return body

            def get_induction_var(self):
                return iv

        class _NoTermBuilder:

            def __init__(self, real):
                self._real = real

            def __getattr__(self, name):
                return getattr(self._real, name)

            def create_scf_ForOp(self, lb, ub, st):
                return _FakeForOp()

        real_builder = tr._b
        tr._b = _NoTermBuilder(real_builder)
        try:
            for i in tr.te_range(4):  # te_range is a generator; exhaustion runs its finally
                assert str(i.value.type) == "i32"
        finally:
            tr._b = real_builder
        assert body.has_terminator()
        assert body.get_terminator().name == "scf.yield"
    finally:
        tr.close()


def test_value_base_from_ir_to_ir_and_type():
    from asc.experimental.te import _te_values as tv

    tr = _trace()
    try:
        raw = tr.const_i32(7)
        wrapped = tv.TeValueBase.from_ir(raw)
        assert wrapped.to_ir() is raw
        assert str(wrapped.type) == "i32"
    finally:
        tr.close()


def test_layout_trait_attr_reraises_version_gated(monkeypatch):

    class _Gated:
        name = "ghost"
        mlir_min_version = (20, 1)

    monkeypatch.setattr("asc.experimental.te.dtype.as_dtype", lambda _d: _Gated())
    tr = _trace()
    try:
        tr._parse_attr = lambda _text: (_ for _ in ()).throw(RuntimeError("parse"))
        with pytest.raises(te.UnsupportedFeatureError, match="upgrade"):
            tr._layout_trait_attr(SimpleNamespace(dtype="f16", c0_element=16))
    finally:
        tr.close()


# ----------------------------------------------------------------------------------
# scalar materialization and C API result types
# ----------------------------------------------------------------------------------
def test_const_scalar_c_type_matrix():
    tr = _trace()
    try:
        assert str(tr.const_scalar(True).type) == "i1"
        assert str(tr.const_scalar(5).type) == "i32"
        assert str(tr.const_scalar(5, "int64_t").type) == "i64"
        assert str(tr.const_scalar(5, "uint64_t").type) == "ui64"
        assert str(tr.const_scalar(5, "size_t").type) == "ui64"
        assert str(tr.const_scalar(1.5).type) == "f32"
        assert str(tr.const_scalar(1.5, "half").type) == "f16"
        assert str(tr.const_scalar(1.5, "bfloat16_t").type) == "bf16"
        assert str(tr.const_scalar(1.5, "double").type) == "f64"
        with pytest.raises(TypeError, match="cannot materialize"):
            tr.const_scalar("text")
    finally:
        tr.close()


def test_cpp_result_type_matrix():
    tr = _trace()
    try:
        assert tr._cpp_result_type("void") is None
        assert str(tr._cpp_result_type("bool")) == "i1"
        assert str(tr._cpp_result_type("int")) == "i32"
        assert str(tr._cpp_result_type("int8_t")) == "i8"
        assert str(tr._cpp_result_type("int64_t")) == "i64"
        assert str(tr._cpp_result_type("uint8_t")) == "ui8"
        assert str(tr._cpp_result_type("size_t")) == "ui64"
        assert str(tr._cpp_result_type("half")) == "f16"
        assert str(tr._cpp_result_type("float")) == "f32"
        assert str(tr._cpp_result_type("double")) == "f64"
        assert str(tr._cpp_result_type("bfloat16_t")) == "bf16"
        assert "emitc.opaque" in str(tr._cpp_result_type("Asc::Tensor"))
        # quotes/backslashes in opaque C types are escaped for the MLIR spelling
        assert "emitc.opaque" in str(tr._cpp_result_type('std::vector<"odd">'))
    finally:
        tr.close()


def test_te_cpp_call_emits_call_opaque():
    tr = _trace()
    try:
        tr.te_cpp_call("Asc::DoThing", [], "void")
        out = tr.te_cpp_call("Asc::GetCount", [], "int32_t")
        text = str(tr.module)
        assert "emitasc.call_opaque" in text
        assert out is not None
    finally:
        tr.close()


# ----------------------------------------------------------------------------------
# async copy / mmad / token plumbing
# ----------------------------------------------------------------------------------
def _cube_views(tr):
    from asc.language.core.ir_value import GlobalAddress
    from asc.language.core.dtype import half

    (a, ) = tr.kernel_args()
    ptr = tr.te_make_pointer(GlobalAddress(handle=a, dtype=half), te.AddressSpace.gm, half)
    gm = tr.te_make_tensor(ptr, tr.te_make_layout(te.make_nd_ext_layout(16, 16)))
    l1 = tr.te_make_tensor(tr.te_make_local_pointer(te.AddressSpace.l1, half, 0),
                           tr.te_make_layout(te.make_nz_layout(16, 16, dtype="half")))
    return gm, l1


def test_async_copy_join_wait_and_mmad_async_with_bias():
    tr = _trace("f16")
    try:
        gm, l1 = _cube_views(tr)
        atom = tr.te_make_copy(te.make_copy(te.CopyGM2L1()))
        t1 = tr.te_copy_async(atom, l1, gm, tr.const_i32(0))
        t2 = tr.te_copy_async(atom, l1, gm, tr.const_i32(0))
        joined = tr.te_join(t1, t2)
        tr.te_wait(joined)

        mmad = tr.te_make_mmad(te.make_mmad(te.MmadOperation()))
        l0a = tr.te_make_tensor(tr.te_make_local_pointer(te.AddressSpace.l0a, "f16", 0),
                                tr.te_make_layout(te.make_nz_layout(16, 16, dtype="f16")))
        l0b = tr.te_make_tensor(tr.te_make_local_pointer(te.AddressSpace.l0b, "f16", 1024),
                                tr.te_make_layout(te.make_zn_layout(16, 16, dtype="f16")))
        l0c = tr.te_make_tensor(tr.te_make_local_pointer(te.AddressSpace.l0c, "f32", 0),
                                tr.te_make_layout(te.make_l0c_layout(16, 16, dtype="f32")))
        bias = tr.te_make_tensor(tr.te_make_local_pointer(te.AddressSpace.bias, "f32", 0),
                                 tr.te_make_layout(te.make_nd_ext_layout(16, 16)))
        token = tr.te_mmad_async(mmad, l0c, l0a, l0b, bias=bias, params=te.MmadParams(16, 16, 16, 0, True))
        assert token is not None
        text = str(tr.module)
        assert "te.mmad_async" in text and "te.join" in text and "te.wait" in text
    finally:
        tr.close()


def test_set_l2_cache_hint():
    tr = _trace("f16")
    try:
        gm, _l1 = _cube_views(tr)
        tr.te_set_l2_cache_hint(gm, te.CacheMode.NORMAL)
        assert "te.set_l2_cache_hint" in str(tr.module)
    finally:
        tr.close()


# ----------------------------------------------------------------------------------
# TeJITFunction codegen rejection paths
# ----------------------------------------------------------------------------------
def _jit_kernel():

    def k(a: asc.GlobalAddress):
        te.make_tensor(te.make_mem_ptr(a), te.make_nd_ext_layout(16, 16))

    return asc.jit(always_compile=True, kernel_type=asc.runtime.config.KernelType.AIC_ONLY, auto_sync=False,
                   npu_arch="dav-3510")(k)


def test_codegen_rejects_unsupported_argument_type():
    from asc.codegen.function_visitor import CodegenOptions
    from asc.codegen.specialization import PlainArgType, Specialization
    from asc.language.core.dtype import DataType

    kernel = _jit_kernel()
    spec = Specialization({"a": PlainArgType(DataType("float64"))}, {})
    with pytest.raises(NotImplementedError, match="GM-pointer, runtime i32"):
        kernel._run_codegen_te_native(spec, CodegenOptions())


def test_codegen_raises_when_lowered_module_fails_verify(monkeypatch):
    from asc.codegen.function_visitor import CodegenOptions
    from asc.codegen.specialization import PointerArgType, Specialization
    from asc.language.core.dtype import half

    class _FakeModule:

        def verify(self):
            return False

    class _FakeTrace:
        module = _FakeModule()
        closed = False

        def finalize(self):
            pass

        def close(self):
            self.closed = True

    fake = _FakeTrace()
    monkeypatch.setattr("asc.experimental.te._te_trace.trace_te_module", lambda *a, **k: fake)
    monkeypatch.setattr("asc.experimental.te._te_trace.lower_te_to_emitasc", lambda *a, **k: None)

    kernel = _jit_kernel()
    spec = Specialization({"a": PointerArgType(half)}, {})
    with pytest.raises(asc.experimental.te.errors.CompilationError, match="failed verify"):
        kernel._run_codegen(spec, CodegenOptions())
    assert fake.closed  # the failed trace is always closed


def test_infer_runtime_arg_types_plain_pointer_path():
    import numpy as np

    kernel = _jit_kernel()
    types = kernel.infer_runtime_arg_types({"a": np.zeros((16, 16), dtype=np.float16)}, {"a": object})
    assert types["a"] is not None


def test_expand_launch_args_plain_pointer_path():
    import numpy as np

    kernel = _jit_kernel()
    arg_types = kernel.infer_runtime_arg_types({"a": np.zeros((16, 16), dtype=np.float16)}, {"a": object})
    out = kernel.expand_launch_args({"a": np.zeros((16, 16), dtype=np.float16)}, arg_types)
    assert len(out) == 1
