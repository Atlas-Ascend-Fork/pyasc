# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Closed te.DType vocabulary: T.f16 / as_dtype, not free-form strings."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import pytest

from asc.language.core import dtype as _dtypes
from asc.experimental import te
from asc.experimental.te.dtype import _DTYPE_TO_CPP, _SPECS, dtype_from_mlir, dtype_to_cpp

# DTypes whose real MLIR spelling postdates the running bindings
# (``DType.mlir_min_version`` — f8E8M0FNU needs LLVM 20, f4E2M1FN needs LLVM 21)
# fail ``Type.parse`` and stay out of JIT round-trips. Every other TENSOR dtype
# parses *and* translates: CodeEmitter emits fp8_e4m3fn_t / fp8_e5m2_t / int4b_t
# natively, so the historical _TRANSLATE_FAIL set is empty.
_MLIR_GATED = frozenset(dt.mlir for dt in _dtypes._CANONICAL.values() if dt.mlir_min_version is not None)
_JIT_SPECS = tuple(spec for spec in _SPECS if spec[3] not in _MLIR_GATED)
_TRANSLATE_SPECS = _JIT_SPECS
# PR #157's emitter prints MLIR bf16 as the distinct C++ spelling bfloat16_t
# (previously conflated with half), so every translatable dtype now has an
# unambiguous canonical MakeMemPtr spelling.
_MEMPTR_SKIPS_CANONICAL = frozenset()


def test_as_dtype_interns_aliases_to_t():
    assert te.as_dtype("f16") is te.T.f16
    assert te.as_dtype("half") is te.T.half
    assert te.T.f16 is te.T.half is te.T.float16
    assert te.as_dtype(te.T.f16) is te.T.f16
    assert te.as_dtype("half").name == "float16"
    assert te.as_dtype("half").cpp == "half"
    assert te.as_dtype(te.T.f16).width_bits == 16
    assert te.as_dtype("f16").c0_element == 16
    assert te.as_dtype("f32") is te.T.f32 is te.T.float
    assert te.as_dtype("float32").name == "float32"
    assert te.as_dtype("float32").cpp == "float"
    assert te.DType is te.dtype.DType
    assert te.as_dtype is te.dtype.as_dtype


def test_as_dtype_rejects_typos_and_none():
    with pytest.raises(ValueError, match="hlaf"):
        te.as_dtype("hlaf")
    with pytest.raises(ValueError, match="hlaf"):
        dtype_to_cpp("hlaf")
    with pytest.raises(ValueError, match="None"):
        te.as_dtype(None)
    with pytest.raises(ValueError, match="F16"):
        te.as_dtype("F16")
    # Spellings no asc-devkit header declares are not kept as aliases.
    with pytest.raises(ValueError, match="int4_t"):
        te.as_dtype("int4_t")


def test_as_dtype_reinterns_known_dtype_and_rejects_forged_names():
    # The closed constructor interns any accepted spelling, so forging a
    # divergent instance through the constructor is no longer possible.
    assert te.DType("half") is te.T.f16
    assert te.DType("float16") is te.T.f16
    assert te.as_dtype(te.T.f16) is te.T.f16
    assert dtype_to_cpp(te.T.f16) == "half"
    assert te.make_gm_mem_ptr("x", te.T.f16).dtype == "half"
    assert te.LayoutTrait(te.T.f16).dtype == "half"
    with pytest.raises(ValueError, match="hlaf"):
        te.DType("hlaf")
    ghost = object.__new__(te.DType)
    object.__setattr__(ghost, "_name", "hlaf")
    object.__setattr__(ghost, "_width_bits", 16)
    object.__setattr__(ghost, "_c0_element", 16)
    object.__setattr__(ghost, "_mlir", "f16")
    with pytest.raises(ValueError, match="hlaf"):
        te.as_dtype(ghost)


def test_dtype_fields_are_read_only():
    with pytest.raises(AttributeError):
        te.T.f16.name = "float"
    with pytest.raises(AttributeError):
        te.T.f16.width_bits = 1
    with pytest.raises(AttributeError):
        te.T.f16.c0_element = 1
    with pytest.raises(AttributeError):
        te.T.f16.mlir = "f32"
    assert te.T.f16.name == "float16"


def test_dtype_repr_eq_hash_str():
    assert repr(te.T.f16) == "DataType('float16')"
    assert str(te.T.f16) == "float16"
    assert te.T.f16 == te.T.half
    assert te.T.f16 != te.T.f32
    assert te.T.f16 != "half"
    assert hash(te.T.f16) == hash(te.T.half)
    assert {te.T.f16, te.T.half, te.T.float16} == {te.T.f16}


def test_as_dtype_accepts_named_and_stringified_objects():

    class Named:
        name = "bf16"

    class StringOnly:

        def __str__(self):
            return "u8"

    class NonStringName:
        name = 123

        def __str__(self):
            return "i32"

    assert te.as_dtype(Named()) is te.T.bf16
    assert te.as_dtype(StringOnly()) is te.T.u8
    assert te.as_dtype(NonStringName()) is te.T.i32


def test_aliases_are_flattened():
    import builtins

    assert "DType" in te.__all__
    assert "T" in te.__all__
    assert "as_dtype" in te.__all__
    assert "dtype" not in te.__all__
    for spec in _SPECS:
        for alias in spec[4]:
            if alias in vars(builtins):
                continue  # never flattened (e.g. "float"); covered by test_flattening_never_shadows_builtins_or_te_api
            assert getattr(te, alias) is getattr(te.T, alias)
            assert alias in te.__all__
    assert te.f16 is te.T.f16 is te.half is te.float16


def _type_checking_annotation_names(path, class_name=None):
    """Collect ``x: DType`` annotation names from ``if TYPE_CHECKING:`` blocks, in declaration order."""
    import ast

    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    names = []

    def collect(if_chain):
        for stmt in if_chain:
            if (isinstance(stmt, ast.If) and isinstance(stmt.test, ast.Name) and stmt.test.id == "TYPE_CHECKING"):
                names.extend(inner.target.id
                             for inner in stmt.body
                             if isinstance(inner, ast.AnnAssign) and isinstance(inner.target, ast.Name))

    if class_name is None:
        collect(tree.body)
    else:
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name == class_name:
                collect(node.body)
    return names


def test_static_dtype_declarations_match_registry():
    """The TYPE_CHECKING mirrors of ``T`` and the flat ``te.<alias>`` names
    (IDE/type-checker visibility, TileLang-style) must cover exactly the live
    TENSOR registry keys — no drift, no stale entries, in registry key order
    (the living-contract test expands ``__all__ += _DTYPE_NAMES`` from the flat
    block, so its order must match the runtime flattening order).

    The flat ``te`` block additionally drops spellings that collide with a
    Python builtin (``float``): those are never flattened onto the package.
    """
    import builtins

    from asc.experimental.te import dtype as dtype_mod

    expected = [key for dt in dtype_mod._TENSOR_DTYPES for key in dt.keys]
    t_names = _type_checking_annotation_names(dtype_mod.__file__, class_name="T")
    flat_names = _type_checking_annotation_names(te.__file__)
    assert t_names == expected, (f"T TYPE_CHECKING block drifted: {sorted(set(t_names) ^ set(expected))} "
                                 f"(or order mismatch: {t_names} vs {expected})")
    builtin_clashes = [key for key in expected if key in vars(builtins)]
    assert builtin_clashes == ["float"], f"unexpected builtin-colliding dtype spellings: {builtin_clashes}"
    expected_flat = [key for key in expected if key not in vars(builtins)]
    assert flat_names == expected_flat, (
        f"te/__init__.py TYPE_CHECKING block drifted: {sorted(set(flat_names) ^ set(expected_flat))} "
        f"(or order mismatch: {flat_names} vs {expected_flat})")


def test_flattening_never_shadows_builtins_or_te_api():
    """``float`` (the AscendC spelling of float32) must not land on the te
    package: ``from asc.experimental.te import *`` can never shadow a builtin.
    The grouped form ``te.T.float`` stays available. A dtype key colliding with
    an existing te public symbol raises RuntimeError at import time."""
    import builtins

    assert "float" not in te.__all__
    assert not hasattr(te, "float")
    assert te.T.float is te.T.f32  # grouped access is unaffected
    assert all(name not in vars(builtins) for name in te._DTYPE_NAMES)
    flat = set(te._DTYPE_NAMES)
    explicit = [name for name in te.__all__ if name not in flat]
    assert not (flat & set(explicit)), "flattened dtype aliases collide with the explicit te API"
    assert len(te.__all__) == len(set(te.__all__)), "duplicate entries in te.__all__"


def test_te_dtype_constructor_is_project_wide_as_dtype_is_tensor_closed():
    """``te.DType`` is ``asc.dtypes.DataType`` and interns any registered hardware
    type. ``te.as_dtype`` is the Tensor API subset and rejects types this API
    does not lower."""
    dt = te.DType("float64")  # in the shared registry; not in the Tensor API subset
    assert dt is _dtypes.float64
    with pytest.raises(ValueError, match="not supported by the Tensor API"):
        te.as_dtype("float64")
    with pytest.raises(ValueError, match="unknown dtype"):
        te.DType("hlaf")


def test_every_spec_and_alias_is_closed():
    assert set(_DTYPE_TO_CPP) == {alias for spec in _SPECS for alias in spec[4]}
    for name, width, c0, mlir, aliases in _SPECS:
        interned = te.as_dtype(name)
        assert interned is getattr(te.T, aliases[0])
        assert interned.cpp == name
        assert interned.width_bits == width
        assert interned.c0_element == c0
        assert interned.mlir == mlir
        assert dtype_from_mlir(mlir) is interned
        for alias in aliases:
            assert te.as_dtype(alias) is interned
            assert getattr(te.T, alias) is interned
            assert dtype_to_cpp(alias) == name


def test_language_datatype_canonicalizes():
    from asc.language.core import dtype as lang

    cases = (
        (lang.half, te.T.f16),
        (lang.float16, te.T.f16),
        (lang.float32, te.T.f32),
        (lang.float_, te.T.f32),
        (lang.int8, te.T.i8),
        (lang.int16, te.T.i16),
        (lang.int32, te.T.i32),
        (lang.int64, te.T.i64),
        (lang.uint8, te.T.u8),
        (lang.uint16, te.T.u16),
        (lang.uint32, te.T.u32),
        (lang.uint64, te.T.u64),
    )
    for lang_dt, interned in cases:
        assert te.as_dtype(lang_dt) is interned
        assert te.make_gm_mem_ptr("x", lang_dt).dtype == interned.cpp
        assert te.LayoutTrait(lang_dt).dtype == interned.cpp
    assert dtype_to_cpp(None) == "float"
    assert te.Pointer("x", None, te.AddressSpace.gm).dtype == "float"
    for bad in (lang.float64, lang.int1, lang.void):
        assert bad.name not in _DTYPE_TO_CPP
        with pytest.raises(ValueError, match="not supported by the Tensor API"):
            te.as_dtype(bad)


def test_shared_registry_identity_across_interfaces():
    """The Tensor API view and the SIMD facade expose the same interned objects."""
    import asc
    from asc.language.core import dtype as dtypes

    assert asc.float16 is te.f16 is te.T.half is dtypes.float16
    assert asc.float32 is te.f32
    assert dtypes.as_dtype("half") is asc.float16
    # The shared registry holds every hardware type. Te decides its own subset.
    assert dtypes.DataType("float64") is dtypes.float64
    assert dtypes.DataType("fp8_e8m0") is dtypes.fp8_e8m0
    with pytest.raises(ValueError, match="not supported by the Tensor API"):
        te.as_dtype(dtypes.float64)
    assert te.as_dtype(dtypes.fp8_e8m0) is te.T.fp8_e8m0


def test_pointer_and_layout_none_and_unknown():
    none_trait = te.LayoutTrait(None)
    assert none_trait.dtype is None and none_trait.c0_element == 16
    assert te.LayoutTrait(None, c0=8).c0_element == 8
    with pytest.raises(ValueError, match="hlaf"):
        te.make_gm_mem_ptr("x", "hlaf")
    with pytest.raises(ValueError, match="hlaf"):
        te.LayoutTrait("hlaf")
    with pytest.raises(ValueError, match="hlaf"):
        te.LayoutTrait("hlaf", c0=16)


def test_layout_trait_aliases_compare_equal():
    assert te.LayoutTrait("f16") == te.LayoutTrait("half")
    assert te.LayoutTrait("float16") == te.LayoutTrait(te.T.f16)


@pytest.mark.parametrize("name,width,c0,mlir,aliases", _SPECS)
def test_host_descriptors_and_emit_use_canonical_cpp(name, width, c0, mlir, aliases):
    expected_layout = f"make_frame_layout<nz_layout_ptn, layout_trait<{name}, Std::Int<{c0}>>>(32, 32)"
    for alias in aliases:
        assert te.make_gm_mem_ptr("x", alias).dtype == name
        assert te.make_local_mem_ptr(te.AddressSpace.l1, alias, 0).dtype == name
        assert te.make_l1_mem_ptr("l1", alias).dtype == name
        assert te.LayoutTrait(alias).dtype == name
        assert te.LayoutTrait(alias).c0_element == c0
        assert te.emit_layout_cpp_expr(te.make_nz_layout(32, 32, dtype=alias)) == expected_layout
        tensor = te.make_tensor(
            te.make_l1_mem_ptr("l1", alias),
            te.make_nz_layout(32, 32, dtype=alias),
        )
        assert tensor.dtype == name


def test_pattern_c0_overrides_keep_canonical_cpp_name():
    l0c = te.make_l0c_layout(32, 32, dtype="f32")
    assert l0c.trait.dtype == "float"
    assert l0c.trait.c0_element == 16
    assert te.emit_layout_cpp_expr(l0c) == (
        "make_frame_layout<nz_layout_ptn, layout_trait<float, Std::Int<16>>>(32, 32)")
    nn = te.make_nn_layout(32, 32, dtype="fp8")
    assert nn.trait.dtype == "fp8_e8m0_t"
    assert nn.trait.c0_element == 2
    assert te.emit_layout_cpp_expr(nn) == (
        "make_frame_layout<nn_layout_ptn, layout_trait<fp8_e8m0_t, Std::Int<2>>>(32, 32)")


def test_trace_only_float8_alias_is_not_in_closed_vocab():
    assert "float8" not in _DTYPE_TO_CPP
    with pytest.raises(ValueError, match="float8"):
        te.as_dtype("float8")


def test_is_dtype_like_accepts_dtype_objects():
    assert te.typing.is_dtype_like(te.T.f16)
    assert te.typing.is_dtype_like("half")
    assert not te.typing.is_dtype_like("")


def test_dtype_from_mlir_rejects_unknown_spelling():
    with pytest.raises(ValueError, match="unknown MLIR element type"):
        dtype_from_mlir("not_a_type")


def _open_trace():
    from asc.language.core.dtype import half
    from asc.experimental.te._te_trace import TeTrace

    return TeTrace("k", [half], helpers=None, arg_names=["a"])


def test_jit_pointer_and_tensor_dtype_roundtrip():
    from asc.language.core.ir_value import GlobalAddress
    from asc.language.core.dtype import half
    from asc.experimental.te._te_trace import mlir_elem_type

    tr = _open_trace()
    try:
        (a, ) = tr.kernel_args()
        for name, _width, _c0, mlir, aliases in _JIT_SPECS:
            alias = aliases[0]
            live = mlir_elem_type(alias)
            assert str(live) == mlir
            assert dtype_from_mlir(live) is te.as_dtype(alias)
            assert dtype_from_mlir(live).cpp == name

            local = tr.te_make_local_pointer(te.AddressSpace.l1, alias, 0)
            assert local.dtype == name
            assert str(local.element_type) == mlir

            gm = tr.te_make_pointer(GlobalAddress(handle=a, dtype=half), te.AddressSpace.gm, alias)
            assert gm.dtype == name
            assert str(gm.element_type) == mlir

            tensor = tr.te_make_tensor(local, tr.te_make_layout(te.make_nz_layout(32, 32, dtype=alias)))
            assert tensor.dtype == name
            assert str(tensor.element_type) == mlir

        ptr = tr.te_make_pointer(GlobalAddress(handle=a, dtype=half), te.AddressSpace.gm, half)
        assert ptr.dtype == "half"
        assert str(ptr.element_type) == "f16"
    finally:
        tr.close()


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


def _l1_l0a_load(alias):
    """Keep a local tensor live so dtype spellings survive translation."""
    l1 = te.make_tensor(
        te.make_local_mem_ptr(te.AddressSpace.l1, alias, 0),
        te.make_nz_layout(32, 32, dtype=alias),
    )
    l0a = te.make_tensor(
        te.make_local_mem_ptr(te.AddressSpace.l0a, alias, 1024),
        te.make_nz_layout(32, 32, dtype=alias),
    )
    te.load_data(l0a, l1)


@contextmanager
def _lowered(fn, dtypes):
    """Yield (te MLIR, emitasc MLIR, translate). C++ names appear only after translate."""
    from asc.experimental.te.runtime import TeCompileOptions
    from asc.runtime.config import KernelType
    from asc.experimental.te._arch import npu_arch_id
    from asc.experimental.te._te_trace import lower_te_to_emitasc, trace_te_module

    opts = TeCompileOptions(matmul_cube_only=True, kernel_type=KernelType.AIC_ONLY, auto_sync=False,
                            npu_arch="dav-3510")
    tr = trace_te_module(fn, dtypes, func_name=fn.__name__)
    try:
        tr.finalize()
        te_mlir = tr.module.operation.get_asm()
        lower_te_to_emitasc(tr.module, materialize_layout=False, target=npu_arch_id(opts.npu_arch))
        emitasc = tr.module.operation.get_asm()
        from asc.experimental.te.runtime import TeCompiler
        yield te_mlir, emitasc, lambda: TeCompiler(opts).lower_translate(tr.module, tr.func_name)
    finally:
        tr.close()


def _assert_te_and_emitasc(te_mlir, emitasc, specs):
    missing = []
    for name, _width, c0, mlir, _aliases in specs:
        # Each stage is asserted in its own spelling. The te dialect carries the
        # trait as an attribute and the pointer's location as an enum attribute;
        # te-to-emitasc re-spells both into the C++ forms it prints -- the trait
        # becomes an opaque template argument named by the canonical C++ type,
        # and the location becomes location::<space>. The dtype spelling is what
        # moves: the trait's is the C++ name, the pointer's stays the MLIR one.
        trait = f"#te.layout_trait<dtype = {mlir}, c0 = {c0}>"
        emitasc_trait = f'#emitc.opaque<"layout_trait<{name}, Std::Int<{c0}>>">'
        emitasc_ptr = f'template_args [#emitc.opaque<"location::l1">, {mlir}]'
        if trait not in te_mlir:
            missing.append(f"te MLIR: {trait}")
        if emitasc_trait not in emitasc:
            missing.append(f"emitasc trait: {emitasc_trait}")
        if emitasc_ptr not in emitasc:
            missing.append(f"emitasc ptr: {emitasc_ptr}")
    assert not missing, "missing MLIR/emitasc spellings:\n  " + "\n  ".join(missing)


def _assert_ascendc_cpp(cpp, specs):
    missing = []
    for name, _width, c0, _mlir, _aliases in specs:
        trait = f"layout_trait<{name}, Std::Int<{c0}>>"
        if trait not in cpp:
            missing.append(trait)
        if name in _MEMPTR_SKIPS_CANONICAL:
            if f"make_mem_ptr<location::l1, {name}>" in cpp:
                missing.append(f"unexpected make_mem_ptr<location::l1, {name}>")
        elif f"make_mem_ptr<location::l1, {name}>" not in cpp:
            missing.append(f"make_mem_ptr<location::l1, {name}>")
    assert not missing, "missing or unexpected AscendC spellings:\n  " + "\n  ".join(missing)


@pytest.mark.skipif(not _libpyasc_available(), reason="asc._C / libpyasc pybind11 bindings not importable")
def test_generated_ascendc_uses_canonical_cpp_for_translatable_types():
    from asc.language.core.dtype import half

    def k(a):
        for spec in _TRANSLATE_SPECS:
            _l1_l0a_load(spec[4][0])
        for alias in ("f16", "float32", "bf16", "u8"):
            _l1_l0a_load(alias)

    with _lowered(k, [half]) as (te_mlir, emitasc, translate):
        _assert_te_and_emitasc(te_mlir, emitasc, _TRANSLATE_SPECS)
        cpp = translate()
        _assert_ascendc_cpp(cpp, _TRANSLATE_SPECS)
        for alias in ("f16", "float32", "u8"):
            assert f"layout_trait<{alias}," not in cpp


@pytest.mark.skipif(not _libpyasc_available(), reason="asc._C / libpyasc pybind11 bindings not importable")
def test_fp8_e8m0_is_carried_as_a_te_dialect_type():
    """The MX scale format parses on the pinned toolchain, without a look-alike.

    Upstream carries e8m0 as the builtin f8E8M0FNU only from MLIR 20, so the
    registry used to gate on that version and parsing raised. The *format* is
    the same either way and AscendC spells it fp8_e8m0_t regardless, so te
    declares it as its own element type - the hif8 precedent, and still the
    real format rather than a substitute for a different one. That is what
    unblocked the L1 -> L0Scale copy routes.
    """
    from asc.experimental.te._te_trace import mlir_elem_type

    assert te.as_dtype("fp8").mlir == "!te.fp8_e8m0"
    assert te.as_dtype("fp8").mlir_min_version is None
    tr = _open_trace()
    try:
        assert "fp8_e8m0" in str(mlir_elem_type("fp8"))
    finally:
        tr.close()

    from asc.language.core.dtype import half
    from asc.experimental.te._te_trace import trace_te_module

    # fp4 is still gated on the MLIR version, so it is what keeps the tracing
    # contract observable now that e8m0 parses: _dispatch passes
    # UnsupportedFeatureError through unwrapped (a deliberate contract:
    # "unavailable in this context" stays distinguishable from a genuine trace
    # failure), so the version error survives tracing intact.
    def k(a):
        te.make_tensor(
            te.make_local_mem_ptr(te.AddressSpace.l1, "fp4", 0),
            te.make_nz_layout(32, 32, dtype="fp4"),
        )

    # MLIR 22 parses fp4 as a builtin; older toolchains reject it with the
    # version-gated UnsupportedFeatureError. Accept only those two outcomes.
    try:
        trace = trace_te_module(k, [half], func_name="k")
    except te.errors.UnsupportedFeatureError as exc:
        assert "f4E2M1FN" in str(exc) and "21" in str(exc)
    else:
        assert "f4E2M1FN" in str(trace.module)
        trace.close()


def test_fp8_family_registered_with_real_mlir_spellings():
    """The asc-devkit fp8 family (common_types.h) with C0_ELEMENT = 32/1 = 32."""
    for name, mlir, cpp in (
        ("fp8_e4m3fn", "f8E4M3FN", "fp8_e4m3fn_t"),
        ("fp8_e5m2", "f8E5M2", "fp8_e5m2_t"),
        ("fp8_e8m0", "!te.fp8_e8m0", "fp8_e8m0_t"),
    ):
        dt = te.as_dtype(name)
        assert dt is getattr(_dtypes, name)
        assert (dt.mlir, dt.cpp, dt.c0_element, dt.width_bits) == (mlir, cpp, 32, 8)
        assert te.as_dtype(name) is dt
    # The full-name C++ spellings from common_types.h are accepted keys.
    assert te.as_dtype("float8_e4m3_t") is te.T.fp8_e4m3fn
    assert te.as_dtype("float8_e5m2_t") is te.T.fp8_e5m2
    assert te.as_dtype("float8_e8m0_t") is te.T.fp8_e8m0


def test_fp4x2_e1m2_is_registered_but_not_a_tensor_api_dtype():
    """asc-devkit declares fp4x2_e1m2_t (C0 64, IsB4Type) but MLIR has no E1M2
    float format. The shared registry keeps it; the Tensor API does not lower it."""
    dt = _dtypes.as_dtype("fp4x2_e1m2_t")
    assert dt is _dtypes.fp4x2_e1m2
    assert dt.mlir is None and dt.mlir_min_version is None
    assert dt.cpp == "fp4x2_e1m2_t" and dt.c0_element == 64
    with pytest.raises(ValueError, match="not supported by the Tensor API"):
        te.as_dtype("fp4x2_e1m2")


def test_fp4_host_contract_and_mlir_capability():
    assert te.as_dtype("fp4") is te.T.fp4 is te.T.f4
    assert te.as_dtype("fp4").cpp == "fp4x2_e2m1_t"
    assert te.as_dtype("fp4").c0_element == 64
    assert te.as_dtype("fp4").mlir_min_version == (21, 0)
    assert dtype_from_mlir("f4E2M1FN") is te.T.fp4
    assert te.make_gm_mem_ptr("x", "fp4").dtype == "fp4x2_e2m1_t"
    assert te.LayoutTrait("fp4").dtype == "fp4x2_e2m1_t"

    from asc.experimental.te._te_trace import mlir_elem_type, trace_te_module
    from asc.language.core.dtype import half, mlir_supports

    supports_fp4 = mlir_supports("fp4")
    tr = _open_trace()
    try:
        if supports_fp4:
            assert str(mlir_elem_type("fp4")) == "f4E2M1FN"
        else:
            with pytest.raises(te.errors.UnsupportedFeatureError, match="f4E2M1FN.*21"):
                mlir_elem_type("fp4")
    finally:
        tr.close()

    def k(a):
        te.make_tensor(
            te.make_local_mem_ptr(te.AddressSpace.l1, "fp4", 0),
            te.make_nz_layout(32, 32, dtype="fp4"),
        )

    if supports_fp4:
        traced = trace_te_module(k, [half], func_name="k")
        traced.close()
    else:
        with pytest.raises(te.errors.UnsupportedFeatureError, match="f4E2M1FN"):
            trace_te_module(k, [half], func_name="k")
