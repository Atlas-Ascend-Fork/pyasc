# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host-side branch coverage for te support modules and the shared dtype registry.

Targets the error/edge branches that the feature tests do not reach on their
happy paths: dtype query contract, registry invariants, MLIR capability probe,
layout-spelling helper edges, host atom resolution, and route-table guards.
"""
from types import SimpleNamespace

import numpy as np
import pytest

import asc
from asc.language.core import dtype as _dtypes
from asc.experimental import te
from asc.experimental.te import _routes, _te_values as tv
from asc.experimental.te._routes import AmbiguousRoutingError


# ----------------------------------------------------------------------------------
# _dtypes contract
# ----------------------------------------------------------------------------------
def test_dtype_name_must_be_string():
    with pytest.raises(TypeError, match="must be a string"):
        _dtypes.DataType(123)


def test_dtype_query_contract():
    d = _dtypes
    assert d.int32.is_int() and d.int32.is_signed() and not d.int32.is_unsigned()
    assert d.uint8.is_int() and d.uint8.is_unsigned() and not d.uint8.is_signed()
    assert d.float16.is_float() and d.float16.is_numeric() and not d.float16.is_int()
    assert d.int64.is_numeric() and not d.int64.is_float()
    assert d.void.is_void() and not d.float32.is_void()
    assert d.float16.bitwidth == d.float16.width_bits == 16


def test_dtype_sizeof_edges():
    assert _dtypes.int32.sizeof() == 4
    assert _dtypes.float16.sizeof() == 2
    with pytest.raises(ValueError, match="does not have a bitwidth"):
        _dtypes.void.sizeof()
    with pytest.raises(ValueError, match="integer number of bytes"):
        _dtypes.int4.sizeof()  # 4 bits do not fill a whole byte


def test_dtype_reduce_pickle_roundtrip():
    import pickle

    assert pickle.loads(pickle.dumps(_dtypes.float16)) is _dtypes.float16


def test_dtype_register_rejects_spelling_collision():
    with pytest.raises(RuntimeError, match="claimed by both"):
        # "int8_t" is already the C++ key of int8; the name stays unique.
        _dtypes._register("ghost_int8", 8, _dtypes.DataType.Kind.Int, "i8ghost", "int8_t", 16, (), None)


def test_mlir_supports_none_spelling_and_cache():
    d = _dtypes
    assert d.mlir_supports("fp4x2_e1m2") is False  # mlir=None: no MLIR representation
    first = d.mlir_supports("float16")
    assert first is True
    assert d.mlir_supports("float16") is first  # cached probe result


def test_mlir_supports_parse_failure_returns_false(monkeypatch):
    d = _dtypes
    d._MLIR_PARSE_CACHE.clear()
    monkeypatch.setattr(
        "asc._C.libpyasc.te.ir.load_dialects",
        lambda _ctx: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    assert d.mlir_supports("hif8") is False
    d._MLIR_PARSE_CACHE.clear()


def test_dtype_to_ir_and_from_ir_roundtrip():
    from asc._C import ir as cir
    from asc.language.core.utils import global_builder

    ctx = cir.Context()
    cir.load_dialects(ctx)
    global_builder.set_ir_builder(ctx)
    try:
        assert str(_dtypes.float32.to_ir()) == "f32"
        assert str(_dtypes.uint16.to_ir()) == "ui16"
        assert str(_dtypes.void.to_ir()) == "none"
        assert _dtypes.DataType.from_ir(_dtypes.int32.to_ir()) is _dtypes.int32
        for dtype in (_dtypes.fp8_e4m3fn, _dtypes.fp8_e5m2):
            ir_type = dtype.to_ir()
            assert str(ir_type) == dtype.mlir
            assert _dtypes.DataType.from_ir(ir_type) is dtype
        with pytest.raises(ValueError, match="Pythonic name"):
            _dtypes.DataType.from_ir(global_builder.get_ir_builder().get_index_type())
    finally:
        global_builder.teardown()


# ----------------------------------------------------------------------------------
# _te_values text helpers
# ----------------------------------------------------------------------------------
def test_layout_pattern_name_variants():
    assert tv.layout_pattern_name(4) == "NZ"
    assert tv.layout_pattern_name(99) == "99"  # out-of-range int falls back to str
    assert tv.layout_pattern_name(SimpleNamespace(name="L0C")) == "L0C"
    assert tv.layout_pattern_name("LayoutPattern.ZN") == "ZN"


def test_inner_after_prefix_rejects_mismatch():
    with pytest.raises(TypeError, match="expected !te.ptr"):
        tv._inner_after_prefix("!te.tensor<f16>", "!te.ptr<")


def test_strip_enum_spelling_forms():
    assert tv._strip_enum_spelling("#te<address_space GM>") == "GM"
    assert tv._strip_enum_spelling("#te.address_space<UB>") == "UB"
    assert tv._strip_enum_spelling("L1") == "L1"
    assert tv._strip_enum_spelling("#te<>") == ""


def test_unwrap_pretty_brackets_edges():
    assert tv._unwrap_pretty_brackets("NZ") == "NZ"
    assert tv._unwrap_pretty_brackets("<NZ, x>") == "NZ, x"
    assert tv._unwrap_pretty_brackets("<<>>") == ""


def test_split_layout_fields_canonical_form():
    pattern, shape_text, stride_text = tv._split_layout_fields(
        "#te.layout<ND, #te.layout_trait<dtype = f16, c0 = 16>, "
        "#te.int_tuple<[#te.int_tuple<#te.int<4, 32, true>>]> : #te.int_tuple<[#te.int_tuple<#te.int<1, 32, true>>]>>")
    assert pattern == "ND"
    assert "4" in shape_text and "1" in stride_text


def test_materialize_layout_shape_stride_partial_host_override():
    text = ("!te.layout<< ND, <dtype = f16, c0 = 16>, <[#te.int_tuple<#te.int<4, 32, true>>]> "
            ": <[#te.int_tuple<#te.int<1, 32, true>>]>>>")
    assert tv._materialize_layout_shape_stride(text) == ((4, ), (1, ))
    assert tv._materialize_layout_shape_stride(text, host_shape=(9, )) == ((9, ), (1, ))
    assert tv._materialize_layout_shape_stride(text, host_stride=(3, )) == ((4, ), (3, ))
    assert tv._materialize_layout_shape_stride("garbage", host_shape=(2, ), host_stride=(1, )) == ((2, ), (1, ))


def test_int_tuple_parser_rejects_malformed_without_hanging():
    # A "<"-prefixed fragment that never terminates in ">" must raise, not recurse.
    with pytest.raises(TypeError, match="int_tuple"):
        tv._int_tuple_attr_to_python("<[#te.int_tuple<#te.int<1, 32, true>>]")


# ----------------------------------------------------------------------------------
# core host helpers
# ----------------------------------------------------------------------------------
def test_te_value_types_import_error_returns_none(monkeypatch):
    import sys

    from asc.experimental.te import core

    monkeypatch.setitem(sys.modules, "asc.experimental.te._te_values", None)
    monkeypatch.delattr(asc.experimental.te, "_te_values", raising=False)
    assert core._te_value_types() is None


def test_host_print_tensor_rejects_nonpositive_dump_size():
    tensor = te.from_dlpack(np.zeros((2, 2), dtype=np.float16))
    with pytest.raises(ValueError, match="positive int"):
        te.print_tensor(tensor, dump_size=0)


def test_host_print_tensor_rejects_zero_sized_dump_cap():
    # A zero-extent tensor resolves dump_size to 0 through the shape product,
    # reaching the cap guard inside _format_host_contents.
    tensor = te.from_dlpack(np.zeros((0, 4), dtype=np.float16))
    with pytest.raises(ValueError, match="positive int"):
        te.print_tensor(tensor)


# ----------------------------------------------------------------------------------
# algorithm host atom resolution
# ----------------------------------------------------------------------------------
def test_resolve_atoms_host_fallback_without_backend():
    from asc.experimental.te import algorithm

    copy_atom = algorithm._resolve_copy_atom(te.CopyGM2L1())
    assert copy_atom is not None
    mmad_atom = algorithm._resolve_mmad_atom(te.MmadOperation())
    assert mmad_atom is not None


# ----------------------------------------------------------------------------------
# _routes guards
# ----------------------------------------------------------------------------------
def test_infer_copy_operation_ambiguous_route(monkeypatch):
    monkeypatch.setitem(_routes._ENGINE_ROUTES, ("UB", "GM"), ("CopyA", "CopyB"))
    monkeypatch.setitem(_routes._LAYOUT_ROUTES, "CopyA", (("ND", "ND"), ))
    monkeypatch.setitem(_routes._LAYOUT_ROUTES, "CopyB", (("ND", "ND"), ))
    dst = SimpleNamespace(engine_name="UB", layout=SimpleNamespace(pattern="ND"))
    src = SimpleNamespace(engine_name="GM", layout=SimpleNamespace(pattern="ND"))
    with pytest.raises(AmbiguousRoutingError, match="ambiguous"):
        _routes.infer_copy_operation(dst, src)


def test_is_copy_route_supported_unknown_operation():
    assert _routes.is_copy_route_supported("not_an_op", object(), object()) is False


# ----------------------------------------------------------------------------------
# _algebra_host edges
# ----------------------------------------------------------------------------------
def test_algebra_host_canonicalize_singleton_rest():
    from asc.experimental.te import _algebra_host

    # shape (4, 1) coalesces through the rest_shape == 1 canonicalize branch.
    layout = te.make_layout((4, 1), stride=(1, 1))
    assert _algebra_host.coalesce(layout).shape == (4, )


def test_algebra_host_composition_residual_tail_append():
    from asc.experimental.te import _algebra_host

    # inner (4,) into outer (2, 2): the composition tail survives (rest != 1),
    # driving the result append + final canonicalize branch.
    out = _algebra_host.composition(te.make_layout((2, 2)), te.make_layout((4, )))
    assert out.shape == ((2, 2), )
    assert out.stride == ((2, 0), )


def test_algebra_host_composition_broadcast_inner_stride_zero():
    from asc.experimental.te import _algebra_host

    out = _algebra_host.composition(te.make_layout((4, 4)), te.make_layout((2, 2), stride=(0, 1)))
    assert out.shape == (2, 2)


def test_algebra_host_logical_divide_rejects_nonstatic_divisor():
    from asc.experimental.te import _algebra_host

    layout = te.make_layout((4, 8), stride=(8, 1))
    divisor = te.make_layout(((2, te.dyn), ), stride=((1, 1), ))
    with pytest.raises(TypeError, match="static integer top-level modes"):
        _algebra_host.logical_divide(layout, divisor)
