# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host-free metadata reads from *printed* te type spellings.

The pybind11 frontend has no ODS type classes: ``TePointer`` / ``TeLayout`` /
``TeTensor`` / ``TeAtom`` parse their metadata out of the printed type text.
These tests wrap raw SSA values *without* the ``_host_shape`` / ``_host_stride``
cache so every read exercises the spelling parser, and pin the failure modes
(malformed -> ``TypeError``, dynamic leaves -> ``UnsupportedFeatureError``).
"""
from __future__ import annotations

import pytest

from asc.experimental import te
from asc.experimental.te import _te_values as tv
from asc.experimental.te.errors import UnsupportedFeatureError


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


def _fresh_builder():
    from asc._C import ir

    ctx = ir.Context()
    ir.load_dialects(ctx)
    from asc.experimental.te._mlir_ctx import load_te_dialects
    load_te_dialects(ctx)
    builder = ir.Builder(ctx)
    module = builder.create_ModuleOp()
    builder.set_insertion_point_to_start(module.get_body())
    return ir, ctx, builder, module


def _flat_int_tuple(entries):
    leaves = ", ".join(f"#te.int_tuple<#te.int<{int(v)}, 32, true>>" for v in entries)
    return f"#te.int_tuple<[{leaves}]>"


def _make_layout_value(builder, shape, stride, pattern="ND", dtype="f16", c0=16):
    shape_op = builder.create_op("te.make_shape", attributes={"static_value": builder.parse_attr(shape)})
    stride_op = builder.create_op("te.make_stride", attributes={"static_value": builder.parse_attr(stride)})
    return builder.create_op(
        "te.make_layout",
        operands=[shape_op.get_result(0), stride_op.get_result(0)],
        attributes={
            "pattern": builder.parse_attr(f"#te<layout_pattern {pattern}>"),
            "trait": builder.parse_attr(f"#te.layout_trait<dtype = {dtype}, c0 = {c0}>"),
        },
    ).get_result(0)


def _make_gm_f16_pointer(builder, ir):
    return builder.create_op(
        "te.make_pointer",
        attributes={
            "engine": builder.parse_attr("#te<address_space GM>"),
            "elem_type": ir.get_type_attr(builder.get_f16_type()),
        },
    ).get_result(0)


# ----------------------------------------------------------------------------------
# Host-free wrappers read real metadata from the printed spelling
# ----------------------------------------------------------------------------------
def test_flat_layout_metadata_from_spelling():
    _ir, _ctx, builder, _module = _fresh_builder()
    value = _make_layout_value(builder, _flat_int_tuple([128, 64]), _flat_int_tuple([64, 1]))
    layout = tv.TeLayout(value)  # no host cache: everything comes from the type text
    assert layout.pattern == tv.layout_pattern_index("ND")
    assert layout.shape == (128, 64)
    assert layout.stride == (64, 1)
    assert layout.rank == 2


def test_nested_nz_layout_metadata_from_spelling():
    _ir, _ctx, builder, _module = _fresh_builder()
    shape = f"#te.int_tuple<[{_flat_int_tuple((1, 128))}, {_flat_int_tuple((1, 64))}]>"
    stride = f"#te.int_tuple<[{_flat_int_tuple((0, 64))}, {_flat_int_tuple((0, 1))}]>"
    value = _make_layout_value(builder, shape, stride, pattern="NZ")
    layout = tv.TeLayout(value)
    assert layout.pattern == tv.layout_pattern_index("NZ")
    assert layout.shape == ((1, 128), (1, 64))
    assert layout.stride == ((0, 64), (0, 1))
    # rank is the top-level arity (legacy rankOfTuple semantics), not leaf count.
    assert layout.rank == 2


def test_scalar_leaf_layout_rank_is_one():
    _ir, _ctx, builder, _module = _fresh_builder()
    value = _make_layout_value(builder, "#te.int_tuple<#te.int<8, 32, true>>", "#te.int_tuple<#te.int<1, 32, true>>")
    layout = tv.TeLayout(value)
    assert layout.shape == 8
    assert layout.stride == 1
    assert layout.rank == 1


def test_pointer_and_tensor_metadata_from_spelling():
    ir, _ctx, builder, _module = _fresh_builder()
    ptr = tv.TePointer(_make_gm_f16_pointer(builder, ir))
    assert ptr.engine is te.AddressSpace.gm
    assert ptr.engine_name == "GM"
    assert ptr.element_type == "f16"
    assert ptr.dtype == "half"

    layout_value = _make_layout_value(builder, _flat_int_tuple([32, 16]), _flat_int_tuple([16, 1]), pattern="ND")
    tensor_op = builder.create_op("te.make_tensor", operands=[ptr.value, layout_value])
    tensor = tv.TeTensor(tensor_op.get_result(0))
    assert tensor.engine is te.AddressSpace.gm
    assert tensor.dtype == "half"
    assert tensor.element_type == "f16"
    embedded = tensor.layout
    assert embedded.shape == (32, 16)
    assert embedded.stride == (16, 1)
    assert embedded.rank == 2
    assert embedded.pattern == tv.layout_pattern_index("ND")


def test_copy_atom_arch_from_spelling():
    _ir, _ctx, builder, _module = _fresh_builder()
    trait = ("#te.copy_trait<kind = DataCopy, transposed = false, roundMode = DEFAULT, "
             "enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>")
    op = builder.create_op(
        "te.make_copy",
        attributes={"arch": builder.parse_attr("#te<copy_arch L0C2UB>"), "trait": builder.parse_attr(trait)},
    )
    atom = tv.TeAtom(op.get_result(0))
    assert atom.copy_arch == "L0C2UB"
    with pytest.raises(TypeError, match="copy_atom"):
        tv.TeAtom(_make_gm_f16_pointer(builder, _ir)).copy_arch


def test_wrap_dispatches_on_spelling():
    ir, _ctx, builder, _module = _fresh_builder()
    ptr = _make_gm_f16_pointer(builder, ir)
    layout = _make_layout_value(builder, _flat_int_tuple([8, 8]), _flat_int_tuple([8, 1]))
    tensor = builder.create_op("te.make_tensor", operands=[ptr, layout]).get_result(0)
    trait = ("#te.copy_trait<kind = DataCopy, transposed = false, roundMode = DEFAULT, "
             "enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>")
    atom = builder.create_op(
        "te.make_copy",
        attributes={"arch": builder.parse_attr("#te<copy_arch GM2L1>"), "trait": builder.parse_attr(trait)},
    ).get_result(0)
    token = builder.create_op("te.copy_async", operands=[atom, tensor, tensor]).get_result(0)

    assert isinstance(tv.wrap(tensor), tv.TeTensor)
    assert isinstance(tv.wrap(ptr), tv.TePointer)
    assert isinstance(tv.wrap(layout), tv.TeLayout)
    assert isinstance(tv.wrap(atom), tv.TeAtom)
    wrapped_token = tv.wrap(token)
    assert isinstance(wrapped_token, tv.TeAsyncToken)
    assert wrapped_token.resource  # resource mnemonic read back from !te.async_token
    i32 = builder.get_i32(7)
    assert tv.wrap(i32).__class__ is tv.TeValueBase


# ----------------------------------------------------------------------------------
# Failure modes are loud: no silent empty-shape substitution
# ----------------------------------------------------------------------------------
def test_parse_layout_fields_rejects_malformed_spelling():
    with pytest.raises(TypeError, match="shape:stride"):
        tv._parse_layout_fields("!te.layout<garbage>")
    with pytest.raises(TypeError, match="pattern/trait/shape"):
        tv._parse_layout_fields("!te.layout<<ND, <dtype = f16, c0 = 16> : <[...]>>")
    with pytest.raises(TypeError, match="int_tuple"):
        tv._int_tuple_attr_to_python("not-an-attr")


def test_unknown_layout_pattern_raises():
    with pytest.raises(ValueError, match="unknown te layout pattern"):
        tv.layout_pattern_index("NOT_A_PATTERN")


def test_dynamic_layout_pattern_readable_but_shape_raises():
    """A frame layout has dynamic leaves: pattern must still read, shape must refuse."""
    _ir, _ctx, builder, _module = _fresh_builder()
    extent = builder.get_i32(8)
    op = builder.create_op(
        "te.make_frame_layout",
        operands=[extent, extent],
        attributes={
            "pattern": builder.parse_attr("#te<layout_pattern ND_EXT>"),
            "trait": builder.parse_attr("#te.layout_trait<dtype = f16, c0 = 16>"),
        },
    )
    layout = tv.TeLayout(op.get_result(0))
    assert layout.pattern == tv.layout_pattern_index("ND_EXT")
    with pytest.raises(UnsupportedFeatureError, match="dynamic type-only"):
        layout.shape
    with pytest.raises(UnsupportedFeatureError, match="dynamic type-only"):
        layout.stride


def test_host_metadata_short_circuits_dynamic_spelling():
    """Host shape/stride are authoritative: present values never force a parse."""
    _ir, _ctx, builder, _module = _fresh_builder()
    extent = builder.get_i32(8)
    op = builder.create_op(
        "te.make_frame_layout",
        operands=[extent, extent],
        attributes={
            "pattern": builder.parse_attr("#te<layout_pattern ND_EXT>"),
            "trait": builder.parse_attr("#te.layout_trait<dtype = f16, c0 = 16>"),
        },
    )
    layout = tv.TeLayout(op.get_result(0), host_shape=(8, 16), host_stride=(16, 1))
    assert layout.shape == (8, 16)
    assert layout.stride == (16, 1)
    assert layout.rank == 2


# ----------------------------------------------------------------------------------
# Layout algebra results carry no host cache and still answer shape/rank/calls
# ----------------------------------------------------------------------------------
def _trace():
    from asc.experimental.te._te_trace import TeTrace

    return TeTrace("k", [], helpers=None)


def test_algebra_results_read_from_spelling_against_host_oracle():
    tr = _trace()
    try:
        host_outer = te.make_layout((4, 8), stride=(8, 1))
        host_inner = te.make_layout((2, 4), stride=(4, 1))
        composed = tr.te_composition(tr.te_make_layout(host_outer), tr.te_make_layout(host_inner))
        assert composed._host_shape is None  # algebra results never carry the cache
        oracle = te.composition(host_outer, host_inner)
        assert composed.shape == oracle.shape
        assert composed.stride == oracle.stride
        assert composed.rank == tv._tuple_rank(oracle.shape)

        coalesced = tr.te_coalesce(tr.te_make_layout(host_outer))
        assert coalesced.shape == te.coalesce(host_outer).shape

        divided = tr.te_logical_divide(tr.te_make_layout(host_outer), tr.te_make_layout(host_inner))
        oracle_div = te.logical_divide(host_outer, host_inner)
        assert divided.shape == oracle_div.shape
        assert divided.stride == oracle_div.stride
    finally:
        tr.close()


def test_algebra_result_layout_call_folds_statically():
    tr = _trace()
    try:
        host_outer = te.make_layout((5, 4), stride=(4, 1))
        host_inner = te.make_layout((5, 2), stride=(2, 1))
        composed = tr.te_composition(tr.te_make_layout(host_outer), tr.te_make_layout(host_inner))
        assert composed(2, 1) == te.crd2idx((2, 1), te.composition(host_outer, host_inner))
    finally:
        tr.close()


def _as_tuple(node):
    """A single-mode layout may materialize as a scalar leaf or a 1-tuple; normalize."""
    return tuple(node) if isinstance(node, (list, tuple)) else (node, )


def test_complement_codomain_from_spelling():
    tr = _trace()
    try:
        host = te.make_layout((4, 8), stride=(8, 1))
        complemented = tr.te_complement(tr.te_make_layout(host), 64)
        oracle = te.complement(host, 64)
        assert _as_tuple(complemented.shape) == _as_tuple(oracle.shape)
        assert _as_tuple(complemented.stride) == _as_tuple(oracle.stride)
    finally:
        tr.close()


# ----------------------------------------------------------------------------------
# TeTrace.close() semantics
# ----------------------------------------------------------------------------------
def test_trace_close_is_idempotent_and_blocks_emission():
    tr = _trace()
    tr.close()
    tr.close()  # idempotent
    with pytest.raises(RuntimeError, match="closed"):
        tr.finalize()
    with pytest.raises(RuntimeError, match="closed"):
        tr.te_make_layout(te.make_layout((4, 4), stride=(4, 1)))


def test_trace_finalize_then_close_keeps_module_text():
    tr = _trace()
    text = tr.finalize()
    assert "func.func" in text
    tr.close()
    with pytest.raises(RuntimeError, match="closed"):
        tr.te_make_layout(te.make_layout((4, 4), stride=(4, 1)))
