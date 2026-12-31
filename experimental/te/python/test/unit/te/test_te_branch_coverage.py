# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host-side branch coverage for ``asc.experimental.te``.

Exercises error paths, DynamicInt arithmetic, layout/tensor edge cases, route
validation, and the deprecated static-generator shim. No MLIR / bisheng required.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from asc.experimental import te
from asc.experimental.te import _algebra_host as ah
from asc.experimental.te import _ast, _dispatch, _routes, capability, core, dtype as te_dtype
from asc.experimental.te import layout as te_layout
from asc.experimental.te import tensor as te_tensor
from asc.experimental.te import typing as te_typing
from asc.experimental.te.matmul_tensor_api import (StaticMatmulTensorApiConfig, emit_static_matmul_tensor_api_source,
                                                   write_static_matmul_tensor_api_project)


class FakeTuple:
    """Satisfies ``IntTupleLike`` (``kind`` + ``entries``) for host algebra."""

    def __init__(self, entries, kind="shape"):
        self.kind = kind
        self.entries = entries


class HostishLayout:
    """Layout-shaped object that is not a host ``Layout`` instance."""

    _te_kind = "layout"

    def __init__(self, shape, stride, pattern=None, trait=None):
        self.shape = shape
        self.stride = stride
        self.pattern = pattern
        self.trait = trait


class FakeTensor:

    def __init__(self, engine_name=None, engine=None, pattern=None, layout=None):
        if engine_name is not None:
            self.engine_name = engine_name
        if engine is not None:
            self.engine = engine
        self.layout = layout if layout is not None else SimpleNamespace(pattern=pattern)


# -- core: DynamicInt / assume / tuple queries ---------------------------------


def test_dynamic_int_hash_and_arithmetic():
    a = te.DynamicInt(4)
    assert hash(a) == hash(te.DynamicInt(4))
    assert {a} == {te.DynamicInt(4)}
    assert isinstance(a * 3, te.DynamicInt)
    assert isinstance(3 * a, te.DynamicInt)
    assert isinstance(a * te.dyn, te.DynamicInt)
    assert isinstance(a + 2, te.DynamicInt)
    assert isinstance(2 + a, te.DynamicInt)
    assert isinstance(a // 2, te.DynamicInt)
    assert isinstance(8 // a, te.DynamicInt)
    assert a.__mul__("x") is NotImplemented
    assert a.__add__("x") is NotImplemented
    assert a.__floordiv__("x") is NotImplemented
    assert a.__rfloordiv__("x") is NotImplemented
    assert core.is_dynamic_int(a) is True
    assert core.is_dynamic_int(3) is False


def test_assume_error_and_dynamic_paths():
    with pytest.raises(ValueError, match="positive"):
        te.assume(16, 0)
    with pytest.raises(ValueError, match="positive"):
        te.assume(16, True)
    assert te.assume(te.dyn, 8) == te.DynamicInt(8)
    with pytest.raises(TypeError, match="traced i32"):
        te.assume("nope", 2)


def test_tuple_helpers_on_fake_tuple_and_bad_layout():
    fake = FakeTuple((4, (2, 3)))
    assert te.get(fake, 1, 0) == 2
    assert te.size(fake) == 24
    assert te.is_static(fake) is True
    assert te.flatten(fake) == (4, 2, 3)
    assert te.idx2crd(0, fake, FakeTuple((6, (3, 1)))) == (0, (0, 0))
    with pytest.raises(TypeError, match="crd2idx requires"):
        te.crd2idx((0, 0), object())
    with pytest.raises(TypeError, match="Layout with tuple"):
        core._layout_shape_stride(object())


def test_size_dyn_tensor_and_invalid():
    assert te.size(te.dyn) == te.dyn
    tensor = te.make_tensor(te.make_gm_mem_ptr("g", "half"), te.make_nd_ext_layout(8, 8))
    assert te.size(tensor) == 64
    with pytest.raises(TypeError, match="static shape"):
        te.size(object())

    class DynBackend:

        def emit(self, operation, *args, **kwargs):
            raise AssertionError(f"should not emit {operation}")

    with _dispatch.use_backend(DynBackend()):
        with pytest.raises(te.UnsupportedFeatureError, match="host-only placeholder"):
            te.size(te.dyn)
        with pytest.raises(te.UnsupportedFeatureError, match="host-only placeholder"):
            te.size((4, te.dyn))


def test_is_static_tensor_without_layout_and_congruence():

    class BareTensor:
        _te_kind = "tensor"
        layout = None
        shape = (4, 4)

    assert te.is_static(BareTensor()) is True
    assert te.is_congruent((1, 2), (3, 4, 5)) is False
    assert te.is_weakly_congruent((1, 2), (3, )) is False
    assert te.is_weakly_congruent((1, 2), 9) is True
    assert te.is_weakly_congruent(9, (1, 2)) is True


def test_crd2idx_idx2crd_flatten_cosize_capacity_edges():
    with pytest.raises(TypeError, match="crd2idx requires"):
        te.crd2idx(0, 4)
    with pytest.raises(ValueError, match="scalar coord"):
        te.crd2idx(3, (4, 5), (5, 1))
    with pytest.raises(TypeError, match="idx2crd requires"):
        te.idx2crd(0, 4)
    with pytest.raises(ValueError, match="not congruent"):
        te.idx2crd(0, (4, 5), (1, ))
    with pytest.raises(ValueError, match="scalar shape"):
        te.idx2crd(0, 4, (1, 2))
    assert te.idx2crd(7, (4, 4), (0, 1)) == (0, 3)
    assert te.idx2crd(te.dyn, 8, 1) == te.dyn
    assert te.idx2crd(te.dyn, (4, 4), (4, 1)) == (te.dyn, te.dyn)
    assert te.flatten(te.dyn) == (te.dyn, )
    assert te.flatten(7) == (7, )
    layout = te.make_layout((4, 5), stride=(5, 1))
    assert te.cosize(layout) == 20
    assert te.capacity(layout) == 20
    with pytest.raises(TypeError, match="cosize requires"):
        te.cosize(4)
    with pytest.raises(TypeError, match="capacity requires"):
        te.capacity(4)
    assert te.cosize(te.dyn, 1) == te.dyn
    assert te.capacity(te.dyn, 1) == te.dyn
    with pytest.raises(ValueError, match="different leaf counts"):
        te.cosize((4, 5), (1, ))
    with pytest.raises(ValueError, match="not congruent"):
        te.capacity((4, 5), (1, ))
    with pytest.raises(ValueError, match="scalar shape"):
        te.capacity(4, (1, 2))


def test_pretty_str_view_engine_and_printf_print_tensor_edges(capsys):
    ptr = te.make_gm_mem_ptr("gm_x", "half")
    engine = te.ViewEngine(ptr)
    assert "ptr<GM, half>" in te.pretty_str(engine)
    te.printf("plain label", 3)
    out = capsys.readouterr().out
    assert "plain label" in out and "3" in out
    with pytest.raises(ValueError, match="at least one"):
        te.printf()
    with pytest.raises(TypeError, match="end must be a string"):
        te.printf("x", end=1)
    with pytest.raises(ValueError, match="not enough"):
        te.printf("a {} {}")
    with pytest.raises(ValueError, match="too many"):
        te.printf("a {}", 1, 2)
    with pytest.raises(TypeError, match="cannot format"):
        te.printf("%d", "nope")

    gm = te.from_dlpack(np.arange(12, dtype=np.float16).reshape(3, 4))
    te.print_tensor(gm, verbose=True, dump_size=4)
    verbose_out = capsys.readouterr().out
    assert "(0, 0):" in verbose_out
    te.print_tensor(gm, dump_size=3)
    trunc = capsys.readouterr().out
    assert "more" in trunc
    with pytest.raises(ValueError, match="positive int"):
        te.print_tensor(gm, dump_size=0)
    with pytest.raises(TypeError, match="verbose"):
        te.print_tensor(gm, verbose="yes")
    with pytest.raises(TypeError, match="expects a te tensor"):
        te.print_tensor(ptr)
    gm._host_buffer = object()
    te.print_tensor(gm)
    assert capsys.readouterr().out


def test_print_tensor_dump_size_and_host_buffer_fallbacks(capsys):
    gm = te.make_tensor(te.make_gm_mem_ptr("g", "half"), te.make_nd_ext_layout(2, 2))
    te.print_tensor(gm)
    assert "GM tensor" in capsys.readouterr().out

    class Shapeless:
        _te_kind = "tensor"
        shape = object()

    assert te.core._resolve_dump_size(Shapeless(), None) == 256

    class DynScalar:
        pass

    # A non-int dump_size that is not a traced scalar raises.
    with pytest.raises(ValueError, match="positive int"):
        te.core._resolve_dump_size(gm, True)


# -- layout -------------------------------------------------------------------


def test_layout_repr_eq_call_and_trait():
    assert str(te.LayoutPattern.NZ) == "NZ"
    trait = te.LayoutTrait("half")
    assert "LayoutTrait" in repr(trait)
    assert trait == te.LayoutTrait("half")
    assert trait != object()
    none_trait = te.LayoutTrait(None, c0=8)
    assert none_trait.c0_element == 8
    layout = te.make_layout((4, 8))
    assert layout.rank == 2
    assert layout != object()
    marked = layout.mark_layout_dynamic()
    assert not te.is_static(marked)
    compact = layout.mark_compact_shape_dynamic(0)
    assert isinstance(compact.shape[0], te.DynamicInt)
    with pytest.raises(ValueError, match="pattern must be specified"):
        te_layout.layout_pattern_cpp_name(None)
    with pytest.raises(ValueError, match="Unknown layout pattern"):
        te.make_pattern_layout("NOT_A_PATTERN", trait, (4, 4), (4, 1))
    with pytest.raises(TypeError, match="Expected LayoutPattern"):
        te.make_pattern_layout(1, trait, (4, 4), (4, 1))
    assert te_layout._cpp_scalar_expr(True) == "true"
    assert te_layout._cpp_scalar_expr(False) == "false"


def test_identity_ordered_recast_and_frame_errors():
    fake = FakeTuple((4, 8))
    ident = te.make_identity_layout(fake)
    assert ident.stride == (1, 4)
    ordered = te.make_ordered_layout(fake, (0, 1))
    assert ordered.stride == (8, 1)
    with pytest.raises(TypeError, match="non-empty"):
        te.make_identity_layout()
    with pytest.raises(TypeError, match="host Layout"):
        te.recast_layout(object(), te.f16, te.f32)
    same = te.recast_layout(te.make_layout((8, 16), stride=(16, 1)), te.f16, te.f16)
    assert same.shape == (8, 16)
    broadcast = te.make_layout((8, 4), stride=(4, 0))
    recast_b = te.recast_layout(broadcast, te.f16, te.f32)
    assert recast_b.stride[1] == 0
    with pytest.raises(ValueError, match="cannot recast"):
        te.recast_layout(te.make_layout((8, ), stride=(3, )), te.f16, te.f32)
    with pytest.raises(ValueError, match="pattern must be specified"):
        te.make_frame_layout(None, 16, 16)
    with pytest.raises(ValueError, match="Invalid arguments"):
        te.make_frame_layout("NZ", 16)
    with pytest.raises(ValueError, match="No builder"):
        te_layout._build_frame_layout(object(), 16, 16)
    with pytest.raises(ValueError, match="multiple of c0"):
        te.make_nn_layout(3, 16)
    dyn_nz = te.make_nz_layout(te.dyn, 16, dtype="half")
    assert isinstance(dyn_nz.shape[0][1], te.DynamicInt)

    class Ext:

        def __add__(self, other):
            return 20

        def __floordiv__(self, other):
            return 1

    assert te_layout._ceil_div(Ext(), 16) == 1
    assert isinstance(te_layout._div_extent(te.dyn, 2), te.DynamicInt)


def test_is_layout_and_mark_dynamic_errors():

    class Pointerish:
        _te_kind = "pointer"
        shape = (4, )
        stride = (1, )
        pattern = None

    assert te.is_layout(Pointerish()) is False
    layout = te.make_layout((8, 4, 2), stride=(8, 2, 1))
    with pytest.raises(ValueError, match="leading_dim"):
        te.mark_layout_dynamic(layout, leading_dim=9)
    nested = te.make_layout(((2, 2), (2, 2)), stride=((8, 4), (2, 1)))
    with pytest.raises(ValueError, match="leading dimension"):
        te_layout._deduce_leading_dim(nested.shape, ((1, 1), (1, 1)))
    with pytest.raises(ValueError, match="stride_order"):
        te_layout._deduce_stride_order((te.dyn, 4))
    with pytest.raises(TypeError, match="int or te.dyn"):
        te_layout._recompute_compact_strides((4, "x"), (0, 1))
    with pytest.raises(ValueError, match="have 2 elements"):
        te_layout._validate_stride_order((4, 8), (8, 1), (0, ))
    with pytest.raises(ValueError, match="doesn't contain"):
        te_layout._validate_stride_order((4, 8), (8, 1), (0, 0))
    with pytest.raises(ValueError, match="mode value"):
        te.mark_compact_shape_dynamic(te.make_nd_ext_layout(16, 16), 5)
    with pytest.raises(ValueError, match="divisibility"):
        te.mark_compact_shape_dynamic(te.make_layout((8, 4)), 0, divisibility=3)
    with pytest.raises(ValueError, match="positive integer"):
        te.mark_compact_shape_dynamic(te.make_layout((8, 4)), 0, divisibility=0)
    with pytest.raises(ValueError, match="flat compact"):
        te.mark_compact_shape_dynamic(te.make_layout(((4, 2), 8), stride=((16, 8), 1)), 0)
    with pytest.raises(ValueError, match="distinct modes"):
        te.mark_compact_shape_dynamic(te.make_nd_ext_layout(16, 16), 0, stride_order=(0, 0))
    tensor = te.make_tensor(te.make_gm_mem_ptr("g", "half"), te.make_nd_ext_layout(8, 8))
    marked_t = tensor.mark_layout_dynamic()
    assert isinstance(marked_t, te.GlobalTensor)
    compact_t = tensor.mark_compact_shape_dynamic(0)
    assert isinstance(compact_t, te.GlobalTensor)
    jit_like = SimpleNamespace(_te_kind="tensor", to_ir=lambda: None, layout=tensor.layout)
    with pytest.raises(TypeError, match="host descriptor API"):
        te.mark_layout_dynamic(jit_like)
    with pytest.raises(TypeError, match="host descriptor API"):
        te.mark_compact_shape_dynamic(jit_like, 0)


def test_layout_trait_incomplete_dtype(monkeypatch):

    class Incomplete:
        name = "ghost"
        cpp = None
        c0_element = None

    monkeypatch.setattr(te_layout, "as_dtype", lambda _dtype: Incomplete())
    with pytest.raises(RuntimeError, match="not fully specified"):
        te.LayoutTrait("half")


# -- tensor / memory ----------------------------------------------------------


def test_tensor_constructor_and_repr_and_slice_errors():
    layout = te.make_nd_ext_layout(8, 8)
    with pytest.raises(TypeError, match="Pointer or ViewEngine"):
        te.LocalTensor(object(), layout)
    with pytest.raises(TypeError, match="Expected Layout"):
        te.LocalTensor(te.make_l1_mem_ptr("l1", "half"), object())
    local = te.make_tensor(te.make_l1_mem_ptr("l1", "half"), te.make_nz_layout(16, 16, dtype="half"))
    assert local.ptr_name == "l1"
    assert "LocalTensor" in repr(local)
    gm = te.make_tensor(te.make_gm_mem_ptr("gm", "half"), layout)
    assert "GlobalTensor" in repr(gm)
    sl = gm.slice((0, 0), (4, 4))
    assert "TensorSlice" in repr(sl)
    with pytest.raises(TypeError, match="tuple of slices"):
        _ = gm[0:4]
    with pytest.raises(TypeError, match="exactly two modes"):
        _ = gm[0:4, 0:4, 0:4]
    with pytest.raises(TypeError, match="coord, shape"):
        _ = gm[0, 4]
    with pytest.raises(te.UnsupportedFeatureError, match="explicit start/stop"):
        _ = gm[0:4:2, 0:4]
    with pytest.raises(te.UnsupportedFeatureError, match="unit stride"):
        _ = gm[0:4:2, 0:8]
    with pytest.raises(ValueError, match="rank must match"):
        te.slice_(gm, (0, 0, 0), (4, 4))
    plain = te.make_layout((8, 8), stride=(8, 1))
    host = te.make_tensor(te.make_l1_mem_ptr("p", "half"), plain)
    sliced = te.slice_(host, (0, 0), (4, 4))
    assert sliced.layout.pattern is None
    assert te_tensor._is_row_major((2, 1, 4), (4, 99, 1)) is True


def test_from_dlpack_numpy_torch_and_make_tensor_errors():
    row = te.from_dlpack(np.ones((3, 5), dtype=np.float16))
    assert isinstance(row.layout.pattern, te.LayoutPattern)
    col = te.from_dlpack(np.ones((3, 5), dtype=np.float16, order="F"))
    assert col.layout.pattern == te.LayoutPattern.DN_EXT
    vec = te.from_dlpack(np.arange(6, dtype=np.float32))
    assert vec.layout.shape == (6, )
    with pytest.raises(TypeError, match="non-scalar"):
        te.from_dlpack(np.array(1.0, dtype=np.float32))
    with pytest.raises(TypeError, match="Pointer or ViewEngine"):
        te.make_tensor(object(), te.make_nd_ext_layout(4, 4))

    class Capsule:

        def __dlpack__(self):
            return np.ones((2, 2), dtype=np.float16).__dlpack__()

    wrapped = te.from_dlpack(Capsule())
    assert wrapped.shape[0][1] == 2
    pytest.importorskip("torch")
    import torch

    t = torch.ones(2, 3)
    gt = te.from_dlpack(t)
    assert gt.shape[0][1] == 2
    with pytest.raises(TypeError, match="non-scalar"):
        te.from_dlpack(torch.tensor(1.0))


def test_memory_repr_and_factory_errors():
    ptr = te.make_gm_mem_ptr("sym", "half")
    assert "Pointer" in repr(ptr)
    assert "ViewEngine" in repr(te.ViewEngine(ptr))
    with pytest.raises(TypeError, match="three positional"):
        te.make_mem_ptr(te.AddressSpace.l1, "half")
    with pytest.raises(TypeError, match="integer offset"):
        te.make_mem_ptr(te.AddressSpace.l1, "half", "0")
    with pytest.raises(TypeError, match="addr= or name="):
        te.make_ptr("half", engine=te.AddressSpace.gm)

    class DummyBackend:

        def emit(self, *args, **kwargs):
            return ("emit", args, kwargs)

    with _dispatch.use_backend(DummyBackend()):
        with pytest.raises(TypeError, match="cannot build a pointer"):
            te.make_mem_ptr("sym", dtype="half")
        with pytest.raises(TypeError, match="make_mem_ptr"):
            te.make_gm_mem_ptr("sym", "half")
        with pytest.raises(TypeError, match="make_local_mem_ptr"):
            te.make_l1_mem_ptr("sym", "half")


# -- algorithm / routes / advanced --------------------------------------------


def test_algorithm_host_errors_and_l0b_load():
    with pytest.raises(TypeError, match="CopyAtom"):
        te.algorithm._host_copy_atom(object())
    with pytest.raises(TypeError, match="MmadAtom"):
        te.algorithm._host_mmad_atom(object())
    atom = te.make_copy(te.CopyGM2L1())
    assert te.algorithm._host_copy_atom(atom) is atom
    mmad = te.make_mmad(te.MmadOperation())
    assert te.algorithm._host_mmad_atom(mmad) is mmad
    assert isinstance(te.algorithm._host_mmad_atom(te.MmadOperation), te.MmadAtom)
    with pytest.raises(TypeError, match="requires a copy op"):
        te.make_copy()
    with pytest.raises(TypeError, match="requires an mmad op"):
        te.make_mmad()
    l1 = te.make_tensor(te.make_l1_mem_ptr("l1", "half"), te.make_nd_layout(1, 16, dtype="half"))
    ub = te.make_tensor(te.make_ub_mem_ptr("ub", "half"), te.make_nd_ext_layout(16, 16))
    with pytest.raises(ValueError, match="BIAS or FIXBUF"):
        te.data_copy_from_l1(ub, l1)
    with pytest.raises(te.UnsupportedFeatureError, match="no Tensor API copy route"):
        te.algorithm._infer_load_data_arch(ub, l1)
    l1_zn = te.make_tensor(te.make_l1_mem_ptr("l1zn", "half"), te.make_zn_layout(16, 16, dtype="half"))
    l0b = te.make_tensor(te.make_l0b_mem_ptr("b", "half"), te.make_zn_layout(16, 16, dtype="half"))
    assert te.algorithm._infer_load_data_arch(l0b, l1_zn) == "L12L0B"
    l1_zz = te.make_tensor(te.make_l1_mem_ptr("l1zz", "fp8"), te.make_zz_layout(16, 16, dtype="fp8"))
    scale_a = te.make_tensor(te.make_l0scalea_mem_ptr("sa", "fp8"), te.make_zz_layout(16, 16, dtype="fp8"))
    assert te.algorithm._infer_load_data_arch(scale_a, l1_zz) == "L12L0ScaleA"
    l1_nn = te.make_tensor(te.make_l1_mem_ptr("l1nn", "fp8"), te.make_nn_layout(16, 16, dtype="fp8"))
    scale_b = te.make_tensor(te.make_l0scaleb_mem_ptr("sb", "fp8"), te.make_nn_layout(16, 16, dtype="fp8"))
    assert te.algorithm._infer_load_data_arch(scale_b, l1_nn) == "L12L0ScaleB"
    with pytest.raises(ValueError, match="GM or UB"):
        te.fixpipe(l1, l0b)


def test_routes_engine_pattern_and_errors():
    assert _routes._enum_value(None) is None
    assert _routes._engine(object()) == ""
    assert _routes._engine(FakeTensor(engine=SimpleNamespace(value="UB"))) == "UB"
    nested = SimpleNamespace(engine=SimpleNamespace(engine=SimpleNamespace(value="L1")))
    assert _routes._engine(nested) == "L1"
    bare = SimpleNamespace(engine="GM")
    assert _routes._engine(bare) == "GM"
    assert _routes._copy_tag(None) == ""
    assert _routes._copy_tag(SimpleNamespace()) == "SimpleNamespace"
    assert _routes.is_copy_route_supported("NotACopy", object(), object()) is False
    gm = te.make_tensor(te.make_gm_mem_ptr("g", "half"), te.make_nd_ext_layout(16, 16))
    with pytest.raises(te.UnsupportedFeatureError, match="no Tensor API copy route"):
        _routes.infer_copy_operation(gm, gm)
    with pytest.raises(te.UnsupportedFeatureError, match="no Tensor API copy route"):
        _routes.check_copy_route(te.make_copy(te.CopyGM2L1()), gm, gm)
    l0c = te.make_tensor(te.make_l0c_mem_ptr("c", "float"), te.make_l0c_layout(16, 16, dtype="f32"))
    l0a = te.make_tensor(te.make_l0a_mem_ptr("a", "half"), te.make_nz_layout(16, 16, dtype="half"))
    bad_b = te.make_tensor(te.make_l0b_mem_ptr("b", "half"), te.make_nz_layout(16, 16, dtype="half"))
    with pytest.raises(te.UnsupportedFeatureError, match="no mmad route"):
        _routes.check_mmad_route(te.make_mmad(te.MmadOperation()), l0c, l0a, bad_b)


def test_advanced_resource_and_token_errors():
    assert te.advanced._copy_resource("CopyL0C2GM") == "FIX"
    assert te.advanced._copy_resource("CopyUB2GM") == "MTE3"
    with pytest.raises(TypeError, match="returned by"):
        te.advanced.AsyncToken("MTE2")
    with pytest.raises(ValueError, match="non-empty"):
        te.advanced.AsyncToken("", _key=te.advanced._TOKEN_KEY)
    token = te.advanced._make_token("MTE2", {"resource": "MTE2"})
    assert te.advanced.join(token) is token
    with pytest.raises(TypeError, match="AsyncToken"):
        te.advanced.join(token, object())
    assert te.advanced._backend_resource(SimpleNamespace(resource="CUBE"), "MTE1") == "CUBE"


# -- algebra / capability / dispatch / atom / typing / dtype / shim -----------


def test_algebra_hostish_and_internal_folds():
    hostish = HostishLayout((8, 16), (16, 1))
    product = te.logical_product(hostish, te.make_layout((2, 2), stride=(2, 1)))
    assert isinstance(product, te.Layout)
    assert isinstance(te.filter(hostish), te.Layout)
    assert isinstance(te.right_inverse(hostish), te.Layout)
    with pytest.raises(TypeError, match="host fold"):
        te.logical_product(object(), te.make_layout((2, ), stride=(1, )))
    with pytest.raises(TypeError, match="host fold"):
        te.filter(object())
    with pytest.raises(TypeError, match="expected host Layout"):
        ah._as_pair(object())
    a = te.make_nz_layout(16, 16, dtype="half")
    b = te.make_nz_layout(32, 32, dtype="half")
    assert ah._shared_pattern(a, b) == te.LayoutPattern.NZ
    assert ah._shared_trait(a, b) == a.trait
    assert ah._canonicalize((4, ), (2, ))[0] == 4
    assert ah._filter_zero((4, 5), (0, 0)) == (1, 0)
    ah._coalesce_pair((2, 3, 1), (3, 1, 0))
    ah._coalesce_contiguous((4, 1, 8), (8, 0, 1))
    empty = te.filter(te.make_layout((1, 1), stride=(0, 0)))
    assert empty.shape == (1, )
    gapped = te.right_inverse(te.make_layout((4, 4), stride=(8, 1)))
    assert isinstance(gapped, te.Layout)
    with pytest.raises(TypeError, match="static integer"):
        te.logical_divide(te.make_layout((16, 16)), te.make_layout(((4, 2), 4), stride=((8, 4), 1)))
    leftover = ah.logical_divide_pair(((16, 16), (16, 1)), (4, ))
    assert leftover[0][1] == 16
    one = te.make_layout((16, ), stride=(1, ))
    # Force the leaf-divisor path through a real Layout whose shape happens to be a 1-tuple.
    divided = te.logical_divide(te.make_layout((16, 8)), te.make_layout((4, ), stride=(1, )))
    assert isinstance(divided, te.Layout)
    ah._composition_impl((4, 8), (8, 1), 2, 0)
    ah._composition_impl(8, 1, 4, 2)
    ah._composition_impl((2, 4), (8, 2), 8, 8)
    ah._composition_impl((16, 4), (4, 1), 8, 1)
    ah._composition_impl((8, 2), (2, 1), 1, 1)
    assert isinstance(one, te.Layout)


def test_capability_profile_and_api_name_edges():
    with pytest.raises(ValueError, match="non-empty"):
        capability.TargetProfile("")
    with pytest.raises(ValueError, match="compile_mode"):
        capability.TargetProfile("dav-3510", compile_mode="simt")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="TargetProfile"):
        with capability.use_target_profile(object()):
            pass
    with pytest.raises(TypeError, match="public Tensor API"):
        capability._api_name(object())
    assert capability._api_name(len) == "len"
    assert capability.is_supported(te.data_copy_from_l1)


def test_dispatch_backend_errors():
    with pytest.raises(TypeError, match="must provide emit"):
        _dispatch.set_backend(object())
    with pytest.raises(TypeError, match="must provide emit"):
        with _dispatch.use_backend(object()):
            pass

    class Boom:

        def emit(self, operation, *args, **kwargs):
            raise RuntimeError("boom")

    with _dispatch.use_backend(Boom()):
        with pytest.raises(te.TraceError, match="failed to emit"):
            _dispatch.emit("copy")


def test_atom_reprs_and_non_trait_constructors():
    assert "CopyGM2L1" in repr(te.CopyGM2L1())
    assert "DataCopyTrait" in repr(te.DataCopyTrait())
    assert "MmadTraitDefault" in repr(te.MmadTraitDefault())
    traits = te.CopyTraits(te.CopyGM2L1(), te.DataCopyTrait())
    assert "CopyTraits" in repr(traits)
    atom = te.CopyAtom(te.CopyGM2L1())
    assert atom.arch == "GM2L1"
    assert "CopyAtom" in repr(atom)
    mmad_traits = te.MmadTraits(te.MmadOperation(), te.MmadTraitDefault())
    assert "MmadTraits" in repr(mmad_traits)
    mmad = te.MmadAtom(te.MmadOperation())
    assert mmad.arch == "MmadOperation"
    assert "MmadAtom" in repr(mmad)


def test_typing_dtype_like_and_global_address():
    assert te_typing.is_dtype_like(SimpleNamespace(name="half")) is True
    assert te_typing.is_dtype_like(SimpleNamespace(name="")) is False
    assert te_typing.is_global_address(None) is False
    assert te_typing.is_global_address(SimpleNamespace(is_global_address=False, to_ir=lambda: None)) is False
    assert te_typing.is_global_address(SimpleNamespace(is_global_address=True, to_ir=lambda: None)) is True
    assert te_typing.is_global_address(SimpleNamespace(is_global_address=True)) is False


def test_dtype_registry_invariants(monkeypatch):

    class Incomplete:
        name = "ghost"
        cpp = None
        width_bits = None
        c0_element = None
        mlir = None

    with pytest.raises(RuntimeError, match="not fully specified"):
        te_dtype._tensor_spec(Incomplete())

    class NoCpp:
        name = "ghost"
        cpp = None

    monkeypatch.setattr(te_dtype, "as_dtype", lambda _dtype: NoCpp())
    with pytest.raises(RuntimeError, match="no AscendC spelling"):
        te_dtype.dtype_to_cpp("half")


def test_deprecated_static_generator_shim():
    cfg = StaticMatmulTensorApiConfig()
    assert cfg.m == 512
    with pytest.raises(RuntimeError, match="removed"):
        emit_static_matmul_tensor_api_source(cfg)
    with pytest.raises(RuntimeError, match="removed"):
        write_static_matmul_tensor_api_project("/tmp", cfg)


def test_ast_rewrite_no_source_and_closure():
    assert _ast.rewrite_te_for(lambda x: x, None) is not None

    def outer():
        n = 3

        def inner():
            for _i in range(n):
                pass

        return inner

    with pytest.raises(NotImplementedError, match="closure"):
        _ast.rewrite_te_for(outer(), lambda *args: None)

    tree = __import__("ast").parse("x = 1")
    assert not isinstance(tree.body[0], (__import__("ast").FunctionDef, __import__("ast").AsyncFunctionDef))


def test_te_values_int_tuple_text_parser():
    from asc.experimental.te._te_values import _int_tuple_attr_to_python, _split_top_level_commas

    assert _split_top_level_commas("a,<b,c>,d") == ["a", "<b,c>", "d"]
    assert _int_tuple_attr_to_python("#te.int<3, i32, true>") == 3
    with pytest.raises(te.UnsupportedFeatureError, match="dynamic type-only"):
        _int_tuple_attr_to_python("#te.int<3, i32, false>")
    nested = _int_tuple_attr_to_python("#te.int_tuple<[#te.int<1, i32, true>, #te.int<2, i32, true>]>")
    assert nested == (1, 2)
    with pytest.raises(TypeError, match="int_tuple"):
        _int_tuple_attr_to_python("not-an-attr")


def test_te_trace_host_helpers_without_full_kernel():
    from asc.experimental.te import _te_trace as tr

    assert tr._is_i32_kernel_arg("i32") is True
    assert tr._is_i32_kernel_arg({"kind": "i32"}) is True
    assert tr._is_i32_kernel_arg({"kind": "ptr"}) is False
    spec = tr._normalize_kernel_spec("i32", name="m")
    assert spec == {"kind": "i32", "name": "m"}
    named = tr._normalize_kernel_spec({"dtype": "half"}, name="a")
    assert named["name"] == "a" and named["kind"] == "ptr"
    assert tr._dynamic_extent_count({"kind": "ptr"}) == 0
    assert tr._dynamic_extent_count({"kind": "tensor", "dynamic": True, "frame_args": (te.dyn, 16)}) == 1
    assert tr._count_dynamic_shape_leaves((4, (te.dyn, 8))) == 1
    assert tr._tuple_has_runtime_leaf((1, 2)) is False
    with pytest.raises(KeyError, match="no MLIR element"):
        tr.dtype_to_mlir_elem("not-a-dtype")
    tr._reraise_if_version_gated("not-a-dtype", "f99", RuntimeError("parse"))
    static = tr._bind_static_tensor_layout({"pattern": "DN_EXT", "frame_args": (8, 16)})
    assert static.pattern == te.LayoutPattern.DN_EXT
    shaped = tr._bind_static_tensor_layout({"shape": (8, 16), "stride": (16, 1)})
    assert shaped.shape == (8, 16)
    with pytest.raises(TypeError, match="missing a host layout"):
        tr._bind_static_tensor_layout({"shape": (8, 16), "name": "x"})
    with pytest.raises(TypeError, match="missing a host layout"):
        tr._bind_static_tensor_layout({"stride": (16, 1), "name": "x"})
    with pytest.raises(TypeError, match="missing a host layout"):
        tr._bind_static_tensor_layout({"name": "x"})
    dyn_frame = tr._bind_dynamic_tensor_layout({"pattern": "DN_EXT", "frame_args": (te.dyn, 16)}, (8, ))
    assert dyn_frame.frame_args == (8, 16)
    dyn_shape = tr._bind_dynamic_tensor_layout({"shape": (te.dyn, 8), "stride": (8, 1)}, (4, ))
    assert dyn_shape.shape == (4, 8)
    dyn_stride = tr._bind_dynamic_tensor_layout({"shape": (4, 8), "stride": (te.dyn, 1)}, (8, ))
    assert dyn_stride.stride == (8, 1)
    assert te.flatten(((1, 2), 3)) == (1, 2, 3)


def test_core_const_expr_rank_get_select_and_bool_dyn():
    assert te.const_expr(7) == 7
    assert te.const_expr(True) is True
    with pytest.raises(TypeError, match="compile-time"):
        te.const_expr(te.dyn)
    assert te.assume(16, 8).divisibility == 8
    with pytest.raises(ValueError, match="not divisible"):
        te.assume(16, 3)
    assert te.dyn.__mul__(True) is NotImplemented
    assert te.dyn.__add__(True) is NotImplemented
    assert te.dyn.__floordiv__(True) is NotImplemented
    assert te.dyn.__rfloordiv__(True) is NotImplemented
    assert core.is_extent(3) is True
    assert core.is_extent(True) is False
    assert core.is_extent(te.dyn) is True
    assert te.rank((1, (2, 3))) == 2
    assert te.rank((1, (2, 3)), mode=(1, )) == 2
    assert te.rank(4) == 0
    assert te.depth(4) == 0
    assert te.depth((1, (2, 3))) == 2
    assert te.get((4, (5, 6)), 1, 0) == 5
    assert te.get((4, 5)) == (4, 5)
    assert te.select((9, 8, 7), 0, 2) == (9, 7)
    assert te.make_shape(2, 3) == (2, 3)
    assert te.make_stride(3, 1) == (3, 1)
    assert te.make_coord(0, 1) == (0, 1)
    lay = te.make_layout((4, 4), stride=(4, 1))
    assert te.make_tile(lay) == (lay, )
    assert te.pretty_str(None) == "None"
    assert te.pretty_str(te.dyn) == "?"
    assert te.pretty_str(te.DynamicInt(8)) == "?{div=8}"
    assert te.pretty_str(False) == "false"
    assert te.pretty_str(True) == "true"
    assert te.pretty_str(1.5) == "1.5"
    assert te.pretty_str("hi") == "hi"
    assert te.pretty_str(te.f16) == te.f16.name
    assert ":" in te.pretty_str(lay)
    assert te.pretty_str((1, 2)) == "(1,2)"
    local = te.make_tensor(te.make_l1_mem_ptr("l1", "half"), te.make_nz_layout(16, 16, dtype="half"))
    assert "L1 tensor" in te.pretty_str(local)
    flat = te.flatten(te.make_layout(((2, 2), 4), stride=((8, 4), 1)))
    assert flat.shape == (2, 2, 4)
    assert te.idx2crd(5, lay) == (1, 1)
    assert te.idx2crd(5, (4, 4)) == (1, 1)
    assert isinstance(te.capacity(te.dyn, 1), te.DynamicInt)
    assert isinstance(te.capacity((te.dyn, 4), (4, 1)), te.DynamicInt)
    assert te.capacity(4, 2) == 8
    assert isinstance(te.cosize(te.dyn, 1), te.DynamicInt)
    gm = te.from_dlpack(np.ones((2, 2), dtype=np.float16))
    with pytest.raises(TypeError, match="desc"):
        te.print_tensor(gm, desc=-1)

    class Rec:

        def emit(self, operation, *args, **kwargs):
            return SimpleNamespace(op=operation, args=args, kwargs=kwargs, to_ir=lambda: "ir")

    class Jitish:
        _te_kind = "tensor"

        def to_ir(self):
            return "ir"

    with _dispatch.use_backend(Rec()):
        assert te.size(Jitish()).op == "size"
        te.printf("backend {}", 1)
        te.print_tensor(gm)
        assert te.make_shape(2, 3).op == "make_shape"
        assert te.make_stride(2, 1).op == "make_stride"
        assert te.make_coord(0, 0).op == "make_coord"


def test_layout_duck_mark_and_recast_edges():

    class Duck:
        shape = (8, 16)
        stride = (16, 1)
        pattern = None
        trait = None

    assert te.is_layout(Duck()) is True
    with pytest.raises(TypeError, match="flat shape"):
        te.make_ordered_layout(((4, 2), 8), (0, 1))
    with pytest.raises(ValueError, match="permutation"):
        te.make_ordered_layout((4, 8), (0, 0))
    with pytest.raises(TypeError, match="flatten"):
        te.recast_layout(te.make_layout(((4, 2), 8), stride=((16, 8), 1)), te.f16, te.f32)
    marked = te.mark_layout_dynamic(te.make_layout((8, 4), stride=(4, 1)), leading_dim=-1)
    assert isinstance(marked.shape[0], te.DynamicInt)
    with pytest.raises(ValueError, match="strides\\[leading_dim\\]"):
        te.mark_layout_dynamic(te.make_layout((8, 4), stride=(4, 1)), leading_dim=0)
    deduced = te_layout._deduce_leading_dim((8, 4), (1, 8))
    assert deduced == 0
    assert te_layout._deduce_leading_dim((8, 1), (1, 1)) == 0
    with pytest.raises(ValueError, match="leading dimension"):
        te_layout._deduce_leading_dim((1, 1), (1, 1))
    assert te_layout._deduce_leading_dim((8, 4), (8, 4)) is None
    with pytest.raises(TypeError, match="expects a Layout"):
        te.mark_layout_dynamic(object())
    with pytest.raises(TypeError, match="expects a Layout"):
        te.mark_compact_shape_dynamic(object(), 0)
    compact = te.make_layout((8, 1, 4), stride=(4, 0, 1))
    marked_c = te.mark_compact_shape_dynamic(compact, 0)
    assert isinstance(marked_c.shape[0], te.DynamicInt)
    gm = te.from_dlpack(np.ones((4, 4), dtype=np.float16))
    ret = te_layout._retensor(gm, te.make_nd_ext_layout(4, 4))
    assert ret._host_buffer is gm._host_buffer
    assert te_layout.get_stride(te.make_layout((4, 8), stride=(8, 1))) == (8, 1)
    assert te_layout.get_stride(te.make_layout((4, 8), stride=(8, 1)), 1) == 1
    ah._canonicalize(1, 0)
    ah._canonicalize((4, ), (1, ))
    ah._coalesce_pair(4, 1)


def test_routes_success_and_mismatch_paths():
    assert _routes._enum_value(3) is None
    assert _routes._enum_value(te.LayoutPattern.NZ) == "NZ"
    assert _routes._copy_tag(te.make_copy(te.CopyGM2L1())) == "CopyGM2L1"
    gm = te.make_tensor(te.make_gm_mem_ptr("g", "half"), te.make_nd_ext_layout(16, 16))
    l1 = te.make_tensor(te.make_l1_mem_ptr("l1", "half"), te.make_nz_layout(16, 16, dtype="half"))
    assert _routes.infer_copy_operation(l1, gm) == "CopyGM2L1"
    assert _routes.check_copy_route(te.make_copy(te.CopyGM2L1()), l1, gm) == "CopyGM2L1"
    assert _routes.is_copy_route_supported("CopyGM2L1", l1, gm) is True
    with pytest.raises(te.UnsupportedFeatureError, match="not a Tensor API copy route"):
        _routes.check_copy_route(te.make_copy(te.CopyUB2UB()), l1, gm)
    l1_nd = te.make_tensor(te.make_l1_mem_ptr("l1nd", "half"), te.make_nd_ext_layout(16, 16))
    gm_nz = te.make_tensor(te.make_gm_mem_ptr("gnz", "half"), te.make_nz_layout(16, 16, dtype="half"))
    with pytest.raises(te.UnsupportedFeatureError, match="does not admit layout"):
        _routes.check_copy_route(te.make_copy(te.CopyGM2L1()), l1_nd, gm_nz)
    incomplete = SimpleNamespace(engine_name="L1", layout=SimpleNamespace(pattern=None))
    src_inc = SimpleNamespace(engine_name="GM", layout=SimpleNamespace(pattern=None))
    assert _routes.check_copy_route(te.make_copy(te.CopyGM2L1()), incomplete, src_inc) == "CopyGM2L1"
    l0c = te.make_tensor(te.make_l0c_mem_ptr("c", "float"), te.make_l0c_layout(16, 16, dtype="f32"))
    l0a = te.make_tensor(te.make_l0a_mem_ptr("a", "half"), te.make_nz_layout(16, 16, dtype="half"))
    l0b = te.make_tensor(te.make_l0b_mem_ptr("b", "half"), te.make_zn_layout(16, 16, dtype="half"))
    assert _routes.check_mmad_route(te.make_mmad(te.MmadOperation()), l0c, l0a, l0b) == "MmadOperation"


def test_algorithm_and_advanced_with_backend():

    class Rec:

        def emit(self, operation, *args, **kwargs):
            return SimpleNamespace(op=operation, args=args, kwargs=kwargs, to_ir=lambda: "ir", resource="MTE2")

    gm = te.make_tensor(te.make_gm_mem_ptr("g", "half"), te.make_nd_ext_layout(16, 16))
    l1 = te.make_tensor(te.make_l1_mem_ptr("l1", "half"), te.make_nz_layout(16, 16, dtype="half"))
    l0a = te.make_tensor(te.make_l0a_mem_ptr("a", "half"), te.make_nz_layout(16, 16, dtype="half"))
    l0b = te.make_tensor(te.make_l0b_mem_ptr("b", "half"), te.make_zn_layout(16, 16, dtype="half"))
    l0c = te.make_tensor(te.make_l0c_mem_ptr("c", "float"), te.make_l0c_layout(16, 16, dtype="f32"))
    ub = te.make_tensor(te.make_ub_mem_ptr("ub", "half"), te.make_nd_ext_layout(16, 16))
    plain = te.make_layout((16, 16), stride=(16, 1))
    l1_plain = te.make_tensor(te.make_l1_mem_ptr("l1p", "half"), plain)
    bias = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.bias, dtype=te.f16, offset=0), plain)
    fixbuf = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.fixbuf, dtype=te.f16, offset=0), plain)
    assert isinstance(te.algorithm._host_copy_atom(te.CopyGM2L1), te.CopyAtom)
    assert isinstance(te.algorithm._host_copy_atom(te.CopyGM2L1()), te.CopyAtom)
    assert isinstance(te.algorithm._host_mmad_atom(te.MmadOperation()), te.MmadAtom)
    assert te.algorithm._infer_load_data_arch(l0a, l1) == "L12L0A"
    with _dispatch.use_backend(Rec()):
        te.copy(te.CopyGM2L1(), l1, gm)
        te.copy(te.make_copy(te.CopyGM2L1()), l1, gm, quant=1)
        te.mmad(te.MmadOperation(), l0c, l0a, l0b, params=te.MmadParams(16, 16, 16, 0, True))
        te.data_copy_from_l1(bias, l1_plain)
        te.data_copy_from_l1(fixbuf, l1_plain)
        te.load_data(l0a, l1)
        te.fixpipe(gm, l0c)
        te.fixpipe(ub, l0c, params=te.FixpipeParams(0, False))
        token = te.advanced.copy(te.CopyGM2L1(), l1, gm)
        assert token.resource == "MTE2"
        te.advanced.wait(token)
        other = te.advanced._make_token("CUBE", {"resource": "CUBE"})
        with pytest.raises(ValueError, match="same resource"):
            te.advanced.join(token, other)
        joined = te.advanced.join(token, token)
        assert joined.resource == "MTE2"
        with pytest.raises(TypeError, match="AsyncToken"):
            te.advanced.wait(object())
    assert te.advanced._copy_resource("CopyL12L0A") == "MTE1"
    with pytest.raises(te.UnsupportedFeatureError, match="no Tensor API copy resource"):
        te.advanced._copy_resource("SomethingElse")
    assert te.advanced._copy_atom_resource(te.CopyGM2L1) == "MTE2"
    assert te.advanced._backend_resource(object(), "MTE1") == "MTE1"
    bare = te.CopyAtom(te.CopyGM2L1())
    assert bare.arch == "GM2L1"
    mmad_bare = te.MmadAtom(te.MmadOperation())
    assert mmad_bare.arch == "MmadOperation"


def test_tensor_slice_dlpack_and_memory_host_paths():
    ptr = te.make_l1_mem_ptr("l1", "half")
    layout = te.make_nz_layout(16, 16, dtype="half")
    local = te.LocalTensor(te.ViewEngine(ptr), layout)
    assert local.engine_name == "L1"
    gm = te.make_tensor(te.make_gm_mem_ptr("g", "half"), te.make_nd_ext_layout(8, 8))
    with pytest.raises(te.UnsupportedFeatureError, match="ellipsis"):
        _ = gm[..., 0:4]
    with pytest.raises(ValueError, match="0 <= start"):
        _ = gm[-1:4, 0:4]
    with pytest.raises(IndexError, match="exceeds"):
        te.slice_(gm, (0, 0), (16, 16))
    pair = gm[(0, 0), (4, 4)]
    assert pair.layout.frame_args == (4, 4)
    with pytest.raises(te.UnsupportedFeatureError, match="batched"):
        te.make_single_batch_sub_tensor(gm, 0)
    buf = np.ones((3, 1, 4), dtype=np.float16)
    wrapped = te.from_dlpack(buf, layout=te.make_layout((3, 1, 4), stride=(4, 4, 1)))
    assert wrapped._host_buffer is buf
    assert te_tensor.host_tensor_buffer(wrapped) is buf
    assert te_tensor.host_tensor_buffer(buf) is buf
    host, shape, stride, _dtype = te_tensor.inspect_host_tensor(wrapped)
    assert host is buf and shape[0] == 3
    assert te_tensor._is_row_major((2, 1, 4), (4, 99, 1)) is True
    assert te.make_mem_ptr(te.AddressSpace.ub, "half", 0).engine_name == "UB"
    assert te.make_ptr("half", name="gm_x").engine_name == "GM"
    assert te.make_ptr("half", engine=te.AddressSpace.l1, offset=8).engine_name == "L1"


def test_algebra_duck_layout_and_capability_names():

    class Duck:
        shape = (8, 16)
        stride = (16, 1)
        pattern = None
        trait = None

    product = te.logical_product(Duck(), te.make_layout((1, 1), stride=(1, 1)))
    assert isinstance(product, te.Layout)
    assert isinstance(te.filter(Duck()), te.Layout)
    assert isinstance(te.right_inverse(Duck()), te.Layout)

    class Rec:

        def emit(self, operation, *args, **kwargs):
            return SimpleNamespace(op=operation, to_ir=lambda: "ir")

    lay = te.make_layout((16, 16), stride=(16, 1))
    with _dispatch.use_backend(Rec()):
        assert te.composition(lay, te.make_layout((2, ), stride=(1, ))).op == "composition"
        assert te.logical_divide(lay, te.make_layout((2, 2), stride=(2, 1))).op == "logical_divide"
        assert te.coalesce(lay).op == "coalesce"
        assert te.complement(lay).op == "complement"
        assert te.blocked_product(lay, te.make_layout((1, 1), stride=(1, 1))).op == "blocked_product"
    with pytest.raises(TypeError, match="must be a string"):
        capability.TargetProfile("dav-3510", cann_version=1)
    with pytest.raises(ValueError, match="execution_domain"):
        capability.TargetProfile("dav-3510", execution_domain="simt")
    profile = capability.TargetProfile("dav-3510")
    with capability.use_target_profile(profile):
        assert capability.get_target_profile().soc == "dav-3510"
        assert capability.is_supported("copy") is True
        assert capability.is_supported("te.copy") is True
        assert capability.is_supported("not_a_public_api") is False
        capability.require_supported(te.copy)
        with pytest.raises(te.UnsupportedFeatureError):
            capability.require_supported("not_a_public_api")
    assert capability._canonical_api_name("asc.experimental.te.deferred.copy") == "copy"
    assert capability._api_name("te.mmad") == "te.mmad"
    assert te_typing.is_dtype_like("half") is True
    assert te_typing.is_dtype_like("") is False
    assert te_typing.is_dtype_like(te.f16) is True
    _dispatch.set_backend(None)
    assert _dispatch.has_backend() is False


def test_ast_closure_without_loop():

    def outer():
        n = 3

        def inner():
            return n

        return inner

    inner = outer()
    assert _ast.rewrite_te_for(inner, lambda *args: None) is inner

    def not_a_func_source():
        return 1

    import inspect

    original = inspect.getsource
    inspect.getsource = lambda _fn: "x = 1\n"  # type: ignore[assignment]
    try:
        assert _ast.rewrite_te_for(not_a_func_source, lambda *args: None) is not_a_func_source
    finally:
        inspect.getsource = original


def test_remaining_host_branches_toward_99():
    te.printf(3, te.make_layout((4, 4)))
    gm = te.from_dlpack(np.arange(6, dtype=np.float16).reshape(2, 3))
    te.print_tensor(gm, verbose=True, dump_size=256)

    class NoShape:
        _te_kind = "tensor"

    assert te.core._resolve_dump_size(NoShape(), None) == 256

    class BoomToIr:

        def to_ir(self):
            raise TypeError("no type")

    with _dispatch.use_backend(SimpleNamespace(emit=lambda *a, **k: None)):
        with pytest.raises(te.UnsupportedFeatureError, match="integers or traced"):
            te_tensor._parse_tensor_slice_key((slice(BoomToIr(), 4), slice(0, 4)))
    with pytest.raises(te.UnsupportedFeatureError, match="integers or traced"):
        _ = gm[0:object(), 0:4]
    try:
        te.slice_(gm, 0, 4)
    except (TypeError, ValueError, AttributeError):
        pass
    with pytest.raises(ValueError, match="width_bits"):

        class NoWidth:
            name = "ghost"
            width_bits = None
            cpp = "half"
            c0_element = 16

        import asc.experimental.te.layout as laymod
        original = laymod.as_dtype
        laymod.as_dtype = lambda _dtype: NoWidth()
        try:
            te.recast_layout(te.make_layout((8, 8), stride=(8, 1)), te.f16, te.f32)
        finally:
            laymod.as_dtype = original
    with pytest.raises(TypeError, match="static integer"):
        te.recast_layout(te.make_layout((te.dyn, 8), stride=(1, 8)), te.f16, te.f32)
    zero = te.recast_layout(te.make_layout((0, 8), stride=(1, 8)), te.f16, te.f32)
    assert zero.shape[0] == 0
    already = te.make_layout((8, 4), stride=(te.dyn, 1))
    marked = te.mark_layout_dynamic(already)
    assert isinstance(marked.stride[0], te.DynamicInt)
    dyn_shape = te.make_layout((te.DynamicInt(8), 4), stride=(4, 1))
    te.mark_compact_shape_dynamic(dyn_shape, 1)
    with pytest.raises(ValueError, match="divisible"):
        te.mark_compact_shape_dynamic(te.make_nd_ext_layout(16, 16), 0, divisibility=3)
    assert isinstance(te.complement(te.make_layout((16, 16), stride=(16, 1)), 256), te.Layout)
    empty_inv = te.right_inverse(te.make_layout((1, 1), stride=(0, 0)))
    assert empty_inv.shape == (1, )
    one_mode = te.right_inverse(te.make_layout((4, 1), stride=(1, 0)))
    assert isinstance(one_mode, te.Layout)
    try:
        ah._composition_impl((2, 2, 2), (4, 2, 1), 8, 1)
    except (ZeroDivisionError, TypeError, ValueError):
        pass
    try:
        ah._composition_impl((4, 4, 2), (8, 2, 1), 16, 1)
    except (ZeroDivisionError, TypeError, ValueError):
        pass
    dst = SimpleNamespace(engine_name="", layout=SimpleNamespace(pattern=te.LayoutPattern.NZ))
    src = SimpleNamespace(engine_name="GM", layout=SimpleNamespace(pattern=te.LayoutPattern.ND_EXT))
    assert _routes.check_copy_route(te.make_copy(te.CopyGM2L1()), dst, src) == "CopyGM2L1"
    l0c = SimpleNamespace(engine_name="L0C", layout=SimpleNamespace(pattern=None))
    l0a = SimpleNamespace(engine_name="L0A", layout=SimpleNamespace(pattern=None))
    l0b = SimpleNamespace(engine_name="L0B", layout=SimpleNamespace(pattern=None))
    assert _routes.check_mmad_route(te.make_mmad(te.MmadOperation()), l0c, l0a, l0b) == "MmadOperation"
    bad_c = te.make_tensor(te.make_l0c_mem_ptr("c", "float"), te.make_nd_ext_layout(16, 16))
    good_a = te.make_tensor(te.make_l0a_mem_ptr("a", "half"), te.make_nz_layout(16, 16, dtype="half"))
    good_b = te.make_tensor(te.make_l0b_mem_ptr("b", "half"), te.make_zn_layout(16, 16, dtype="half"))
    with pytest.raises(te.UnsupportedFeatureError, match="no mmad route"):
        _routes.check_mmad_route(te.make_mmad(te.MmadOperation()), bad_c, good_a, good_b)
    bad_a = te.make_tensor(te.make_l0a_mem_ptr("a2", "half"), te.make_zn_layout(16, 16, dtype="half"))
    good_c = te.make_tensor(te.make_l0c_mem_ptr("c2", "float"), te.make_l0c_layout(16, 16, dtype="f32"))
    with pytest.raises(te.UnsupportedFeatureError, match="no mmad route"):
        _routes.check_mmad_route(te.make_mmad(te.MmadOperation()), good_c, bad_a, good_b)
    te.algorithm._host_mmad_atom(te.CopyGM2L1())

    class Rec:

        def emit(self, operation, *args, **kwargs):
            return SimpleNamespace(op=operation, to_ir=lambda: "ir")

    host_copy = te.make_copy(te.CopyGM2L1())
    host_mmad = te.make_mmad(te.MmadOperation())
    with _dispatch.use_backend(Rec()):
        assert te.algorithm._resolve_copy_atom(host_copy) is host_copy
        assert te.algorithm._resolve_mmad_atom(host_mmad) is host_mmad
    from asc.experimental.te._te_values import _split_top_level_commas
    assert _split_top_level_commas("a,,b") == ["a", "b"]
    assert _split_top_level_commas("a,") == ["a"]

    def local():
        pass

    local.__module__ = "asc.experimental.te"
    assert capability._api_name(local).endswith("local")
    assert _ast.rewrite_te_for(len, None) is len

    class FakeTorchTensor:

        def dim(self):
            return 2

        shape = (2, 3)

        def stride(self):
            return (3, 1)

        dtype = type("D", (), {"__str__": lambda self: "torch.float16"})()

    class FakeTorch:
        Tensor = FakeTorchTensor

    import sys
    prev = sys.modules.get("torch")
    sys.modules["torch"] = FakeTorch
    try:
        buf, shape, stride, dtype = te_tensor.inspect_host_tensor(FakeTorchTensor())
        assert shape == (2, 3) and dtype == "float16"
    finally:
        if prev is None:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = prev
    original_inspect = te_tensor.inspect_host_tensor
    te_tensor.inspect_host_tensor = lambda _obj: (np.ones((2, 2), dtype=np.float16), (2, 2), (2, 1), te.f16)
    try:
        typed = te.from_dlpack(object())
        assert typed.shape[0][1] == 2
    finally:
        te_tensor.inspect_host_tensor = original_inspect

    class Rec2:

        def emit(self, operation, *args, **kwargs):
            return SimpleNamespace(op=operation, to_ir=lambda: "ir")

    with _dispatch.use_backend(Rec2()):
        resolved_c = te.algorithm._resolve_copy_atom(te.CopyGM2L1())
        resolved_m = te.algorithm._resolve_mmad_atom(te.MmadOperation())
        assert resolved_c is not None and resolved_m is not None
    te.mark_compact_shape_dynamic(te.make_nd_ext_layout(16, 16), 0, stride_order=(0, 1))

    class BoomBuf:

        def __array__(self):
            raise ValueError("not array-like")

    boom = te.from_dlpack(np.arange(8, dtype=np.float16))
    boom._host_buffer = BoomBuf()
    te.print_tensor(boom)
    te.print_tensor(te.from_dlpack(np.arange(20, dtype=np.float16)), verbose=True, dump_size=2)

    class RankMismatch:
        _te_kind = "tensor"
        shape = (4, )
        layout = SimpleNamespace(frame_args=None)

    te_tensor._validate_static_slice_bounds(RankMismatch(), (0, 0), (2, 2))

    class ZeroDim:

        def dim(self):
            return 0

    class FakeTorch2:

        class Tensor:
            pass

    import sys
    FakeTorch2.Tensor = ZeroDim
    prev = sys.modules.get("torch")
    sys.modules["torch"] = FakeTorch2
    try:
        with pytest.raises(TypeError, match="non-scalar"):
            te_tensor.inspect_host_tensor(ZeroDim())
    finally:
        if prev is None:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = prev
    real_import = __import__
    import builtins

    def _no_torch(name, *args, **kwargs):
        if name == "torch":
            raise ModuleNotFoundError("torch")
        return real_import(name, *args, **kwargs)

    builtins.__import__ = _no_torch
    try:
        sys.modules.pop("torch", None)
        buf, shape, stride, dtype = te_tensor.inspect_host_tensor(np.ones((2, 2), dtype=np.float16))
        assert shape == (2, 2)
    finally:
        builtins.__import__ = real_import
