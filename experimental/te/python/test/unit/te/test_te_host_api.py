# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host-side (no-JIT) behavior tests for the descriptor/algebra asc.experimental.te APIs.

These cover the layout/tuple/pointer/tensor APIs that build Python descriptors
outside @asc.jit (the bulk of the "implemented" surface in the planning sheet):
their numeric/structural results must be correct, not just non-raising. No LLVM /
MLIR bindings needed — pure Python. JIT emission is covered by test_te_emission.py.
"""
import asc
import asc.experimental.te
import pytest
from asc.experimental.te._tensor_api_deprecated import AscTensorApiDeprecationWarning

te = asc.experimental.te


# ----------------------------------------------------------------------------------
# Tuple algebra: make_shape/stride/coord/tile, rank/depth/size/get/select, predicates
# ----------------------------------------------------------------------------------
def test_make_shape_stride_coord_tile_host_tuples():
    assert te.make_shape(4, 8) == (4, 8)
    assert te.make_stride(8, 1) == (8, 1)
    assert te.make_coord(0, 2) == (0, 2)
    assert te.make_tile(4, 8) == (4, 8)


def test_rank_depth_size():
    assert te.rank((4, 5, 6)) == 3
    assert te.rank(7) == 0
    assert te.rank(((1, 2), 3), mode=(0, )) == 2
    assert te.depth(4) == 0
    assert te.depth((4, 5)) == 1
    assert te.depth((4, (5, 6))) == 2
    assert te.size((4, (2, 3))) == 24
    assert te.size((4, 5), mode=(1, )) == 5


def test_get_select_host():
    assert te.get((4, (5, 6)), 1, 0) == 5
    assert te.get((4, 5)) == (4, 5)
    assert te.select((10, 20, 30), 0, 2) == (10, 30)


def test_static_and_congruence_predicates():
    assert te.is_static((1, (2, 3))) is True
    assert te.is_static((1, "x")) is False
    assert te.is_congruent((1, (2, 3)), (4, (5, 6))) is True
    assert te.is_congruent((1, 2), (1, (2, 3))) is False
    assert te.is_weakly_congruent(5, (1, 2, 3)) is True
    assert te.is_weakly_congruent((1, 2), (1, (2, 3))) is True


# ----------------------------------------------------------------------------------
# Layout index/extent algebra (mirrors AscendC::Te Crd2Idx / Cosize / Capacity)
# ----------------------------------------------------------------------------------
def test_crd2idx():
    assert te.crd2idx((2, 3), (4, 5), (5, 1)) == 13  # 2*5 + 3*1
    assert te.crd2idx(3, 10, 4) == 12  # scalar coord * stride
    layout = te.make_layout((5, 4), stride=(4, 1))
    assert layout(2, 3) == layout((2, 3)) == 11
    with pytest.raises(ValueError):
        te.crd2idx((1, 2), (4, 5, 6), (1, 1, 1))  # non-congruent
    with pytest.raises(TypeError, match="coordinate"):
        layout()


def test_cosize_and_capacity():
    # cosize = sum((s-1)*|d|) + 1 ; capacity = max(s*d) over leaf modes
    assert te.cosize((4, 5), (5, 1)) == 20  # 3*5 + 4*1 + 1
    assert te.capacity((4, 5), (5, 1)) == 20  # max(20, 5)
    assert te.cosize(4, 3) == 10  # (4-1)*3 + 1
    assert te.capacity(4, 3) == 12


# ----------------------------------------------------------------------------------
# Layout constructors: structural shape/stride must match the asc-devkit formulas
# ----------------------------------------------------------------------------------
def test_nd_dn_layout_shape_stride():
    nd = te.make_nd_layout(128, 64)
    assert nd.shape == ((1, 128), (1, 64)) and nd.stride == ((0, 64), (0, 1))
    dn = te.make_dn_layout(128, 64)
    assert dn.shape == ((1, 128), (1, 64)) and dn.stride == ((0, 1), (0, 128))


def test_nz_layout_fractal_shape_stride_half():
    # half -> C0_ELEMENT = 16, FRACTAL_FIXED = 16
    nz = te.make_nz_layout(128, 64, dtype="half")
    assert nz.shape == ((16, 8), (16, 4))
    assert nz.stride == ((16, 256), (1, 2048))
    assert nz.size == 128 * 64
    assert te.is_layout(nz) and nz.pattern is te.LayoutPattern.NZ


def test_zn_layout_fractal_shape_stride_half():
    zn = te.make_zn_layout(64, 256, dtype="half")
    assert zn.shape == ((16, 4), (16, 16))
    assert zn.stride == ((1, 4096), (16, 256))


def test_l0c_layout_c0_is_16_regardless_of_dtype():
    l0c = te.make_l0c_layout(128, 256, dtype="f32")
    assert l0c.pattern is te.LayoutPattern.L0C
    assert l0c.trait.c0_element == 16  # L0C pins C0 = 16 (not float's 8)


def test_scale_and_nn_layouts_are_fp8_c0_2():
    for layout in (te.make_scale_adn_layout(64, 64), te.make_nn_layout(64, 64, dtype="fp8")):
        assert layout.trait.c0_element == 2


def test_get_shape_get_stride():
    nd = te.make_nd_layout(8, 16)
    assert te.get_shape(nd) == ((1, 8), (1, 16))
    assert te.get_stride(nd) == ((0, 16), (0, 1))
    assert te.get_shape(nd, 1) == (1, 16)


@pytest.mark.parametrize("dtype,c0", [
    ("half", 16),
    ("bf16", 16),
    ("float", 8),
    ("int8_t", 32),
    ("fp8", 32),
    ("fp4", 64),
])
def test_layout_trait_c0_per_dtype(dtype, c0):
    assert te.LayoutTrait(dtype).c0_element == c0


def test_emit_layout_cpp_expr_strings():
    nz = te.make_nz_layout(128, 64, dtype="half")
    assert te.emit_layout_cpp_expr(nz) == "make_frame_layout<nz_layout_ptn, layout_trait<half, Std::Int<16>>>(128, 64)"
    ndx = te.make_nd_ext_layout(8, 16)
    assert te.emit_layout_cpp_expr(ndx) == "make_frame_layout<nd_ext_layout_ptn>(8, 16)"


# ----------------------------------------------------------------------------------
# Memory pointers (host descriptors) and engines
# ----------------------------------------------------------------------------------
def test_address_space_engine_names():
    assert te.AddressSpace.gm.value == "GM"
    assert te.AddressSpace.l0a.value == "L0A"
    assert te.AddressSpace.bias.value == "BIAS"
    assert te.AddressSpace.fixbuf.value == "FIXBUF"
    # Deprecated alias: it still resolves, and reaching for it says so.
    with pytest.warns(AscTensorApiDeprecationWarning, match="Engine is deprecated since 9.2.0"):
        assert te.Engine is te.AddressSpace


@pytest.mark.parametrize("factory,engine", [
    (te.make_gm_mem_ptr, "GM"),
    (te.make_ub_mem_ptr, "UB"),
    (te.make_l1_mem_ptr, "L1"),
    (te.make_l0a_mem_ptr, "L0A"),
    (te.make_l0b_mem_ptr, "L0B"),
    (te.make_l0c_mem_ptr, "L0C"),
    (te.make_bias_mem_ptr, "BIAS"),
    (te.make_fixbuf_mem_ptr, "FIXBUF"),
])
def test_make_mem_ptr_factories(factory, engine):
    p = factory("sym", "half")
    assert isinstance(p, te.Pointer)
    assert p.name == "sym" and p.dtype == "half" and p.engine_str == engine


def test_pointer_dtype_canonicalizes_aliases():
    assert te.make_gm_mem_ptr("x", "f32").dtype == "float"
    assert te.make_gm_mem_ptr("x", "half").dtype == "half"
    assert te.make_gm_mem_ptr("x", te.T.f16).dtype == "half"
    from asc.language.core.dtype import half
    assert te.make_gm_mem_ptr("x", half).dtype == "half"


def test_view_engine_wraps_pointer():
    p = te.make_ub_mem_ptr("u", "half")
    ve = te.ViewEngine(p)
    assert ve.engine is te.AddressSpace.ub and ve.dtype == "half" and ve.begin() is p


# ----------------------------------------------------------------------------------
# Tensor descriptors (host)
# ----------------------------------------------------------------------------------
def test_make_tensor_local_vs_global():
    gm = te.make_tensor(te.make_gm_mem_ptr("g", "half"), te.make_nd_ext_layout(8, 16))
    assert isinstance(gm, te.GlobalTensor) and gm.engine_name == "GM"
    ub = te.make_tensor(te.make_ub_mem_ptr("u", "half"), te.make_nd_ext_layout(8, 16))
    assert isinstance(ub, te.LocalTensor) and not isinstance(ub, te.GlobalTensor)
    assert ub.shape == ((1, 8), (1, 16)) and ub.dtype == "half" and ub.engine_name == "UB"
    assert ub.size() == 128


def test_global_tensor_requires_gm():
    with pytest.raises(ValueError):
        te.GlobalTensor(te.make_ub_mem_ptr("u", "half"), te.make_nd_ext_layout(8, 16))


def test_tensor_slice_host():
    t = te.make_tensor(te.make_l1_mem_ptr("l", "half"), te.make_nz_layout(128, 64, dtype="half"))
    s = t.slice((0, 0), (64, 64))
    assert isinstance(s, te.TensorSlice)
    assert s.parent is t and s.coord == (0, 0) and s.slice_shape == (64, 64)


def test_rank_and_depth_answer_for_a_layout():
    """A Layout must not fall through the tuple test to 0.

    Upstream: layout::rank is rank_size and layout::depth is
    nesting_depth_v<ShapeTuple>, so ND's ((1, m), (1, n)) is 2 for both.
    """
    layout = te.make_nd_layout(3, 4, dtype="f16")
    assert layout.rank == 2
    assert layout.depth == 2
    assert te.rank(layout) == 2
    assert te.depth(layout) == 2
    # The tuple and scalar answers are unchanged.
    assert te.rank((2, (3, 4))) == 2
    assert te.depth((2, (3, 4))) == 2
    assert te.rank(5) == 0
    assert te.depth(5) == 0


def test_rank_descends_into_a_layouts_shape():
    layout = te.make_nd_layout(3, 4, dtype="f16")
    assert te.rank(layout, mode=(0, )) == 2


def test_make_tensor_accepts_a_shape_and_stride():
    """Upstream forwards make_tensor's trailing args to make_layout."""
    ptr = te.make_gm_mem_ptr("g", "half")
    from_shape = te.make_tensor(ptr, (4, 8))
    assert from_shape.shape == (4, 8)
    assert from_shape.stride == (8, 1)

    strided = te.make_tensor(ptr, (4, 8), (1, 4))
    assert strided.stride == (1, 4)

    # The layout form is unchanged, and the two forms agree.
    from_layout = te.make_tensor(ptr, te.make_layout((4, 8)))
    assert from_layout.shape == from_shape.shape
    assert from_layout.stride == from_shape.stride


def test_make_tensor_rejects_mixing_a_layout_with_a_stride():
    with pytest.raises(TypeError, match="not both"):
        te.make_tensor(te.make_gm_mem_ptr("g", "half"), te.make_nd_ext_layout(4, 8), (1, 4))


def test_get_and_select_project_a_layout():
    """Upstream: both are make_layout(<pick>(shape), <pick>(stride)).

    te.select(layout) used to return an empty tuple, so the projection silently
    lost both halves.
    """
    layout = te.make_nd_layout(3, 4, dtype="f16")
    assert layout.shape == ((1, 3), (1, 4))

    # No modes: select is the identity on a layout.
    selected = te.select(layout)
    assert selected.shape == layout.shape
    assert selected.stride == layout.stride

    # One mode keeps that mode's shape and stride together.
    mode0 = te.select(layout, 0)
    assert mode0.shape == ((1, 3), )
    assert mode0.stride == ((0, 4), )

    # get descends a level rather than picking a top-level mode.
    descended = te.get(layout, 0)
    assert descended.shape == (1, 3)
    assert descended.stride == (0, 4)

    # Both preserve the Ascend-specific pattern, which re-inference cannot recover.
    assert mode0.pattern is layout.pattern
    assert descended.pattern is layout.pattern

    # The tuple behaviour is unchanged.
    assert te.get((4, (5, 6)), 1, 1) == 6
    assert te.select((4, (5, 6)), 0) == (4, )
