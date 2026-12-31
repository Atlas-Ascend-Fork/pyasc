# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Phase F layout-algebra tests. Two layers:

  * Pure-Python ALGEBRA ORACLE (Task 2, no MLIR/build needed): re-exported from
    ``_algebra_oracle`` so this collected module also runs the value-for-value
    research-gate proof.

  * MLIR end-to-end (F1b, Task 11): build NZ/ZN/L0C via the te.blocked_product
    algebra op (oracle recipe), run the ``te-materialize-layout`` pass in-process,
    and assert the materialized shape/stride equal ``_build_nz/zn/l0c_layout``
    value-for-value (shape-1 strides treated as wildcards, per the oracle).
"""

from __future__ import annotations

import os
import re
import sys

import pytest

# --- Layer 1: the pure-Python oracle assertions (always run) -----------------
sys.path.insert(0, os.path.dirname(__file__))
from _algebra_oracle import (  # noqa: F401,E402
    test_ceil_align_identity_used_by_recipe, test_complement_synthesizes_interfractal_stride,
    test_gap_logical_divide_of_nd_is_not_nz, test_l0c_blocked_product_matches_build_l0c, test_nd_ext_is_the_base,
    test_nz_blocked_product_matches_build_nz, test_zn_blocked_product_matches_build_zn,
)

from asc.experimental.te.layout import (  # noqa: E402
    FRACTAL_FIXED, LayoutTrait, _build_l0c_layout, _build_nn_layout, _build_nz_layout, _build_zn_layout,
    _build_zz_layout, _ceil_div,
)

# --- Layer 2: MLIR e2e (F1b) -------------------------------------------------

try:
    from asc._mlir import ir as _ir  # noqa: F401

    _HAVE_MLIR = True
except Exception:  # pragma: no cover - import guard
    _HAVE_MLIR = False

requires_mlir = pytest.mark.skipif(
    not _HAVE_MLIR,
    reason="asc._mlir bindings not importable (set LD_LIBRARY_PATH=$LLVM_INSTALL_PREFIX/lib)",
)

_LEAF = re.compile(r"#te\.int<(-?\d+), 32, true>")

C0_VALUES = [16, 8, 4, 2]
MN_SHAPES = [
    (16, 16),
    (32, 64),
    (128, 64),
    (128, 256),
    (64, 256),
    (24, 48),
    (48, 24),
    (80, 96),
]


def _flat_leaves(int_tuple_type) -> list[int]:
    return [int(v) for v in _LEAF.findall(str(int_tuple_type.attr))]


def _zero_singletons(shape: list[int], stride: list[int]) -> list[int]:
    return [0 if s == 1 else d for s, d in zip(shape, stride)]


def _materialize_blocked_product(block, grid, fractal_patterns):
    """Build te.blocked_product(block, grid) in-process, run te-materialize-layout,
    return (shape, stride) flat leaf lists of the materialized fractal layout."""
    from asc._mlir import ir
    from asc._mlir.dialects import func, te
    from asc._mlir.dialects.te import IntTupleType, LayoutType
    from asc._mlir.passmanager import PassManager

    block_shape, block_stride, block_trait = block
    grid_shape, grid_stride, grid_trait = grid

    with ir.Context(), ir.Location.unknown():

        def itattr(t):
            return IntTupleType.get(t).attr

        def make_layout(shape, stride, trait):
            sh = te.MakeShapeOp([], static_value=itattr(shape)).result
            st = te.MakeStrideOp([], static_value=itattr(stride)).result
            kw = {"pattern": te.LayoutPattern.ND}
            if trait is not None:
                kw["trait"] = ir.Attribute.parse(trait)
            return te.MakeLayoutOp(sh, st, **kw).result

        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            fn = func.FuncOp("frac", ([], []))
            blk = fn.add_entry_block()
            with ir.InsertionPoint(blk):
                b = make_layout(block_shape, block_stride, block_trait)
                g = make_layout(grid_shape, grid_stride, grid_trait)
                te.BlockedProductOp(b, g)
                func.ReturnOp([])
        assert module.operation.verify()

        PassManager.parse("builtin.module(te-materialize-layout)").run(module.operation)

        wanted = {int(getattr(te.LayoutPattern, p)) for p in fractal_patterns}
        found = None
        body = module.body.operations[0].regions[0].blocks[0]
        for op in body.operations:
            if op.operation.name != "te.make_layout":
                continue
            lt = LayoutType(op.results[0].type)
            if lt.pattern in wanted:
                found = lt
        assert found is not None, f"no materialized fractal make_layout in:\n{module}"
        return _flat_leaves(found.shape), _flat_leaves(found.stride), found.pattern


def _assert_equiv(got_shape, got_stride, ref, ctx):
    exp_shape = ref.flat_shape()
    exp_stride = ref.flat_stride()
    assert got_shape == exp_shape, f"{ctx}: shape {got_shape} != {exp_shape}"
    assert _zero_singletons(got_shape, got_stride) == _zero_singletons(
        exp_shape, exp_stride), (f"{ctx}: stride (shape-1-normalized) {got_stride} != {exp_stride}")


@requires_mlir
@pytest.mark.parametrize("c0", C0_VALUES)
@pytest.mark.parametrize("m,n", MN_SHAPES)
def test_nz_materialize_matches_build_nz(c0, m, n):
    from asc._mlir.dialects import te

    m1, n1 = _ceil_div(m, FRACTAL_FIXED), _ceil_div(n, c0)
    block = ((FRACTAL_FIXED, c0), (c0, 1), "#te.layout_trait<dtype = f16, c0 = 16>")
    grid = ((m1, n1), (1, m1), "#te.layout_trait<dtype = f16, c0 = 16>")
    got_shape, got_stride, pat = _materialize_blocked_product(block, grid, ["NZ", "L0C"])
    ref = _build_nz_layout(m, n, LayoutTrait("uint16_t", c0=c0))
    _assert_equiv(got_shape, got_stride, ref, f"NZ c0={c0} m={m} n={n}")
    assert pat == int(te.LayoutPattern.NZ), f"NZ retag failed (got pattern {pat})"


@requires_mlir
@pytest.mark.parametrize("c0", C0_VALUES)
@pytest.mark.parametrize("m,n", MN_SHAPES)
def test_zn_materialize_matches_build_zn(c0, m, n):
    from asc._mlir.dialects import te

    mc0, n1 = _ceil_div(m, c0), _ceil_div(n, FRACTAL_FIXED)
    block = ((c0, FRACTAL_FIXED), (1, c0), "#te.layout_trait<dtype = f16, c0 = 16>")
    grid = ((mc0, n1), (n1, 1), "#te.layout_trait<dtype = f16, c0 = 16>")
    got_shape, got_stride, pat = _materialize_blocked_product(block, grid, ["ZN"])
    ref = _build_zn_layout(m, n, LayoutTrait("uint16_t", c0=c0))
    _assert_equiv(got_shape, got_stride, ref, f"ZN c0={c0} m={m} n={n}")
    assert pat == int(te.LayoutPattern.ZN), f"ZN retag failed (got pattern {pat})"


@requires_mlir
@pytest.mark.parametrize("m,n", MN_SHAPES)
def test_l0c_materialize_matches_build_l0c(m, n):
    from asc._mlir.dialects import te

    # L0C == NZ recipe with c0 pinned to 16 and a trait-less (NoneType dtype, c0=16)
    # block, so classifyFractalPattern resolves the NZ signature to L0C.
    c0 = FRACTAL_FIXED
    m1, n1 = _ceil_div(m, FRACTAL_FIXED), _ceil_div(n, c0)
    block = ((FRACTAL_FIXED, c0), (c0, 1), None)
    grid = ((m1, n1), (1, m1), None)
    got_shape, got_stride, pat = _materialize_blocked_product(block, grid, ["L0C", "NZ"])
    ref = _build_l0c_layout(m, n)
    _assert_equiv(got_shape, got_stride, ref, f"L0C m={m} n={n}")
    assert pat == int(te.LayoutPattern.L0C), f"L0C retag failed (got pattern {pat})"


# ZZ / NN are classified from a generic algebra result only when unambiguous: NZ vs ZZ (and ZN vs
# NN) are structurally identical for tiny layouts (m<=16 / n<=c0), where classify deliberately
# keeps the existing NZ/ZN tag rather than misclassify. So exercise the retag on m>16, n>16 shapes.
_BIG_MN = [(32, 64), (128, 64), (128, 256), (64, 256), (24, 48), (48, 24), (80, 96)]


@requires_mlir
@pytest.mark.parametrize("c0", C0_VALUES)
@pytest.mark.parametrize("m,n", _BIG_MN)
def test_zz_materialize_matches_build_zz(c0, m, n):
    from asc._mlir.dialects import te

    # ZZ == blocked_product(row-major 16xc0 block, row-major grid). Mirrors nz_via_algebra but
    # with a row-major grid ((m1,n1),(n1,1)), which moves the fixed c0*16 stride to d11 (the ZZ
    # signature) — verified against the oracle across all c0.
    m1, n1 = _ceil_div(m, FRACTAL_FIXED), _ceil_div(n, c0)
    block = ((FRACTAL_FIXED, c0), (c0, 1), "#te.layout_trait<dtype = f16, c0 = 16>")
    grid = ((m1, n1), (n1, 1), "#te.layout_trait<dtype = f16, c0 = 16>")
    got_shape, got_stride, pat = _materialize_blocked_product(block, grid, ["ZZ"])
    ref = _build_zz_layout(m, n, LayoutTrait("uint16_t", c0=c0))
    _assert_equiv(got_shape, got_stride, ref, f"ZZ c0={c0} m={m} n={n}")
    assert pat == int(te.LayoutPattern.ZZ), f"ZZ retag failed (got pattern {pat})"


@requires_mlir
@pytest.mark.parametrize("m,n", _BIG_MN)
def test_nn_materialize_matches_build_nn(m, n):
    from asc._mlir.dialects import te

    # NN (MX fp8, c0 pinned to 2) == blocked_product(col-major 2x16 block, col-major grid), which
    # puts the fixed c0*16 stride at d01 (the NN signature). Verified against the oracle.
    c0 = 2
    mc0, n1 = m // c0, _ceil_div(n, FRACTAL_FIXED)
    block = ((c0, FRACTAL_FIXED), (1, c0), None)
    grid = ((mc0, n1), (1, mc0), None)
    got_shape, got_stride, pat = _materialize_blocked_product(block, grid, ["NN"])
    ref = _build_nn_layout(m, n)
    _assert_equiv(got_shape, got_stride, ref, f"NN m={m} n={n}")
    assert pat == int(te.LayoutPattern.NN), f"NN retag failed (got pattern {pat})"
