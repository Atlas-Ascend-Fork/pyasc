# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
r"""Phase F research gate -- pure-Python CuTe/FlyDSL layout-algebra ORACLE.

Goal (spec/plan Task 2, "prove-before-code"): before writing any C++, prove with
executable assertions that the *core* layout algebra
(``composition`` / ``logical_divide`` / ``coalesce``) -- WITH NO TiledCopy/TiledMma,
i.e. NO TV partitioning -- can reproduce, value-for-value, the hand-written
fractal layouts ``_build_nz_layout`` / ``_build_zn_layout`` / ``_build_l0c_layout``
(and the ``ND_EXT`` base) from ``asc.experimental.te.layout``.

This module is a faithful Python port of the FlyDSL algebra in
``include/flydsl/Dialect/Fly/Utils/LayoutUtils.h``:
``coalesceImpl`` (~591), ``compositionImpl`` (~683), ``complementImpl`` (~772),
``canonicalizeStridePair`` (~25), ``layoutComposition`` (~861),
``layoutComplement`` (~919), ``layoutLogicalDivide`` (~1280),
``layoutLogicalProduct`` (~1439), ``layoutBlockedProduct`` (~1494). Layouts are the
same ``(shape, stride)`` nested-tuple form the hand-written ``Layout`` uses; a leaf
is a Python ``int``, a tuple is a hierarchical mode.

====================================================================
RESULT SUMMARY  (the decisive input for the C++ phase)
====================================================================

(1) Which fractals match ``_build_*`` value-for-value, and the minimal recipe:

  ND_EXT   -- IS the base, not a derived fractal. It equals the extent-wrapped
              ``((1,m),(1,n)):((0,n),(0,1))``; ``coalesce`` of it is the logical
              row-major base ``(m,n):(n,1)``. Trivially reachable.

  NZ       == blocked_product( block = (16, c0) : (c0, 1),       # row-major 16xc0 fractal
                               grid  = (M1, N1) : (1,  M1) )     # COLUMN-major fractal grid
              with  M1 = ceil_div(m, 16),  N1 = ceil_div(n, c0).

  ZN       == blocked_product( block = (c0, 16) : (1, c0),       # COLUMN-major c0x16 fractal
                               grid  = (Mc0, N1): (N1, 1) )      # row-major fractal grid
              with  Mc0 = ceil_div(m, c0),  N1 = ceil_div(n, 16).

  L0C      == NZ recipe with c0 pinned to 16 (LayoutTraitDefault<float,_16>):
              blocked_product( (16,16):(16,1), (M1,N1):(1,M1) ),
              M1 = ceil_div(m,16),  N1 = ceil_div(n,16).

  Verified value-for-value across c0 in {16,8,4,2} and (m,n) in
  {(16,16),(32,64),(128,64),(128,256),(64,256)} plus ceil (non-divisible) shapes.
  ``blocked_product`` expands to  logical_product == complement + composition,
  then a mode ``zip`` -- see the gap list below.

(2) What CANNOT be done with the core trio alone -- the GAP ops (NO TV introduced):

  * The CORE trio (composition / logical_divide / coalesce) applied to the *ND
    base* is PROVABLY INSUFFICIENT to synthesize NZ/ZN/L0C. logical_divide of the
    ND base ``(m,n):(n,1)`` by tile ``(16,c0)`` yields
        ((16,M1),(c0,N1)) : ((n,16n),(1,c0))
    whose stride VALUES are inherited from the base (they contain ``n``), whereas
    the fractal strides are ``((c0,16c0),(1,16c0*M1))`` -- functions of
    ``(16, c0, ceil_align(m,16))`` and INDEPENDENT of ``n``. logical_divide keeps
    the base's strides; composition-with-a-permutation only reorders modes; coalesce
    only merges. None can manufacture the new constant ``16*c0`` (the inter-fractal
    stride). So the core trio cannot reach the fractals from ND. (Asserted below in
    ``test_gap_logical_divide_of_nd_is_not_nz``.)

  * MINIMAL ADDITIONAL OPS REQUIRED (still NO TiledCopy/TiledMma / TV):
      - complement(layout, codomain)   -- synthesizes the inter-fractal stride
                                          (= size(block) = 16*c0) as the codomain
                                          "gap". This is the load-bearing op.
      - product (logical_product / blocked_product) -- = make_layout(block,
                                          composition(complement(block,...), grid)),
                                          then a mode ``zip`` that interleaves
                                          (block_i, grid_i). "blocked" (not "raked")
                                          is the variant that places each fractal
                                          contiguously, matching _build_*.
      - zip / mode-interleave          -- the rank-2 mode regrouping inside
                                          blocked_product. Pure structural, no math.
    All three already exist in the FlyDSL algebra family (FlyOps.td has
    coalesce/composition/complement/logical_divide/zipped_product); Task 4 should add
    ``te.complement`` + a product op (``te.blocked_product`` or
    ``te.logical_product`` + zip) on top of the core trio. NONE of these is TV.

(3) D#1 tension (CheckLayoutPattern may reject a "raw" algebraic layout):
    DEFUSED. The blocked_product output is shape/stride-IDENTICAL to _build_nz/zn/l0c
    (modulo shape-1 singleton strides, see (4)), so a CheckLayoutPattern-style
    classifier CAN reverse-map the materialized (shape,stride) back to an NZ/ZN/L0C
    tag from its structural signature:
      NZ/L0C : shape ((16,*),(c0,*)),  stride ((c0,16c0),(1,*))
      ZN     : shape ((c0,*),(16,*)),  stride ((1,*),(c0,16c0))
    (L0C vs NZ are structurally identical; disambiguate by trait/dtype context --
    L0C pins c0=16.) Hence F1c can EITHER emit raw MakeLayout(MakeShape,MakeStride)
    OR re-attach the pattern tag for MakeFrameLayout<NZ>. The classifier must treat
    shape-1 strides as wildcards (see (4)).

(4) Key semantic pitfalls discovered (carry into the C++ port):
    a. coalesce convention is inner-first: it merges modes i,i+1 iff
       shape[i+1]*stride[i+1] == stride[i]. So (16,c0):(c0,1) does NOT coalesce
       (it is "row-major" order), while (c0,16):(1,c0) coalesces to (16c0:1).
       => NZ uses the row-major block, ZN the column-major block. Get this wrong
          and complement/product produce a different layout.
    b. canonicalizeStridePair forces the stride of any shape-1 mode to 0. So for
       fully/partly degenerate grids (M1==1 and/or N1==1, i.e. m<=16 or n<=c0) the
       algebra yields stride 0 on the singleton mode, while _build_* keeps the
       FORMULA constant there (e.g. 256 = c0*16). The two are SEMANTICALLY EQUAL
       (a shape-1 mode's stride is a don't-care) but not literally equal. Tests use
       strict equality on non-degenerate shapes and shape-1-insensitive equality
       everywhere. The materializer/classifier MUST treat shape-1 strides as
       wildcards (relevant to D#1 reverse-mapping and to F1b's value compare).
    c. complement needs codomain = size(block) * cosize(grid); it is what injects
       the 16*c0 (block footprint) inter-fractal stride. Without it there is no way
       to express "the next fractal starts size(block) elements later".
    d. blocked vs raked: blocked_product zips (block_i, grid_i) -> tile-contiguous
       (== _build_*). raked_product zips (grid_i, block_i) -> strided/interleaved
       (does NOT match the fractals).
    e. grid orientation matters: NZ needs a COLUMN-major grid (fractals stacked down
       m first), ZN needs a ROW-major grid. ceil_align(x,16) == 16*ceil_div(x,16),
       so c0*16*M1 == c0*ceil_align(m,16) -- the recipe is exact even for shapes not
       divisible by the fractal dims.
"""

from __future__ import annotations

import pytest

# Truth source: the hand-written fractal builders we are oracle-checking against.
from asc.experimental.te.layout import (  # noqa: E402
    FRACTAL_FIXED, LayoutTrait, _build_l0c_layout, _build_nd_ext_layout, _build_nz_layout, _build_zn_layout,
    _ceil_align, _ceil_div,
)

# ============================================================================
# IntTuple primitives -- a leaf is `int`, a hierarchical mode is `tuple`.
# ============================================================================

from asc.experimental.te._algebra_host import (
    blocked_product_pair,
    coalesce_pair,
    complement_pair,
    composition_pair,
    logical_divide_pair,
    product,
)


def is_leaf(x) -> bool:
    return isinstance(x, int)


def flatten_leaves(t) -> list:
    if is_leaf(t):
        return [t]
    out = []
    for e in t:
        out.extend(flatten_leaves(e))
    return out


def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


# ============================================================================
# canonicalizeStridePair  (LayoutUtils.h:25) -- shape-1 modes get stride 0.
# ============================================================================


def canonicalize(shape, stride):
    if is_leaf(shape):
        if shape == 1:
            return (1, 0)
        return (shape, stride)
    if len(shape) == 1:
        return canonicalize(shape[0], stride[0])
    rs, rd = [], []
    for s_i, d_i in zip(shape, stride):
        cs, cd = canonicalize(s_i, d_i)
        rs.append(cs)
        rd.append(cd)
    return (tuple(rs), tuple(rd))


# ============================================================================
# coalesceImpl  (LayoutUtils.h:591)
# ============================================================================


def coalesce(shape, stride):
    return coalesce_pair(shape, stride)


# ============================================================================
# compositionImpl  (LayoutUtils.h:683)  +  layoutComposition (861)
# ============================================================================


def composition(outer, inner):
    rs, rd = composition_pair(outer, inner)
    return canonicalize(rs, rd)


def complement(layout, codomain):
    return complement_pair(layout, codomain)


# ============================================================================
# logical_divide (1280) -- per-mode by an integer tile (TileAttr path, 1302)
# ============================================================================


def logical_divide_bymode(layout, tile):
    return logical_divide_pair(layout, tile)


# ============================================================================
# product:  logical_product (1439)  +  blocked_product (1494)
# ============================================================================


def _zip2(a, b):
    """intTupleZip of two equal-length mode tuples -> tuple of pairs."""
    assert len(a) == len(b), (a, b)
    return tuple((a[i], b[i]) for i in range(len(a)))


def blocked_product(block, grid):
    return blocked_product_pair(block, grid)


# ============================================================================
# Recipes: derive the fractals via the algebra.
# ============================================================================


def nd_ext_via_algebra(m, n):
    """ND_EXT is the extent-wrapped base; build it directly (make_layout form)."""
    return (((1, m), (1, n)), ((0, n), (0, 1)))


def nz_via_algebra(m, n, c0):
    m1 = ceil_div(m, FRACTAL_FIXED)
    n1 = ceil_div(n, c0)
    block = ((FRACTAL_FIXED, c0), (c0, 1))  # row-major 16xc0 fractal
    grid = ((m1, n1), (1, m1))  # COLUMN-major fractal grid
    return blocked_product(block, grid)


def zn_via_algebra(m, n, c0):
    mc0 = ceil_div(m, c0)
    n1 = ceil_div(n, FRACTAL_FIXED)
    block = ((c0, FRACTAL_FIXED), (1, c0))  # COLUMN-major c0x16 fractal
    grid = ((mc0, n1), (n1, 1))  # row-major fractal grid
    return blocked_product(block, grid)


def l0c_via_algebra(m, n):
    return nz_via_algebra(m, n, FRACTAL_FIXED)  # L0C == NZ with c0 pinned to 16


# ============================================================================
# Comparison helpers (strict value-for-value vs. shape-1-insensitive).
# ============================================================================


def _zero_singletons(shape, stride):
    """Return a stride tree with the stride of every shape-1 leaf forced to 0."""
    if is_leaf(shape):
        return 0 if shape == 1 else stride
    return tuple(_zero_singletons(shape[i], stride[i]) for i in range(len(shape)))


def _has_singleton(shape) -> bool:
    return any(s == 1 for s in flatten_leaves(shape))


def assert_layout_equal(alg, ref_layout, ctx):
    """Strict value-for-value equality of (shape, stride) vs a hand-written Layout."""
    a_s, a_d = alg
    r_s, r_d = ref_layout.shape, ref_layout.stride
    assert a_s == r_s, f"{ctx}: shape mismatch alg={a_s} ref={r_s}"
    assert a_d == r_d, f"{ctx}: stride mismatch alg={a_d} ref={r_d}"


def assert_layout_equiv(alg, ref_layout, ctx):
    """Equality modulo shape-1 strides (semantic / function equality of layouts)."""
    a_s, a_d = alg
    r_s, r_d = ref_layout.shape, ref_layout.stride
    assert a_s == r_s, f"{ctx}: shape mismatch alg={a_s} ref={r_s}"
    az = _zero_singletons(a_s, a_d)
    rz = _zero_singletons(r_s, r_d)
    assert az == rz, f"{ctx}: stride (shape-1-normalized) mismatch alg={az} ref={rz}"


# ============================================================================
# Test matrix.
# ============================================================================

C0_VALUES = [16, 8, 4, 2]
# Divisible "clean" shapes from the plan + a couple of ceil (non-divisible) shapes
# to exercise ceil_div / ceil_align.
MN_SHAPES = [
    (16, 16),
    (32, 64),
    (128, 64),
    (128, 256),
    (64, 256),
    (24, 48),  # m,n not multiples of 16 -> ceil_div / ceil_align exercised
    (48, 24),
    (80, 96),
]


def _nz_cases():
    return [(c0, m, n) for c0 in C0_VALUES for (m, n) in MN_SHAPES]


# ============================================================================
# Executable assertions (pytest collects test_* functions).
# ============================================================================


@pytest.mark.parametrize("m,n", MN_SHAPES)
def test_nd_ext_is_the_base(m, n):
    alg = nd_ext_via_algebra(m, n)
    ref = _build_nd_ext_layout(m, n)
    assert_layout_equal(alg, ref, f"ND_EXT m={m} n={n}")
    # coalesce of the extent base is the logical row-major layout (m,n):(n,1).
    cs, cd = coalesce(alg[0], alg[1])
    assert (cs, cd) == ((m, n), (n, 1)), f"coalesce(ND_EXT) m={m} n={n} -> {(cs, cd)}"


@pytest.mark.parametrize("c0,m,n", _nz_cases())
def test_nz_blocked_product_matches_build_nz(c0, m, n):
    alg = nz_via_algebra(m, n, c0)
    ref = _build_nz_layout(m, n, LayoutTrait("uint16_t", c0=c0))
    ctx = f"NZ c0={c0} m={m} n={n}"
    assert_layout_equiv(alg, ref, ctx)  # function-equal everywhere
    if not _has_singleton(alg[0]):
        assert_layout_equal(alg, ref, ctx)  # literal value-for-value when non-degenerate


@pytest.mark.parametrize("c0,m,n", _nz_cases())
def test_zn_blocked_product_matches_build_zn(c0, m, n):
    alg = zn_via_algebra(m, n, c0)
    ref = _build_zn_layout(m, n, LayoutTrait("uint16_t", c0=c0))
    ctx = f"ZN c0={c0} m={m} n={n}"
    assert_layout_equiv(alg, ref, ctx)
    if not _has_singleton(alg[0]):
        assert_layout_equal(alg, ref, ctx)


@pytest.mark.parametrize("m,n", MN_SHAPES)
def test_l0c_blocked_product_matches_build_l0c(m, n):
    alg = l0c_via_algebra(m, n)
    ref = _build_l0c_layout(m, n)  # c0 pinned to 16
    ctx = f"L0C m={m} n={n}"
    assert_layout_equiv(alg, ref, ctx)
    if not _has_singleton(alg[0]):
        assert_layout_equal(alg, ref, ctx)


@pytest.mark.parametrize("c0,m,n", _nz_cases())
def test_gap_logical_divide_of_nd_is_not_nz(c0, m, n):
    """The CORE trio on the ND base CANNOT reach NZ: logical_divide keeps the base's
    strides (which depend on n), the fractal strides depend on (16,c0,ceil_align(m)).
    This documents WHY product/complement are required (the gap)."""
    base = ((m, n), (n, 1))  # coalesced ND base (logical row-major)
    div = logical_divide_bymode(base, (FRACTAL_FIXED, c0))
    # logical_divide gives ((16,M1),(c0,N1)) : ((n,16n),(1,c0)) -- structurally a tiling,
    # but the STRIDE VALUES are the base's, not the fractal's.
    m1, n1 = ceil_div(m, FRACTAL_FIXED), ceil_div(n, c0)
    assert div[0] == ((FRACTAL_FIXED, m1), (c0, n1)), f"divide shape {div}"
    nz = nz_via_algebra(m, n, c0)
    divn = _zero_singletons(*div)
    nzn = _zero_singletons(*nz)
    if m1 >= 2 and n1 >= 2:
        # Genuinely 2D-tiled: logical_divide keeps the base stride n (mode0 inner == n,
        # and n>c0 here since n1>=2), so it provably DIFFERS from the fractal stride c0.
        # => the core trio cannot synthesize the fractal layout; product/complement needed.
        assert divn != nzn, f"unexpected: logical_divide(ND) matched NZ for c0={c0} m={m} n={n}"
    elif m1 == 1 and n1 == 1:
        # Single fractal: the tiling is trivial and logical_divide coincides with the
        # block itself -- there is no inter-fractal stride for the gap to manifest in.
        assert divn == nzn, f"single-fractal should coincide for c0={c0} m={m} n={n}"


@pytest.mark.parametrize("c0,m,n", _nz_cases())
def test_complement_synthesizes_interfractal_stride(c0, m, n):
    """complement is the load-bearing gap op: it injects the inter-fractal stride
    == size(block) == 16*c0 as the codomain gap."""
    block = ((FRACTAL_FIXED, c0), (c0, 1))
    m1, n1 = ceil_div(m, FRACTAL_FIXED), ceil_div(n, c0)
    if m1 * n1 == 1:
        pytest.skip("single fractal: no inter-fractal stride to synthesize")
    codomain = product(block[0]) * (m1 * n1)
    comp = complement(block, codomain)  # expected (M1*N1 : 16*c0)
    assert comp == (m1 * n1, FRACTAL_FIXED * c0), f"complement c0={c0} m={m} n={n} -> {comp}"


def test_ceil_align_identity_used_by_recipe():
    """Document the identity the recipe relies on: ceil_align(x,16) == 16*ceil_div(x,16),
    so c0*16*M1 == c0*ceil_align(m,16) (exactness for non-divisible shapes)."""
    for x in [16, 24, 32, 48, 64, 80, 128, 7, 100]:
        assert _ceil_align(x, FRACTAL_FIXED) == FRACTAL_FIXED * _ceil_div(x, FRACTAL_FIXED)


if __name__ == "__main__":  # allow direct execution for quick iteration
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
