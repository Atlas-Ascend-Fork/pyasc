# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host-side static layout algebra folds (Phase F at import time)."""
from __future__ import annotations

from typing import Any, Optional, Tuple

from .layout import Layout, LayoutTrait

# A host layout in (shape, stride) pair form; leaves are ints or nested tuples.
_PairLayout = Tuple[Any, Any]


def _is_leaf(x) -> bool:
    return isinstance(x, int)


def _flatten_leaves(t) -> list:
    if _is_leaf(t):
        return [t]
    out = []
    for e in t:
        out.extend(_flatten_leaves(e))
    return out


def _product(shape) -> int:
    p = 1
    for s in _flatten_leaves(shape):
        p *= s
    return p


def _cosize(shape, stride) -> int:
    fs = _flatten_leaves(shape)
    fd = _flatten_leaves(stride)
    return 1 + sum((s - 1) * d for s, d in zip(fs, fd))


def _canonicalize(shape, stride):
    if _is_leaf(shape):
        return (1, 0) if shape == 1 else (shape, stride)
    if len(shape) == 1:
        return _canonicalize(shape[0], stride[0])
    rs, rd = [], []
    for s_i, d_i in zip(shape, stride):
        cs, cd = _canonicalize(s_i, d_i)
        rs.append(cs)
        rd.append(cd)
    return (tuple(rs), tuple(rd))


def _coalesce_pair(shape, stride):
    fs = _flatten_leaves(shape)
    fd = _flatten_leaves(stride)
    n = len(fs)
    curr_s, curr_d = fs[-1], fd[-1]
    if n == 1:
        return (1, 0) if curr_s == 1 else (curr_s, curr_d)
    res_s, res_d = [], []
    for i in range(n - 2, -1, -1):
        ns, nd = fs[i], fd[i]
        if ns == 1:
            continue
        if curr_s == 1:
            curr_s, curr_d = ns, nd
            continue
        if ns * nd == curr_d:
            curr_s, curr_d = ns * curr_s, nd
        else:
            res_s.append(curr_s)
            res_d.append(curr_d)
            curr_s, curr_d = ns, nd
    if not res_s:
        return (1, 0) if curr_s == 1 else (curr_s, curr_d)
    res_s.append(curr_s)
    res_d.append(curr_d)
    res_s.reverse()
    res_d.reverse()
    return (tuple(res_s), tuple(res_d))


def _composition_impl(ls, ld, rs, rd):
    if not _is_leaf(rs):
        out_s, out_d = [], []
        for i in range(len(rs)):
            es, ed = _composition_impl(ls, ld, rs[i], rd[i])
            out_s.append(es)
            out_d.append(ed)
        return (tuple(out_s), tuple(out_d))
    if rd == 0:
        return (rs, rd)
    if _is_leaf(ls):
        return _canonicalize(rs, ld * rd)
    rest_shape, rest_stride = rs, rd
    result_shape, result_stride = [], []
    last_shape, last_stride = rs, rd
    for i in range(len(ls) - 1):
        curr_shape, curr_stride = ls[i], ld[i]
        next_shape = (curr_shape + rest_stride - 1) // rest_stride
        next_stride = rest_stride // curr_shape if curr_shape else rest_stride
        if next_shape == 1 or rest_shape == 1:
            rest_stride = next_stride
            continue
        new_shape = min(next_shape, rest_shape)
        new_stride = rest_stride * curr_stride
        last_shape, last_stride = new_shape, new_stride
        result_shape.append(last_shape)
        result_stride.append(last_stride)
        rest_shape = rest_shape // new_shape
        rest_stride = next_stride
    lhs_last_stride = ld[len(ls) - 1]
    if not result_shape:
        return _canonicalize(rest_shape, rest_stride * lhs_last_stride)
    if rest_shape == 1:
        if len(result_shape) == 1:
            return _canonicalize(last_shape, last_stride)
        return _canonicalize(tuple(result_shape), tuple(result_stride))
    result_shape.append(rest_shape)
    result_stride.append(rest_stride * lhs_last_stride)
    return _canonicalize(tuple(result_shape), tuple(result_stride))


def _composition_pair(outer: _PairLayout, inner: _PairLayout):
    os, od = outer
    ins, ind = inner
    cs, cd = _coalesce_pair(os, od)
    return _composition_impl(cs, cd, ins, ind)


def _filter_zero(shape, stride):
    fs = _flatten_leaves(shape)
    fd = _flatten_leaves(stride)
    ks = [s for s, d in zip(fs, fd) if d != 0]
    kd = [d for d in fd if d != 0]
    if not ks:
        return (1, 0)
    if len(ks) == 1:
        return (ks[0], kd[0])
    return (tuple(ks), tuple(kd))


def _complement_impl(fs, fd, codomain):
    flat_s = _flatten_leaves(fs)
    flat_d = _flatten_leaves(fd)
    modes = sorted(zip(flat_s, flat_d), key=lambda m: m[1])
    last_stride = 1
    result_shape = []
    result_stride = [1]
    for i in range(len(modes) - 1):
        min_stride = modes[i][1]
        new_shape = min_stride // last_stride
        new_stride = min_stride * modes[i][0]
        result_shape.append(new_shape)
        result_stride.append(new_stride)
        last_stride = new_stride
    last_mode = modes[-1]
    result_shape.append(last_mode[1] // last_stride)
    new_stride_for_rest = last_mode[1] * last_mode[0]
    result_shape.append((codomain + new_stride_for_rest - 1) // new_stride_for_rest)
    result_stride.append(new_stride_for_rest)
    return _coalesce_pair(tuple(result_shape), tuple(result_stride))


def _complement_pair(layout: _PairLayout, codomain) -> _PairLayout:
    s, d = layout
    filtered_shape, filtered_stride = _filter_zero(s, d)
    cs, cd = _coalesce_pair(filtered_shape, filtered_stride)
    return _complement_impl(cs, cd, codomain)


def _zip2(a, b):
    return tuple((a[i], b[i]) for i in range(len(a)))


def _logical_product_pair(block: _PairLayout, grid: _PairLayout):
    (bs, bd), (gs, gd) = block, grid
    codomain = _product(bs) * _cosize(gs, gd)
    comp = _complement_pair(block, codomain)
    composed = _composition_pair(comp, grid)
    return _canonicalize((bs, composed[0]), (bd, composed[1]))


def blocked_product_pair(block: _PairLayout, grid: _PairLayout):
    ls, ld = _logical_product_pair(block, grid)
    return _zip2(ls[0], ls[1]), _zip2(ld[0], ld[1])


def _as_pair(layout: Layout) -> Tuple[tuple, tuple]:
    if not isinstance(layout, Layout):
        raise TypeError(f"expected host Layout, got {type(layout).__name__}")
    return layout.shape, layout.stride


def _from_pair(shape, stride, *, pattern=None, trait: Optional[LayoutTrait] = None) -> Layout:
    if isinstance(shape, int):
        shape = (shape, )
    if isinstance(stride, int):
        stride = (stride, )
    return Layout(shape, stride, pattern=pattern, trait=trait)


def _shared_pattern(a: Layout, b: Layout):
    if a.pattern is not None and a.pattern == b.pattern:
        return a.pattern
    return None


def _shared_trait(a: Layout, b: Layout) -> Optional[LayoutTrait]:
    if a.trait is not None and a.trait == b.trait:
        return a.trait
    return None


def _leaf_divide_pair(sub_layout, tile_int):
    s, d = sub_layout
    size = _product(s)
    divisor = (tile_int, 1)
    comp = _complement_pair(divisor, size)
    rhs = ((tile_int, comp[0]), (1, comp[1]))
    return _composition_pair(sub_layout, rhs)


def logical_divide_pair(layout: _PairLayout, tile):
    s, d = layout
    out_s, out_d = [], []
    for i in range(len(s)):
        if i < len(tile) and tile[i] is not None:
            ds, dd = _leaf_divide_pair((s[i], d[i]), tile[i])
            out_s.append(ds)
            out_d.append(dd)
        else:
            out_s.append(s[i])
            out_d.append(d[i])
    return (tuple(out_s), tuple(out_d))


def composition(outer: Layout, inner: Layout) -> Layout:
    shape, stride = _composition_pair(_as_pair(outer), _as_pair(inner))
    return _from_pair(shape, stride, pattern=_shared_pattern(outer, inner), trait=_shared_trait(outer, inner))


def logical_divide(layout: Layout, divisor: Layout) -> Layout:
    div_s, _ = _as_pair(divisor)
    if _is_leaf(div_s):
        tile = (div_s, )
    elif all(isinstance(x, int) for x in div_s):
        tile = div_s
    else:
        raise TypeError("host logical_divide divisor must have static integer top-level modes")
    shape, stride = logical_divide_pair(_as_pair(layout), tile)
    return _from_pair(shape, stride, pattern=layout.pattern, trait=layout.trait)


def coalesce(layout: Layout) -> Layout:
    shape, stride = _coalesce_pair(*_as_pair(layout))
    return _from_pair(shape, stride, pattern=layout.pattern, trait=layout.trait)


def complement(layout: Layout, codomain=None) -> Layout:
    shape, stride = _as_pair(layout)
    if codomain is None:
        codomain = _product(shape)
    out_shape, out_stride = _complement_pair((shape, stride), codomain)
    return _from_pair(out_shape, out_stride, pattern=layout.pattern, trait=layout.trait)


def blocked_product(block: Layout, grid: Layout) -> Layout:
    shape, stride = blocked_product_pair(_as_pair(block), _as_pair(grid))
    return _from_pair(shape, stride, pattern=_shared_pattern(block, grid), trait=_shared_trait(block, grid))


def logical_product(block: Layout, grid: Layout) -> Layout:
    """``logical_product(block, grid)`` before the zip that yields ``blocked_product``."""
    shape, stride = _logical_product_pair(_as_pair(block), _as_pair(grid))
    return _from_pair(shape, stride, pattern=_shared_pattern(block, grid), trait=_shared_trait(block, grid))


def _exclusive_prefix_product(shape) -> list:
    acc = 1
    out = []
    for extent in _flatten_leaves(shape):
        out.append(acc)
        acc *= extent
    return out


def _coalesce_contiguous(shape, stride):
    """CuTe / pycute outer-first coalesce (used by ``filter`` / ``right_inverse``)."""
    result_s, result_d = [1], [0]
    for extent, step in zip(_flatten_leaves(shape), _flatten_leaves(stride)):
        if extent == 1:
            continue
        if result_s[-1] == 1:
            result_s[-1], result_d[-1] = extent, step
        elif result_s[-1] * result_d[-1] == step:
            result_s[-1] *= extent
        else:
            result_s.append(extent)
            result_d.append(step)
    if len(result_s) == 1:
        return (result_s[0], result_d[0])
    return (tuple(result_s), tuple(result_d))


def filter_layout(layout: Layout) -> Layout:
    """Drop shape-1 and stride-0 modes, then CuTe-contiguous coalesce."""
    kept_s, kept_d = [], []
    for extent, step in zip(_flatten_leaves(layout.shape), _flatten_leaves(layout.stride)):
        if extent != 1 and step != 0:
            kept_s.append(extent)
            kept_d.append(step)
    if not kept_s:
        return _from_pair((1, ), (0, ), pattern=layout.pattern, trait=layout.trait)
    shape, stride = _coalesce_contiguous(tuple(kept_s), tuple(kept_d))
    return _from_pair(shape, stride, pattern=layout.pattern, trait=layout.trait)


def right_inverse(layout: Layout) -> Layout:
    """CuTe / FlyDSL ``right_inverse``: ``layout(result(i)) == i`` on ``size(result)``."""
    flat_shape = _flatten_leaves(layout.shape)
    flat_stride = _flatten_leaves(layout.stride)
    prefixes = _exclusive_prefix_product(layout.shape)
    result_s, result_d = [], []
    current = 1
    for step, extent, rstride in sorted(zip(flat_stride, flat_shape, prefixes)):
        if extent == 1:
            continue
        if current != step:
            break
        result_s.append(extent)
        result_d.append(rstride)
        current = extent * step
    if not result_s:
        return _from_pair((1, ), (0, ), pattern=layout.pattern, trait=layout.trait)
    shape, stride = _coalesce_contiguous(tuple(result_s), tuple(result_d))
    return _from_pair(shape, stride, pattern=layout.pattern, trait=layout.trait)


# Tuple-level API shared with te_mlir oracle tests (one implementation).
coalesce_pair = _coalesce_pair
composition_pair = _composition_pair
complement_pair = _complement_pair
logical_divide_pair = logical_divide_pair
logical_product_pair = _logical_product_pair
product = _product
cosize = _cosize
