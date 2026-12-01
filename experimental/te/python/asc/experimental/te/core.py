# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Core types and operations — Shape, Stride, Coord, Tile, and tuple algebra.

Aligns with the snake-case ``asc::te`` constructors ``make_shape`` /
``make_stride`` / ``make_coord`` / ``make_tile``
and CuTe tuple utilities (rank, depth, size, get, select, is_congruent).
Also hosts the debugging helpers ``pretty_str`` / ``printf`` / ``print_tensor``.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, Optional, Sequence, Tuple

from asc.language.core.constexpr import ConstExpr as Constexpr

from ._dispatch import emit, has_backend
from .errors import UnsupportedFeatureError
from .typing import is_int_tuple_like, is_tensor

if TYPE_CHECKING:
    from .layout import Layout

# -- Dynamic integer (CuTe ``?`` / IntValue placeholder) -----------------------


class DynamicInt:
    """Host-side placeholder for a runtime-unknown integer (CuTe ``?``).

    ``te.dyn`` is the default instance (divisibility 1). ``te.assume(value, n)``
    and ``te.DynamicInt(n)`` attach a divisibility constraint, rendered as
    ``?{div=n}`` by ``pretty_str``. This is a descriptor: it has no SSA value
    and cannot be used as a kernel operand. Inside ``@asc.jit``, pass a runtime
    ``i32`` (kernel ``int`` argument or a traced value) instead.
    """

    __slots__ = ("divisibility", )

    def __init__(self, divisibility: int = 1):
        if not isinstance(divisibility, int) or isinstance(divisibility, bool) or divisibility < 1:
            raise ValueError(f"divisibility must be a positive integer, got {divisibility!r}")
        self.divisibility = divisibility

    def __repr__(self) -> str:
        return "?" if self.divisibility == 1 else f"?{{div={self.divisibility}}}"

    def __eq__(self, other) -> bool:
        return isinstance(other, DynamicInt) and self.divisibility == other.divisibility

    def __hash__(self) -> int:
        return hash(("dyn", self.divisibility))

    def __mul__(self, other):
        if isinstance(other, (int, DynamicInt)) and not isinstance(other, bool):
            return DynamicInt()
        return NotImplemented

    __rmul__ = __mul__

    def __add__(self, other):
        if isinstance(other, (int, DynamicInt)) and not isinstance(other, bool):
            return DynamicInt()
        return NotImplemented

    __radd__ = __add__

    def __floordiv__(self, other):
        if isinstance(other, (int, DynamicInt)) and not isinstance(other, bool):
            return DynamicInt()
        return NotImplemented

    def __rfloordiv__(self, other):
        if isinstance(other, (int, DynamicInt)) and not isinstance(other, bool):
            return DynamicInt()
        return NotImplemented


dyn = DynamicInt()


def const_expr(value):
    """Require a compile-time Python value (CuTe ``cutlass.const_expr``).

    Use ``if te.const_expr(flag):`` when ``flag`` is a ``te.Constexpr`` argument
    so the branch is taken at trace time. A traced i32 raises: that is a runtime
    value, not a compile-time constant.
    """
    if _is_dynamic_scalar(value) or _is_trace_int(value) or isinstance(value, DynamicInt):
        raise TypeError("te.const_expr() requires a compile-time value (te.Constexpr / Python int/bool); "
                        "a traced i32 or te.dyn is runtime-dynamic")
    return Constexpr.unwrap(value)


def assume(value, divisibility: int = 1):
    """Attach a divisibility constraint (CuTe ``cute.assume``).

    On the host, an ``int`` or ``te.dyn`` becomes ``DynamicInt(divisibility)``
    after checking that a static value is divisible by ``divisibility``. Inside
    ``@asc.jit``, a traced i32 is returned unchanged (the dialect does not yet
    store divisibility on SSA values).
    """
    if not isinstance(divisibility, int) or isinstance(divisibility, bool) or divisibility < 1:
        raise ValueError(f"divisibility must be a positive integer, got {divisibility!r}")
    if isinstance(value, int) and not isinstance(value, bool):
        if value % divisibility != 0:
            raise ValueError(f"value {value} is not divisible by {divisibility}")
        return DynamicInt(divisibility)
    if isinstance(value, DynamicInt):
        return DynamicInt(divisibility)
    if has_backend() and _is_dynamic_scalar(value):
        return value
    raise TypeError(f"assume() expects an int, te.dyn, or a traced i32, got {type(value).__name__}")


def is_dynamic_int(x) -> bool:
    """Return True for a host ``DynamicInt`` placeholder (``te.dyn``)."""
    return isinstance(x, DynamicInt)


def _is_trace_int(x) -> bool:
    """True for a JIT ``TraceInt`` without importing the MLIR wrapper module on the host."""
    return type(x).__name__ == "TraceInt" and callable(getattr(x, "to_ir", None))


def is_extent(x) -> bool:
    """True for a layout extent: a static ``int``, ``te.dyn``, or a traced i32."""
    return (isinstance(x, int) and not isinstance(x, bool)) or isinstance(x, DynamicInt) or _is_trace_int(x)


def _mul_extent(a, b):
    """Multiply two extents; any dynamic placeholder yields ``te.dyn``."""
    if isinstance(a, DynamicInt) or isinstance(b, DynamicInt):
        return DynamicInt()
    return a * b


# -- Factory functions ---------------------------------------------------------


def make_shape(*dims) -> Any:
    """Construct a hierarchical Shape tuple or a JIT Tensor API Shape value.

    In @asc.jit returns a structured ``TeTuple`` of components instead of a Python tuple.
    """
    if has_backend():
        return emit("make_shape", dims)
    return tuple(dims)


def make_stride(*dims) -> Any:
    """Construct a hierarchical Stride tuple or a JIT Tensor API Stride value.

    In @asc.jit returns a structured ``TeTuple`` of components instead of a Python tuple.
    """
    if has_backend():
        return emit("make_stride", dims)
    return tuple(dims)


def make_coord(*coords) -> Any:
    """Construct a hierarchical Coord tuple or a JIT Tensor API Coord value.

    In @asc.jit returns a structured ``TeTuple`` of components instead of a Python tuple.
    """
    if has_backend():
        return emit("make_coord", coords)
    return tuple(coords)


class _ZeroCoord:
    """The "no coordinate" sentinel, ``asc::te::zero_coord``.

    As a copy coordinate it means "start at the origin". Upstream resolves it
    with ``resolve_copy_coord``; te resolves it the same way, to an all-zero
    coordinate whose structure matches the copy shape, so the emitted call
    passes explicit zeros and the sentinel never has to reach the device.
    """

    _te_kind = "zero_coord"
    __slots__ = ()

    def __repr__(self) -> str:
        return "te.zero_coord"

    def __bool__(self) -> bool:
        return False


#: Use as ``dst_coord``/``src_coord`` to mean "start at the origin".
zero_coord = _ZeroCoord()


def make_tile(*layouts) -> tuple:
    """Construct a host-only tile tuple from one or more layouts.

    There is no ``te.make_tile`` dialect op; this is a Python convenience
    matching CuTe / AscendC ``MakeTile``. Inside ``@asc.jit`` pass layouts
    directly to algebra or constructors.
    """
    return tuple(layouts)


# -- Query functions -----------------------------------------------------------


def _as_components(x):
    """Unwrap a traced Shape/Coord/Stride to leaf components for tuple algebra."""
    if is_int_tuple_like(x):
        return list(x.entries)
    return x


def _is_layout_queryable(x) -> bool:
    """True when ``x`` exposes tuple shape/stride (host ``Layout`` or JIT ``TeLayout``)."""
    from .layout import is_layout

    if not is_layout(x):
        return False
    shape = getattr(x, "shape", None)
    stride = getattr(x, "stride", None)
    return isinstance(shape, (tuple, list)) and isinstance(stride, (tuple, list))


def _layout_shape_stride(x) -> Tuple[tuple, tuple]:
    if not _is_layout_queryable(x):
        raise TypeError(f"expected a Layout with tuple shape/stride, got {type(x).__name__}")
    return tuple(x.shape), tuple(x.stride)


def _as_coord_tree(node):
    """Unwrap a ``TeTuple`` / nested tuple into a plain coord tree for ``crd2idx``."""
    if is_int_tuple_like(node):
        return tuple(_as_coord_tree(entry) for entry in node.entries)
    if isinstance(node, (tuple, list)):
        return tuple(_as_coord_tree(entry) for entry in node)
    return node


def _layout_call_coord(*coord):
    """CuTe ``layout(coord)`` / ``L(i, j)`` packing: one tuple or a star-coord."""
    if not coord:
        raise TypeError("layout application requires a coordinate; L(i, j) is crd2idx((i, j), L)")
    return coord[0] if len(coord) == 1 else coord


def _descend(x, mode: Optional[Sequence[int]]):
    """Descend into a hierarchical tuple by following a sequence of indices.

    Returns x unchanged (but unwrapped) when mode is None.
    """
    x = _as_components(x)
    if mode is None:
        return x
    for index in mode:
        x = _as_components(x[index])
    return x


def rank(x, mode: Optional[Sequence[int]] = None) -> int:
    """Return the top-level rank (number of direct sub-elements) of a hierarchical tuple.

    A ``Layout`` answers for its shape, matching ``layout::rank`` upstream rather
    than falling through the tuple test to 0.

    Args:
        x: A tuple (Shape/Stride/Coord/Tile), a ``Layout``, or a scalar.
        mode: Optional sequence of indices to descend before computing rank.

    Returns:
        Number of elements at the target level.
    """
    from .layout import is_layout

    if is_layout(x):
        return rank(x.shape, mode)
    x = _descend(x, mode)
    if isinstance(x, (list, tuple)):
        return len(x)
    return 0


def depth(x) -> int:
    """Return the nesting depth of a hierarchical tuple.

    0 for scalar ints, 1 for flat tuples, 2+ for nested tuples. A ``Layout``
    answers for its shape, matching ``layout::depth`` (``nesting_depth_v`` of
    the shape tuple) upstream rather than falling through to 0.
    """
    from .layout import is_layout

    if is_layout(x):
        return depth(x.shape)
    if isinstance(x, (list, tuple)):
        return 1 + max((depth(e) for e in x), default=0)
    return 0


def _has_runtime_leaf(x) -> bool:
    """True when a tuple tree contains a traced JIT scalar (not ``te.dyn``)."""
    x = _as_components(x)
    if isinstance(x, (list, tuple)):
        return any(_has_runtime_leaf(entry) for entry in x)
    if isinstance(x, (int, DynamicInt)):
        return False
    return True


def _has_dynamic_placeholder(x) -> bool:
    x = _as_components(x)
    if isinstance(x, (list, tuple)):
        return any(_has_dynamic_placeholder(entry) for entry in x)
    return isinstance(x, DynamicInt)


def size(x, mode: Optional[Sequence[int]] = None) -> Any:
    """Return the logical number of elements (product of all leaf values).

    Accepts a hierarchical tuple/scalar or a host ``Layout`` (``te.size(L)``).
    """
    if mode is None:
        if has_backend() and callable(getattr(x, "to_ir", None)):
            if is_tensor(x) or getattr(x, "_te_kind", None) == "layout":
                return emit("size", x)
        if is_tensor(x):
            x = x.shape
        elif _is_layout_queryable(x):
            x = _layout_shape_stride(x)[0]
    x = _descend(x, mode)
    if isinstance(x, DynamicInt):
        if has_backend():
            raise UnsupportedFeatureError("te.dyn is a host-only placeholder; pass a runtime i32 inside @asc.jit")
        return x
    if isinstance(x, (list, tuple)):
        if has_backend() and _has_runtime_leaf(x):
            return emit("size", x)
        if _has_dynamic_placeholder(x):
            if has_backend():
                raise UnsupportedFeatureError("te.dyn is a host-only placeholder; pass a runtime i32 inside @asc.jit")
            return DynamicInt()
        result = 1
        for e in x:
            result *= size(e)
        return result
    if has_backend() and callable(getattr(x, "to_ir", None)):
        return x
    try:
        return int(x)
    except (TypeError, ValueError):
        raise TypeError(f"size() requires a static shape or a JIT runtime value, but got {x!r}") from None


def get(input_, *modes) -> Any:
    """Extract a sub-element by descending through mode indices.

    AscendC equivalent: Get<Is...>(tuple)

    Args:
        input_: A hierarchical tuple.
        *modes: Zero or more index arguments.
            get(x) → x
            get(x, 0) → x[0]
            get(x, 0, 1) → x[0][1]

    Returns:
        The sub-element at the specified path.
    """
    # Structured te backend: make_shape/make_coord return a TeTuple carrying its raw
    # components; descend into them directly (static literals or TraceInt runtime values).
    if is_int_tuple_like(input_):
        result = input_.entries
        for m in modes:
            result = result[m]
        return result
    from .layout import is_layout

    if is_layout(input_):
        return _project_layout(input_, modes, descend=True)
    result = input_
    for m in modes:
        result = result[m]
    return result


def _project_layout(layout, modes, *, descend: bool):
    """A Layout from projecting shape and stride together, as upstream does.

    ``select<Is...>`` and ``get<Is...>`` are both
    ``make_layout(<pick>(shape), <pick>(stride))`` upstream, so a projection is
    a layout rather than a tuple, and the two halves must be picked in lockstep.
    te keeps the source's pattern and trait, which upstream's re-inference
    cannot recover for the Ascend-specific ones (L0C, Scale*).
    """
    from .layout import Layout

    if descend:
        shape = get(layout.shape, *modes)
        stride = get(layout.stride, *modes)
    else:
        shape = tuple(get(layout.shape, m) for m in modes)
        stride = tuple(get(layout.stride, m) for m in modes)
    if not modes and not descend:
        return layout
    # A projection that descends past the mode level lands on a scalar; upstream
    # wraps that with make_layout, so te makes it a rank-1 mode.
    if not isinstance(shape, (list, tuple)):
        shape, stride = (shape, ), (stride, )
    return Layout(shape, stride, pattern=layout.pattern, trait=layout.trait)


def select(input_, *modes) -> tuple:
    """Select multiple modes to form a new tuple.

    AscendC equivalent: Select<Is...>(tuple)

    Args:
        input_: A tuple.
        *modes: Index arguments specifying which elements to pick.

    Returns:
        A new tuple containing the selected elements.
    """
    from .layout import is_layout

    if is_layout(input_):
        return _project_layout(input_, modes, descend=False)
    # Reuse get()'s trace-aware descent so select works on traced TeTuple shapes
    # (make_shape/make_coord) inside @asc.jit, not just plain Python tuples.
    return tuple(get(input_, m) for m in modes)


# -- Type predicates -----------------------------------------------------------


def is_static(x) -> bool:
    """Return True if ``x`` is a compile-time constant (every leaf is a Python ``int``).

    ``te.dyn``, traced JIT scalars, and layouts/tensors that contain either are
    dynamic. Hierarchical tuples, ``TeTuple``, host/JIT layouts, and tensors are
    walked through their leaves.
    """
    if isinstance(x, DynamicInt):
        return False
    if isinstance(x, bool):
        return False
    if isinstance(x, int):
        return True
    if is_int_tuple_like(x):
        return all(is_static(e) for e in x.entries)
    if isinstance(x, (list, tuple)):
        return all(is_static(e) for e in x)
    kind = getattr(x, "_te_kind", None)
    if kind == "layout":
        return is_static(getattr(x, "shape", None)) and is_static(getattr(x, "stride", None))
    if kind == "tensor":
        layout = getattr(x, "layout", None)
        if layout is not None:
            return is_static(layout)
        return is_static(getattr(x, "shape", None))
    if _is_dynamic_scalar(x) or _is_trace_int(x):
        return False
    return False


def is_congruent(a, b) -> bool:
    """Check if a and b have exactly the same hierarchical structure.

    Both must have matching tuple nesting and element counts at every level.
    """
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return False
        return all(is_congruent(x, y) for x, y in zip(a, b))
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        return False
    return True


def is_weakly_congruent(a, b) -> bool:
    """Check if a and b are weakly congruent — scalars match tuples.

    A scalar is weakly congruent with any shape tuple; two tuples are
    weakly congruent if each corresponding pair is weakly congruent.
    """
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return False
        return all(is_weakly_congruent(x, y) for x, y in zip(a, b))
    if isinstance(a, (list, tuple)):
        return all(is_weakly_congruent(x, b) for x in a)
    if isinstance(b, (list, tuple)):
        return all(is_weakly_congruent(a, y) for y in b)
    return True


# -- Internal helpers ----------------------------------------------------------


def _flatten_nested(value) -> tuple:
    """Recursively flatten a hierarchical tuple into a flat tuple of leaves.

    Static leaves are ``int``; dynamic placeholders stay as ``DynamicInt``.
    """
    result: list = []
    for v in value:
        if isinstance(v, (list, tuple)):
            result.extend(_flatten_nested(v))
        elif isinstance(v, DynamicInt):
            result.append(v)
        else:
            result.append(int(v))
    return tuple(result)


# -- Layout index / extent functions ------------------------------------------


def crd2idx(coord, shape, stride=None) -> int:
    """Map a coord to a linear index given shape/stride or a ``Layout``.

    CuTe / FlyDSL spelling: ``crd2idx(coord, layout)``. The decomposed
    ``crd2idx(coord, shape, stride)`` form is also accepted. ``Layout(coord)``
    and ``L(i, j)`` reuse this path. Static leaves fold to a Python ``int``;
    a ``TraceInt`` coordinate emits ``arith.muli`` / ``arith.addi``.
    """
    coord = _as_coord_tree(coord)
    if stride is None:
        if _is_layout_queryable(shape):
            shape, stride = _layout_shape_stride(shape)
        else:
            raise TypeError("crd2idx requires (coord, layout) or (coord, shape, stride)")
    else:
        shape = _as_coord_tree(shape)
        stride = _as_coord_tree(stride)
    if isinstance(coord, tuple):
        # tuple coord + tuple shape/stride: element-wise sum (Crd2IdxTTT path).
        # Require congruent structure: a bare zip would silently truncate on a length
        # mismatch, and a flat coord against a hierarchical shape would crash deep in
        # the recursion (int() of a tuple) instead of giving a clear error.
        if not (isinstance(shape, tuple) and isinstance(stride, tuple) and len(coord) == len(shape) == len(stride)):
            raise ValueError(f"crd2idx: coord {coord!r} is not congruent with "
                             f"shape {shape!r} / stride {stride!r}")
        return sum(crd2idx(c, s, d) for c, s, d in zip(coord, shape, stride))
    if isinstance(shape, tuple) or isinstance(stride, tuple):
        # scalar coord against a hierarchical shape/stride is the C++-only Crd2IdxITT
        # path (decompose via div/mod); intentionally unsupported here -- fail clearly.
        raise ValueError(f"crd2idx: scalar coord {coord!r} is not congruent with "
                         f"shape {shape!r} / stride {stride!r}")
    # scalar coord + scalar shape/stride: coord * stride (TraceInt emits arith.muli).
    return _mul_extent(coord, stride)


def idx2crd(idx, shape, stride=None):
    """Inverse of :func:`crd2idx`: map a linear index back to a coordinate.

    CuTe / FlyDSL spelling: ``idx2crd(idx, layout)``. The decomposed
    ``idx2crd(idx, shape, stride)`` form is also accepted. When ``stride`` is
    omitted and ``shape`` is a tuple (not a layout), compact right-major
    strides matching :func:`asc.experimental.te.layout.make_layout` are used.

    For a broadcast mode (stride 0) the coordinate is 0. Overlapping layouts
    are not uniquely invertible; the result satisfies ``crd2idx`` when the
    layout is injective.
    """
    if stride is None:
        if _is_layout_queryable(shape):
            shape, stride = _layout_shape_stride(shape)
        elif isinstance(shape, (tuple, list)) or is_int_tuple_like(shape):
            from .layout import _auto_stride

            shape = tuple(shape.entries) if is_int_tuple_like(shape) else tuple(shape)
            stride = _auto_stride(shape)
        else:
            raise TypeError("idx2crd requires (idx, layout) or (idx, shape, stride)")
    if is_int_tuple_like(shape):
        shape = tuple(shape.entries)
    if is_int_tuple_like(stride):
        stride = tuple(stride.entries)
    if isinstance(idx, DynamicInt) or isinstance(shape, DynamicInt) or isinstance(stride, DynamicInt):
        if isinstance(shape, (tuple, list)):
            return tuple(idx2crd(idx, s, d) for s, d in zip(shape, stride))
        return DynamicInt()
    if isinstance(shape, (tuple, list)):
        if not (isinstance(stride, (tuple, list)) and len(shape) == len(stride)):
            raise ValueError(f"idx2crd: shape {shape!r} is not congruent with stride {stride!r}")
        return tuple(idx2crd(idx, s, d) for s, d in zip(shape, stride))
    if isinstance(stride, (tuple, list)):
        raise ValueError(f"idx2crd: scalar shape {shape!r} vs tuple stride {stride!r}")
    extent = int(shape)
    step = int(stride)
    if step == 0:
        return 0
    return (int(idx) // step) % extent


def flatten(x):
    """Flatten a hierarchical IntTuple, or a layout's shape/stride leaves.

    CuTe ``cute.flatten`` / FlyDSL layout flatten. A layout becomes a rank-1
    (in leaf count) layout; fractal ``pattern`` / ``frame_args`` are dropped
    because they describe the hierarchical frame, not the flat pair. Tuples
    and ``TeTuple`` become a flat tuple of leaves.
    """
    if _is_layout_queryable(x):
        from .layout import Layout

        shape = _flatten_nested(x.shape) if isinstance(x.shape, (tuple, list)) else (int(x.shape), )
        stride = _flatten_nested(x.stride) if isinstance(x.stride, (tuple, list)) else (int(x.stride), )
        trait = getattr(x, "trait", None)
        return Layout(shape, stride, trait=trait)
    if is_int_tuple_like(x):
        return _flatten_nested(x.entries)
    if isinstance(x, (list, tuple)):
        return _flatten_nested(x)
    if isinstance(x, DynamicInt):
        return (x, )
    return (int(x), )


def squeeze(x, dims=None, pattern=None) -> "Layout":
    """Drop rank-1 modes from a layout, keeping the others as they are.

    Two devkit forms, both of which only ever remove modes whose extent is one:

    * ``squeeze(layout, dims)`` drops the listed mode indices, but only those
      whose extent is 1 - a non-unit mode named there is kept rather than
      rejected, which is the devkit's own behaviour.
    * ``squeeze(layout, pattern=...)`` drops the positions the pattern marks as
      rank-1, for a pattern that is isomorphic to the shape.

    Unlike :func:`flatten` this never merges modes: surviving modes keep their
    own extents and strides, so the result is still an N-D layout, just shorter.
    """
    from .layout import Layout

    if not _is_layout_queryable(x):
        raise TypeError(f"squeeze expects a host Layout, got {type(x).__name__}")
    shape = list(_flatten_nested(x.shape) if isinstance(x.shape, (tuple, list)) else (int(x.shape), ))
    stride = list(_flatten_nested(x.stride) if isinstance(x.stride, (tuple, list)) else (int(x.stride), ))
    if len(shape) != len(stride):
        raise ValueError("squeeze: layout shape and stride have different leaf counts")
    if dims is None and pattern is None:
        raise TypeError("squeeze requires dims or pattern")
    if pattern is not None:
        flat_pattern = _flatten_nested(pattern)
        if len(flat_pattern) != len(shape):
            raise ValueError(f"squeeze: pattern {pattern!r} is not congruent with shape {tuple(shape)!r}")
        drop = {i for i, mark in enumerate(flat_pattern) if mark == 1 and shape[i] == 1}
    else:
        drop = {
            d
            for d in (dims if isinstance(dims, (tuple, list)) else (dims, ))
            if 0 <= d < len(shape) and shape[d] == 1
        }
    keep = [i for i in range(len(shape)) if i not in drop]
    if not keep:
        raise ValueError("squeeze would drop every mode")
    return Layout(tuple(shape[i] for i in keep), tuple(stride[i] for i in keep), pattern=getattr(x, "pattern", None),
                  trait=getattr(x, "trait", None))


def cosize(shape, stride=None) -> int:
    """Return the codomain size (maximum linear index + 1) for a layout.

    Accepts ``(shape, stride)`` or a host ``Layout`` (``te.cosize(L)``).
    """
    if stride is None:
        if _is_layout_queryable(shape):
            shape, stride = _layout_shape_stride(shape)
        else:
            raise TypeError("cosize requires (shape, stride) or a host Layout")
    if isinstance(shape, DynamicInt) or isinstance(stride, DynamicInt):
        return DynamicInt()
    flat_shape = _flatten_nested(shape) if isinstance(shape, (tuple, list)) else (int(shape), )
    flat_stride = _flatten_nested(stride) if isinstance(stride, (tuple, list)) else (int(stride), )
    if len(flat_shape) != len(flat_stride):
        raise ValueError(f"cosize: shape {shape!r} and stride {stride!r} have different leaf counts")
    if any(isinstance(s, DynamicInt) or isinstance(d, DynamicInt) for s, d in zip(flat_shape, flat_stride)):
        return DynamicInt()
    return sum((s - 1) * abs(d) for s, d in zip(flat_shape, flat_stride)) + 1


def coshape(shape, stride=None) -> int:
    """Return the codomain extent: ``sum((shape[i] - 1) * |stride[i]|)``.

    This is :func:`cosize` without its trailing element, which is how the
    devkit computes it (``m1_shape * abs_stride`` per mode, summed). A layout
    holding one element in one mode therefore has a coshape of zero while its
    codomain still spans that one element.

    Accepts ``(shape, stride)`` or a host ``Layout`` (``te.coshape(L)``).
    """
    if stride is None:
        if _is_layout_queryable(shape):
            shape, stride = _layout_shape_stride(shape)
        else:
            raise TypeError("coshape requires (shape, stride) or a host Layout")
    if isinstance(shape, DynamicInt) or isinstance(stride, DynamicInt):
        return DynamicInt()
    flat_shape = _flatten_nested(shape) if isinstance(shape, (tuple, list)) else (int(shape), )
    flat_stride = _flatten_nested(stride) if isinstance(stride, (tuple, list)) else (int(stride), )
    if len(flat_shape) != len(flat_stride):
        raise ValueError(f"coshape: shape {shape!r} and stride {stride!r} have different leaf counts")
    if any(isinstance(s, DynamicInt) or isinstance(d, DynamicInt) for s, d in zip(flat_shape, flat_stride)):
        return DynamicInt()
    return sum((s - 1) * abs(d) for s, d in zip(flat_shape, flat_stride))


def capacity(shape, stride=None) -> int:
    """Return the storage footprint: max(shape[i] * stride[i]) over leaf modes.

    Accepts ``(shape, stride)`` or a host ``Layout`` (``te.capacity(L)``).
    """
    if stride is None:
        if _is_layout_queryable(shape):
            shape, stride = _layout_shape_stride(shape)
        else:
            raise TypeError("capacity requires (shape, stride) or a host Layout")
    if isinstance(shape, DynamicInt) or isinstance(stride, DynamicInt):
        return DynamicInt()
    if isinstance(shape, (tuple, list)):
        if not (isinstance(stride, (tuple, list)) and len(shape) == len(stride)):
            raise ValueError(f"capacity: shape {shape!r} is not congruent with stride {stride!r}")
        parts = [capacity(s, d) for s, d in zip(shape, stride)]
        if any(isinstance(part, DynamicInt) for part in parts):
            return DynamicInt()
        return max(parts)
    if isinstance(stride, (tuple, list)):
        raise ValueError(f"capacity: scalar shape {shape!r} vs tuple stride {stride!r}")
    return int(shape) * int(stride)


# -- Debugging helpers (pretty_str / printf / print_tensor) --------------------

# Host contents and the default host dump_size stay small (CuTe print_tensor
# prints the whole view; a device print is a small debug probe, not a bulk dump).
_PRINT_TENSOR_MAX = 256

# A ``{}`` generic slot or a C-style conversion (``%d``, ``%.2f``, ...). ``%%`` is
# excluded so a literal percent sign never consumes an argument.
_FMT_TOKEN_RE = re.compile(r"\{\}|%(?!%)[-+ 0#]*\d*(?:\.\d+)?[diuxXfFeEgGcs]")
_FLOAT_CONVERSIONS = "fFeEgG"


def _te_value_types():
    """Import the structured wrapper types, or return None when they are absent.

    Lazy so importing/using the host path never pulls in the JIT emit stack.
    """
    try:
        from . import _te_values as tv
    except ImportError:
        return None
    return tv


def _is_dynamic_scalar(x) -> bool:
    """True for traced JIT scalars (``TraceInt`` / ``TraceBool``); always False on the host."""
    tv = _te_value_types()
    return tv is not None and isinstance(x, (tv.TraceInt, tv.TraceBool))


def pretty_str(arg) -> str:
    """Return a concise, readable string for a te value (CuTe-style).

    Layouts render as ``(shape):(stride)``; tensors and pointers carry their engine
    and dtype; hierarchical tuples recurse. On the JIT path, metadata is read back
    from the traced value's type, so the result is still a plain host string; dynamic
    leaves (``TraceInt`` / ``TraceBool``) render as ``?``.
    """
    if arg is None:
        return "None"
    if isinstance(arg, DynamicInt):
        return repr(arg)
    if isinstance(arg, bool):
        return "true" if arg else "false"
    if isinstance(arg, (int, float)):
        return str(arg)
    if isinstance(arg, str):
        return arg
    from .dtype import DType
    if isinstance(arg, DType):
        return arg.name
    if is_int_tuple_like(arg):  # TeTuple on the JIT path (kind + entries)
        return "(" + ",".join(pretty_str(e) for e in arg.entries) + ")"
    if isinstance(arg, (tuple, list)):
        return "(" + ",".join(pretty_str(e) for e in arg) + ")"
    from .layout import Layout
    if isinstance(arg, Layout):
        # Rendered from shape/stride rather than via repr, because repr's own
        # leaf formatter does not know traced scalars and would print a
        # TraceInt object where the dynamic branch below yields "?". Static
        # layouts render identically either way; the TeLayout branch further
        # down has always done it this way.
        return f"{pretty_str(arg.shape)}:{pretty_str(arg.stride)}"
    from .memory import Pointer, ViewEngine
    if isinstance(arg, Pointer):
        return f"ptr<{arg.engine_name}, {arg.dtype}>"
    if isinstance(arg, ViewEngine):
        return pretty_str(arg.ptr)
    from .tensor import LocalTensor
    if isinstance(arg, LocalTensor):  # host descriptor (GlobalTensor subclasses it)
        return f"{arg.engine_name} tensor<{arg.dtype}> {pretty_str(arg.layout)}"
    tv = _te_value_types()
    if tv is not None:
        if isinstance(arg, tv.TeTensor):
            return f"{arg.engine_name} tensor<{arg.dtype}> {pretty_str(arg.shape)}:{pretty_str(arg.stride)}"
        if isinstance(arg, (tv.TeLayout, tv._EmbeddedLayout)):
            return f"{pretty_str(arg.shape)}:{pretty_str(arg.stride)}"
        if isinstance(arg, tv.TePointer):
            return f"ptr<{arg.engine_name}, {arg.dtype}>"
        if isinstance(arg, (tv.TraceInt, tv.TraceBool)):
            return "?"
    return str(arg)


def _format_spec(spec: str, arg, operands: list) -> str:
    """Render one C-style slot. Dynamic scalars stay as printf operands; static values inline."""
    if _is_dynamic_scalar(arg):
        if spec[-1] in _FLOAT_CONVERSIONS:
            raise TypeError(f"printf: traced te scalars are integers (i32/i1); cannot format {arg!r} with {spec!r}")
        operands.append(arg)
        return spec
    if spec.endswith("s"):
        return pretty_str(arg)
    try:
        return spec % arg
    except (TypeError, ValueError) as exc:
        raise TypeError(f"printf: cannot format {arg!r} with {spec!r}") from exc


def _format_slots(fmt: str, args, end: str) -> Tuple[str, list]:
    """Walk ``{}`` / ``%`` slots left to right, each consuming one argument."""
    args = list(args)
    out: list = []
    operands: list = []
    pos = 0
    for match in _FMT_TOKEN_RE.finditer(fmt):
        out.append(fmt[pos:match.start()])
        pos = match.end()
        if not args:
            raise ValueError(f"printf: not enough arguments for format {fmt!r}")
        arg = args.pop(0)
        token = match.group(0)
        if token == "{}":
            if _is_dynamic_scalar(arg):
                operands.append(arg)
                out.append("%d")
            else:
                out.append(pretty_str(arg))
        else:
            out.append(_format_spec(token, arg, operands))
    out.append(fmt[pos:])
    if args:
        raise ValueError(f"printf: too many arguments for format {fmt!r}")
    return "".join(out).replace("%%", "%") + end, operands


def _format_args(args, end: str) -> Tuple[str, list]:
    """Split printf arguments into a device format string and dynamic operands."""
    first = args[0]
    if isinstance(first, str):
        if _FMT_TOKEN_RE.search(first):
            return _format_slots(first, args[1:], end)
        # A plain leading string is a literal label; "%%" still escapes a percent sign.
        args = (first.replace("%%", "%"), *args[1:])
    parts: list = []
    operands: list = []
    for arg in args:
        if _is_dynamic_scalar(arg):
            parts.append("%d")
            operands.append(arg)
        else:
            parts.append(pretty_str(arg))
    return " ".join(parts) + end, operands


def printf(*args, end: str = "\n") -> None:
    """Print values on the host, or emit a device ``printf`` inside an ``@asc.jit`` kernel.

    Accepts either a format string followed by values, or values printed directly:

    - ``te.printf("block {}, layout {}", idx, layout)`` — ``{}`` takes any value;
      static values are inlined as text, dynamic scalars become ``%d`` operands.
    - ``te.printf("tile %d of %d", i, n)`` — C-style conversions.
    - ``te.printf("checkpoint", tensor)`` — space-separated values.

    Inside ``@asc.jit`` this emits the native Tensor API ``asc::te::print``
    (``tensor_api/utils/print.h``); on the host it prints with ``print``.
    Dynamic operands are integer scalars (i32/i1); use integer conversions for
    them.
    """
    if not args:
        raise ValueError("printf requires at least one argument")
    if not isinstance(end, str):
        raise TypeError(f"printf: end must be a string, got {type(end).__name__}")
    fmt, operands = _format_args(args, end)
    if has_backend():
        emit("printf", fmt, operands)
        return
    print(fmt, end="")


def print_values(*values, sep: str = " ", end: str = "\n") -> None:
    """Render te values through :func:`pretty_str` and write them to stdout.

    The host-side counterpart of the device print path. It runs where it is
    called, so inside a ``@asc.jit`` kernel it prints at trace time and emits
    nothing at all: this is the compile-time print of ``next_work.md`` item 6,
    not a device print. Device output stays on :func:`printf` and
    :func:`print_tensor`.

    Renders what :func:`pretty_str` renders - a layout as ``(shape):(stride)``,
    a tensor with its engine and dtype, a tuple recursively - and a dynamic
    leaf as ``?`` rather than as the wrapper object's ``repr``.

    Named ``print_values`` here because this module already calls the builtin
    ``print``; the package exports it as ``te.print``.
    """
    print(sep.join(pretty_str(value) for value in values), end=end)


def _host_buffer(tensor):
    """Return the launch/host array on a ``from_dlpack`` tensor, if any."""
    return getattr(tensor, "_host_buffer", None)


def _format_host_contents(tensor, dump_size, verbose: bool) -> str | None:
    """Render a small host buffer in a torch-style (CuTe print_tensor) form."""
    buf = _host_buffer(tensor)
    if buf is None:
        return None
    try:
        import numpy as np
        arr = np.asarray(buf)
    except Exception:  # noqa: BLE001 — any buffer that is not array-like
        return str(buf)
    cap = _PRINT_TENSOR_MAX if dump_size is None else int(dump_size)
    if cap < 1:
        raise ValueError(f"print_tensor: dump_size must be a positive int, got {dump_size!r}")
    if verbose:
        lines = []
        for i, idx in enumerate(np.ndindex(*arr.shape)):
            if i >= cap:
                lines.append(f"... ({arr.size - cap} more)")
                break
            lines.append(f"{idx}: {arr[idx]}")
        return "\n".join(lines)
    if arr.size > cap:
        flat = arr.reshape(-1)[:cap]
        return np.array2string(flat, precision=4, separator=", ") + f" ... ({arr.size - cap} more)"
    return np.array2string(arr, precision=4, separator=", ")


def _resolve_dump_size(tensor, dump_size):
    """Static dump length, a traced i32 operand, or the small-contents cap.

    The default prefers a compile-time ``shape`` product so rendering the host
    contents does not need a device ``te.size``.
    """
    if dump_size is not None:
        if _is_dynamic_scalar(dump_size):
            return dump_size
        if not isinstance(dump_size, int) or isinstance(dump_size, bool) or dump_size < 1:
            raise ValueError(f"print_tensor: dump_size must be a positive int, got {dump_size!r}")
        return dump_size
    shape = getattr(tensor, "shape", None)
    if shape is not None:
        try:
            n = size(shape)
        except (TypeError, ValueError, UnsupportedFeatureError):
            n = None
        if isinstance(n, int) and not isinstance(n, bool):
            return n if n < _PRINT_TENSOR_MAX else _PRINT_TENSOR_MAX
        if _is_dynamic_scalar(n):
            return n
    return _PRINT_TENSOR_MAX


def print_tensor(tensor, *, desc: int = 0, dump_size=None, verbose: bool = False, print_type: bool = True) -> None:
    """Print a tensor the way CuTe does with ``cute.print_tensor``.

    A host call prints metadata (``pretty_str``) and, when a ``from_dlpack``
    buffer is attached, a small contents view. Inside ``@asc.jit`` the call
    emits the native Tensor API ``asc::te::print_tensor``
    (``tensor_api/utils/print.h``), which prints the tensor view without a
    separate dump channel. Ordinary ``print`` stays unsupported inside jit
    except where the compile-time print slice later allows it.

    ``dump_size`` and ``verbose`` configure the host rendering: ``dump_size``
    caps the number of printed elements (default: the logical size, at most
    256), and ``verbose`` prints coordinate/value pairs. Neither reaches the
    device, whose overload prints only the tensor view.

    ``desc`` is accepted for API compatibility and has no effect on either
    path: the host renderer does not label its output with it, and the native
    device call takes no such argument.

    ``print_type`` is ``asc::te::print_tensor``'s flag for whether the tensor's
    pointer and layout are printed ahead of its elements. It is forwarded to the
    device call and also governs the host metadata line.
    """
    if not is_tensor(tensor):
        raise TypeError(f"print_tensor expects a te tensor, got {type(tensor).__name__}")
    if not isinstance(desc, int) or isinstance(desc, bool) or desc < 0:
        raise TypeError(f"print_tensor: desc must be a non-negative int, got {desc!r}")
    if not isinstance(verbose, bool):
        raise TypeError(f"print_tensor: verbose must be a bool, got {type(verbose).__name__}")
    if not isinstance(print_type, bool):
        raise TypeError(f"print_tensor: print_type must be a bool, got {type(print_type).__name__}")
    dump_n = _resolve_dump_size(tensor, dump_size)
    if has_backend():
        emit("print_tensor", tensor, desc=desc, dump_size=dump_n, verbose=verbose, print_type=print_type)
        return
    if print_type:
        print(pretty_str(tensor))
    contents = _format_host_contents(tensor, dump_n if isinstance(dump_n, int) else None, verbose)
    if contents is not None:
        print(contents)


def print_layout(layout) -> None:
    """Print a rank-2 layout as a logical-coordinate-to-physical-index table.

    Device counterpart: the native Tensor API ``asc::te::print_layout``, added
    in CANN 9.3.0 (``tensor_api/utils/print.h``). Inside ``@asc.jit`` the call
    reaches that header; on the host the same table is rendered from the
    layout's shape and stride, so a host call shows what the device call would.
    """
    from .layout import is_layout

    if not is_layout(layout):
        raise TypeError(f"print_layout expects a te layout, got {type(layout).__name__}")
    if has_backend():
        emit("print_layout", layout)
        return
    print(_format_layout_table(layout))


def _mode_extent_and_stride(shape_mode, stride_mode):
    """One top-level mode's flattened extent and the stride its index scales."""
    shape_leaves = flatten(shape_mode)
    stride_leaves = flatten(stride_mode)
    extent = 1
    for size in shape_leaves:
        extent = extent * size if isinstance(size, int) else size
    return extent, stride_leaves[-1]


def _format_layout_table(layout: Layout) -> str:
    """Render ``layout`` the way ``asc::te::print_layout`` tabulates it.

    te layouts nest their modes - an ND layout is ``((1, m), (1, n))`` - so
    rank 2 means two top-level modes, not two flattened leaves, and each mode's
    table extent is the product of its own leaves.
    """
    shape, stride = layout.shape, layout.stride
    if len(shape) != 2 or len(stride) != 2:
        raise ValueError(f"print_layout requires a rank-2 layout, got shape {shape!r}")
    (rows, row_stride), (cols, col_stride) = (_mode_extent_and_stride(shape[mode], stride[mode]) for mode in (0, 1))
    if not all(isinstance(v, int) for v in (rows, cols, row_stride, col_stride)):
        raise ValueError(f"print_layout requires static shape and stride, got {shape!r} : {stride!r}")
    width = max(len(str(rows * row_stride + cols * col_stride - 1)), 1)
    return "\n".join(" ".join(f"{(i * row_stride + j * col_stride):{width}d}"
                              for j in range(cols))
                     for i in range(rows))


__all__ = [
    "Constexpr",
    "DynamicInt",
    "assume",
    "capacity",
    "const_expr",
    "cosize",
    "crd2idx",
    "depth",
    "dyn",
    "flatten",
    "get",
    "idx2crd",
    "is_congruent",
    "is_dynamic_int",
    "is_extent",
    "is_static",
    "is_weakly_congruent",
    "make_coord",
    "make_shape",
    "make_stride",
    "make_tile",
    "pretty_str",
    "print_layout",
    "print_values",
    "printf",
    "print_tensor",
    "rank",
    "select",
    "size",
]
