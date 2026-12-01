# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Layout descriptor — pure Python data container, no host-side computation.

Aligns with the snake-case ``asc::te`` layout API (``make_layout`` /
``make_frame_layout<..._layout_ptn, layout_trait<...>>`` etc.)
and the PyAsc Tensor API full design document.

Layout is a descriptor. Tuple queries (``te.size``, ``te.crd2idx``, ``te.cosize``,
``te.capacity``) work on host ``Layout`` values; inside ``@asc.jit`` the matching
``te.*`` ops emit when a tracing backend is active.
"""

from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING, Optional, Union

from .dtype import _DTYPE_TO_CPP, DType, as_dtype, dtype_to_cpp
from .core import DynamicInt, _flatten_nested, _mul_extent, assume, is_extent
from .core import capacity as _tuple_capacity
from .core import cosize as _tuple_cosize
from .core import size as _tuple_size

if TYPE_CHECKING:
    from asc.language.core.dtype import DataType

# -- Layout Pattern ------------------------------------------------------------


class LayoutPattern(Enum):
    """Layout pattern tags matching asc-devkit FrameLayout template parameters."""

    ND = "ND"
    DN = "DN"
    ND_EXT = "ND_EXT"
    DN_EXT = "DN_EXT"
    NZ = "NZ"
    ZN = "ZN"
    ZZ = "ZZ"
    NN = "NN"
    L0C = "L0C"
    ScaleADN = "ScaleADN"
    ScaleAND = "ScaleAND"
    ScaleBDN = "ScaleBDN"
    ScaleBND = "ScaleBND"

    def __str__(self):
        return self.value


# -- LayoutTrait ---------------------------------------------------------------

#: Fractal blocking constant (16) used by NZ / ZN / ZZ / L0C frame layouts.
FRACTAL_FIXED = 16

# C0_ELEMENT<T> — the inner ("C0") fractal dimension, in ELEMENTS, of a default
# NZ/ZN/ZZ DATA layout. Values live on ``DType.c0_element`` (see dtype.py) and
# are re-checked against asc-devkit via BiSheng in test_c0_table_authoritative.
# L0C / NN / Scale override C0 via _PATTERN_DEFAULT_C0.
_C0_TABLE = {alias: as_dtype(alias).c0_element for alias in _DTYPE_TO_CPP}

assert set(_C0_TABLE) == set(_DTYPE_TO_CPP), ("_C0_TABLE and dtype._DTYPE_TO_CPP dtype-alias sets drifted: "
                                              f"{set(_C0_TABLE) ^ set(_DTYPE_TO_CPP)}")


class LayoutTrait:
    """Data-type dependent trait for fractal layout encoding.

    Controls C0_ELEMENT and dtype used in FormatLayout construction.
    AscendC equivalent: LayoutTraitDefault<T>
    """

    def __init__(self, dtype: str | DataType | DType | None, c0: Optional[int] = None):
        if dtype is None:
            self.dtype = None
            self._c0 = 16 if c0 is None else c0
            return
        resolved = as_dtype(dtype)
        if resolved.cpp is None or resolved.c0_element is None:
            # Registry invariant (TENSOR types are fully specified); not an assert (python -O safe).
            raise RuntimeError(f"TENSOR-capable dtype {resolved.name!r} is not fully specified in the registry")
        self.dtype = resolved.cpp
        self._c0 = resolved.c0_element if c0 is None else c0

    @property
    def c0_element(self) -> int:
        return self._c0

    def __repr__(self):
        return f"LayoutTrait(dtype={self.dtype}, C0={self._c0})"

    def __eq__(self, other):
        if not isinstance(other, LayoutTrait):
            return False
        return self.dtype == other.dtype and self._c0 == other._c0


# FormatTraitSet — each layout pattern's default C0_ELEMENT when no data type is
# supplied, mirroring asc-devkit impl/tensor_api/tensor/layout_frame.h. Data layouts
# (NZ/ZN/ZZ) default to layout_trait<uint16_t, Std::Int<16>>; the ND/DN extent
# patterns to 1; the L0C accumulator to 16 (layout_trait<float, Std::Int<16>>); and the
# NN / Scale (MX micro-scaling) patterns to 2 (layout_trait<fp8_e8m0_t, Std::Int<2>>).
# Unlike a DATA layout, these are fixed by the pattern and do NOT follow the dtype's
# C0_ELEMENT.
_PATTERN_DEFAULT_C0 = {
    LayoutPattern.NZ: 16,
    LayoutPattern.ZZ: 16,
    LayoutPattern.ZN: 16,
    LayoutPattern.ND: 1,
    LayoutPattern.DN: 1,
    LayoutPattern.ND_EXT: 1,
    LayoutPattern.DN_EXT: 1,
    LayoutPattern.L0C: 16,
    LayoutPattern.NN: 2,
    LayoutPattern.ScaleADN: 2,
    LayoutPattern.ScaleAND: 2,
    LayoutPattern.ScaleBDN: 2,
    LayoutPattern.ScaleBND: 2,
}

# Pattern-default fallback traits, used by a builder given no explicit data type.
_DEFAULT_NZ_TRAIT = LayoutTrait("uint16_t")  # layout_trait<uint16_t, Std::Int<16>> -> C0 = 16
_SCALE_FP8_TRAIT = LayoutTrait("fp8", c0=2)  # layout_trait<fp8_e8m0_t, Std::Int<2>> -> C0 = 2

# -- Layout --------------------------------------------------------------------


class Layout:
    """A descriptor mapping logical coordinates to memory indices.

    Layout records shape, stride, pattern, and trait. Applying the layout as a
    function (``L(i, j)`` or ``L((i, j))``) is CuTe ``crd2idx(coord, layout)``.

    Attributes:
        shape: Hierarchical tuple (e.g. ((16, 2), (16, 2)) for Nz).
        stride: Hierarchical tuple.
        pattern: LayoutPattern tag for format dispatch in the emitter.
        trait: Optional LayoutTrait for dtype-dependent C0 encoding.
    """

    _te_kind = "layout"

    def __init__(self, shape: tuple, stride: tuple, pattern: Union[LayoutPattern, str,
                                                                   None] = None, trait: Optional[LayoutTrait] = None,
                 frame_args: Optional[tuple] = None, stride_order: Optional[tuple] = None):
        self._shape = tuple(shape)
        self._stride = tuple(stride)
        self._rank = len(self._shape)
        self._pattern = _normalize_pattern(pattern)
        self._trait = trait
        self._frame_args = tuple(frame_args) if frame_args is not None else None
        self._stride_order = tuple(stride_order) if stride_order is not None else None

    # -- read-only properties --------------------------------------------------

    @property
    def shape(self) -> tuple:
        """Hierarchical shape tuple, for example ``((16, 8), (16, 4))`` for NZ."""
        return self._shape

    @property
    def stride(self) -> tuple:
        """Hierarchical stride tuple matching :attr:`shape`."""
        return self._stride

    @property
    def rank(self) -> int:
        """Number of top-level modes (``len(shape)``)."""
        return self._rank

    @property
    def depth(self) -> int:
        """Nesting depth of :attr:`shape`, matching upstream ``layout::depth``.

        ``nesting_depth_v<ShapeTuple>`` upstream; ND's ``((1, m), (1, n))`` is 2.
        """
        from .core import depth as _depth

        return _depth(self._shape)

    @property
    def pattern(self) -> Optional[LayoutPattern]:
        """Optional :class:`LayoutPattern` tag used by frame-layout emission."""
        return self._pattern

    @property
    def trait(self) -> Optional[LayoutTrait]:
        """Optional :class:`LayoutTrait` (dtype + C0) for fractal encoding."""
        return self._trait

    @property
    def frame_args(self) -> Optional[tuple]:
        """Original make_frame_layout arguments for frame-layout code generation."""
        return self._frame_args

    @property
    def size(self) -> int:
        """Logical element count (product of leaf shape values)."""
        return _tuple_size(self._shape)

    @property
    def cosize(self) -> int:
        """Codomain size (max linear index + 1): ``te.cosize(shape, stride)``."""
        return _tuple_cosize(self._shape, self._stride)

    @property
    def coshape(self) -> int:
        """Codomain extent: ``te.coshape(shape, stride)`` (``cosize`` minus one)."""
        from .core import coshape as _core_coshape
        return _core_coshape(self._shape, self._stride)

    @property
    def capacity(self) -> int:
        """Storage footprint: ``te.capacity(shape, stride)`` (max leaf ``shape*stride``)."""
        return _tuple_capacity(self._shape, self._stride)

    def __call__(self, *coord):
        """CuTe ``layout(coord)``: ``crd2idx(coord, self)``. ``L(i, j)`` equals ``L((i, j))``."""
        from .core import _layout_call_coord, crd2idx
        return crd2idx(_layout_call_coord(*coord), self)

    # -- serialization ---------------------------------------------------------

    def flat_shape(self) -> list:
        """Flattened shape for MLIR attribute encoding."""
        return list(_flatten_nested(self._shape))

    def flat_stride(self) -> list:
        """Flattened stride for MLIR attribute encoding."""
        return list(_flatten_nested(self._stride))

    def __repr__(self) -> str:

        def fmt(x):
            if isinstance(x, (tuple, list)):
                return "(" + ",".join(fmt(e) for e in x) + ")"
            if isinstance(x, DynamicInt):
                return repr(x)
            return "?" if x is None else str(x)

        return f"{fmt(self.shape)}:{fmt(self.stride)}"

    def __eq__(self, other):
        if not isinstance(other, Layout):
            return False
        return (self._shape == other._shape and self._stride == other._stride and self._pattern == other._pattern
                and self._trait == other._trait and self._frame_args == other._frame_args
                and self._stride_order == other._stride_order)

    def mark_layout_dynamic(self, leading_dim: Optional[int] = None) -> "Layout":
        """Return a copy whose shape modes are dynamic (CuTe ``mark_layout_dynamic``)."""
        return mark_layout_dynamic(self, leading_dim=leading_dim)

    def mark_compact_shape_dynamic(self, mode: int, stride_order: Optional[tuple] = None,
                                   divisibility: int = 1) -> "Layout":
        """Return a copy with one compact mode marked dynamic (CuTe ``mark_compact_shape_dynamic``)."""
        return mark_compact_shape_dynamic(self, mode, stride_order=stride_order, divisibility=divisibility)


# -- C++ expression emission ---------------------------------------------------

_CPP_LAYOUT_PATTERN_NAMES = {
    LayoutPattern.ND: "nd_layout_ptn",
    LayoutPattern.DN: "dn_layout_ptn",
    LayoutPattern.ND_EXT: "nd_ext_layout_ptn",
    LayoutPattern.DN_EXT: "dn_ext_layout_ptn",
    LayoutPattern.NZ: "nz_layout_ptn",
    LayoutPattern.ZN: "zn_layout_ptn",
    LayoutPattern.ZZ: "zz_layout_ptn",
    LayoutPattern.NN: "nn_layout_ptn",
    LayoutPattern.L0C: "nz_layout_ptn",
    LayoutPattern.ScaleADN: "scalea_dn_layout_ptn",
    LayoutPattern.ScaleAND: "scalea_nd_layout_ptn",
    LayoutPattern.ScaleBDN: "scaleb_dn_layout_ptn",
    LayoutPattern.ScaleBND: "scaleb_nd_layout_ptn",
}


def layout_pattern_cpp_name(pattern: Union[LayoutPattern, str]) -> str:
    """Return the AscendC C++ layout pattern symbol for a layout pattern."""
    normalized = _normalize_pattern(pattern)
    if normalized is None:
        raise ValueError("pattern must be specified")
    return _CPP_LAYOUT_PATTERN_NAMES[normalized]


def emit_layout_cpp_expr(layout: Layout, frame_args: Optional[tuple] = None) -> str:
    """Emit the asc::te C++ expression for a Layout descriptor."""
    args = frame_args if frame_args is not None else layout.frame_args
    return emit_layout_cpp_expr_from_attrs(
        layout.shape,
        layout.stride,
        pattern=layout.pattern,
        frame_args=args,
        trait=layout.trait,
    )


def emit_layout_cpp_expr_from_attrs(shape, stride, *, pattern: Union[LayoutPattern, str, None] = None, frame_args=None,
                                    trait: Optional[LayoutTrait] = None) -> str:
    """Emit a C++ layout expression from serialized layout attributes."""
    normalized = _normalize_pattern(pattern) if pattern else None
    if normalized is not None and frame_args is not None and len(frame_args) > 0:
        args = ", ".join(_cpp_scalar_expr(arg) for arg in frame_args)
        return f"make_frame_layout<{frame_layout_template_args(normalized, trait)}>({args})"
    return (f"make_layout({_nested_cpp_expr('make_shape', shape)}, "
            f"{_nested_cpp_expr('make_stride', stride)})")


def frame_layout_template_args(pattern: Union[LayoutPattern, str], trait: Optional[LayoutTrait]) -> str:
    """Inner ``<...>`` template args for a ``make_frame_layout`` call (pattern [+ trait]).

    Shared by the host string emitter so the pattern/trait template formatting
    lives in exactly one place.
    """
    args = layout_pattern_cpp_name(pattern)
    if trait is not None:
        args = f"{args}, {_layout_trait_cpp_expr(trait)}"
    return args


def _layout_trait_cpp_expr(trait: LayoutTrait) -> str:
    return f"layout_trait<{dtype_to_cpp(trait.dtype)}, Std::Int<{trait.c0_element}>>"


def _nested_cpp_expr(func_name: str, value) -> str:
    if isinstance(value, (list, tuple)):
        return f"{func_name}(" + ", ".join(_nested_cpp_expr(func_name, v) for v in value) + ")"
    return _cpp_scalar_expr(value)


def _cpp_scalar_expr(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


# -- Internal helpers ----------------------------------------------------------


def _normalize_pattern(pattern) -> Optional[LayoutPattern]:
    if pattern is None:
        return None
    if isinstance(pattern, LayoutPattern):
        return pattern
    if isinstance(pattern, str):
        for p in LayoutPattern:
            if p.value == pattern:
                return p
        raise ValueError(f"Unknown layout pattern: {pattern}")
    raise TypeError(f"Expected LayoutPattern or str, got {type(pattern)}")


# -- Layout constructors -------------------------------------------------------


def make_layout(shape, *, stride=None) -> Layout:
    """Construct a Layout from shape and optional stride.

    If stride is not provided, auto-computes a row-major stride.
    AscendC equivalent: MakeLayout(shape, stride) or MakeLayout(shape)
    """
    from .typing import is_int_tuple_like

    if is_int_tuple_like(shape):
        shape = tuple(shape.entries)
    if stride is not None and is_int_tuple_like(stride):
        stride = tuple(stride.entries)
    if stride is None:
        stride = _auto_stride(shape)
    return Layout(shape, stride)


def make_ordered_layout(shape, order) -> Layout:
    """Compact layout whose ``order`` is outermost-to-innermost (FlyDSL / CuTe).

    ``order`` is a permutation of ``range(rank)``: the last entry is the
    fastest (stride-1) mode, matching :func:`mark_compact_shape_dynamic`'s
    ``stride_order``. Flat shapes only.

    Examples::

        make_ordered_layout((8, 16), (0, 1))  # row-major (8, 16):(16, 1)
        make_ordered_layout((8, 16), (1, 0))  # col-major (8, 16):(1, 8)
    """
    from .typing import is_int_tuple_like

    if is_int_tuple_like(shape):
        shape = tuple(shape.entries)
    else:
        shape = tuple(shape)
    if any(isinstance(entry, (list, tuple)) for entry in shape):
        raise TypeError("make_ordered_layout requires a flat shape; flatten() first")
    order = tuple(order)
    if sorted(order) != list(range(len(shape))):
        raise ValueError(f"order must be a permutation of range({len(shape)}), got {order}")
    stride = _recompute_compact_strides(shape, order)
    return Layout(shape, stride, stride_order=order)


def make_identity_layout(*shape) -> Layout:
    """Identity (coordinate) layout: first mode is fastest (FlyDSL prefix products).

    Accepts ``make_identity_layout((4, 8))`` or ``make_identity_layout(4, 8)``.
    Distinct from :func:`make_layout` without a stride, which is compact
    *right-major* (last mode fastest). This is compact *left-major*::

        make_identity_layout(4, 8)          # (4, 8):(1, 4)
        make_layout((4, 8))                 # (4, 8):(8, 1)
    """
    from .typing import is_int_tuple_like

    if len(shape) == 1 and is_int_tuple_like(shape[0]):
        shape = tuple(shape[0].entries)
    elif len(shape) == 1 and isinstance(shape[0], (list, tuple)):
        shape = tuple(shape[0])
    else:
        shape = tuple(shape)
    if not shape:
        raise TypeError("make_identity_layout requires a non-empty shape")
    order = tuple(range(len(shape) - 1, -1, -1))
    return make_ordered_layout(shape, order)


def recast_layout(layout: Layout, old_dtype, new_dtype) -> Layout:
    """Recast a flat layout from ``old_dtype`` to ``new_dtype`` (FlyDSL / CuTe).

    The contiguous (stride-1) mode's extent and every non-unit stride are
    scaled by ``old.width_bits / new.width_bits``. Hierarchical layouts must
    be :func:`~asc.experimental.te.core.flatten` ed first.
    """
    if not isinstance(layout, Layout):
        raise TypeError(f"recast_layout expects a host Layout, got {type(layout).__name__}")
    if any(isinstance(entry, (list, tuple))
           for entry in layout.shape) or any(isinstance(entry, (list, tuple)) for entry in layout.stride):
        raise TypeError("recast_layout requires a flat layout; flatten() first")
    old = as_dtype(old_dtype)
    new = as_dtype(new_dtype)
    old_w, new_w = old.width_bits, new.width_bits
    if not old_w or not new_w:
        raise ValueError(f"recast_layout needs width_bits, got {old.name}={old_w}, {new.name}={new_w}")
    trait = LayoutTrait(new) if layout.trait is None else LayoutTrait(new, c0=layout.trait.c0_element)
    if old_w == new_w:
        return Layout(layout.shape, layout.stride, trait=trait, stride_order=layout._stride_order)

    def _scale(value: int) -> int:
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError(f"recast_layout requires static integer extents/strides, got {value!r}")
        if value == 0:
            return 0
        if (value * old_w) % new_w != 0:
            raise ValueError(f"cannot recast {value} from {old.name} ({old_w}-bit) to {new.name} ({new_w}-bit)")
        return (value * old_w) // new_w

    new_shape = []
    new_stride = []
    for extent, step in zip(layout.shape, layout.stride):
        if step == 0:
            new_shape.append(extent)
            new_stride.append(0)
        elif isinstance(step, int) and abs(step) == 1:
            new_shape.append(_scale(extent))
            new_stride.append(1 if step > 0 else -1)
        else:
            new_shape.append(extent)
            new_stride.append(_scale(step))
    return Layout(tuple(new_shape), tuple(new_stride), trait=trait)


def make_pattern_layout(pattern: Union[LayoutPattern, str], trait: LayoutTrait, shape, stride) -> Layout:
    """Construct a Layout with explicit pattern and trait.

    AscendC equivalent: MakePatternLayout<Pattern, TraitType>(shape, stride)
    """
    return Layout(shape, stride, pattern=pattern, trait=trait)


def make_frame_layout(pattern: Union[LayoutPattern, str], *args, trait: Optional[LayoutTrait] = None) -> Layout:
    """Construct a format-specific Layout.

    AscendC equivalent: make_frame_layout<..._layout_ptn, layout_trait<...>>(args...)
    """
    p = _normalize_pattern(pattern)
    if p is None:
        raise ValueError("pattern must be specified for make_frame_layout")

    if len(args) == 2 and is_extent(args[0]) and is_extent(args[1]):
        # (M, N) form — dispatch to format-specific constructor
        m, n = args[0], args[1]
        return _build_frame_layout(p, m, n, trait)
    raise ValueError(f"Invalid arguments for make_frame_layout: {args}")


def _auto_stride(shape) -> tuple:
    """Compact (right-major) stride whose nesting matches ``shape``.

    A flat ``(8, 4, 16, 2)`` still yields ``(128, 32, 2, 1)``. A hierarchical
    ``((4, 2), 16)`` yields ``((32, 16), 1)`` so asc::te ``make_layout``
    sees congruent Shape/Stride (CuTe compact). Dynamic leaves use
    ``_mul_extent`` so a ``TraceInt`` / ``te.dyn`` extent stays dynamic.
    """

    def _compact(node, current):
        if isinstance(node, (list, tuple)):
            strides = []
            for child in reversed(node):
                stride, current = _compact(child, current)
                strides.append(stride)
            return tuple(reversed(strides)), current
        return current, _mul_extent(current, node)

    stride, _ = _compact(tuple(shape), 1)
    return stride


# -- Frame Layout builders (format-specific) -----------------------------------


def _build_frame_layout(pattern: LayoutPattern, m: int, n: int, trait: Optional[LayoutTrait] = None) -> Layout:
    """Dispatch to the correct format layout builder."""
    builder = _FRAME_LAYOUT_BUILDERS.get(pattern)
    if builder is None:
        raise ValueError(f"No builder for pattern {pattern}")
    return builder(m, n, trait)


# -- ND / DN / NDExt / DNExt ---------------------------------------------------


def _build_nd_layout(m: int, n: int, trait: Optional[LayoutTrait] = None) -> Layout:
    """ND layout: row-major, shape=((1,M),(1,N)), stride=((0,N),(0,1)).

    AscendC equivalent: make_frame_layout<nd_layout_ptn, layout_trait<T, Std::Int<C0>>>(m, n)
    """
    shape = ((1, m), (1, n))
    stride = ((0, n), (0, 1))
    return Layout(shape, stride, pattern=LayoutPattern.ND, trait=trait, frame_args=(m, n))


def _build_dn_layout(m: int, n: int, trait: Optional[LayoutTrait] = None) -> Layout:
    """DN layout: col-major, shape=((1,M),(1,N)), stride=((0,1),(0,M)).

    AscendC equivalent: make_frame_layout<dn_layout_ptn, layout_trait<T, Std::Int<C0>>>(m, n)
    """
    shape = ((1, m), (1, n))
    stride = ((0, 1), (0, m))
    return Layout(shape, stride, pattern=LayoutPattern.DN, trait=trait, frame_args=(m, n))


def _build_nd_ext_layout(m: int, n: int, trait: Optional[LayoutTrait] = None) -> Layout:
    """NDExt layout: extended row-major extent pattern."""
    shape = ((1, m), (1, n))
    stride = ((0, n), (0, 1))
    return Layout(shape, stride, pattern=LayoutPattern.ND_EXT, trait=trait, frame_args=(m, n))


def _build_dn_ext_layout(m: int, n: int, trait: Optional[LayoutTrait] = None) -> Layout:
    """DNExt layout: extended col-major extent pattern."""
    shape = ((1, m), (1, n))
    stride = ((0, 1), (0, m))
    return Layout(shape, stride, pattern=LayoutPattern.DN_EXT, trait=trait, frame_args=(m, n))


# -- Fractal Layouts (NZ / ZN / ZZ / NN / L0C) ---------------------------------


def _ceil_div(a, b):
    if isinstance(a, DynamicInt) or isinstance(b, DynamicInt):
        return DynamicInt()
    if not isinstance(a, int) or not isinstance(b, int):
        return (a + (b - 1)) // b
    return (a + b - 1) // b


def _ceil_align(a, b):
    return _ceil_div(a, b) * b


def _div_extent(a, b):
    if isinstance(a, DynamicInt) or isinstance(b, DynamicInt):
        return DynamicInt()
    return a // b


def _build_nz_layout(m: int, n: int, trait: Optional[LayoutTrait] = None) -> Layout:
    """Nz fractal layout for L0A tensors.

    From asc-devkit docs (Layout和层次化表述法.md):
      Shape  = ((Int<16>, ceil_div(row, 16)), (C0_ELEMENT, ceil_div(col, C0_ELEMENT)))
      Stride = ((C0_ELEMENT, C0_ELEMENT * Int<16>),
                (Int<1>, C0_ELEMENT * ceil_align(row, Int<16>)))

    AscendC equivalent: make_frame_layout<nz_layout_ptn, layout_trait<T, Std::Int<16>>>(m, n)
    """
    resolved_trait = trait if trait is not None else _DEFAULT_NZ_TRAIT
    c0 = resolved_trait.c0_element
    shape = (
        (FRACTAL_FIXED, _ceil_div(m, FRACTAL_FIXED)),
        (c0, _ceil_div(n, c0)),
    )
    stride = (
        (c0, c0 * FRACTAL_FIXED),
        (1, c0 * _ceil_align(m, FRACTAL_FIXED)),
    )
    return Layout(shape, stride, pattern=LayoutPattern.NZ, trait=resolved_trait, frame_args=(m, n))


def _build_zn_layout(m: int, n: int, trait: Optional[LayoutTrait] = None) -> Layout:
    """Zn fractal layout for L0B tensors.

    From asc-devkit docs:
      Shape  = ((C0_ELEMENT, ceil_div(row, C0_ELEMENT)), (Int<16>, ceil_div(col, 16)))
      Stride = ((Int<1>, C0_ELEMENT * ceil_align(col, Int<16>)),
                (C0_ELEMENT, C0_ELEMENT * Int<16>))

    AscendC equivalent: make_frame_layout<zn_layout_ptn, layout_trait<T, Std::Int<16>>>(m, n)
    """
    resolved_trait = trait if trait is not None else _DEFAULT_NZ_TRAIT
    c0 = resolved_trait.c0_element
    shape = (
        (c0, _ceil_div(m, c0)),
        (FRACTAL_FIXED, _ceil_div(n, FRACTAL_FIXED)),
    )
    stride = (
        (1, c0 * _ceil_align(n, FRACTAL_FIXED)),
        (c0, c0 * FRACTAL_FIXED),
    )
    return Layout(shape, stride, pattern=LayoutPattern.ZN, trait=resolved_trait, frame_args=(m, n))


def _build_zz_layout(m: int, n: int, trait: Optional[LayoutTrait] = None) -> Layout:
    """Zz fractal layout (L0B variant / ScaleA).

    From asc-devkit docs:
      Shape  = ((Int<16>, ceil_div(row, 16)), (C0_ELEMENT, ceil_div(col, C0_ELEMENT)))
      Stride = ((C0_ELEMENT, Int<16> * ceil_align(col, C0_ELEMENT)),
                (Int<1>, C0_ELEMENT * Int<16>))

    Note: For fp8 (C0=2), the formula differs; see asc-devkit table.
    """
    resolved_trait = trait if trait is not None else _DEFAULT_NZ_TRAIT
    c0 = resolved_trait.c0_element
    shape = (
        (FRACTAL_FIXED, _ceil_div(m, FRACTAL_FIXED)),
        (c0, _ceil_div(n, c0)),
    )
    stride = (
        (c0, FRACTAL_FIXED * _ceil_align(n, c0)),
        (1, c0 * FRACTAL_FIXED),
    )
    return Layout(shape, stride, pattern=LayoutPattern.ZZ, trait=resolved_trait, frame_args=(m, n))


def _build_nn_layout(m: int, n: int, trait: Optional[LayoutTrait] = None) -> Layout:
    """Nn fractal layout for L0C accumulators (fp8 only, C0=2).

    From asc-devkit docs (fp8_e8m0_t):
      Shape  = ((Int<2>, row/2), (Int<16>, ceil_div(col, 16)))
      Stride = ((Int<1>, Int<32>), (Int<2>, row * Int<16>))

    AscendC equivalent: make_frame_layout<nn_layout_ptn, layout_trait<fp8_e8m0_t, Std::Int<2>>>(m, n)
    """
    # The NN (L0C fp8 / MX) layout pins C0 to 2, mirroring asc-devkit's FormatTraitSet
    # entry layout_trait<fp8_e8m0_t, Std::Int<2>> (layout_frame.h), independent of the dtype.
    dtype = trait.dtype if trait is not None else "fp8"
    c0 = _PATTERN_DEFAULT_C0[LayoutPattern.NN]
    # asc-devkit MakeNnFrameLayout (layout_pattern.h:172) builds the row mode as ``row / c0`` —
    # a TRUNCATING divide — and the column-block stride as raw ``row * FRACTAL_FIXED``. That pair
    # is self-consistent only when ``m`` is a multiple of c0; an odd m would drop a row in the
    # truncated shape while the raw-m stride assumes it, so NN requires even m (matching devkit's
    # implicit contract). Reject odd m loudly instead of silently mis-addressing.
    if isinstance(m, int) and m % c0 != 0:
        raise ValueError(f"make_nn_layout requires m to be a multiple of c0={c0} (got m={m}); "
                         "the NN (MX fp8) fractal does not support an odd row count")
    resolved_trait = LayoutTrait(dtype, c0=c0)
    shape_row = (c0, _div_extent(m, c0))
    shape = (
        shape_row,
        (FRACTAL_FIXED, _ceil_div(n, FRACTAL_FIXED)),
    )
    stride = (
        (1, c0 * FRACTAL_FIXED),
        (c0, m * FRACTAL_FIXED),
    )
    return Layout(shape, stride, pattern=LayoutPattern.NN, trait=resolved_trait, frame_args=(m, n))


def _build_l0c_layout(m: int, n: int, trait: Optional[LayoutTrait] = None) -> Layout:
    """L0C layout for accumulator matrix.

    From asc-devkit docs: L0C format is structurally identical to Nz.
    Shape  = ((Int<16>, ceil_div(row, 16)), (C0_ELEMENT, ceil_div(col, C0_ELEMENT)))
    Stride = ((C0_ELEMENT, C0_ELEMENT * Int<16>),
              (Int<1>, C0_ELEMENT * ceil_align(row, Int<16>)))
    """
    # The L0C accumulator pins C0 to 16 regardless of the logical dtype, mirroring
    # asc-devkit's LayoutTraitDefault<float, _16> / LayoutTraitDefault<> in
    # test_tensor_api_l0c2gm.cpp and test_tensor_api_mmad.cpp.
    dtype = trait.dtype if trait is not None else "f32"
    c0 = _PATTERN_DEFAULT_C0[LayoutPattern.L0C]
    resolved_trait = LayoutTrait(dtype, c0=c0)
    shape = (
        (FRACTAL_FIXED, _ceil_div(m, FRACTAL_FIXED)),
        (c0, _ceil_div(n, c0)),
    )
    stride = (
        (c0, c0 * FRACTAL_FIXED),
        (1, c0 * _ceil_align(m, FRACTAL_FIXED)),
    )
    return Layout(shape, stride, pattern=LayoutPattern.L0C, trait=resolved_trait, frame_args=(m, n))


# -- Scale Layouts -------------------------------------------------------------


def _build_scale_adn_layout(m: int, n: int, trait: Optional[LayoutTrait] = None) -> Layout:
    """ScaleA DN layout (fp8).

    From asc-devkit docs:
      Shape  = ((Int<1>, row), (Int<2>, col/2))
      Stride = ((Int<0>, Int<2>), (Int<1>, Int<2> * row))
    """
    es = 2  # ScaleA inner element size
    shape = ((1, m), (es, _div_extent(n, es)))
    stride = ((0, es), (1, es * m))
    resolved_trait = trait if trait is not None else _SCALE_FP8_TRAIT
    return Layout(shape, stride, pattern=LayoutPattern.ScaleADN, trait=resolved_trait, frame_args=(m, n))


def _build_scale_and_layout(m: int, n: int, trait: Optional[LayoutTrait] = None) -> Layout:
    """ScaleA ND layout (fp8). Same structure as ND.

    From asc-devkit docs:
      Shape  = ((Int<1>, row), (Int<1>, col))
      Stride = ((Int<0>, col), (Int<0>, Int<1>))
    """
    shape = ((1, m), (1, n))
    stride = ((0, n), (0, 1))
    resolved_trait = trait if trait is not None else _SCALE_FP8_TRAIT
    return Layout(shape, stride, pattern=LayoutPattern.ScaleAND, trait=resolved_trait, frame_args=(m, n))


def _build_scale_bdn_layout(m: int, n: int, trait: Optional[LayoutTrait] = None) -> Layout:
    """ScaleB DN layout (fp8). Same structure as DN.

    From asc-devkit docs:
      Shape  = ((Int<1>, row), (Int<1>, col))
      Stride = ((Int<0>, Int<1>), (Int<0>, row))
    """
    shape = ((1, m), (1, n))
    stride = ((0, 1), (0, m))
    resolved_trait = trait if trait is not None else _SCALE_FP8_TRAIT
    return Layout(shape, stride, pattern=LayoutPattern.ScaleBDN, trait=resolved_trait, frame_args=(m, n))


def _build_scale_bnd_layout(m: int, n: int, trait: Optional[LayoutTrait] = None) -> Layout:
    """ScaleB ND layout (fp8).

    From asc-devkit docs:
      Shape  = ((Int<2>, row/2), (Int<1>, col))
      Stride = ((Int<1>, Int<2> * col), (Int<0>, Int<2>))
    """
    es = 2
    shape = ((es, _div_extent(m, es)), (1, n))
    stride = ((1, es * n), (0, es))
    resolved_trait = trait if trait is not None else _SCALE_FP8_TRAIT
    return Layout(shape, stride, pattern=LayoutPattern.ScaleBND, trait=resolved_trait, frame_args=(m, n))


# Pattern -> format builder; module-level so the dispatch table is built once rather
# than per _build_frame_layout call. Defined after the builders for forward refs.
_FRAME_LAYOUT_BUILDERS = {
    LayoutPattern.ND: _build_nd_layout,
    LayoutPattern.DN: _build_dn_layout,
    LayoutPattern.ND_EXT: _build_nd_ext_layout,
    LayoutPattern.DN_EXT: _build_dn_ext_layout,
    LayoutPattern.NZ: _build_nz_layout,
    LayoutPattern.ZN: _build_zn_layout,
    LayoutPattern.ZZ: _build_zz_layout,
    LayoutPattern.NN: _build_nn_layout,
    LayoutPattern.L0C: _build_l0c_layout,
    LayoutPattern.ScaleADN: _build_scale_adn_layout,
    LayoutPattern.ScaleAND: _build_scale_and_layout,
    LayoutPattern.ScaleBDN: _build_scale_bdn_layout,
    LayoutPattern.ScaleBND: _build_scale_bnd_layout,
}

# -- Aliases (convenience, flat API) --------------------------------------------


def make_nd_layout(m: int, n: int, *, dtype: str | DataType | DType | None = None) -> Layout:
    """ND row-major layout. make_nd_layout(m, n, dtype='f32').

    AscendC equivalent: MakeNDLayout<T>(m, n)
    """
    trait = _resolve_trait(dtype)
    return _build_nd_layout(m, n, trait)


def make_dn_layout(m: int, n: int, *, dtype: str | DataType | DType | None = None) -> Layout:
    """DN col-major layout. make_dn_layout(m, n, dtype='f32').

    AscendC equivalent: MakeDNLayout<T>(m, n)
    """
    trait = _resolve_trait(dtype)
    return _build_dn_layout(m, n, trait)


def make_nd_ext_layout(m: int, n: int) -> Layout:
    """ND_EXT frame layout; Cube e2e uses this for GM.

    Host accepts ``te.dyn`` extents; inside ``@asc.jit`` a kernel ``int``
    (traced i32) is a runtime extent. AscendC equivalent:
    ``make_frame_layout<nd_ext_layout_ptn>(m, n)``.
    """
    return _build_nd_ext_layout(m, n)


def make_dn_ext_layout(m: int, n: int) -> Layout:
    """DN_EXT frame layout (column-major GM / extent form).

    Host accepts ``te.dyn`` extents; inside ``@asc.jit`` a kernel ``int``
    (traced i32) is a runtime extent. AscendC equivalent:
    ``make_frame_layout<dn_ext_layout_ptn>(m, n)``.
    """
    return _build_dn_ext_layout(m, n)


def make_nz_layout(m: int, n: int, *, dtype: str | DataType | DType | None = None) -> Layout:
    """Nz fractal layout. make_nz_layout(m, n, dtype='f32').

    AscendC equivalent: MakeNzLayout<T>(m, n)
    """
    trait = _resolve_trait(dtype)
    return _build_nz_layout(m, n, trait)


def make_zn_layout(m: int, n: int, *, dtype: str | DataType | DType | None = None) -> Layout:
    """Zn fractal layout. make_zn_layout(m, n, dtype='f32').

    AscendC equivalent: MakeZnLayout<T>(m, n)
    """
    trait = _resolve_trait(dtype)
    return _build_zn_layout(m, n, trait)


def make_zz_layout(m: int, n: int, *, dtype: str | DataType | DType | None = None) -> Layout:
    """Zz fractal layout. make_zz_layout(m, n, dtype='f32').

    AscendC equivalent: MakeZzLayout<T>(m, n)
    """
    trait = _resolve_trait(dtype)
    return _build_zz_layout(m, n, trait)


def make_nn_layout(m: int, n: int, *, dtype: str | DataType | DType = "fp8") -> Layout:
    """NN fractal layout for MX ScaleB / L0B (default dtype ``fp8`` / e8m0).

    AscendC equivalent: ``make_frame_layout<nn_layout_ptn, layout_trait<...>>(m, n)``.
    """
    trait = LayoutTrait(dtype)
    return _build_nn_layout(m, n, trait)


def make_l0c_layout(m: int, n: int, *, dtype: str | DataType | DType = "f32") -> Layout:
    """L0C accumulator frame layout (Cube e2e default ``f32``).

    AscendC equivalent: ``make_frame_layout<nz_layout_ptn, layout_trait<float, ...>>(m, n)``.
    """
    trait = LayoutTrait(dtype)
    return _build_l0c_layout(m, n, trait)


def make_scale_adn_layout(m: int, n: int) -> Layout:
    """ScaleA DN (column-major) MX scale layout.

    Used with ``CopyL12L0ScaleA`` / ``load_data`` into L0A as ``ZZ``.
    """
    return _build_scale_adn_layout(m, n)


def make_scale_and_layout(m: int, n: int) -> Layout:
    """ScaleA ND (row-major) MX scale layout.

    Used with ``CopyL12L0ScaleA`` / ``load_data`` into L0A as ``ZZ``.
    """
    return _build_scale_and_layout(m, n)


def make_scale_bdn_layout(m: int, n: int) -> Layout:
    """ScaleB DN (column-major) MX scale layout.

    Used with ``CopyL12L0ScaleB`` / ``load_data`` into L0B as ``NN``.
    """
    return _build_scale_bdn_layout(m, n)


def make_scale_bnd_layout(m: int, n: int) -> Layout:
    """ScaleB ND (row-major) MX scale layout.

    Used with ``CopyL12L0ScaleB`` / ``load_data`` into L0B as ``NN``.
    """
    return _build_scale_bnd_layout(m, n)


def _resolve_trait(dtype) -> Optional[LayoutTrait]:
    """Resolve a dtype (str, DType, or DataType) to LayoutTrait, or None."""
    if dtype is None:
        return None
    return LayoutTrait(dtype)


# -- Layout queries (pure data, no computation) --------------------------------


def get_shape(layout: Layout, *modes) -> tuple:
    """Return the (sub-)shape of a layout.

    AscendC equivalent: GetShape<Is...>(layout)
    """
    if not modes:
        return layout.shape
    result = layout.shape
    for m in modes:
        result = result[m]
    return result


def get_stride(layout: Layout, *modes) -> tuple:
    """Return the (sub-)stride of a layout.

    AscendC equivalent: GetStride<Is...>(layout)
    """
    if not modes:
        return layout.stride
    result = layout.stride
    for m in modes:
        result = result[m]
    return result


def is_layout(x) -> bool:
    """Return True for a host ``Layout`` or any layout object (``_te_kind == \"layout\"``)."""
    if isinstance(x, Layout):
        return True
    if getattr(x, "_te_kind", None) == "layout":
        return True
    kind = getattr(x, "_te_kind", None)
    if kind in ("tensor", "pointer"):
        return False
    return hasattr(x, "shape") and hasattr(x, "stride") and hasattr(x, "pattern")


# -- Static / dynamic marking (CuTe mark_layout_dynamic / mark_compact_shape_dynamic)


def _innermost_leaf(node):
    if isinstance(node, (list, tuple)):
        return _innermost_leaf(node[-1])
    return node


def _map_leaves(node, fn):
    if isinstance(node, (list, tuple)):
        return tuple(_map_leaves(child, fn) for child in node)
    return fn(node)


def _mode_extent(mode_shape):
    if isinstance(mode_shape, (list, tuple)):
        result = 1
        for child in mode_shape:
            result = _mul_extent(result, _mode_extent(child))
        return result
    return mode_shape


def _deduce_leading_dim(shape, stride) -> Optional[int]:
    stride1 = []
    for i, mode_stride in enumerate(stride):
        if _innermost_leaf(mode_stride) == 1:
            stride1.append(i)
    if len(stride1) == 1:
        return stride1[0]
    if len(stride1) > 1:
        big = []
        for i in stride1:
            extent = _mode_extent(shape[i])
            if isinstance(extent, int) and extent > 1:
                big.append(i)
        if len(big) == 1:
            return big[0]
        raise ValueError("Can't deduce the leading dimension from layout "
                         "(multiple dimensions have stride 1 but none has size > 1)")
    return None


def _retensor(tensor, layout: Layout):
    from .tensor import make_tensor
    result = make_tensor(tensor.data, layout)
    host = getattr(tensor, "_host_buffer", None)
    if host is not None:
        result._host_buffer = host
        result._host_layout = getattr(tensor, "_host_layout", None)
    return result


def mark_layout_dynamic(obj, leading_dim: Optional[int] = None):
    """Mark every shape mode dynamic (CuTe ``mark_layout_dynamic``).

    Stride leaves stay static when they are 0 (broadcast) or when they are the
    leading-dimension stride of 1. ``leading_dim`` indexes a top-level mode and
    accepts a negative index. When omitted, the leading mode is deduced: the
    unique stride-1 mode, or the unique stride-1 mode whose extent is greater
    than 1. If no mode has stride 1, every non-zero stride becomes dynamic.

    Accepts a host ``Layout`` or tensor and returns the same kind of object.
    """
    if getattr(obj, "_te_kind", None) == "tensor" and not isinstance(obj, Layout):
        if callable(getattr(obj, "to_ir", None)):
            raise TypeError("mark_layout_dynamic is a host descriptor API; inside @asc.jit pass "
                            "runtime i32 extents to make_*_layout / make_layout")
        return _retensor(obj, mark_layout_dynamic(obj.layout, leading_dim=leading_dim))
    if not isinstance(obj, Layout):
        raise TypeError(f"mark_layout_dynamic expects a Layout or tensor, got {type(obj).__name__}")
    layout = obj
    rank = len(layout.stride)
    if leading_dim is not None:
        if not (-rank <= leading_dim < rank):
            raise ValueError(f"Expected leading_dim to be in range [0, {rank}), got {leading_dim}")
        leading_dim = leading_dim % rank
        innermost = _innermost_leaf(layout.stride[leading_dim])
        if innermost != 1:
            raise ValueError(f"Expected strides[leading_dim] == 1, but got {innermost}")
    else:
        leading_dim = _deduce_leading_dim(layout.shape, layout.stride)

    new_shape = _map_leaves(layout.shape, lambda leaf: leaf if isinstance(leaf, DynamicInt) else DynamicInt())

    def _stride_leaf(top_mode, leaf):
        if leaf == 0:
            return 0
        if leaf == 1 and top_mode == leading_dim:
            return 1
        if isinstance(leaf, DynamicInt):
            return leaf
        return DynamicInt()

    new_stride = tuple(
        _map_leaves(child, lambda leaf, mode=i: _stride_leaf(mode, leaf)) for i, child in enumerate(layout.stride))
    new_frame = tuple(DynamicInt() for _ in layout.frame_args) if layout.frame_args is not None else None
    return Layout(new_shape, new_stride, pattern=layout.pattern, trait=layout.trait, frame_args=new_frame,
                  stride_order=layout._stride_order)


def _deduce_stride_order(stride) -> tuple:
    if any(not isinstance(value, int) for value in stride):
        raise ValueError("The layout could not be deduced, please specify the stride_order explicitly")
    ones = [i for i, value in enumerate(stride) if value == 1]
    if len(ones) > 1:
        raise ValueError("The layout could not be deduced, please specify the stride_order explicitly")
    return tuple(sorted(range(len(stride)), key=lambda i: stride[i], reverse=True))


def _recompute_compact_strides(shape, stride_order, marked_mode=None) -> tuple:
    new_stride = [1] * len(shape)
    prod = 1
    prod_div = 1
    prod_dyn = False
    for mode in reversed(stride_order):
        new_stride[mode] = DynamicInt(prod_div) if prod_dyn else prod
        extent = shape[mode]
        if isinstance(extent, DynamicInt):
            prod_dyn = True
            prod_div *= extent.divisibility
        elif isinstance(extent, int):
            prod *= extent
            prod_div *= extent
        else:
            raise TypeError(f"compact shape modes must be int or te.dyn, got {extent!r}")
    for i, extent in enumerate(shape):
        if i != marked_mode and isinstance(extent, int) and extent == 1:
            new_stride[i] = 0
    return tuple(new_stride)


def _validate_stride_order(shape, stride, order) -> None:
    rank = len(shape)
    if len(order) != rank:
        raise ValueError(f"Expected stride_order to have {rank} elements, but got {len(order)}")
    if sorted(order) != list(range(rank)):
        missing = next((i for i in range(rank) if i not in order), None)
        if missing is not None:
            raise ValueError("Expected stride_order to contain all the dimensions of the tensor, "
                             f"but it doesn't contain {missing}.")
        raise ValueError("Expected stride_order to contain all the dimensions of the tensor")
    if all(isinstance(extent, int) for extent in shape) and all(isinstance(value, int) for value in stride):
        expected = _recompute_compact_strides(shape, order)
        for i, (got, exp) in enumerate(zip(stride, expected)):
            if isinstance(shape[i], int) and shape[i] == 1:
                continue
            if got != exp:
                raise ValueError("The stride_order is not consistent with the layout")


def _mark_frame_compact(layout: Layout, mode: int, stride_order, divisibility: int) -> Layout:
    args = list(layout.frame_args)
    rank = len(args)
    if not (-rank <= mode < rank):
        raise ValueError(f"Expected mode value to be in range [0, {rank}), but got {mode}")
    mode = mode % rank
    if stride_order is not None:
        stride_order = tuple(stride_order)
        if len(stride_order) != rank or sorted(stride_order) != list(range(rank)):
            raise ValueError(f"Expected stride_order to have {rank} distinct modes, got {stride_order}")
    current = args[mode]
    if isinstance(current, int) and current % divisibility != 0:
        raise ValueError(f"The shape({current}) of mode({mode}) is not divisible by the divisibility({divisibility})")
    args[mode] = assume(current, divisibility)
    return _build_frame_layout(layout.pattern, args[0], args[1], layout.trait)


def mark_compact_shape_dynamic(obj, mode: int, stride_order: Optional[tuple] = None, divisibility: int = 1):
    """Mark one compact-layout mode dynamic (CuTe ``mark_compact_shape_dynamic``).

    ``mode`` is a top-level mode index. ``divisibility`` is the assumed alignment
    of that dynamic extent. ``stride_order`` is outermost-to-innermost and is
    deduced from descending strides when omitted. Size-1 modes have their stride
    canonicalized to 0, matching CuTe / PyTorch.

    Frame layouts (``make_nd_ext_layout`` and the fractal builders) apply the
    mark to ``(M, N)`` and rebuild. Flat ``make_layout`` values use the compact
    stride reconstruction. Hierarchical non-frame layouts are rejected.
    """
    if getattr(obj, "_te_kind", None) == "tensor" and not isinstance(obj, Layout):
        if callable(getattr(obj, "to_ir", None)):
            raise TypeError("mark_compact_shape_dynamic is a host descriptor API; inside @asc.jit pass "
                            "runtime i32 extents to make_*_layout / make_layout")
        return _retensor(
            obj, mark_compact_shape_dynamic(obj.layout, mode, stride_order=stride_order, divisibility=divisibility))
    if not isinstance(obj, Layout):
        raise TypeError(f"mark_compact_shape_dynamic expects a Layout or tensor, got {type(obj).__name__}")
    if not isinstance(divisibility, int) or isinstance(divisibility, bool) or divisibility < 1:
        raise ValueError(f"divisibility must be a positive integer, got {divisibility!r}")
    layout = obj
    if layout.frame_args is not None and layout.pattern is not None:
        return _mark_frame_compact(layout, mode, stride_order, divisibility)
    shape = layout.shape
    stride = layout.stride
    if any(isinstance(entry, (list, tuple))
           for entry in shape) or any(isinstance(entry, (list, tuple)) for entry in stride):
        raise ValueError("mark_compact_shape_dynamic requires a flat compact layout or a frame layout; "
                         "use mark_layout_dynamic for hierarchical non-frame layouts")
    rank = len(shape)
    if not (-rank <= mode < rank):
        raise ValueError(f"Expected mode value to be in range [0, {rank}), but got {mode}")
    mode = mode % rank
    stored = layout._stride_order
    if stride_order is not None:
        stride_order = tuple(stride_order)
        if stored is not None and stride_order != stored:
            raise ValueError("The stride_order is not consistent with the last stride_order")
        _validate_stride_order(shape, stride, stride_order)
    elif stored is not None:
        stride_order = stored
    else:
        stride_order = _deduce_stride_order(stride)
        _validate_stride_order(shape, stride, stride_order)
    current = shape[mode]
    if isinstance(current, int) and current % divisibility != 0:
        raise ValueError(f"The shape({current}) of mode({mode}) is not divisible by the divisibility({divisibility})")
    new_shape = list(shape)
    new_shape[mode] = DynamicInt(divisibility)
    new_stride = _recompute_compact_strides(tuple(new_shape), stride_order, marked_mode=mode)
    return Layout(tuple(new_shape), new_stride, pattern=layout.pattern, trait=layout.trait, frame_args=None,
                  stride_order=stride_order)


__all__ = [
    "FRACTAL_FIXED",
    "Layout",
    "LayoutPattern",
    "LayoutTrait",
    "emit_layout_cpp_expr",
    "get_shape",
    "get_stride",
    "is_layout",
    "mark_compact_shape_dynamic",
    "mark_layout_dynamic",
    "make_dn_ext_layout",
    "make_dn_layout",
    "make_frame_layout",
    "make_identity_layout",
    "make_l0c_layout",
    "make_layout",
    "make_nd_ext_layout",
    "make_ordered_layout",
    "recast_layout",
    "make_nd_layout",
    "make_nn_layout",
    "make_nz_layout",
    "make_pattern_layout",
    "make_scale_adn_layout",
    "make_scale_and_layout",
    "make_scale_bdn_layout",
    "make_scale_bnd_layout",
    "make_zn_layout",
    "make_zz_layout",
]
