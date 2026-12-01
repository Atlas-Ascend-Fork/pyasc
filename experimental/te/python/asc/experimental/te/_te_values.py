# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Value wrappers for the structured ``te`` emission backend (Phase E / E-1).

A structured wrapper holds a single libpyasc SSA value (whose result type is a
parameterized ``te`` type) and reads *all* metadata back from that type
(C1 "metadata-in-types"), instead of caching engine / dtype / layout fields on the
Python object. Type accessors parse the printed type spelling so the frontend
does not depend on ODS-generated MLIR Python type classes.

``TraceInt`` / ``TraceBool`` wrap an ``i32`` / ``i1`` scalar value and overload the Python
arithmetic / comparison operators so kernel-source expressions like ``block_idx % n`` or
``k_iter * BASE_K`` emit ``arith.*`` ops on the active trace.

This module is imported on the structured TeTrace path, which is the only Tensor API
emit path.
"""
from __future__ import annotations

from typing import Any, List

from .dtype import dtype_from_mlir
from .memory import AddressSpace

_LAYOUT_PATTERN_NAMES = (
    "ND",
    "DN",
    "ND_EXT",
    "DN_EXT",
    "NZ",
    "ZN",
    "ZZ",
    "NN",
    "L0C",
    "ScaleADN",
    "ScaleAND",
    "ScaleBDN",
    "ScaleBND",
)
_LAYOUT_PATTERN_INDEX = {name: i for i, name in enumerate(_LAYOUT_PATTERN_NAMES)}


def layout_pattern_name(value) -> str:
    """Map a layout-pattern int, enum, or spelling to the dialect case name."""
    if isinstance(value, int) and not isinstance(value, bool):
        if 0 <= value < len(_LAYOUT_PATTERN_NAMES):
            return _LAYOUT_PATTERN_NAMES[value]
        return str(value)
    name = getattr(value, "name", None) or str(value)
    return name.rsplit(".", 1)[-1]


def layout_pattern_index(name: str) -> int:
    index = _LAYOUT_PATTERN_INDEX.get(str(name))
    if index is None:
        raise ValueError(f"unknown te layout pattern {name!r}")
    return index


def _type_text(ty) -> str:
    return "" if ty is None else str(ty)


def _split_top_level(text: str, sep: str = ",") -> list[str]:
    parts: list[str] = []
    depth = 0
    current: list[str] = []
    for ch in text:
        if ch in "<([":
            depth += 1
        elif ch in ">)]":
            depth -= 1
        elif ch == sep and depth == 0:
            part = "".join(current).strip()
            if part:
                parts.append(part)
            current = []
            continue
        current.append(ch)
    tail = "".join(current).strip()
    if tail:
        parts.append(tail)
    return parts


def _split_top_level_commas(text: str) -> list[str]:
    return _split_top_level(text, ",")


def _inner_after_prefix(spelling: str, prefix: str) -> str:
    text = spelling.strip()
    if not text.startswith(prefix) or not text.endswith(">"):
        raise TypeError(f"expected {prefix}...>, got {spelling!r}")
    return text[len(prefix):-1]


def _strip_enum_spelling(text: str) -> str:
    value = text.strip()
    if value.startswith("#te<") and value.endswith(">"):
        inner = value[len("#te<"):-1].strip()
        parts = inner.split(None, 1)
        return parts[-1] if parts else inner
    if value.startswith("#te.") and "<" in value and value.endswith(">"):
        return value[value.find("<") + 1:-1].strip()
    return value


def _unwrap_pretty_brackets(text: str) -> str:
    value = text.strip()
    while value.startswith("<") and value.endswith(">"):
        inner = value[1:-1].strip()
        if inner.startswith("[") or inner.startswith("#") or "," in inner or inner[:1].isalpha():
            return inner
        value = inner
    return value


def _int_tuple_attr_to_python(attr) -> tuple | int:
    """Parse a ``#te.int_tuple<...>`` / ``#te.int<...>`` attribute to Python ints."""
    from .errors import UnsupportedFeatureError

    text = str(attr).strip()
    if text.startswith("#te.int<"):
        inner = text[len("#te.int<"):-1]
        value_text, _, static_text = [part.strip() for part in inner.split(",")]
        if static_text != "true":
            raise UnsupportedFeatureError("asc.experimental.te cannot materialize a dynamic type-only int_tuple leaf; "
                                          "keep the traced shape value instead")
        return int(value_text)
    if text.startswith("#te.int_tuple<"):
        text = _inner_after_prefix(text, "#te.int_tuple<")
    else:
        text = _unwrap_pretty_brackets(text)
    inner = text.strip()
    if inner.startswith("[") and inner.endswith("]"):
        inner = inner[1:-1].strip()
        entries = _split_top_level_commas(inner)
        return tuple(_int_tuple_attr_to_python(entry) for entry in entries)
    if inner.startswith("#te.int<") or inner.startswith("#te.int_tuple<"):
        return _int_tuple_attr_to_python(inner)
    # A remaining "<"-prefixed fragment cannot be reduced further (the unwrap
    # above already looped to a fixpoint); recursing on it would not progress.
    raise TypeError(f"expected te int_tuple attribute, got {attr!r}")


def _split_layout_fields(layout_text: str):
    """Structurally split a ``!te.layout`` / ``#te.layout`` spelling.

    Returns ``(pattern_name, shape_text, stride_text)`` without materializing
    the int_tuple leaves, so reading the *pattern* of a dynamic layout never
    forces its dynamic shape leaves into Python ints.
    """
    text = layout_text.strip()
    if text.startswith("!te.layout<"):
        text = _inner_after_prefix(text, "!te.layout<")
    if text.startswith("#te.layout<"):
        text = _inner_after_prefix(text, "#te.layout<")
    text = _unwrap_pretty_brackets(text)
    colon = None
    depth = 0
    for i, ch in enumerate(text):
        if ch in "<([":
            depth += 1
        elif ch in ">)]":
            depth -= 1
        elif ch == ":" and depth == 0:
            colon = i
            break
    if colon is None:
        raise TypeError(f"expected te layout shape:stride, got {layout_text!r}")
    head = text[:colon].strip()
    stride_text = text[colon + 1:].strip()
    head_parts = _split_top_level_commas(head)
    if len(head_parts) < 3:
        raise TypeError(f"expected te layout pattern/trait/shape, got {layout_text!r}")
    return _strip_enum_spelling(head_parts[0]), head_parts[-1], stride_text


def _parse_layout_fields(layout_text: str):
    """Fully parse a layout spelling into ``(pattern_name, shape, stride)``.

    Dynamic (type-only) leaves raise ``UnsupportedFeatureError`` and malformed
    spellings raise ``TypeError`` — a failed parse is never silently replaced
    with an empty shape/stride.
    """
    pattern, shape_text, stride_text = _split_layout_fields(layout_text)
    return pattern, _int_tuple_attr_to_python(shape_text), _int_tuple_attr_to_python(stride_text)


def _materialize_layout_shape_stride(layout_text: str, *, host_shape=None, host_stride=None):
    # Host metadata is authoritative when present; short-circuiting also keeps
    # dynamic layouts (whose type spelling has no static leaves) readable.
    if host_shape is not None and host_stride is not None:
        return host_shape, host_stride
    _, shape, stride = _parse_layout_fields(layout_text)
    if host_shape is not None:
        shape = host_shape
    if host_stride is not None:
        stride = host_stride
    return shape, stride


def _tuple_rank(node) -> int:
    """Nesting rank of an int_tuple: a leaf int has rank 1, a tuple its top-level arity.

    Matches the legacy ODS ``LayoutType.rank`` / ``IntTupleType.rank``
    (``rankOfTuple`` in lib/Bindings/Python/TeExtension.cpp).
    """
    if isinstance(node, (list, tuple)):
        return len(node)
    return 1


# Raised when a traced ``i32`` / ``i1`` SSA value is forced into a Python ``bool`` (an ``if`` /
# ``and`` / ``or`` / ``assert`` / ``not`` on it). It has no compile-time truth value.
_TRACE_BOOL_CONTEXT_MSG = ("cannot use a traced te value in a Python boolean context (if/and/or/assert); it is a "
                           "runtime SSA value — pass it as a value or use structured control flow")


def _require_active_trace():
    """Return the active structured trace, or raise a clear error if there is none.

    The ``TeTensor`` / ``TeAtom`` wrapper methods below delegate to ``jit.emit_*``,
    which require an active structured TeTrace. Fail fast if none is installed.
    """
    from . import jit as _jit

    if _jit._structured_trace() is None:
        raise RuntimeError("te wrapper method called outside an active @asc.jit trace")
    return _jit


class TeValueBase:
    """Base wrapper for a single structured ``te`` SSA value.

    Holds the libpyasc ``ir.Value`` (a ``te.*`` typed result). ``to_ir()`` returns the
    raw value so it can be used directly as an operand of another op.
    """

    __slots__ = ("value", )

    def __init__(self, value):
        self.value = value

    @classmethod
    def from_ir(cls, value):
        return cls(value)

    def to_ir(self):
        return self.value

    @property
    def type(self):
        return self.value.type


class TePointer(TeValueBase):
    """Wraps a ``!te.ptr<engine, elem>`` value; metadata read from the pointer type."""

    _te_kind = "pointer"

    @property
    def engine(self) -> AddressSpace:
        inner = _inner_after_prefix(_type_text(self.value.type), "!te.ptr<")
        engine_text, _elem = _split_top_level_commas(inner)[:2]
        return AddressSpace(_strip_enum_spelling(engine_text))

    @property
    def engine_name(self) -> str:
        return self.engine.value

    @property
    def element_type(self):
        inner = _inner_after_prefix(_type_text(self.value.type), "!te.ptr<")
        _engine, elem = _split_top_level_commas(inner)[:2]
        return elem

    @property
    def dtype(self) -> str:
        cpp = dtype_from_mlir(self.element_type).cpp
        if cpp is None:  # registry invariant (te element types carry a spelling); not an assert (python -O safe)
            raise RuntimeError(f"te element type {self.element_type} has no AscendC spelling")
        return cpp


class TeLayout(TeValueBase):
    """Wraps a ``!te.layout<...>`` value; pattern/shape/stride read from the layout type."""

    _te_kind = "layout"
    descriptor = None  # structured layouts carry their metadata in the type, not a host descriptor
    __slots__ = ("_host_shape", "_host_stride")

    def __init__(self, value, *, host_shape=None, host_stride=None):
        super().__init__(value)
        self._host_shape = host_shape
        self._host_stride = host_stride

    @property
    def pattern(self) -> int:
        name = _split_layout_fields(_type_text(self.value.type))[0]
        return layout_pattern_index(name)

    @property
    def shape(self):
        shape, _ = _materialize_layout_shape_stride(_type_text(self.value.type), host_shape=self._host_shape,
                                                    host_stride=self._host_stride)
        return shape

    @property
    def stride(self):
        _, stride = _materialize_layout_shape_stride(_type_text(self.value.type), host_shape=self._host_shape,
                                                     host_stride=self._host_stride)
        return stride

    @property
    def rank(self) -> int:
        return _tuple_rank(self.shape)

    # -- layout algebra (Phase F) -- emit a te algebra op, return a wrapped TeLayout.
    def compose(self, inner):
        from . import jit as _jit
        return _jit.emit_composition(self, inner)

    def logical_divide(self, divisor):
        from . import jit as _jit
        return _jit.emit_logical_divide(self, divisor)

    def coalesce(self):
        from . import jit as _jit
        return _jit.emit_coalesce(self)

    def complement(self, codomain=None):
        from . import jit as _jit
        return _jit.emit_complement(self, codomain)

    def blocked_product(self, grid):
        from . import jit as _jit
        return _jit.emit_blocked_product(self, grid)

    def __call__(self, *coord):
        """CuTe ``layout(coord)``: reuse ``te.crd2idx``, including ``TraceInt`` coordinates."""
        from .core import _layout_call_coord, crd2idx
        return crd2idx(_layout_call_coord(*coord), self)


class _EmbeddedLayout:
    """Read-only layout metadata embedded in a ``!te.tensor`` type (no standalone SSA value)."""

    _te_kind = "layout"
    __slots__ = ("_layout_text", "_host_shape", "_host_stride")

    def __init__(self, layout_text, *, host_shape=None, host_stride=None):
        self._layout_text = layout_text
        self._host_shape = host_shape
        self._host_stride = host_stride

    @property
    def pattern(self) -> int:
        name = _split_layout_fields(self._layout_text)[0]
        return layout_pattern_index(name)

    @property
    def shape(self):
        shape, _ = _materialize_layout_shape_stride(self._layout_text, host_shape=self._host_shape,
                                                    host_stride=self._host_stride)
        return shape

    @property
    def stride(self):
        _, stride = _materialize_layout_shape_stride(self._layout_text, host_shape=self._host_shape,
                                                     host_stride=self._host_stride)
        return stride

    @property
    def rank(self) -> int:
        return _tuple_rank(self.shape)

    def __call__(self, *coord):
        """CuTe ``layout(coord)`` over the tensor's embedded layout."""
        from .core import _layout_call_coord, crd2idx
        return crd2idx(_layout_call_coord(*coord), self)


class TeTensor(TeValueBase):
    """Wraps a ``!te.tensor<elem, engine, layout>`` value; metadata read from the tensor type."""

    _te_kind = "tensor"
    __slots__ = ("_host_shape", "_host_stride")

    def __init__(self, value, *, host_shape=None, host_stride=None):
        super().__init__(value)
        self._host_shape = host_shape
        self._host_stride = host_stride

    def _fields(self):
        inner = _inner_after_prefix(_type_text(self.value.type), "!te.tensor<")
        elem, engine, layout = _split_top_level_commas(inner)[:3]
        return elem, engine, layout

    @property
    def engine(self) -> AddressSpace:
        return AddressSpace(_strip_enum_spelling(self._fields()[1]))

    @property
    def engine_name(self) -> str:
        return self.engine.value

    @property
    def element_type(self):
        return self._fields()[0]

    @property
    def dtype(self) -> str:
        cpp = dtype_from_mlir(self.element_type).cpp
        if cpp is None:  # registry invariant (te element types carry a spelling); not an assert (python -O safe)
            raise RuntimeError(f"te element type {self.element_type} has no AscendC spelling")
        return cpp

    @property
    def shape(self):
        return self.layout.shape

    @property
    def stride(self):
        return self.layout.stride

    @property
    def layout(self):
        """Layout object for this tensor (``TeLayout`` or embedded type view)."""
        return _EmbeddedLayout(
            self._fields()[2],
            host_shape=self._host_shape,
            host_stride=self._host_stride,
        )

    def slice(self, coord, info):
        """Emit ``te.slice`` and return a new ``TeTensor`` (mirrors the legacy method API)."""
        _jit = _require_active_trace()
        return _jit.emit_slice(self, coord, info)

    def tensor(self):
        """Identity accessor, mirroring ``base_tensor::tensor()``.

        Upstream it unwraps the ``TensorAttribute`` layer a ``global_tensor`` or
        ``local_tensor`` adds over ``base_tensor``; te has no such layer on the
        traced side, so this returns the tensor itself.
        """
        return self

    def size(self):
        """Logical element count, the method form of ``te.size(tensor)``.

        Mirrors ``base_tensor::size()``; delegates so the JIT and host answers
        cannot drift.
        """
        from .core import size as _size

        return _size(self)

    def capacity(self):
        """Storage footprint (``max(shape[i] * stride[i])``), as ``base_tensor::capacity()``."""
        from .core import capacity as _capacity

        return _capacity(self.shape, self.stride)

    def __getitem__(self, key):
        from .tensor import _getitem_slice
        return _getitem_slice(self, key)

    def set_l2_cache_hint(self, mode):
        _jit = _require_active_trace()
        _jit.emit_set_l2_cache_hint(self, mode)


class TeAtom(TeValueBase):
    """Wraps a ``!te.copy_atom`` / ``!te.mma_atom`` value (copy / mmad atom)."""

    def with_params(self, params):
        _jit = _require_active_trace()
        return _jit.emit_with(self, params)

    def with_mmad(self, **kwargs):
        from .atom import MmadParams
        return self.with_params(MmadParams(**kwargs))

    @property
    def copy_arch(self) -> str:
        text = _type_text(self.value.type)
        if not text.startswith("!te.copy_atom<"):
            raise TypeError(f"expected !te.copy_atom, got {text!r}")
        arch_text = _split_top_level_commas(_inner_after_prefix(text, "!te.copy_atom<"))[0]
        return _strip_enum_spelling(arch_text)


class TeAsyncToken(TeValueBase):
    """Wraps a pipe-scoped ``!te.async_token`` completion dependency."""

    _te_kind = "async_token"

    @property
    def resource(self) -> str:
        return _strip_enum_spelling(_inner_after_prefix(_type_text(self.value.type), "!te.async_token<"))


def wrap(value) -> TeValueBase:
    """Wrap a structured ``te`` value in the right ``TeValueBase`` subclass by its type."""
    text = _type_text(getattr(value, "type", None))
    if text.startswith("!te.tensor"):
        return TeTensor(value)
    if text.startswith("!te.ptr"):
        return TePointer(value)
    if text.startswith("!te.layout"):
        return TeLayout(value)
    if text.startswith("!te.copy_atom") or text.startswith("!te.mma_atom"):
        return TeAtom(value)
    if text.startswith("!te.async_token"):
        return TeAsyncToken(value)
    return TeValueBase(value)


class TeTuple:
    """A make_shape / make_coord / make_stride result on the structured path.

    The components (``int`` literals and ``TraceInt`` runtime values) are kept verbatim so the
    consumer (``te.slice``) can lower them either to a static ``#te.int_tuple`` attribute or to
    runtime ``i32`` operands. The tuple itself does not eagerly build a ``te.make_*`` op.
    """

    __slots__ = ("kind", "entries")

    def __init__(self, kind: str, entries: List[Any]):
        self.kind = kind
        self.entries = list(entries)


class TraceInt:
    """An ``i32`` SSA value with operator overloads that emit ``arith.*`` on the active trace."""

    __slots__ = ("value", "trace")

    def __init__(self, value, trace):
        self.value = value
        self.trace = trace

    def to_ir(self):
        return self.value

    # arithmetic -------------------------------------------------------------
    def __mul__(self, other):
        return self.trace.muli(self, other)

    __rmul__ = __mul__

    def __add__(self, other):
        return self.trace.addi(self, other)

    __radd__ = __add__

    def __sub__(self, other):
        return self.trace.subi(self, other)

    def __rsub__(self, other):
        return self.trace.subi(other, self)

    def __mod__(self, other):
        return self.trace.remsi(self, other)

    def __rmod__(self, other):
        return self.trace.remsi(other, self)

    def __floordiv__(self, other):
        return self.trace.divsi(self, other)

    def __rfloordiv__(self, other):
        return self.trace.divsi(other, self)

    def __neg__(self):
        return self.trace.subi(0, self)  # 0 - self

    # comparison -------------------------------------------------------------
    def __eq__(self, other):
        return self.trace.cmpi_eq(self, other)

    def __ne__(self, other):
        return self.trace.cmpi_ne(self, other)

    def __lt__(self, other):
        return self.trace.cmpi_slt(self, other)

    def __le__(self, other):
        return self.trace.cmpi_sle(self, other)

    def __gt__(self, other):
        return self.trace.cmpi_sgt(self, other)

    def __ge__(self, other):
        return self.trace.cmpi_sge(self, other)

    def __hash__(self):
        return id(self)

    def __bool__(self):
        raise TypeError(_TRACE_BOOL_CONTEXT_MSG)


class TraceBool:
    """An ``i1`` SSA value (e.g. a comparison result or a dynamic ``cmatrixInit``)."""

    __slots__ = ("value", "trace")

    def __init__(self, value, trace):
        self.value = value
        self.trace = trace

    def to_ir(self):
        return self.value

    # boolean algebra on i1 (e.g. combining two comparison masks) ------------
    def __and__(self, other):
        return self.trace.andi(self, other)

    __rand__ = __and__

    def __or__(self, other):
        return self.trace.ori(self, other)

    __ror__ = __or__

    def __xor__(self, other):
        return self.trace.xori(self, other)

    __rxor__ = __xor__

    def __invert__(self):
        return self.trace.xori(self, True)  # x ^ 1

    def __bool__(self):
        raise TypeError(_TRACE_BOOL_CONTEXT_MSG)
