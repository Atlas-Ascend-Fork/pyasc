# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Public typing vocabulary for the Tensor API contract.

This module is documentation-oriented. It does not add hardware spaces or
frontend-only types (no ``L0SCALEA``, no unified ``Tensor``).
"""

from __future__ import annotations

from typing import Any, Protocol, Sequence, Union, runtime_checkable

from .dtype import DType

IntLike = Union[int]
ScalarLike = Union[int, float, bool]
DTypeLike = Union[str, DType]

TupleElement = Union[int, tuple]
TupleLike = Union[int, tuple]
Shape = TupleLike
Stride = TupleLike
CoordElement = Union[int, tuple]
Coord = TupleLike
TileElement = Any
Tile = tuple


@runtime_checkable
class IntTupleLike(Protocol):
    """Structured or host tuple with ``kind`` + ``entries`` (``TeTuple`` on the JIT path)."""

    kind: str
    entries: Sequence[Any]


@runtime_checkable
class LayoutLike(Protocol):
    """Structural layout: shape, stride, and pattern."""

    @property
    def shape(self) -> Shape:
        ...

    @property
    def stride(self) -> Stride:
        ...

    @property
    def pattern(self) -> Any:
        ...


@runtime_checkable
class TensorLike(Protocol):
    """Host or JIT tensor handle with engine, dtype, shape, stride, and layout."""

    @property
    def engine_name(self) -> str:
        ...

    @property
    def dtype(self) -> str:
        ...

    @property
    def shape(self) -> Shape:
        ...

    @property
    def stride(self) -> Stride:
        ...

    @property
    def layout(self) -> LayoutLike:
        ...


@runtime_checkable
class PointerLike(Protocol):
    """Host or JIT pointer with engine and dtype."""

    @property
    def engine_name(self) -> str:
        ...

    @property
    def dtype(self) -> str:
        ...


@runtime_checkable
class GlobalAddress(Protocol):
    """Kernel GM argument protocol used by ``make_mem_ptr``."""

    dtype: Any
    is_global_address: bool

    def to_ir(self) -> object:
        ...


def is_dtype_like(value: Any) -> bool:
    """Return whether ``value`` is a non-empty dtype name or a named dtype object."""
    if isinstance(value, DType):
        return True
    if isinstance(value, str):
        return bool(value)
    name = getattr(value, "name", None)
    return isinstance(name, str) and bool(name) and not isinstance(value, type)


def is_int_tuple_like(value: Any) -> bool:
    """Return whether ``value`` is a ``TeTuple`` or satisfies ``IntTupleLike``."""
    if isinstance(value, IntTupleLike):
        return True
    kind = getattr(value, "kind", None)
    entries = getattr(value, "entries", None)
    return isinstance(kind, str) and entries is not None and not isinstance(value, type)


def is_tensor(value: Any) -> bool:
    """Return whether ``value`` is a host or JIT tensor (``_te_kind == \"tensor\"``)."""
    return getattr(value, "_te_kind", None) == "tensor"


def is_pointer(value: Any) -> bool:
    """Return whether ``value`` is a host or JIT pointer (``_te_kind == \"pointer\"``)."""
    return getattr(value, "_te_kind", None) == "pointer"


def is_global_address(value: Any) -> bool:
    """Return whether ``value`` looks like a typed GM kernel argument."""
    if value is None or isinstance(value, (int, str, list, tuple)):
        return False
    if not getattr(value, "is_global_address", False):
        return False
    return callable(getattr(value, "to_ir", None))


__all__ = [
    "Coord",
    "CoordElement",
    "DType",
    "DTypeLike",
    "GlobalAddress",
    "IntLike",
    "IntTupleLike",
    "LayoutLike",
    "PointerLike",
    "ScalarLike",
    "Shape",
    "Stride",
    "TensorLike",
    "Tile",
    "TileElement",
    "TupleElement",
    "TupleLike",
    "is_dtype_like",
    "is_global_address",
    "is_int_tuple_like",
    "is_pointer",
    "is_tensor",
]
