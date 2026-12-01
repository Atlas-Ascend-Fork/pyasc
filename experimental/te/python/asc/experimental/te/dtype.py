# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Tensor API view over the project-wide dtype registry (``asc.language.core.dtype``).

The shared registry lists every hardware element type. This module keeps the
Tensor API subset: the names ``as_dtype`` accepts. Aliases such as ``"f16"`` /
``"half"`` / ``"float16"`` resolve to one ``DType``; unknown names raise
``ValueError``. Registered types this API does not lower (``float64``,
``int1``, ``void``, ``fp4x2_e1m2``) are rejected here, not by a flag on the
shared type.

The shared class is ``asc.language.core.dtype.DataType``. ``te.DType`` is that class, so
``te.DType("float64")`` interns successfully. ``as_dtype`` (and ``T``,
``LayoutTrait``, the ``make_*_mem_ptr`` factories) applies the Tensor API
subset.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ...language.core.dtype import DataType, _CANONICAL, as_dtype as _as_dtype

# Extension spelling. The shared class stays ``DataType``.
DType = DataType


class T:
    """FlyDSL-style dtype aliases over the Tensor API subset.

    ``T.f16 is T.half``; every alias is also flattened onto the
    ``asc.experimental.te`` package (``te.f16 is T.f16``), PyTorch/Triton-style.
    """

    if TYPE_CHECKING:
        # Static mirror of the registry-driven attributes populated below, so
        # IDEs and type checkers resolve ``T.f16`` & co. — the same trick
        # TileLang's language/dtypes.py uses for its dtype constants. Entries
        # follow the Tensor API subset key order exactly (``T.float`` is
        # kept here: grouped access cannot shadow the builtin).
        # test_dtype.py::test_static_dtype_declarations_match_registry locks
        # this block against the live TENSOR registry keys, order included.
        int8: DType
        int8_t: DType
        i8: DType
        bool_: DType
        int16: DType
        int16_t: DType
        i16: DType
        int32: DType
        int32_t: DType
        i32: DType
        int_: DType
        int64: DType
        int64_t: DType
        i64: DType
        uint8: DType
        uint8_t: DType
        u8: DType
        uint16: DType
        uint16_t: DType
        u16: DType
        uint32: DType
        uint32_t: DType
        u32: DType
        uint64: DType
        uint64_t: DType
        u64: DType
        float16: DType
        half: DType
        f16: DType
        bfloat16: DType
        bfloat16_t: DType
        bf16: DType
        float32: DType
        float: DType
        f32: DType
        float_: DType
        int4: DType
        int4b_t: DType
        i4: DType
        fp8_e4m3fn: DType
        fp8_e4m3fn_t: DType
        float8_e4m3fn: DType
        float8_e4m3fn_t: DType
        float8_e4m3_t: DType
        fp8_e5m2: DType
        fp8_e5m2_t: DType
        float8_e5m2: DType
        float8_e5m2_t: DType
        fp8_e8m0: DType
        fp8_e8m0_t: DType
        fp8: DType
        float8_e8m0_t: DType
        hifloat8: DType
        hifloat8_t: DType
        hif8: DType
        fp4: DType
        fp4x2_e2m1_t: DType
        f4: DType
        fp4x2_e2m1: DType
        float4_e2m1x2_t: DType


# Canonical names this API lowers. The shared registry also holds types this
# list omits (``void``, ``int1``, ``float64``, ``fp4x2_e1m2``).
_TENSOR_NAMES: tuple[str, ...] = (
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "float16",
    "bfloat16",
    "float32",
    "int4",
    "fp8_e4m3fn",
    "fp8_e5m2",
    "fp8_e8m0",
    "hifloat8",
    "fp4",
)
_TENSOR_DTYPES: tuple[DType, ...] = tuple(_CANONICAL[name] for name in _TENSOR_NAMES)

for _dt in _TENSOR_DTYPES:
    for _key in _dt.keys:
        setattr(T, _key, _dt)


def _tensor_spec(dt: DType) -> tuple[str, int, int, str, tuple[str, ...]]:
    """Project a registry entry to the historical te spec shape.

    Tensor API types are fully specified: they always carry an AscendC
    spelling, a width, a C0 element count, and an MLIR spelling.
    """
    if dt.cpp is None or dt.width_bits is None or dt.c0_element is None or dt.mlir is None:
        raise RuntimeError(
            f"Tensor API dtype {dt.name!r} is not fully specified in the asc.language.core.dtype registry")
    return (dt.cpp, dt.width_bits, dt.c0_element, dt.mlir, (dt.cpp, dt.name, *dt.aliases))


# Historical te spec shape: (canonical C++ name, width_bits, c0_element, MLIR spelling, aliases).
_SPECS: tuple[tuple[str, int, int, str, tuple[str, ...]], ...] = tuple(_tensor_spec(dt) for dt in _TENSOR_DTYPES)

# alias/C++ spelling -> canonical C++ name; MLIR spelling -> DType; alias -> MLIR spelling.
_DTYPE_TO_CPP: dict[str, str] = {alias: spec[0] for spec in _SPECS for alias in spec[4]}
_MLIR_TO_DTYPE: dict[str, DType] = {spec[3]: dt for spec, dt in zip(_SPECS, _TENSOR_DTYPES)}
_DTYPE_TO_MLIR: dict[str, str] = {alias: spec[3] for spec in _SPECS for alias in spec[4]}


def as_dtype(dtype: Any) -> DType:
    """Return the interned ``DType`` for a name, alias, or ``DType``.

    ``as_dtype("f16") is T.f16``. A ``DType`` is re-interned by ``name`` so a
    hand-built instance cannot smuggle an unknown spelling. Language
    ``DataType`` objects are accepted via ``.name`` — they are the same
    registry instances. Unknown names raise ``ValueError``. Names the shared
    registry knows but this API does not lower (e.g. ``float64``) raise
    ``ValueError`` too.
    """
    dt = _as_dtype(dtype)
    if dt.name not in _TENSOR_NAMES:
        raise ValueError(f"dtype {dt.name!r} is not supported by the Tensor API")
    return dt


def dtype_to_cpp(dtype: Any) -> str:
    """Map a dtype (``DType``, alias string, ``DataType``, or ``None``) to C++.

    ``None`` falls back to float32 (``"float"``). Unknown names raise
    ``ValueError``.
    """
    if dtype is None:
        dtype = "float"
    cpp = as_dtype(dtype).cpp
    if cpp is None:
        raise RuntimeError(f"Tensor API dtype {as_dtype(dtype).name!r} has no AscendC spelling")
    return cpp


def dtype_from_mlir(elem: Any) -> DType:
    """Map an MLIR element type (or its spelling) back to the interned ``DType``."""
    spelling = elem if isinstance(elem, str) else str(elem)
    found = _MLIR_TO_DTYPE.get(spelling)
    if found is None:
        raise ValueError(f"unknown MLIR element type {elem!r}")
    return found


__all__ = [
    "DType",
    "T",
    "as_dtype",
]
