# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Memory and pointer layer — Pointer, ViewEngine, and hardware memory factory functions.

Aligns with the snake-case ``asc::te`` pointer API (``make_mem_ptr<location::gm, ...>`` /
``make_mem_ptr<location::ub, ...>`` etc.) and its view-engine concept.
"""

from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from asc.language.core.dtype import DataType

from ._dispatch import emit, has_backend
from .dtype import DType, dtype_to_cpp

# -- AddressSpace --------------------------------------------------------------


class AddressSpace(Enum):
    """Memory address spaces matching Ascend C hardware hierarchy.

    Aligns with the asc::te location enum (location::gm / ub / l1 / l0a / l0b / l0c / bias /
    fixbuf / l0scalea / l0scaleb).
    """

    gm = "GM"
    ub = "UB"
    l1 = "L1"
    l0a = "L0A"
    l0b = "L0B"
    l0c = "L0C"
    bias = "BIAS"
    fixbuf = "FIXBUF"
    l0scalea = "L0ScaleA"
    l0scaleb = "L0ScaleB"

    def __str__(self):
        return self.value


# -- Pointer -------------------------------------------------------------------


class Pointer:
    """A hardware memory pointer carrying name (addr symbol), dtype, and engine.

    AscendC equivalent: the pointer value built by asc::te ``make_mem_ptr<location::*, T>``.
    The Pointer is used by ViewEngine to form a Tensor.
    """

    _te_kind = "pointer"

    def __init__(self, name: str, dtype: str | DataType | DType | None, engine: AddressSpace):
        self._name = name
        self._dtype: str = dtype_to_cpp(dtype)
        self._engine = engine if isinstance(engine, AddressSpace) else AddressSpace(str(engine))

    @property
    def name(self) -> str:
        """Host symbol or ``ENGINE:offset`` label for this pointer."""
        return self._name

    @property
    def dtype(self) -> str:
        """Canonical AscendC element spelling (for example ``half``)."""
        return self._dtype

    @property
    def engine(self) -> AddressSpace:
        """Hardware address space (GM, L1, L0A, …)."""
        return self._engine

    @property
    def engine_str(self) -> str:
        return self._engine.value

    @property
    def engine_name(self) -> str:
        return self._engine.value

    def __repr__(self):
        return f"Pointer({self._name}, dtype={self._dtype}, engine={self._engine.value})"


# -- ViewEngine ----------------------------------------------------------------


class ViewEngine:
    """Data view engine wrapping a Pointer.

    AscendC equivalent: the asc::te view-engine concept (the iterator a tensor
    begins from). The ViewEngine provides the Begin() method and carries the
    iterator type information (elementType, valueType, reference).
    """

    def __init__(self, ptr: Pointer):
        self._ptr = ptr

    @property
    def ptr(self) -> Pointer:
        return self._ptr

    @property
    def engine(self) -> AddressSpace:
        return self._ptr.engine

    @property
    def dtype(self) -> str:
        return self._ptr.dtype

    def begin(self):
        """Return the underlying pointer (Begin() equivalent).

        In the MLIR lowering, this resolves to the actual memory address.
        """
        return self._ptr

    def __repr__(self):
        return f"ViewEngine({self._ptr})"


# -- Hardware memory pointer factories -----------------------------------------

_ENGINE_BY_NAMED_FACTORY = {
    "make_gm_mem_ptr": AddressSpace.gm,
    "make_ub_mem_ptr": AddressSpace.ub,
    "make_l1_mem_ptr": AddressSpace.l1,
    "make_l0a_mem_ptr": AddressSpace.l0a,
    "make_l0b_mem_ptr": AddressSpace.l0b,
    "make_l0c_mem_ptr": AddressSpace.l0c,
    "make_bias_mem_ptr": AddressSpace.bias,
    "make_fixbuf_mem_ptr": AddressSpace.fixbuf,
    "make_l0scalea_mem_ptr": AddressSpace.l0scalea,
    "make_l0scaleb_mem_ptr": AddressSpace.l0scaleb,
}


def make_mem_ptr(first, second=None, third=None, *, engine: AddressSpace = AddressSpace.gm, dtype=None):
    """Construct a memory pointer: host descriptor, GM JIT pointer, or on-chip JIT pointer.

    Host GM: ``make_mem_ptr("sym", dtype=...)`` or ``make_gm_mem_ptr(...)``.
    JIT GM: ``make_mem_ptr(global_address_arg)``.
    JIT/host on-chip: ``make_mem_ptr(AddressSpace.l1, "half", 0)`` or ``make_local_mem_ptr(...)``.

    AscendC equivalent: make_mem_ptr<location::gm, dtype>(...) / make_mem_ptr<location::ub, dtype>(...) / etc.
    """
    if isinstance(first, AddressSpace):
        if second is None or third is None:
            raise TypeError("make_mem_ptr(engine, dtype, offset) requires three positional arguments")
        if not isinstance(third, int):
            raise TypeError("make_mem_ptr(engine, dtype, offset) requires an integer offset")
        return make_local_mem_ptr(first, second, third)

    name = first
    resolved_engine = second if isinstance(second, AddressSpace) else engine
    resolved_dtype = third if third is not None else (second if not isinstance(second, AddressSpace) else dtype)
    if resolved_dtype is None:
        resolved_dtype = dtype

    if has_backend():
        from asc.language.core.ir_value import GlobalAddress
        if isinstance(name, GlobalAddress):
            return emit("make_mem_ptr", name,
                        dtype=dtype_to_cpp(resolved_dtype) if resolved_dtype is not None else resolved_dtype)
        raise TypeError(f"make_mem_ptr({name!r}) cannot build a pointer inside @asc.jit. Use "
                        "make_mem_ptr(addr) with a GlobalAddress kernel parameter for GM, or "
                        "make_local_mem_ptr(engine, dtype, offset) for on-chip memory.")
    return Pointer(str(name), resolved_dtype, resolved_engine)


def make_local_mem_ptr(engine: AddressSpace, dtype: str | DataType | DType | None = "float", offset: int = 0):
    """Construct a local Tensor API memory pointer from location and byte offset.

    AscendC equivalent: make_mem_ptr<location::<engine>, dtype>(offset)
    """
    engine = engine if isinstance(engine, AddressSpace) else AddressSpace(str(engine))
    if has_backend():
        return emit("make_local_mem_ptr", engine, dtype_to_cpp(dtype), offset)
    return Pointer(f"{engine.value}:{offset}", dtype, engine)


def make_ptr(dtype: str | DataType | DType | None, *, engine: AddressSpace = AddressSpace.gm, addr=None,
             offset: int = 0, name: str | None = None):
    """CuTe-shaped alias: one factory for GM (``addr=``) and on-chip (``offset=``) pointers."""
    engine = engine if isinstance(engine, AddressSpace) else AddressSpace(str(engine))
    if engine == AddressSpace.gm:
        target = addr if addr is not None else name
        if target is None:
            raise TypeError("make_ptr(..., engine=AddressSpace.gm) requires addr= or name=")
        return make_mem_ptr(target, engine, dtype)
    return make_local_mem_ptr(engine, dtype, offset)


def _named_mem_ptr(caller: str, name: str, dtype: str | DataType | DType | None = "float") -> Pointer:
    engine = _ENGINE_BY_NAMED_FACTORY[caller]
    if has_backend():
        if engine is AddressSpace.gm:
            raise TypeError(f"{caller}({name!r}, ...) cannot build a pointer inside @asc.jit. "
                            "Use make_mem_ptr(addr).")
        raise TypeError(f"{caller}({name!r}, ...) cannot build a pointer inside @asc.jit. "
                        f"Use make_local_mem_ptr(te.AddressSpace.{engine.name.lower()}, dtype, offset).")
    return make_mem_ptr(name, engine, dtype)


def make_gm_mem_ptr(name: str, dtype: str | DataType | DType | None = "float") -> Pointer:
    """Host-only named GM pointer. Inside ``@asc.jit`` use ``make_mem_ptr(addr)``.

    AscendC equivalent: make_mem_ptr<location::gm>(iter)
    """
    return _named_mem_ptr("make_gm_mem_ptr", name, dtype)


def make_ub_mem_ptr(name: str, dtype: str | DataType | DType | None = "float") -> Pointer:
    """Host-only named UB pointer. Inside ``@asc.jit`` use ``make_local_mem_ptr``.

    AscendC equivalent: make_mem_ptr<location::ub>(iter)
    """
    return _named_mem_ptr("make_ub_mem_ptr", name, dtype)


def make_l1_mem_ptr(name: str, dtype: str | DataType | DType | None = "float") -> Pointer:
    """Host-only named L1 pointer. Inside ``@asc.jit`` use ``make_local_mem_ptr``.

    AscendC equivalent: make_mem_ptr<location::l1>(iter)
    """
    return _named_mem_ptr("make_l1_mem_ptr", name, dtype)


def make_l0a_mem_ptr(name: str, dtype: str | DataType | DType | None = "float") -> Pointer:
    """Host-only named L0A pointer (Cube input A).

    Inside ``@asc.jit`` use ``make_local_mem_ptr(AddressSpace.l0a, dtype, offset)``.
    AscendC equivalent: make_mem_ptr<location::l0a>(iter)
    """
    return _named_mem_ptr("make_l0a_mem_ptr", name, dtype)


def make_l0b_mem_ptr(name: str, dtype: str | DataType | DType | None = "float") -> Pointer:
    """Host-only named L0B pointer (Cube input B).

    Inside ``@asc.jit`` use ``make_local_mem_ptr(AddressSpace.l0b, dtype, offset)``.
    AscendC equivalent: make_mem_ptr<location::l0b>(iter)
    """
    return _named_mem_ptr("make_l0b_mem_ptr", name, dtype)


def make_l0c_mem_ptr(name: str, dtype: str | DataType | DType | None = "float") -> Pointer:
    """Host-only named L0C pointer (Cube accumulator).

    Inside ``@asc.jit`` use ``make_local_mem_ptr(AddressSpace.l0c, dtype, offset)``.
    AscendC equivalent: make_mem_ptr<location::l0c>(iter)
    """
    return _named_mem_ptr("make_l0c_mem_ptr", name, dtype)


def make_bias_mem_ptr(name: str, dtype: str | DataType | DType | None = "float") -> Pointer:
    """Host-only named BiasTable pointer.

    Inside ``@asc.jit`` use ``make_local_mem_ptr(AddressSpace.bias, dtype, offset)``.
    AscendC equivalent: make_mem_ptr<location::bias>(iter)
    """
    return _named_mem_ptr("make_bias_mem_ptr", name, dtype)


def make_fixbuf_mem_ptr(name: str, dtype: str | DataType | DType | None = "float") -> Pointer:
    """Host-only named Fixpipe Buffer pointer.

    Inside ``@asc.jit`` use ``make_local_mem_ptr(AddressSpace.fixbuf, dtype, offset)``.
    AscendC equivalent: make_mem_ptr<location::fixbuf>(iter)
    """
    return _named_mem_ptr("make_fixbuf_mem_ptr", name, dtype)


def make_l0scalea_mem_ptr(name: str, dtype: str | DataType | DType | None = "fp8_e4m3fn") -> Pointer:
    """Host-only named L0ScaleA pointer for the MX ScaleA path.

    Inside ``@asc.jit`` use ``make_local_mem_ptr(AddressSpace.l0scalea, dtype, offset)``.
    AscendC equivalent: make_mem_ptr<location::l0scalea>(iter)

    The devkit's ``l1_to_l0scalea`` copy static_asserts that its destination is
    ``location::l0scalea``, which is why this is its own address space rather
    than L0A: building the tensor on L0A reaches the route and then fails to
    compile.
    """
    return _named_mem_ptr("make_l0scalea_mem_ptr", name, dtype)


def make_l0scaleb_mem_ptr(name: str, dtype: str | DataType | DType | None = "fp8_e4m3fn") -> Pointer:
    """Host-only named L0ScaleB pointer; ``l1_to_l0scaleb`` asserts ``location::l0scaleb``."""
    return _named_mem_ptr("make_l0scaleb_mem_ptr", name, dtype)


# Deprecated aliases this module resolves on demand instead of binding. CANN
# 9.3.0 retires the PascalCase ``Engine`` member spelling in favour of
# ``engine``, so the alias stays reachable but must announce itself: an eager
# binding cannot warn, and a deprecation nobody sees is not a deprecation.
#
# Resolved through module __getattr__ (PEP 562), which means the name is absent
# from this module's namespace and every access takes the warning path. The
# name stays in __all__ so the contract table, the API index and the generators
# keep treating it as a documented legacy symbol rather than a removal.
_DEPRECATED_ALIASES = {"Engine": AddressSpace}


def __getattr__(name: str):
    """Resolve a deprecated alias, warning; reject anything else."""
    if name in _DEPRECATED_ALIASES:
        from asc.common.deprecation import DeprecationInfo, warn_deprecated
        from ._tensor_api_deprecated import AscTensorApiDeprecationWarning, get_deprecated_tensor_apis

        # Prefer the fields the installed headers record; fall back to the
        # local spelling when a devkit predates the snapshot.
        info = get_deprecated_tensor_apis().get(name) or DeprecationInfo(name, replacement="AddressSpace")
        warn_deprecated(info, stacklevel=2, category=AscTensorApiDeprecationWarning)
        return _DEPRECATED_ALIASES[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AddressSpace",
    "Engine",  # noqa: F822 - resolved by __getattr__ to preserve the deprecation warning
    "Pointer",
    "ViewEngine",
    "make_bias_mem_ptr",
    "make_fixbuf_mem_ptr",
    "make_l0scalea_mem_ptr",
    "make_l0scaleb_mem_ptr",
    "make_gm_mem_ptr",
    "make_l0a_mem_ptr",
    "make_l0b_mem_ptr",
    "make_l0c_mem_ptr",
    "make_l1_mem_ptr",
    "make_local_mem_ptr",
    "make_mem_ptr",
    "make_ptr",
    "make_ub_mem_ptr",
]
