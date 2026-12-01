# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Arch-level control interfaces of ``asc::te``.

These mirror ``tensor_api/arch/``: the DMA atomic modes, the DCache controls,
the GM-to-UB padding value, and the Cube L1 fill. All of them are *statement*
interfaces - they configure hardware state or write registers and return nothing
- so they take no layouts and produce no trace values.

They are the Tensor API replacement for the Ascend C C API calls of the same
shape (``asc_set_atomic_add_*``, ``asc_disable_dma_atomic``,
``asc_set_copy_pad_val``, ``asc_fill_l1``, ``asc_dcci_*``,
``asc_dci``). Generated kernels must reach the ``asc::te`` spelling; the C API
form is rejected by the native-source contract.
"""

from enum import Enum

from ._dispatch import emit
from .dtype import dtype_to_cpp

# ``set_atomic_add`` / ``set_atomic_max`` / ``set_atomic_min`` dispatch on the
# element type through ``detail::dma_atomic_dispatch<T>``, which has no primary
# definition: an unsupported T is a compile error inside the header rather than
# a diagnosable Python error. Reject it here instead, with the header's own list.
_ATOMIC_DTYPES = frozenset({"int8_t", "int16_t", "int32_t", "half", "bfloat16_t", "float"})

# ``set_copy_pad_val`` static_asserts this set (arch/vector/set_copy_pad_val_impl.h).
_PAD_VALUE_DTYPES = frozenset({
    "int8_t",
    "uint8_t",
    "int16_t",
    "uint16_t",
    "half",
    "bfloat16_t",
    "int32_t",
    "uint32_t",
    "float",
})

# ``fill`` static_asserts this set (arch/cube/data_fill/data_fill_impl.h) and
# requires the destination to live in L1.
_FILL_DTYPES = frozenset({
    "half",
    "bfloat16_t",
    "int16_t",
    "uint16_t",
    "int32_t",
    "uint32_t",
    "float",
})


class AtomicKind(Enum):
    """Reduction a subsequent supported DMA transfer to GM performs."""

    ADD = "set_atomic_add"
    MAX = "set_atomic_max"
    MIN = "set_atomic_min"


class CleanTarget(Enum):
    """DCache domain of :func:`datacache_clean_and_invalid` (``clean_target``)."""

    ALL = "all"
    UB = "ub"
    GM = "gm"
    ATOMIC = "atomic"


def _atomic_cpp(dtype) -> str:
    cpp = dtype_to_cpp(dtype)
    if cpp not in _ATOMIC_DTYPES:
        allowed = ", ".join(sorted(_ATOMIC_DTYPES))
        raise ValueError(f"DMA atomic does not support {cpp!r}; supported element types are {allowed}")
    return cpp


def set_atomic_add(dtype):
    """Enable atomic addition for subsequent supported DMA transfers to GM.

    ``asc::te::set_atomic_add<T>()``. ``dtype`` names the element type of the
    following transfer; supported are int8/int16/int32, half, bfloat16 and
    float. The mode stays enabled until :func:`disable_dma_atomic` or the next
    ``set_atomic_*`` call.
    """
    emit("set_dma_atomic", AtomicKind.ADD, _atomic_cpp(dtype))


def set_atomic_max(dtype):
    """Enable atomic maximum for subsequent supported DMA transfers to GM."""
    emit("set_dma_atomic", AtomicKind.MAX, _atomic_cpp(dtype))


def set_atomic_min(dtype):
    """Enable atomic minimum for subsequent supported DMA transfers to GM."""
    emit("set_dma_atomic", AtomicKind.MIN, _atomic_cpp(dtype))


def disable_dma_atomic():
    """Disable DMA atomic mode.

    ``asc::te::disable_dma_atomic``. This does not wait for transfer
    completion; synchronize the write pipeline separately when the result must be
    visible.
    """
    emit("disable_dma_atomic")


def datacache_clean_and_invalid(target=CleanTarget.ALL):
    """Clean and invalidate DCache lines in the selected domain.

    ``asc::te::datacache_clean_and_invalid(clean_target)``. ``ALL`` refreshes
    every valid line, ``UB`` / ``GM`` the lines covering Unified Buffer or Global
    Memory addresses, and ``ATOMIC`` the lines related to scalar atomics. Use it
    after a scalar (non-DMA) write that other cores or a subsequent DMA must
    observe.
    """
    if not isinstance(target, CleanTarget):
        raise TypeError("datacache_clean_and_invalid expects a te.CleanTarget")
    emit("datacache_clean_and_invalid", target)


def datacache_clean():
    """Invalidate the whole DCache without writing back dirty lines.

    ``asc::te::datacache_clean``. Use it before reading a buffer another core
    wrote, so no stale line is served from this core's cache.
    """
    emit("datacache_clean")


def set_copy_pad_val(dtype, value):
    """Set the constant used to fill padding on subsequent GM-to-UB copies.

    ``asc::te::set_copy_pad_val<T>(T)``. ``dtype`` fixes the template argument
    and therefore the width and interpretation of the constant; ``value`` is a
    host-side literal converted to it. Pair it with
    :class:`~asc.experimental.te.atom.GmToUbParams` and
    ``enable_constant_pad=True`` - the parameter only turns constant padding on,
    this sets what the constant is.

    Supported element types are int8/uint8, int16/uint16, int32/uint32, half,
    bfloat16 and float.
    """
    cpp = dtype_to_cpp(dtype)
    if cpp not in _PAD_VALUE_DTYPES:
        allowed = ", ".join(sorted(_PAD_VALUE_DTYPES))
        raise ValueError(f"the GM-to-UB padding value does not support {cpp!r}; supported are {allowed}")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("set_copy_pad_val expects a numeric literal for value")
    emit("set_copy_pad_val", cpp, value)


class FillParams:
    """Physical L1 fill configuration (``asc::te::fill_params<T>``).

    Attributes:
        repeat_times: Number of repeats; 0 is the header default.
        block_num: Physical blocks written per repeat.
        dst_gap: Blocks skipped between repeats.
        init_value: Value written to every selected block.
    """

    __slots__ = ("repeat_times", "block_num", "dst_gap", "init_value")

    def __init__(self, repeat_times=0, block_num=0, dst_gap=0, init_value=0):
        for name, value, maximum in (("repeat_times", repeat_times, 0xFFFF), ("block_num", block_num, 0xFFFF),
                                     ("dst_gap", dst_gap, 0xFFFF)):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"FillParams: {name} must be an int (uint16), got {type(value).__name__}")
            if not 0 <= value <= maximum:
                raise ValueError(f"FillParams: {name} must be in 0..{maximum}, got {value!r}")
            object.__setattr__(self, name, value)
        if isinstance(init_value, bool) or not isinstance(init_value, (int, float)):
            raise TypeError("FillParams: init_value must be a numeric literal")
        object.__setattr__(self, "init_value", init_value)

    def __repr__(self):
        return (f"FillParams(repeat_times={self.repeat_times}, block_num={self.block_num}, "
                f"dst_gap={self.dst_gap}, init_value={self.init_value!r})")


def fill(dst, value):
    """Fill an L1 tensor on the AIC with a scalar or a physical-block pattern.

    ``asc::te::fill``. ``dst`` is a local (L1) tensor on the Cube core; ``value``
    is either a numeric literal - filling every element - or a
    :class:`FillParams` describing repeats, block counts and the gap between
    them. The element type comes from ``dst`` and must be one of half, bfloat16,
    int16/uint16, int32/uint32 or float.

    This is the Cube L1 initializer, distinct from the register-level
    ``asc::te::experimental::fill`` that refills a ``reg_tensor`` inside a VF.
    """
    from .typing import is_tensor

    if not is_tensor(dst):
        raise TypeError("fill expects a te tensor destination (a local L1 tensor)")
    cpp = getattr(dst, "dtype", None)
    if cpp is not None and cpp not in _FILL_DTYPES:
        allowed = ", ".join(sorted(_FILL_DTYPES))
        raise ValueError(f"fill does not support {cpp!r}; supported element types are {allowed}")
    if isinstance(value, FillParams):
        emit("fill_params", dst, value)
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("fill expects a numeric literal or te.FillParams")
    emit("fill", dst, value)


__all__ = [
    "AtomicKind",
    "CleanTarget",
    "FillParams",
    "set_atomic_add",
    "set_atomic_max",
    "set_atomic_min",
    "disable_dma_atomic",
    "datacache_clean_and_invalid",
    "datacache_clean",
    "set_copy_pad_val",
    "fill",
]
