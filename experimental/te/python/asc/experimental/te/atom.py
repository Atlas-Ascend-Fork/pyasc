# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Atom layer — CopyAtom, CopyTraits, MmadAtom, MmadTraits, and arch operation tags.

Aligns with the ``asc::te`` atom/trait concepts (copy/mmad traits, ``mmad_params``)
and the arch operation tags defined in arch/cube/copy_op.h, arch/cube/mmad_op.h,
arch/vector/copy_op.h, and utils/utils.h.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, IntEnum
from typing import Any, Optional

from ._arch import op_class_to_arch

# -- Enums (from asc-devkit utils/utils.h) ------------------------------------


class CacheMode(Enum):
    """L2 cache mode (mirrors the asc::te cache_mode enum)."""
    NORMAL = 0
    DISABLE = 4
    LAST = 5
    PERSISTENT = 6


class MmadType(Enum):
    """Mmad operation type."""
    NORMAL = 0
    MX = 1


class RoundMode(Enum):
    """Fixpipe quantization round mode."""
    DEFAULT = 0
    HYBRID = 1


class DualDstMode(Enum):
    """Fixpipe dual-destination mode."""
    DUAL_DST_DISABLE = 0
    DUAL_DST_SPLIT_M = 1
    DUAL_DST_SPLIT_N = 2


# -- Arch Operation Tags (Cube Copy Ops) ---------------------------------------


class _ArchOp:
    """Base class marker for arch operation tags."""

    def __repr__(self):
        return self.__class__.__name__


class CopyGM2L1(_ArchOp):
    """Copy from Global Memory (GM) to L1 Buffer."""


class CopyL12UB(_ArchOp):
    """Copy from L1 Buffer to Unified Buffer (UB)."""


class CopyL12L0A(_ArchOp):
    """Copy from L1 Buffer to L0A Buffer (Cube input A)."""


class CopyL12L0B(_ArchOp):
    """Copy from L1 Buffer to L0B Buffer (Cube input B)."""


class CopyL12L0ScaleA(_ArchOp):
    """Copy MX ScaleA from L1 to L0A (``ZZ <- ZZ``; no L0ScaleA address space yet)."""


class CopyL12L0ScaleB(_ArchOp):
    """Copy MX ScaleB from L1 to L0B (``NN <- NN``; no L0ScaleB address space yet)."""


class CopyL12FB(_ArchOp):
    """Copy from L1 to Fixpipe Buffer (``ui64 <- ui64`` only)."""


class CopyL12BT(_ArchOp):
    """Copy from L1 to BiasTable. The one widening DataCopy route (``f32 <- bf16 / f16 / f32``)."""


class CopyL0C2GM(_ArchOp):
    """Copy from L0C Buffer to Global Memory."""


class CopyL0C2UB(_ArchOp):
    """Copy from L0C Buffer to Unified Buffer."""


class CopyL0C2L1(_ArchOp):
    """Copy L0C accumulator back to L1 (``NZ <- NZ``)."""


# Vector Arch Copy Ops
class CopyGM2UB(_ArchOp):
    """Copy from GM to UB (vector arch)."""


class CopyUB2L1(_ArchOp):
    """Copy from UB to L1 (vector arch)."""


class CopyUB2GM(_ArchOp):
    """Copy from UB to GM (vector arch)."""


class CopyUB2UB(_ArchOp):
    """Copy between Unified Buffer (UB) tensors."""


# -- Copy Traits ---------------------------------------------------------------


class DataCopyTrait:
    """Default copy trait for GM/L1/UB data transfer.

    AscendC equivalent: DataCopyTrait / DEFAULT_DATA_COPY_TRAIT
    """

    def __repr__(self):
        return "DataCopyTrait()"


@dataclass(frozen=True)
class LoadDataTrait:
    """Trait for L1→L0A/L0B LoadData operations.

    AscendC equivalent: LoadDataTrait(transposed=...)

    Attributes:
        transposed: Whether transpose is applied. Typically derived from
                    source/destination format combination.
    """

    transposed: bool = False


@dataclass(frozen=True)
class FixpipeTrait:
    """Trait for L0C→GM/UB/L1 output-copy operations.

    AscendC equivalent: FixpipeTrait(roundMode, enableRelu, enableChannelSplit, dualDstCtl)

    Attributes:
        round_mode: Quantization round mode.
        enable_relu: Whether ReLU is enabled.
        enable_channel_split: Whether channel split is enabled.
        dual_dst_ctl: Dual-destination mode.
    """

    round_mode: RoundMode = RoundMode.DEFAULT
    enable_relu: bool = False
    enable_channel_split: bool = False
    dual_dst_ctl: DualDstMode = DualDstMode.DUAL_DST_DISABLE


@dataclass(frozen=True)
class GmToUbParams:
    """Runtime parameters for a GM-to-UB copy.

    AscendC equivalent: ``gm_to_ub_params`` (arch/vector/vector_copy_op.h), the
    parameter struct ``copy_gm_to_ub`` takes: the left and right padding counts
    in elements and whether the padding is filled with a constant.

    Attributes:
        left_padding_count: Padding elements inserted before each block, 0..255.
        right_padding_count: Padding elements inserted after each block, 0..255.
        enable_constant_pad: Fill the padding with a constant rather than
            leaving it untouched.
    """

    left_padding_count: int = 0
    right_padding_count: int = 0
    enable_constant_pad: bool = True

    def __post_init__(self) -> None:
        for name in ("left_padding_count", "right_padding_count"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"GmToUbParams: {name} must be an int (uint8), got {type(value).__name__}")
            if not 0 <= value <= 0xFF:
                raise ValueError(f"GmToUbParams: {name} must be in 0..255, got {value!r}")
        if not isinstance(self.enable_constant_pad, bool):
            raise TypeError("GmToUbParams: enable_constant_pad must be a bool, got "
                            f"{type(self.enable_constant_pad).__name__}")


class UnitFlagMode(IntEnum):
    """``asc::te::unit_flag_mode`` (utils/utils.h).

    The enumeration is not contiguous: ``disable`` is 0 and the two enabled
    modes are 2 and 3, so 1 is not a mode. Upstream states the requirement in
    ``debug_check_unit_flag`` - "unitFlag must be %u, %u, or %u" - and asserts
    it for mmad and for every l0c_to_* copy, so a value outside the three is a
    mistake rather than a mode te does not know about.
    """

    disable = 0
    enable_keep = 2
    enable_update = 3


_UNIT_FLAG_VALUES = frozenset(int(mode) for mode in UnitFlagMode)


def _check_unit_flag(name: str, value) -> int:
    """Accept a ``UnitFlagMode`` or one of its three ints; reject anything else."""
    raw = int(value)
    if raw not in _UNIT_FLAG_VALUES:
        allowed = ", ".join(f"{int(mode)} ({mode.name})" for mode in UnitFlagMode)
        raise ValueError(f"{name}: unit_flag must be one of {allowed}; got {value!r}")
    return raw


def _check_sub_block_id(name: str, value) -> int:
    """``l0c_to_ub_params::sub_block_id`` is a uint8, not a flag.

    ``bool`` stays acceptable because it is the same 0/1 this field always
    meant; what changes is that a genuine integer above 1 is carried through
    instead of being collapsed to 1 by a bool parameter.
    """
    if not isinstance(value, int):
        raise TypeError(f"{name}: sub_block_id must be an int (uint8), got {type(value).__name__}")
    if not 0 <= value <= 0xFF:
        raise ValueError(f"{name}: sub_block_id must be in 0..255, got {value!r}")
    return int(value)


@dataclass(frozen=True)
class FixpipeParams:
    """Runtime parameters for Fixpipe operations.

    AscendC equivalent: ``l0c_to_*_params{unit_flag_mode unit_flag, uint8_t
    sub_block_id}`` (arch/cube/cube_copy_op.h).

    Attributes:
        unit_flag: One of :class:`UnitFlagMode` (or its int).
        sub_block_id: The AIV sub-block the copy writes, 0..255. Upstream
            declares this ``uint8_t``; modelling it as a flag folded every
            non-zero value to 1.
    """

    unit_flag: int = int(UnitFlagMode.disable)
    sub_block_id: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "unit_flag", _check_unit_flag("FixpipeParams", self.unit_flag))
        object.__setattr__(self, "sub_block_id", _check_sub_block_id("FixpipeParams", self.sub_block_id))


# -- CopyTraits / CopyAtom -----------------------------------------------------


class CopyTraits:
    """Traits parameterizing a CopyAtom with a specific hardware operation and traits.

    AscendC equivalent: CopyTraits<CopyOperation, CopyOpArgs...>

    Usage:
        traits = CopyTraits(CopyGM2L1(), DataCopyTrait())
        atom = CopyAtom(traits)
    """

    def __init__(self, op: Any, *args: Any) -> None:
        self.op = op
        self.args = args

    @property
    def arch(self) -> str:
        return _infer_arch_name(self.op)

    def __repr__(self) -> str:
        args_str = ", ".join(str(a) for a in self.args) if self.args else ""
        return f"CopyTraits({self.op}{', ' + args_str if args_str else ''})"


class CopyAtom:
    """A CopyAtom binds a Copy operation with specific traits.

    AscendC equivalent: CopyAtom<CopyTraits<CopyOperation, Args...>>

    Usage:
        atom = make_copy(CopyGM2L1(), DataCopyTrait())
        copy(atom, dst, src)
    """

    def __init__(self, traits_or_op: Optional["CopyTraits"] = None, *, arch: Optional[str] = None,
                 params: Any = None) -> None:
        if isinstance(traits_or_op, CopyTraits):
            self.traits: Any = traits_or_op
            self._arch = arch or traits_or_op.arch
        else:
            self.traits = traits_or_op
            self._arch = arch or "GM2L1"
        self.params = params

    @property
    def arch(self) -> str:
        return self._arch

    def with_params(self, params) -> "CopyAtom":
        """Return a new CopyAtom with runtime params bound (e.g. FixpipeParams)."""
        return CopyAtom(self.traits, arch=self._arch, params=params)

    def __repr__(self) -> str:
        return f"CopyAtom(arch={self._arch}, traits={self.traits})"


# -- Mmad Arch Operation Tags --------------------------------------------------


class MmadOperation(_ArchOp):
    """Mmad operation tag (matrix multiply-accumulate on Cube unit)."""


class MmadTraitDefault:
    """Default Mmad trait.

    AscendC equivalent: MmadTraitDefault (from arch/cube/mmad_op.h)
    """

    def __repr__(self):
        return "MmadTraitDefault()"


# -- MmadTrait (full config from asc-devkit utils.h) ---------------------------


@dataclass(frozen=True)
class MmadTrait:
    """Full Mmad trait with low-level Cube configuration.

    AscendC equivalent: MmadTrait(fmOffset, kDirectionAlign, cmatrixSource, disableGemv, mmadType)

    Attributes:
        fm_offset: Feature map offset.
        k_direction_align: Whether K-dimension alignment is enabled.
        cmatrix_source: Whether C-matrix is used as source operand.
        disable_gemv: Whether GEMV mode is disabled.
        mmad_type: NORMAL or MX.
    """

    fm_offset: int = 0
    k_direction_align: bool = False
    cmatrix_source: bool = False
    disable_gemv: bool = True
    mmad_type: MmadType = MmadType.NORMAL


# -- MmadParams / MmadTraits / MmadAtom ----------------------------------------


@dataclass(frozen=True)
class MmadParams:
    """Parameters for Mmad operation.

    Native equivalent: ``asc::te::mmad_params(m, n, k, unit_flag, init_with_zero)``.
    Dimensions may be static integers or runtime kernel integers in [0, 4095].
    Zero makes the native operation a no-op. Runtime values must respect the
    on-chip layouts and storage reserved by the kernel.

    Attributes:
        m: Matrix M dimension.
        n: Matrix N dimension.
        k: Matrix K dimension.
        unit_flag: Unit flag for parallelism control.
        cmatrix_init_val: Whether to initialize the C matrix accumulator.
    """

    m: int = 16
    n: int = 16
    k: int = 16
    unit_flag: int = int(UnitFlagMode.disable)
    cmatrix_init_val: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "unit_flag", _check_unit_flag("MmadParams", self.unit_flag))
        from .core import _is_trace_int
        for name in ("m", "n", "k"):
            value = getattr(self, name)
            if _is_trace_int(value):
                continue
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"MmadParams.{name} must be an integer or a runtime kernel integer")
            if not 0 <= value <= 4095:
                raise ValueError(f"MmadParams.{name} must be in [0, 4095], got {value}")


class MmadTraits:
    """Traits parameterizing an MmadAtom with a specific hardware operation and traits.

    AscendC equivalent: MmadTraits<MmadOperation, Args...>

    Usage:
        traits = MmadTraits(MmadOperation(), MmadTraitDefault())
        atom = MmadAtom(traits)
    """

    def __init__(self, op: Any, *args: Any) -> None:
        self.op = op
        self.args = args

    @property
    def arch(self) -> str:
        return _infer_arch_name(self.op)

    def __repr__(self) -> str:
        args_str = ", ".join(str(a) for a in self.args) if self.args else ""
        return f"MmadTraits({self.op}{', ' + args_str if args_str else ''})"


class MmadAtom:
    """An MmadAtom binds an Mmad operation with specific traits and params.

    AscendC equivalent: MmadAtom<MmadTraits<MmadOperation, Args...>>

    Usage:
        atom = make_mmad(MmadOperation(), MmadTraitDefault())
        atom = atom.with_mmad(m=16, n=16, k=16)
        mmad(atom, c, a, b, bias=None, params=MmadParams(...))
    """

    def __init__(self, traits_or_op: Optional["MmadTraits"] = None, *, arch: Optional[str] = None,
                 params: Optional[MmadParams] = None) -> None:
        if isinstance(traits_or_op, MmadTraits):
            self.traits: Any = traits_or_op
            self._arch = arch or traits_or_op.arch
        else:
            self.traits = traits_or_op
            self._arch = arch or "MmadOperation"
        self.params = params or MmadParams()

    @property
    def arch(self) -> str:
        return self._arch

    def with_params(self, params: MmadParams) -> "MmadAtom":
        """Return a new MmadAtom with the given MmadParams (immutable; CuTe ``Atom.with_``)."""
        return MmadAtom(self.traits, arch=self._arch, params=params)

    def with_mmad(self, **kwargs) -> "MmadAtom":
        """Return a new MmadAtom with ``MmadParams(**kwargs)``.

        Equivalent to binding params on the atom (CuTe ``Atom.with_``).
        """
        return MmadAtom(self.traits, arch=self._arch, params=MmadParams(**kwargs))

    def __repr__(self):
        return f"MmadAtom(arch={self._arch}, traits={self.traits}, params={self.params})"


# -- Internal helpers ----------------------------------------------------------


def _infer_arch_name(op) -> str:
    """Infer the short arch name from an _ArchOp instance/class or string."""
    if isinstance(op, str):
        return op
    name = op.__name__ if isinstance(op, type) else type(op).__name__
    return op_class_to_arch(name)


__all__ = [
    "CacheMode",
    "CopyAtom",
    "CopyGM2L1",
    "CopyGM2UB",
    "CopyL0C2GM",
    "CopyL0C2L1",
    "CopyL0C2UB",
    "CopyL12BT",
    "CopyL12FB",
    "CopyL12L0A",
    "CopyL12L0B",
    "CopyL12L0ScaleA",
    "CopyL12L0ScaleB",
    "CopyL12UB",
    "CopyTraits",
    "CopyUB2GM",
    "CopyUB2L1",
    "CopyUB2UB",
    "DataCopyTrait",
    "DualDstMode",
    "FixpipeParams",
    "FixpipeTrait",
    "LoadDataTrait",
    "MmadAtom",
    "MmadOperation",
    "MmadParams",
    "MmadTrait",
    "MmadTraitDefault",
    "MmadTraits",
    "MmadType",
    "RoundMode",
]
