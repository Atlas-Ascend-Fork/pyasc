# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Algorithm layer — Copy, Mmad, and specialized data movement operations.

Aligns with the snake-case ``asc::te`` actions ``copy`` / ``mmad`` and the
``make_copy`` / ``make_mmad`` atom factories (per-route atom types such as
``copy_gm_to_l1``, ``copy_l1_to_l0a``, ``copy_l0c_to_gm``).
"""

from __future__ import annotations

from typing import Optional, Union

from ._arch import op_class_to_arch
from ._dispatch import emit, has_backend
from ._routes import _pattern, check_copy_route, check_mmad_route, infer_copy_operation, trait_kind_for_arch
from .atom import (CopyAtom, CopyGM2L1, CopyL0C2GM, CopyL0C2UB, CopyL12BT, CopyL12FB, CopyTraits, DataCopyTrait,
                   FixpipeParams, FixpipeTrait, LoadDataTrait, MmadAtom, MmadOperation, MmadParams, MmadTraits, _ArchOp,
                   _infer_arch_name)
from .core import zero_coord
from .errors import UnsupportedFeatureError
from .tensor import LocalTensor
from .typing import is_int_tuple_like, is_tensor

# -- Copy API ------------------------------------------------------------------


def add(dst: LocalTensor, lhs: LocalTensor, rhs: LocalTensor) -> None:
    """Add matching dense f16/f32 UB tensors on a 3510 AIV (destination first).

    Direct, static, 32-byte-aligned UB views are required. Exact in-place
    computation is supported; partial overlap is rejected. Reserve each UB
    extent rounded up to 32 bytes. Pipeline synchronization is explicit.
    """
    emit("add", dst, lhs, rhs)


def mul(dst: LocalTensor, lhs: LocalTensor, rhs: LocalTensor) -> None:
    """Multiply dense UB tensors under the same contract as :func:`add`."""
    emit("mul", dst, lhs, rhs)


def sub(dst: LocalTensor, lhs: LocalTensor, rhs: LocalTensor) -> None:
    """Subtract dense UB tensors under the same contract as :func:`add`."""
    emit("sub", dst, lhs, rhs)


def div(dst: LocalTensor, lhs: LocalTensor, rhs: LocalTensor) -> None:
    """Divide dense UB tensors under the same contract as :func:`add`.

    The quotient is accurate to one ULP of the correctly rounded result, but is
    not guaranteed to be correctly rounded: on the dav-3510 Model, f32 division
    was one ULP off for 9% of measured elements and f16 agreed exactly. Special
    values are outside what the numerical tests establish.
    """
    emit("div", dst, lhs, rhs)


def max(dst: LocalTensor, lhs: LocalTensor, rhs: LocalTensor) -> None:
    """Elementwise maximum of dense UB tensors under the same contract as :func:`add`."""
    emit("max", dst, lhs, rhs)


def min(dst: LocalTensor, lhs: LocalTensor, rhs: LocalTensor) -> None:
    """Elementwise minimum of dense UB tensors under the same contract as :func:`add`."""
    emit("min", dst, lhs, rhs)


# -- Unary elementwise ----------------------------------------------------------
#
# Same destination-first, dense static UB view contract as add/mul, with one
# input. The element type set each one accepts comes from the devkit's
# ``reg_utils.h`` ``supports_*_v`` traits, which the VF body enforces through
# the register expression it instantiates.


def abs_(dst: LocalTensor, src: LocalTensor) -> None:
    """Absolute value, elementwise, under the same contract as :func:`add`.

    Supported element types: int8, int16, half, int32, float.
    """
    emit("abs", dst, src)


def neg(dst: LocalTensor, src: LocalTensor) -> None:
    """Negation, elementwise, under the same contract as :func:`add`.

    Supported element types: int8, int16, half, int32, float.
    """
    emit("neg", dst, src)


def relu(dst: LocalTensor, src: LocalTensor) -> None:
    """ReLU (``max(x, 0)``), elementwise, under the same contract as :func:`add`.

    Supported element types: half, int32, float.
    """
    emit("relu", dst, src)


def exp(dst: LocalTensor, src: LocalTensor) -> None:
    """Base-e exponential, elementwise, under the same contract as :func:`add`.

    Supported element types: half, float.
    """
    emit("exp", dst, src)


def ln(dst: LocalTensor, src: LocalTensor) -> None:
    """Natural logarithm, elementwise, under the same contract as :func:`add`.

    Supported element types: half, float.
    """
    emit("ln", dst, src)


def log(dst: LocalTensor, src: LocalTensor) -> None:
    """Base-10 logarithm, elementwise, under the same contract as :func:`add`.

    Supported element types: half, float.
    """
    emit("log", dst, src)


def log2(dst: LocalTensor, src: LocalTensor) -> None:
    """Base-2 logarithm, elementwise, under the same contract as :func:`add`.

    Supported element types: half, float.
    """
    emit("log2", dst, src)


def sqrt(dst: LocalTensor, src: LocalTensor) -> None:
    """Square root, elementwise, under the same contract as :func:`add`.

    Supported element types: half, float.
    """
    emit("sqrt", dst, src)


def log10(dst: LocalTensor, src: LocalTensor) -> None:
    """Base-10 logarithm, elementwise, under the same contract as :func:`add`.

    Supported element types: half, float.
    """
    emit("log10", dst, src)


def trunc(dst: LocalTensor, src: LocalTensor) -> None:
    """Fractional-part truncation, elementwise, under the same contract as :func:`add`.

    Drops the fractional part of each element (round toward zero) without
    changing the element type. Supported element types: half, bfloat16, float.
    """
    emit("trunc", dst, src)


def abs_diff(dst: LocalTensor, lhs: LocalTensor, rhs: LocalTensor) -> None:
    """Absolute difference, elementwise, under the same contract as :func:`add`.

    ``|lhs - rhs|`` as a register expression. Supported element types: half,
    float.
    """
    emit("abs_diff", dst, lhs, rhs)


# -- Bitwise -------------------------------------------------------------------
#
# `logical_compute.h` declares these as register *operators* over reg_tensor
# rather than as named functions, so te names them explicitly: `not` is a Python
# keyword and `and`/`or` cannot be identifiers. The binary three are
# integer-only upstream (`supports_and_v` / `supports_or_v` / `supports_xor_v`
# exclude half and float), while `bitwise_not` follows `supports_not_v`, which
# also admits half and float.


def bitwise_not(dst: LocalTensor, src: LocalTensor) -> None:
    """Bitwise complement, elementwise, under the same contract as :func:`add`.

    Supported element types: bool, int8, uint8, int16, uint16, half, int32,
    uint32, float.
    """
    emit("bitwise_not", dst, src)


# -- Accumulator composites ----------------------------------------------------
#
# `madd` / `mula` fold their sources into the destination register rather than
# producing a fresh value, so `dst` is an input as well as an output: the
# kernel must have written something meaningful into it first, and the lanes the
# hardware accumulates are selected by `dst`, not by either source.


def madd(dst: LocalTensor, src0: LocalTensor, src1: LocalTensor) -> None:
    """``dst = dst * src0 + src1``, elementwise, accumulating in place.

    The destination is both an input and an output. Supported element types:
    half, bfloat16, float.
    """
    emit("madd", dst, src0, src1)


def mula(dst: LocalTensor, src0: LocalTensor, src1: LocalTensor) -> None:
    """``dst = dst + src0 * src1``, elementwise, accumulating in place.

    The destination is both an input and an output. Supported element types:
    int16, uint16, half, bfloat16, int32, uint32, float.
    """
    emit("mula", dst, src0, src1)


def bitwise_and(dst: LocalTensor, lhs: LocalTensor, rhs: LocalTensor) -> None:
    """Bitwise AND, elementwise, under the same contract as :func:`add`.

    Supported element types: bool, int8, uint8, int16, uint16, int32, uint32.
    """
    emit("bitwise_and", dst, lhs, rhs)


def bitwise_or(dst: LocalTensor, lhs: LocalTensor, rhs: LocalTensor) -> None:
    """Bitwise OR, elementwise, under the same contract as :func:`add`.

    Supported element types: bool, int8, uint8, int16, uint16, int32, uint32.
    """
    emit("bitwise_or", dst, lhs, rhs)


def bitwise_xor(dst: LocalTensor, lhs: LocalTensor, rhs: LocalTensor) -> None:
    """Bitwise exclusive-OR, elementwise, under the same contract as :func:`add`.

    Supported element types: bool, int8, uint8, int16, uint16, int32, uint32.
    """
    emit("bitwise_xor", dst, lhs, rhs)


# -- Shifts --------------------------------------------------------------------
#
# `logical_compute.h` also declares an `int16_t` scalar shift. Only the register
# form is bound: te's Vector contract here is tensor-tensor, and a scalar
# operand has no representation in it. The shift amount must be the signed
# integer of the same width as the input (`supports_shift_pair_v`).


def shift_left(dst: LocalTensor, src: LocalTensor, shift: LocalTensor) -> None:
    """Elementwise left shift of ``src`` by the ``shift`` register.

    ``dst`` and ``src`` share one 8/16/32-bit integer element type; ``shift``
    carries the signed integer of the same width (int8 for int8/uint8, and so
    on). The three views are otherwise on the same contract as :func:`add`.
    """
    emit("shift_left", dst, src, shift)


def shift_right(dst: LocalTensor, src: LocalTensor, shift: LocalTensor) -> None:
    """Elementwise right shift of ``src`` by the ``shift`` register.

    Same contract as :func:`shift_left`.
    """
    emit("shift_right", dst, src, shift)


def prelu(dst: LocalTensor, src: LocalTensor, slope: LocalTensor) -> None:
    """Parametric ReLU: ``src`` where positive, ``slope * src`` elsewhere.

    ``slope`` is a per-element negative slope, not a scalar. All three views
    share one element type and the same contract as :func:`add`. Supported
    element types: half, float.
    """
    emit("prelu", dst, src, slope)


def leaky_relu(dst: LocalTensor, src: LocalTensor, slope) -> None:
    """Leaky ReLU with one scalar slope for every element.

    ``slope`` is a compile-time constant, so it needs no UB view - unlike
    :func:`prelu`, whose slope is a tensor. Supported element types: half,
    float.
    """
    emit("leaky_relu", dst, src, slope)


def axpy(dst: LocalTensor, src: LocalTensor, scale) -> None:
    """``dst = scale * src + dst``, elementwise, accumulating in place.

    The destination is both an input and an output, like :func:`mula`, and the
    factor is a compile-time scalar rather than a tensor. Supported element
    types: half, float.
    """
    emit("axpy", dst, src, scale)


def reduce_sum(dst: LocalTensor, src: LocalTensor, scope="element") -> None:
    """Sum every element of ``src`` into ``dst``'s first element.

    The register layer leaves the total in lane 0 and zeroes the rest, so
    ``dst`` only has to hold a single element. ``reduce_sum`` may widen:
    int16->int32 and uint16->uint32 are supported, as are the same-type half and
    float forms. ``scope`` is ``"element"`` (one value) or ``"datablock"``.
    """
    emit("reduce_sum", dst, src, scope)


def reduce_max(dst: LocalTensor, src: LocalTensor, scope="element") -> None:
    """Maximum of every element of ``src`` into ``dst``'s first element.

    Source and destination must share one element type: int16, uint16, int32,
    uint32, half or float. ``scope`` is ``"element"`` or ``"datablock"``.
    """
    emit("reduce_max", dst, src, scope)


def reduce_min(dst: LocalTensor, src: LocalTensor, scope="element") -> None:
    """Minimum of every element of ``src`` into ``dst``'s first element.

    Same contract as :func:`reduce_max`.
    """
    emit("reduce_min", dst, src, scope)


def fill_(dst: LocalTensor, value) -> None:
    """Broadcast ``value`` into every element of ``dst``.

    This is the register-level fill from ``arch/vector/data_padding.h``, not the
    L1-side :func:`te.fill` - the trailing underscore keeps them apart, the same
    way ``abs_`` and ``select_`` do.
    """
    emit("fill_", dst, value)


def histograms(dst: LocalTensor, src: LocalTensor, half="low", mode="frequency") -> None:
    emit("histograms", dst, src, half, mode)


def move_mask(dst: LocalTensor, src: LocalTensor, offset=0) -> None:
    emit("move_mask", dst, src, offset)


def compress(dst: LocalTensor, src: LocalTensor, cond: LocalTensor) -> None:
    emit("compress", dst, src, cond)


def move(dst: LocalTensor, src: LocalTensor, cond: LocalTensor) -> None:
    """Copy the elements ``cond`` selects from ``src`` into ``dst``.

    The destination is read as well as written: elements the condition does not
    select keep their value there, so this is a merge rather than a copy of the
    whole tensor. ``cond`` is a packed uint32 mask view.
    """
    emit("move", dst, src, cond)


def pack(dst: LocalTensor, src: LocalTensor, part="low") -> None:
    """Narrow each element to the low half of its bits.

    ``dst`` must be half the source's element width and both are integers:
    uint16 to uint8, int16 to uint8, uint32 to uint16, int32 to uint16 are the
    pairs the devkit admits, and the destination is unsigned even from a signed
    source. ``part`` selects which half of the destination register is written.
    """
    emit("pack", dst, src, part)


def unpack(dst: LocalTensor, src: LocalTensor, part="low") -> None:
    """Widen each element to twice its width, extending its sign or zeros.

    The reverse ratio of :func:`pack`. ``part`` selects which half of the source
    register is read.
    """
    emit("unpack", dst, src, part)


def expand(dst: LocalTensor, cond: LocalTensor) -> None:
    """Turn a packed mask into per-lane prefix counts.

    Position ``i`` of ``dst`` receives the number of set mask bits before ``i``,
    so the first lane is always zero. ``cond`` is the packed uint32 view a mask
    takes; ``dst`` is an 8/16/32-bit integer data view.
    """
    emit("expand", dst, cond)


def add_carry(dst: LocalTensor, carry: LocalTensor, src0: LocalTensor, src1: LocalTensor) -> None:
    """``dst = src0 + src1`` with the per-element carry into ``carry``.

    Both data views are int32 or uint32, the pair ``supports_carry_v`` admits.
    ``carry`` is a packed uint32 view, not a data tensor: one bit per element,
    in the same layout :func:`make_mask` writes.
    """
    emit("add_carry", dst, carry, src0, src1)


def sub_carry(dst: LocalTensor, carry: LocalTensor, src0: LocalTensor, src1: LocalTensor) -> None:
    """``dst = src0 - src1`` with the per-element borrow into ``carry``.

    Same contract as :func:`add_carry`; a set bit means an incoming borrow.
    """
    emit("sub_carry", dst, carry, src0, src1)


def none_mask(dst: LocalTensor, dtype="float") -> None:
    """Fill ``dst`` with an all-clear packed mask, selecting no lane.

    The devkit declares this alongside :func:`make_mask` as its own name, so it
    is bound as one rather than left to ``make_mask(dst, "none")``.
    """
    emit("make_mask", dst, "none", dtype)


def select_(dst: LocalTensor, cond: LocalTensor, src0: LocalTensor, src1: LocalTensor) -> None:
    """``dst = cond ? src0 : src1``, elementwise, under a register mask.

    ``cond`` is a packed uint32 view produced by :func:`make_mask`, not a data
    tensor: a set bit selects ``src0``.

    The trailing underscore keeps this apart from :func:`asc.experimental.te.
    core.select`, which projects modes out of a tuple or layout and is a
    different operation that happens to share the devkit's spelling - the same
    reason ``abs`` is exported as ``abs_``.
    """
    emit("select_", dst, cond, src0, src1)


def make_mask(dst: LocalTensor, pattern="all", dtype="float") -> None:
    """Fill ``dst`` with a packed register-mask pattern.

    ``dst`` is a uint32 view holding the eight words a 256-bit mask register
    occupies. ``pattern`` is one of ``all``, ``vl1`` .. ``vl128``, ``every3``,
    ``every4``, ``half``, ``quarter`` and ``none``; ``dtype`` names the element
    whose width fixes the lane granularity, so a mask for half lanes and one for
    float lanes are different bitmaps of the same register.
    """
    emit("make_mask", dst, pattern, dtype)


def muls_cast(dst: LocalTensor, src: LocalTensor, scale) -> None:
    """``dst = half(src * scale)``, elementwise.

    The destination is a half view and the source a float view; that pair is the
    only one ``supports_muls_cast_v`` admits. Like :func:`leaky_relu` the factor
    is a Python float rather than a tensor.
    """
    emit("muls_cast", dst, src, scale)


def exp_diff(dst: LocalTensor, lhs: LocalTensor, rhs: LocalTensor) -> None:
    """``exp(lhs - rhs)``, elementwise, under the same contract as :func:`add`.

    Only the float/float overload is bound. Supported element types: float.
    """
    emit("exp_diff", dst, lhs, rhs)


def cast(dst: LocalTensor, src: LocalTensor, layout="unknown", round="unknown", sat="unknown") -> None:
    """Convert ``src`` to ``dst``'s element type.

    Both views must be the same width - the supported pairs are half<->bfloat16,
    half<->int16 and float<->int32. A cross-width cast is rejected during
    compilation rather than miscompiled: ``layout`` selects source-lane parity
    (a ``zero`` cast measured on dav3510 yields ``dst[i] = src[2i]``), so widening
    one register of elements needs both parities plus an interleaved store, which
    the single ``te.element_count`` model does not express yet.

    ``layout`` is one of unknown/zero/one/two/three, ``round`` one of
    unknown/rint/round/floor/ceil/trunc/odd/hybrid, and ``sat`` one of
    unknown/not_sat/sat; not every combination is instantiated by the device
    headers, so an unsupported triple is a device-compiler error.
    """
    emit("cast", dst, src, layout, round, sat)


def iota(dst: LocalTensor, start=0, order="increase") -> None:
    """Fill ``dst`` with a lane-index sequence starting at ``start``.

    The only elementwise Vector op with no source tensor. ``order`` is
    ``"increase"`` or ``"decrease"``. Supported element types: int8, int16,
    int32, half, float - note that this excludes the unsigned integers the other
    integer ops accept.
    """
    emit("iota", dst, start, order)


def mull(dst0: LocalTensor, dst1: LocalTensor, lhs: LocalTensor, rhs: LocalTensor) -> None:
    """Elementwise 32-bit multiply, split into its low and high halves.

    ``asc::te::experimental::mull`` returns a ``reg_pair``: ``dst0`` receives the
    low 32-bit word of each 64-bit product and ``dst1`` the high word. All four
    views share one element type, which must be int32 or uint32.
    """
    emit("mull", dst0, dst1, lhs, rhs)


def fma(dst: LocalTensor, a: LocalTensor, b: LocalTensor, c: LocalTensor) -> None:
    """Fused multiply-add, elementwise: ``dst = a * b + c``.

    Three dense static UB views on the same contract as :func:`add`. Supported
    element types: half, bfloat16, float.
    """
    emit("fma", dst, a, b, c)


def interleave(dst0: LocalTensor, dst1: LocalTensor, lhs: LocalTensor, rhs: LocalTensor) -> None:
    """Interleave two dense UB tensors element-wise into two destinations.

    ``asc::te::experimental::interleave`` returns a ``reg_pair``; ``dst0`` takes
    the first half and ``dst1`` the second. All four views share one element
    type, which may be any 8/16/32-bit integer or float.
    """
    emit("interleave", dst0, dst1, lhs, rhs)


def deinterleave(dst0: LocalTensor, dst1: LocalTensor, lhs: LocalTensor, rhs: LocalTensor) -> None:
    """Deinterleave two dense UB tensors element-wise into two destinations."""
    emit("deinterleave", dst0, dst1, lhs, rhs)


def _host_copy_atom(atom) -> CopyAtom:
    if isinstance(atom, CopyAtom):
        return atom
    if isinstance(atom, type) and issubclass(atom, _ArchOp):
        op = atom()
    elif isinstance(atom, _ArchOp):
        op = atom
    else:
        raise TypeError(f"expected CopyAtom or copy arch op, got {type(atom).__name__}")
    return CopyAtom(CopyTraits(op), arch=_infer_arch_name(op))


def _host_mmad_atom(atom) -> MmadAtom:
    if isinstance(atom, MmadAtom):
        return atom
    if isinstance(atom, type) and issubclass(atom, MmadOperation):
        op = atom()
    elif isinstance(atom, MmadOperation):
        op = atom
    elif isinstance(atom, _ArchOp):
        op = atom
    else:
        raise TypeError(f"expected MmadAtom or MmadOperation, got {type(atom).__name__}")
    return make_mmad(op) if not has_backend() else MmadAtom(MmadTraits(op), arch=_infer_arch_name(op))


def _resolve_copy_atom(atom):
    if has_backend() and hasattr(atom, "to_ir"):
        return atom
    if isinstance(atom, CopyAtom):
        return atom
    host = _host_copy_atom(atom)
    if has_backend():
        return emit("make_copy", host)
    return host


def _resolve_mmad_atom(atom):
    if has_backend() and hasattr(atom, "to_ir"):
        return atom
    if isinstance(atom, MmadAtom):
        return atom
    host = _host_mmad_atom(atom)
    if has_backend():
        return emit("make_mmad", host)
    return host


def _copy_action(atom: CopyAtom, dst: LocalTensor, src: LocalTensor, *params, quant=None, dst_coord=None,
                 src_coord=None, copy_shape=None, return_token: bool = False):
    if hasattr(atom, "to_ir"):
        resolved = atom
        host = None
    else:
        host = atom if isinstance(atom, CopyAtom) else _host_copy_atom(atom)
        if _pattern(dst) is not None and _pattern(src) is not None:
            check_copy_route(host, dst, src)
        resolved = _resolve_copy_atom(atom)
    extra = list(params)
    if host is not None and host.params is not None:
        extra.insert(0, host.params)
    if quant is not None:
        extra.append(quant)
    if copy_shape is not None:
        return emit("copy", resolved, dst, src, *extra, dst_coord=dst_coord, src_coord=src_coord, copy_shape=copy_shape,
                    return_token=return_token)
    return emit("copy", resolved, dst, src, *extra, return_token=return_token)


def _implicit_copy_atom(dst, src) -> CopyAtom:
    """The atom CANN 9.3.0's implicit-atom ``copy(dst, src)`` infers.

    Upstream picks the atom from the tensor pair, which is the same question the
    route table answers for the explicit form. ``infer_copy_operation`` already
    resolves it and refuses when the pair is ambiguous, so this is a thin wrap:
    it turns the inferred route tag into the arch op the atom carries.
    """
    from . import atom as _atoms

    tag = infer_copy_operation(dst, src)
    op_cls = getattr(_atoms, tag, None)
    if op_cls is None:
        raise UnsupportedFeatureError(f"no copy arch op for the inferred route {tag}")
    # Build it through make_copy rather than constructing the atom here: on the
    # trace path te.copy needs the emitted atom handle, not the host descriptor,
    # and make_copy is the one place that decides which of the two to hand back.
    return make_copy(op_cls())


def _is_region_tuple(x) -> bool:
    """Whether ``x`` could be a copy coordinate or copy shape.

    Upstream requires a tuple for each, and te has to accept both the
    ``TeTuple`` the JIT path builds and the plain Python tuples the host folds
    return - ``te.make_shape(4, 8)`` is ``(4, 8)`` off the JIT path - so
    ``is_int_tuple_like`` alone is not enough.
    """
    if x is zero_coord or is_int_tuple_like(x):
        return True
    if isinstance(x, (list, tuple)):
        return bool(x) and all(
            _is_region_tuple(entry) or (isinstance(entry, int) and not isinstance(entry, bool)) for entry in x)
    return False


def _split_region_args(params):
    """Peel a trailing ``(dst_coord, src_coord, copy_shape)`` off positionals.

    Upstream puts the quant operand *before* the region arguments, so for the
    quant form the last three positionals are still the region and anything
    ahead of them stays a quant operand. A scalar is not a region tuple, so the
    plain quant form cannot be mistaken for this one.
    """
    if len(params) >= 3 and all(_is_region_tuple(param) for param in params[-3:]):
        return list(params[:-3]), tuple(params[-3:])
    return list(params), None


def _zeros_like_structure(shape):
    """The all-zero coordinate of ``shape``'s structure (``resolve_copy_coord``)."""
    if isinstance(shape, (list, tuple)):
        return tuple(_zeros_like_structure(entry) for entry in shape)
    return 0


def _check_copy_region(dst, src, dst_coord, src_coord, copy_shape) -> tuple:
    """Enforce what upstream's ``debug_check_copy_region_args`` enforces.

    Only the structural half is checkable on the host, and only that half is
    checked here: each coordinate must be ``zero_coord`` or have the same
    structure as the copy shape (``is_copy_coord_shape_compatible_v``). The
    bounds half - the region must fit entirely inside both tensors, which
    upstream states as ``actual_size == product(copy_shape)`` - is left to the
    device, because deciding it needs the clipped slice shape a fractal layout
    produces and a host approximation could reject a legal region.
    """
    if dst_coord is zero_coord:
        dst_coord = _zeros_like_structure(copy_shape)
    if src_coord is zero_coord:
        src_coord = _zeros_like_structure(copy_shape)
    for name, coord in (("dst_coord", dst_coord), ("src_coord", src_coord)):
        if not _is_region_tuple(coord):
            raise TypeError(f"copy: {name} must be a coordinate tuple or te.zero_coord, got {coord!r}")
        if _shape_of(coord) != _shape_of(copy_shape):
            raise ValueError(f"copy: {name} structure {_shape_of(coord)} does not match the copy shape "
                             f"{_shape_of(copy_shape)}; upstream requires is_same_structure_v")
    return dst_coord, src_coord


def _shape_of(x):
    """The nesting shape of a tuple, for the structural comparison."""
    if isinstance(x, (list, tuple)):
        return tuple(_shape_of(entry) for entry in x)
    entries = getattr(x, "entries", None)
    if entries is not None:
        return tuple(_shape_of(entry) for entry in entries)
    return ()


def copy(atom: Union[CopyAtom, LocalTensor], dst: LocalTensor, src: Optional[LocalTensor] = None, *params, quant=None,
         dst_coord=None, src_coord=None, copy_shape=None):
    """Execute a data copy between two tensors. Only valid inside an @asc.jit kernel.

    Two forms, matching ``asc::te``:

    ``copy(atom, dst, src[, quant])`` -- the explicit atom. ``quant`` (a Tensor API
    tensor or a scalar) is appended after any positional ``params`` as the trailing
    Copy argument; a FixpipeParams in ``params`` is instead bound onto the atom via
    ``atom.with_params(params)``.

    ``copy(dst, src[, quant])`` -- the implicit-atom form CANN 9.3.0 added. The atom
    is inferred from the tensor pair through the same route table the explicit form is
    checked against, so it is accepted only when exactly one route matches; a pair
    that no route admits, or one two routes admit, fails with the routing error the
    explicit form would give for the same operands.

    Any of the above may carry a region, as ``[quant,] dst_coord, src_coord,
    copy_shape`` -- the form CANN 9.3.0 added that copies a sub-region rather
    than the whole tensor. A coordinate is a tuple or :data:`te.zero_coord`
    ("start at the origin"), and it must have the same structure as the copy
    shape. Region arguments may also be passed by keyword. The region must fit
    entirely inside both tensors; that bound is the device's to enforce, the
    same way it is upstream.
    """
    # The two forms put their arguments in different places, so normalize the
    # positionals before peeling the region: the explicit form's atom comes
    # first, the implicit form has no atom and its third positional is already
    # past the source. Peeling only `params` would shift the implicit form's
    # coordinates into the quant slot.
    implicit = is_tensor(atom)
    trailing = ([src] + list(params)) if implicit else list(params)
    trailing, positional_region = _split_region_args(trailing)
    region = positional_region
    if copy_shape is not None:
        if region is not None:
            raise TypeError("copy: pass the region either positionally or by keyword, not both")
        region = (dst_coord, src_coord, copy_shape)

    if implicit:
        implicit_dst, implicit_src = atom, dst
        # What is left after the region is at most the single quant operand
        # upstream's implicit form takes.
        if len(trailing) > 1:
            raise TypeError(f"copy: unexpected operands after the source tensor: {tuple(trailing[1:])!r}")
        if trailing:
            if quant is not None:
                raise TypeError("copy: quant was given both positionally and by keyword")
            quant = trailing[0]
        atom = _implicit_copy_atom(implicit_dst, implicit_src)
        dst, src = implicit_dst, implicit_src
        params = ()
    else:
        if src is None:
            raise TypeError("copy requires a destination and a source tensor")
        params = tuple(trailing)

    if region is None:
        _copy_action(atom, dst, src, *params, quant=quant, return_token=False)
        return None

    region_dst_coord, region_src_coord, region_shape = region
    region_dst_coord, region_src_coord = _check_copy_region(dst, src, region_dst_coord, region_src_coord, region_shape)
    _copy_action(atom, dst, src, *params, quant=quant, dst_coord=region_dst_coord, src_coord=region_src_coord,
                 copy_shape=region_shape, return_token=False)
    return None


def make_copy(*args) -> CopyAtom:
    """Create a CopyAtom descriptor or emit a JIT MakeCopy atom.

    Accepts ``(op[, trait])`` where ``op`` is an _ArchOp class/instance or a short
    arch string; the optional second arg is the copy trait.
    """
    if not args:
        raise TypeError("make_copy requires a copy op (arch class/instance or short-arch string)")
    op = args[0]
    if isinstance(op, type):
        op = op()
    traits = CopyTraits(op, *args[1:])
    atom = CopyAtom(traits, arch=_infer_arch_name(op))
    if has_backend():
        return emit("make_copy", atom)
    return atom


def mmad(atom: MmadAtom, c: LocalTensor, a: LocalTensor, b: LocalTensor, *, bias=None,
         params: Optional[MmadParams] = None):
    """Execute a Cube matrix multiply-accumulate. Only valid inside ``@asc.jit``.

    AscendC equivalent: ``mmad(atom, c, a, b)``. ``atom`` may be an
    :class:`~asc.experimental.te.atom.MmadAtom`, :class:`~asc.experimental.te.atom.MmadOperation`,
    or a short-form instance. Optional ``bias`` is an L0C or BIAS tensor.
    ``params`` is :class:`~asc.experimental.te.atom.MmadParams` (or bound earlier
    with ``atom.with_params`` / ``atom.with_mmad``). Ordinary ``te.mmad`` returns
    ``None``; :func:`asc.experimental.te.advanced.mmad` returns an async token.
    """
    _matrix_action(atom, c, a, b, bias=bias, params=params, return_token=False)
    return None


def _matrix_action(atom: MmadAtom, c: LocalTensor, a: LocalTensor, b: LocalTensor, *, bias=None,
                   params: Optional[MmadParams] = None, return_token: bool = False):
    # A traced atom handle carries no host descriptor to preview the route with,
    # so the compiler owns mmad legality on that path - the same division
    # _copy_action draws with its hasattr("to_ir") branch.
    if not hasattr(atom, "to_ir"):
        if _pattern(c) is not None and _pattern(a) is not None and _pattern(b) is not None:
            preview = atom if isinstance(atom, MmadAtom) else _host_mmad_atom(atom)
            check_mmad_route(preview, c, a, b, bias=bias)
    atom = _resolve_mmad_atom(atom)
    return emit("mmad", atom, c, a, b, bias=bias, params=params, return_token=return_token)


def make_mmad(*args) -> MmadAtom:
    """Create an MmadAtom descriptor or emit a JIT MakeMmad atom.

    Accepts ``(op[, trait])`` where ``op`` is an _ArchOp class/instance or a short
    arch string; the optional second arg is the mmad trait.
    """
    if not args:
        raise TypeError("make_mmad requires an mmad op (arch class/instance or short-arch string)")
    op = args[0]
    if isinstance(op, type):
        op = op()
    traits = MmadTraits(op, *args[1:])
    atom = MmadAtom(traits, arch=_infer_arch_name(op))
    if has_backend():
        return emit("make_mmad", atom)
    return atom


def data_copy_gm2l1(dst: LocalTensor, src: LocalTensor, *, trait: Optional[DataCopyTrait] = None):
    """GM→L1 data copy (Cube arch).

    AscendC equivalent: DataCopyGM2L1

    Supports ND→ND, ND→NZ, ND→ZN, DN→NZ, DN→ZN, NZ→NZ, ZN→ZN,
    ScaleAND/ScaleADN/ZZ→ZZ, ScaleBND/ScaleBDN/NN→NN format conversions.
    """
    resolved_trait = trait or DataCopyTrait()
    atom = make_copy(CopyGM2L1(), resolved_trait)
    copy(atom, dst, src)


def data_copy_from_l1(dst: LocalTensor, src: LocalTensor, *, trait: Optional[DataCopyTrait] = None):
    """L1→BiasTable or L1→Fixpipe Buffer copy (Cube arch).

    AscendC equivalent: DataCopyFromL1

    Source and destination layouts are both ND. BiasTable aligned to 64B,
    Fixpipe Buffer aligned to 128B, L1 source aligned to 32B.
    """
    resolved_trait = trait or DataCopyTrait()
    if dst.engine_name == "BIAS":
        atom = make_copy(CopyL12BT(), resolved_trait)
    elif dst.engine_name == "FIXBUF":
        atom = make_copy(CopyL12FB(), resolved_trait)
    else:
        raise ValueError(f"data_copy_from_l1 destination must be BIAS or FIXBUF, got {dst.engine_name}")
    copy(atom, dst, src)


def load_data(dst: LocalTensor, src: LocalTensor, *, trait: Optional[LoadDataTrait] = None):
    """L1→L0A/L0B/L0ScaleA/L0ScaleB load (Cube arch).

    AscendC equivalent: LoadData

    L0A and L0B destinations use NZ and ZN formats respectively; L0ScaleA and
    L0ScaleB destinations use ZZ and NN. The source and destination layout pair
    must be supported by the generated route table.

    Only valid inside an @asc.jit kernel.
    """
    resolved_trait = trait or LoadDataTrait()
    arch = _infer_load_data_arch(dst, src)
    copy(make_copy(arch, resolved_trait), dst, src)


def _infer_load_data_arch(dst_tensor, src_tensor) -> str:
    """Infer the LoadData Copy arch through the generated copy route table."""
    tag = infer_copy_operation(dst_tensor, src_tensor)
    if trait_kind_for_arch(tag) != "LoadData":
        raise UnsupportedFeatureError(f"load_data requires a LoadData route, got {tag}")
    return op_class_to_arch(tag)


def fixpipe(dst: LocalTensor, src: LocalTensor, *, quant=None, params: Optional[FixpipeParams] = None,
            trait: Optional[FixpipeTrait] = None):
    """L0C→GM or L0C→UB data output (Cube arch).

    AscendC equivalent: Fixpipe

    Supports format conversion, quantization, ReLU, channel split, dual-dst.
    Quantization parameter can be a scalar or an L1 ND Tensor.

    Only valid inside an @asc.jit kernel.
    """
    resolved_trait = trait or FixpipeTrait()
    if dst.engine_name not in ("GM", "UB"):
        raise ValueError(f"fixpipe destination must be GM or UB, got {dst.engine_name}")
    atom = make_copy(CopyL0C2GM() if dst.engine_name == "GM" else CopyL0C2UB(), resolved_trait)
    # emit_copy binds a FixpipeParams via atom.with_params(...) and forwards quant as the
    # trailing Copy() argument, so just hand both through in order.
    extra = [p for p in (params, quant) if p is not None]
    copy(atom, dst, src, *extra)


__all__ = [
    "add",
    "compress",
    "copy",
    "data_copy_from_l1",
    "data_copy_gm2l1",
    "div",
    "fill_",
    "fixpipe",
    "load_data",
    "make_copy",
    "make_mmad",
    "max",
    "min",
    "mmad",
    "mul",
    "sub",
    "sub_carry",
    "madd",
    "move",
    "move_mask",
    "mula",
    "mull",
    "leaky_relu",
    "muls_cast",
    "axpy",
    "histograms",
    "iota",
    "cast",
    "exp_diff",
    "reduce_sum",
    "reduce_max",
    "reduce_min",
    "bitwise_not",
    "bitwise_and",
    "bitwise_or",
    "bitwise_xor",
    "shift_left",
    "shift_right",
    "pack",
    "prelu",
    "abs_",
    "neg",
    "relu",
    "exp",
    "ln",
    "log",
    "log2",
    "log10",
    "sqrt",
    "trunc",
    "unpack",
    "abs_diff",
    "fma",
    "interleave",
    "deinterleave",
]
