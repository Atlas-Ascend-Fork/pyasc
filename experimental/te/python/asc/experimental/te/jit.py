# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Structured TeTrace emit dispatch for the Tensor API DSL.

Tensor API kernels use structured ``TeTrace`` + ``Compiler.run_inprocess``. This
module routes descriptor-layer ``emit_*`` calls onto the active ``TeTrace``. The
leftover ``TeValue`` / ``emitasc.call_opaque`` path and the ``_upstream.py`` text
bridge have been removed: there is no Python-side C++-string emission and no
print-then-``parse_module`` seam.
"""

from __future__ import annotations

from typing import Sequence

from asc._C import ir
from asc.language.core.ir_value import GlobalAddress
from asc.language.core.utils import global_builder

from . import _dispatch, _route_data
from .errors import UnsupportedFeatureError
from .layout import Layout
from .memory import AddressSpace

_active_trace = None

# The active trace lives in this extension. Language ops stay unaware of it;
# kernels call te.set_flag / te.wait_flag / te.get_block_idx.


class TeTraceBackend:
    """``Backend.emit`` adapter over the structured ``TeTrace`` helpers below."""

    def emit(self, operation: str, /, *args, **kwargs):
        handler = _EMIT_HANDLERS.get(operation)
        if handler is None:
            raise UnsupportedFeatureError(f"structured TeTrace does not implement asc.experimental.te.{operation}")
        return handler(*args, **kwargs)


def set_active_trace(trace) -> None:
    """Install (or clear with None) the active structured TeTrace and backend."""
    global _active_trace
    _active_trace = trace
    _dispatch.set_backend(None if trace is None else TeTraceBackend())


def in_jit() -> bool:
    return _active_trace is not None or isinstance(global_builder.get_ir_builder(), ir.Builder)


def has_active_trace() -> bool:
    """Whether a structured TeTrace is executing right now.

    Unlike :func:`in_jit` this ignores the mainline builder, because the caller
    is asking specifically whether the Tensor API stack is the one running.
    """
    return _active_trace is not None


def set_flag(event, event_id=0):
    """Notify the consumer after earlier work on the event's source pipeline.

    Legal same-core pairs use two narrowly scoped asc-devkit event helpers.
    Same-pipeline and unsupported cross-core combinations retain the
    conservative ``asc::te::sync_pipe`` fallback. Static event IDs must be in
    [0, 7]. Only valid inside an ``@asc.jit`` Tensor API kernel.
    """
    _require_structured("set_flag").emit_flag("te.set_flag", int(event), event_id)
    return None


def wait_flag(event, event_id=0):
    """Wait for the matching :func:`set_flag` on the destination pipeline.

    Supported pairs use the asc-devkit event wait and preserve the event ID.
    Same-pipeline events sync only that pipeline; combinations without a legal
    same-core event retain the stronger ``pipe_t::PIPE_ALL`` fallback. Only
    valid inside an ``@asc.jit`` Tensor API kernel.
    """
    _require_structured("wait_flag").emit_flag("te.wait_flag", int(event), event_id)
    return None


def get_sub_block_id():
    """Return this core's sub-block id as an i32 ``TraceInt``.

    The value comes from the native Tensor API ``asc::te::get_sub_block_id``:
    an AIV pair reports ``0`` and ``1``, while an AIC reports ``0``. Combine it
    with :func:`get_sub_block_num` to select one participant of a MIX kernel.

    Only valid on the structured TeTrace path inside an ``@asc.jit`` Tensor API
    kernel.
    """
    return _require_structured("get_sub_block_id").get_sub_block_id()


def get_sub_block_num():
    """Return this core's sub-block count as an i32 ``TraceInt``.

    The value comes from the native Tensor API ``asc::te::get_sub_block_num``:
    two for an AIV pair, one for an AIC. The condition
    ``(te.get_sub_block_num() > 1) & (te.get_sub_block_id() == 0)`` is true only
    on ``AIV0``, so it can gate device work through :func:`if_`.

    Only valid on the structured TeTrace path inside an ``@asc.jit`` Tensor API
    kernel.
    """
    return _require_structured("get_sub_block_num").get_sub_block_num()


def if_(condition):
    """Open a structured ``scf.if`` region with no ``else`` and no results.

    ``condition`` must be a ``TraceBool`` or a Python ``bool``, and the call is a
    context manager::

        with te.if_((te.get_sub_block_num() > 1) & (te.get_sub_block_id() == 0)):
            te.print_tensor(tensor)

    Only the statements in the ``with`` body are emitted in the ``scf.if`` then
    region; there is no ``else`` branch and the region yields no value. The
    condition is traced from the native Tensor API sub-block accessors, so an
    AIC and ``AIV1`` skip the body while ``AIV0`` executes it.

    Only valid on the structured TeTrace path inside an ``@asc.jit`` Tensor API
    kernel.
    """
    trace = _require_structured("if_")
    return trace.te_if(condition)


def get_vf_len():
    """Return the vector register length in bytes as an i32 ``TraceInt``.

    ``asc::te::get_vf_len()`` is ``constexpr int64_t`` and reports 256 on
    dav-3510. Divide it by ``sizeof(T)`` to get the number of elements one
    register operation covers, which is what the Vector tail handling does.

    Only valid on the structured TeTrace path inside an ``@asc.jit`` Tensor API
    kernel.
    """
    return _require_structured("get_vf_len").get_vf_len()


def get_phy_buf_addr(offset):
    """Return the physical buffer address for ``offset`` bytes, as ``ui64``.

    ``asc::te::get_phy_buf_addr(uint64_t)`` maps an on-chip byte offset to its
    physical address. The result is a physical address, not a Tensor pointer or
    a GM virtual address, and it is not the offset of an array-allocated buffer.
    ``offset`` is a Python int or a traced integer.

    Only valid on the structured TeTrace path inside an ``@asc.jit`` Tensor API
    kernel.
    """
    return _require_structured("get_phy_buf_addr").get_phy_buf_addr(offset)


def init_soc_state():
    """Re-initialize the device state of the current AI Core.

    ``asc::te::init_soc_state()``. ``@asc.jit`` already emits one call at kernel
    entry; this reaches it a second time when a kernel has left hardware flags
    in a state it must clear. It takes no arguments and returns nothing.

    Only valid on the structured TeTrace path inside an ``@asc.jit`` Tensor API
    kernel.
    """
    _require_structured("init_soc_state").emit_init_soc_state()
    return None


def get_block_idx():
    """Return the current core's block index as an ``int32_t``, with AIV global numbering.

    The trace emits ``PyAscTeBlockIdx``, which is built only from the official
    ``block_idx`` builtin and the Tensor API sub-block accessors
    (``asc::te::get_sub_block_num`` / ``get_sub_block_id``). It keeps the
    retired ``AscendC::GetBlockIdx`` contract:

    * AIV reports the global vector-core index
      ``block_idx * get_sub_block_num() + get_sub_block_id()``, so two vector
      sub-cores of one AI core get two distinct indices.
    * AIC reports the plain ``block_idx``: an AI core has one sub-block, and the
      sub-block id is only read when a core has more than one.

    Only valid on the structured TeTrace path inside an ``@asc.jit`` Tensor API
    kernel.
    """
    return _require_structured("get_block_idx").get_block_idx()


def _structured_trace():
    """Return the active structured TeTrace, or None."""
    trace = _active_trace
    if trace is not None and getattr(trace, "structured", False):
        return trace
    return None


def _require_structured(name: str):
    st = _structured_trace()
    if st is None:
        raise RuntimeError(f"te.{name} is only available on the structured TeTrace path "
                           "inside an @asc.jit Tensor API kernel")
    return st


def is_jit_tensor(value) -> bool:
    """True for a structured TeTensor handle on the active TeTrace."""
    from . import _te_values
    return isinstance(value, _te_values.TeTensor)


def is_jit_pointer(value) -> bool:
    """True for a structured TePointer handle on the active TeTrace."""
    from . import _te_values
    return isinstance(value, _te_values.TePointer)


# NOTE: the helpers below mirror the snake-case Tensor API (`namespace asc::te`)
# from asc-devkit/include/tensor_api/ and must be kept in sync with that
# devkit version. TeTrace injects them as emitasc.verbatim so te-to-emitasc's
# call_opaque callees resolve. This is not a Python text-bridge.
#
# The route-specific half (one trait wrapper and one make_copy factory per copy
# route) is generated from the same table te-to-emitasc reads, so the callee names
# cannot drift from the ones the pass emits and a new route needs no edit here.
_VECTOR_HELPERS = r"""
#include "tensor_api/experimental/vector_ops.h"

// One tag per arithmetic op. TeToEmitAsc names the wrapper, the wrapper names
// the tag, and the VF body resolves the expression, so each op is its own
// instantiation of the loop rather than a runtime branch inside it. Every
// expression the body uses is declared normatively in CANN 9.3.0's
// experimental/arch/vector/basic_arithmetic.h, tensor-tensor overloads only -
// this layer is elementwise, scalar operands are not part of its contract.
struct PyAscTeAddTag {};
struct PyAscTeMulTag {};
struct PyAscTeSubTag {};
struct PyAscTeDivTag {};
struct PyAscTeMaxTag {};
struct PyAscTeMinTag {};
struct PyAscTeAbsTag {};
struct PyAscTeNegTag {};
struct PyAscTeReluTag {};
struct PyAscTeExpTag {};
struct PyAscTeLnTag {};
struct PyAscTeLogTag {};
struct PyAscTeLog2Tag {};
struct PyAscTeLog10Tag {};
struct PyAscTeSqrtTag {};
struct PyAscTeTruncTag {};
struct PyAscTeAbsDiffTag {};
struct PyAscTeFmaTag {};
struct PyAscTeNotTag {};
struct PyAscTeAndTag {};
struct PyAscTeOrTag {};
struct PyAscTeXorTag {};
struct PyAscTeMaddTag {};
struct PyAscTeMulaTag {};
struct PyAscTeShiftLeftTag {};
struct PyAscTeShiftRightTag {};
struct PyAscTePreluTag {};
struct PyAscTeExpDiffTag {};
struct PyAscTeLeakyReluTag {};
struct PyAscTeAxpyTag {};

// std::is_same without pulling <type_traits> into the emitted kernel.
template <typename A, typename B>
struct PyAscTeIsSame {
    static constexpr bool value = false;
};
template <typename A>
struct PyAscTeIsSame<A, A> {
    static constexpr bool value = true;
};

// One register expression per tag, so the loop body and the tail body resolve
// the same operator or function call.
template <typename Operation>
struct PyAscTeApply {
    template <typename A, typename B>
    __simd_callee__ static inline auto run(const A& a, const B& b)
    {
        if constexpr (PyAscTeIsSame<Operation, PyAscTeMulTag>::value) {
            return a * b;
        } else if constexpr (PyAscTeIsSame<Operation, PyAscTeSubTag>::value) {
            return a - b;
        } else if constexpr (PyAscTeIsSame<Operation, PyAscTeDivTag>::value) {
            return a / b;
        } else if constexpr (PyAscTeIsSame<Operation, PyAscTeMaxTag>::value) {
            return asc::te::experimental::max(a, b);
        } else if constexpr (PyAscTeIsSame<Operation, PyAscTeMinTag>::value) {
            return asc::te::experimental::min(a, b);
        } else if constexpr (PyAscTeIsSame<Operation, PyAscTeAbsDiffTag>::value) {
            return asc::te::experimental::abs_diff(a, b);
        } else if constexpr (PyAscTeIsSame<Operation, PyAscTeAndTag>::value) {
            return a & b;
        } else if constexpr (PyAscTeIsSame<Operation, PyAscTeOrTag>::value) {
            return a | b;
        } else if constexpr (PyAscTeIsSame<Operation, PyAscTeXorTag>::value) {
            return a ^ b;
        } else if constexpr (PyAscTeIsSame<Operation, PyAscTeShiftLeftTag>::value) {
            return a << b;
        } else if constexpr (PyAscTeIsSame<Operation, PyAscTeShiftRightTag>::value) {
            return a >> b;
        } else if constexpr (PyAscTeIsSame<Operation, PyAscTePreluTag>::value) {
            return asc::te::experimental::prelu(a, b);
        } else if constexpr (PyAscTeIsSame<Operation, PyAscTeExpDiffTag>::value) {
            return asc::te::experimental::exp_diff(a, b);
        } else {
            return a + b;
        }
    }

    // Unary register expression, resolved from the same tag set.
    template <typename A>
    __simd_callee__ static inline auto run(const A& a)
    {
        if constexpr (PyAscTeIsSame<Operation, PyAscTeNegTag>::value) {
            return asc::te::experimental::neg(a);
        } else if constexpr (PyAscTeIsSame<Operation, PyAscTeReluTag>::value) {
            return asc::te::experimental::relu(a);
        } else if constexpr (PyAscTeIsSame<Operation, PyAscTeExpTag>::value) {
            return asc::te::experimental::exp(a);
        } else if constexpr (PyAscTeIsSame<Operation, PyAscTeLnTag>::value) {
            return asc::te::experimental::ln(a);
        } else if constexpr (PyAscTeIsSame<Operation, PyAscTeLogTag>::value) {
            return asc::te::experimental::log(a);
        } else if constexpr (PyAscTeIsSame<Operation, PyAscTeLog2Tag>::value) {
            return asc::te::experimental::log2(a);
        } else if constexpr (PyAscTeIsSame<Operation, PyAscTeLog10Tag>::value) {
            return asc::te::experimental::log10(a);
        } else if constexpr (PyAscTeIsSame<Operation, PyAscTeSqrtTag>::value) {
            return asc::te::experimental::sqrt(a);
        } else if constexpr (PyAscTeIsSame<Operation, PyAscTeTruncTag>::value) {
            return asc::te::experimental::trunc(a);
        } else if constexpr (PyAscTeIsSame<Operation, PyAscTeNotTag>::value) {
            return !a;
        } else {
            return asc::te::experimental::abs(a);
        }
    }
    // Ternary register expression (`fma`): the destination is the addend.
    template <typename A, typename B, typename C>
    __simd_callee__ static inline auto run(const A& a, const B& b, const C& c)
    {
        return asc::te::experimental::fma(a, b, c);
    }

    // Accumulator expression (`madd` / `mula`): the destination register is an
    // in/out argument, so the call needs an lvalue and mutates it.
    template <typename Accum, typename A, typename B>
    __simd_callee__ static inline auto accumulate(Accum& accum, const A& a, const B& b)
    {
        if constexpr (PyAscTeIsSame<Operation, PyAscTeMulaTag>::value) {
            return asc::te::experimental::mula(accum, a, b);
        } else {
            return asc::te::experimental::madd(accum, a, b);
        }
    }
};

// Element-gather index type: 16-bit data gathers through a 16-bit index
// register, 32-bit data through a 32-bit one (reg_data_load.h's asc_gather
// overload set, mirrored by the u32 index overloads for 16-bit data).
template <uint32_t ELEMENT_BYTES>
struct PyAscTeGatherIndex {
    using type = uint32_t;
};
template <>
struct PyAscTeGatherIndex<2> {
    using type = uint16_t;
};

// The TE arithmetic contract is dense f16/f32 tensors, so the tail below only
// has to cover 2-byte and 4-byte elements.
template <typename Operation, typename Dst, typename Lhs, typename Rhs>
__simd_vf__ inline void PyAscTeArithmeticVF(Dst dst, Lhs lhs, Rhs rhs, uint32_t count)
{
    using T = typename Lhs::data_type;
    using R = typename asc::te::experimental::reg_tensor<T>::reg_type;
    using Index = typename PyAscTeGatherIndex<sizeof(T)>::type;
    constexpr uint32_t lanes = sizeof(R) / sizeof(T);
    const uint32_t whole = count - count % lanes;

    // Whole vector registers: load() reads exactly the lanes that are stored
    // back, so every address stays inside the tensor.
    for (uint32_t offset = 0; offset < whole; offset += lanes) {
        auto coord = asc::te::make_coord(offset);
        auto mask = asc::te::experimental::all_mask<T>();
        auto a = asc::te::experimental::load(lhs, coord).with_mask(mask);
        auto b = asc::te::experimental::load(rhs, coord).with_mask(mask);
        asc::te::experimental::store(dst, coord, PyAscTeApply<Operation>::run(a, b));
    }

    // Tail. The Tensor API has no sub-register load: load() always reads one
    // full vector register, so a register read at `whole` would address up to
    // `lanes - 1` elements past the tensor's logical end. An element gather
    // reads only the `tail` remaining elements, all of them at coords in
    // [whole, count).
    const uint32_t tail = count - whole;
    if (tail != 0) {
        uint32_t mask_count = tail;
        auto mask = asc::te::experimental::update_mask<T>(mask_count);
        // expand() numbers the lanes 0 .. lanes-1 in order. Clamping the whole
        // register - under an all-lanes mask, so every lane is written - at
        // tail-1 bounds the index of every lane, active or not. The gather can
        // then only carry offsets in [0, tail), and the tail predicate selects
        // exactly the lanes whose offset is its own position.
        auto all = asc::te::experimental::all_mask<Index>();
        auto index = asc::te::experimental::min(asc::te::experimental::expand<Index>(all),
                                                static_cast<Index>(tail - 1));
        auto coord = asc::te::make_coord(whole);
        auto a = asc::te::experimental::load_gather<asc::te::experimental::gather_mode::element>(
            lhs, coord, index, mask);
        auto b = asc::te::experimental::load_gather<asc::te::experimental::gather_mode::element>(
            rhs, coord, index, mask);
        asc::te::experimental::store(dst, coord, PyAscTeApply<Operation>::run(a, b));
    }
}

template <typename Operation, typename Dst, typename Lhs, typename Rhs>
__aicore__ inline void PyAscTeArithmetic(Dst dst, Lhs lhs, Rhs rhs, uint32_t count)
{
    auto layout = asc::te::make_layout(asc::te::make_shape(count));
    auto d = asc::te::make_tensor(dst.data(), layout);
    auto a = asc::te::make_tensor(lhs.data(), layout);
    auto b = asc::te::make_tensor(rhs.data(), layout);
    PyAscTeArithmeticVF<Operation>(d, a, b, count);
}

// Unary counterpart. Same whole-register/tail split, with one source operand;
// the tail gather exists for the same reason - load() always reads a full
// register, so the read at `whole` would run past the logical end.
template <typename Operation, typename Dst, typename Src>
__simd_vf__ inline void PyAscTeUnaryVF(Dst dst, Src src, uint32_t count)
{
    using T = typename Src::data_type;
    using R = typename asc::te::experimental::reg_tensor<T>::reg_type;
    using Index = typename PyAscTeGatherIndex<sizeof(T)>::type;
    constexpr uint32_t lanes = sizeof(R) / sizeof(T);
    const uint32_t whole = count - count % lanes;

    for (uint32_t offset = 0; offset < whole; offset += lanes) {
        auto coord = asc::te::make_coord(offset);
        auto mask = asc::te::experimental::all_mask<T>();
        auto a = asc::te::experimental::load(src, coord).with_mask(mask);
        asc::te::experimental::store(dst, coord, PyAscTeApply<Operation>::run(a));
    }

    const uint32_t tail = count - whole;
    if (tail != 0) {
        uint32_t mask_count = tail;
        auto mask = asc::te::experimental::update_mask<T>(mask_count);
        auto all = asc::te::experimental::all_mask<Index>();
        auto index = asc::te::experimental::min(asc::te::experimental::expand<Index>(all),
                                                static_cast<Index>(tail - 1));
        auto coord = asc::te::make_coord(whole);
        auto a = asc::te::experimental::load_gather<asc::te::experimental::gather_mode::element>(
            src, coord, index, mask);
        asc::te::experimental::store(dst, coord, PyAscTeApply<Operation>::run(a));
    }
}

template <typename Operation, typename Dst, typename Src>
__aicore__ inline void PyAscTeUnary(Dst dst, Src src, uint32_t count)
{
    auto layout = asc::te::make_layout(asc::te::make_shape(count));
    auto d = asc::te::make_tensor(dst.data(), layout);
    auto a = asc::te::make_tensor(src.data(), layout);
    PyAscTeUnaryVF<Operation>(d, a, count);
}

#define PYASC_TE_ARITHMETIC_WRAPPER(name, tag)                    \
    template <typename Dst, typename Lhs, typename Rhs>           \
    __aicore__ inline void name(Dst dst, Lhs lhs, Rhs rhs, uint32_t count) \
    {                                                             \
        PyAscTeArithmetic<tag>(dst, lhs, rhs, count);             \
    }

PYASC_TE_ARITHMETIC_WRAPPER(PyAscTeAdd, PyAscTeAddTag)
PYASC_TE_ARITHMETIC_WRAPPER(PyAscTeMul, PyAscTeMulTag)
PYASC_TE_ARITHMETIC_WRAPPER(PyAscTeSub, PyAscTeSubTag)
PYASC_TE_ARITHMETIC_WRAPPER(PyAscTeDiv, PyAscTeDivTag)
PYASC_TE_ARITHMETIC_WRAPPER(PyAscTeMax, PyAscTeMaxTag)
PYASC_TE_ARITHMETIC_WRAPPER(PyAscTeMin, PyAscTeMinTag)

#undef PYASC_TE_ARITHMETIC_WRAPPER

#define PYASC_TE_UNARY_WRAPPER(name, tag)                         \
    template <typename Dst, typename Src>                         \
    __aicore__ inline void name(Dst dst, Src src, uint32_t count) \
    {                                                             \
        PyAscTeUnary<tag>(dst, src, count);                       \
    }

PYASC_TE_UNARY_WRAPPER(PyAscTeAbs, PyAscTeAbsTag)
PYASC_TE_UNARY_WRAPPER(PyAscTeNeg, PyAscTeNegTag)
PYASC_TE_UNARY_WRAPPER(PyAscTeRelu, PyAscTeReluTag)
PYASC_TE_UNARY_WRAPPER(PyAscTeExp, PyAscTeExpTag)
PYASC_TE_UNARY_WRAPPER(PyAscTeLn, PyAscTeLnTag)
PYASC_TE_UNARY_WRAPPER(PyAscTeLog, PyAscTeLogTag)
PYASC_TE_UNARY_WRAPPER(PyAscTeLog2, PyAscTeLog2Tag)
PYASC_TE_UNARY_WRAPPER(PyAscTeLog10, PyAscTeLog10Tag)
PYASC_TE_UNARY_WRAPPER(PyAscTeSqrt, PyAscTeSqrtTag)
PYASC_TE_UNARY_WRAPPER(PyAscTeTrunc, PyAscTeTruncTag)
PYASC_TE_UNARY_WRAPPER(PyAscTeBitNot, PyAscTeNotTag)

#undef PYASC_TE_UNARY_WRAPPER

#define PYASC_TE_BINARY_WRAPPER(name, tag)                        \
    template <typename Dst, typename Lhs, typename Rhs>           \
    __aicore__ inline void name(Dst dst, Lhs lhs, Rhs rhs, uint32_t count) \
    {                                                             \
        PyAscTeArithmetic<tag>(dst, lhs, rhs, count);             \
    }

PYASC_TE_BINARY_WRAPPER(PyAscTeAbsDiff, PyAscTeAbsDiffTag)
PYASC_TE_BINARY_WRAPPER(PyAscTeBitAnd, PyAscTeAndTag)
PYASC_TE_BINARY_WRAPPER(PyAscTeBitOr, PyAscTeOrTag)
PYASC_TE_BINARY_WRAPPER(PyAscTeBitXor, PyAscTeXorTag)
PYASC_TE_BINARY_WRAPPER(PyAscTeShiftLeft, PyAscTeShiftLeftTag)
PYASC_TE_BINARY_WRAPPER(PyAscTeShiftRight, PyAscTeShiftRightTag)
PYASC_TE_BINARY_WRAPPER(PyAscTePrelu, PyAscTePreluTag)
PYASC_TE_BINARY_WRAPPER(PyAscTeExpDiff, PyAscTeExpDiffTag)

#undef PYASC_TE_BINARY_WRAPPER

// ``leaky_relu`` takes its slope as a scalar rather than a tensor, so it cannot
// use the binary wrapper: the third parameter is a value, not a view. The body
// is the unary loop with the scalar folded into the register expression.
template <typename Operation, typename Dst, typename Src, typename Scalar>
__simd_vf__ inline void PyAscTeLeakyReluVF(Dst dst, Src src, Scalar slope, uint32_t count)
{
    using T = typename Src::data_type;
    using R = typename asc::te::experimental::reg_tensor<T>::reg_type;
    using Index = typename PyAscTeGatherIndex<sizeof(T)>::type;
    constexpr uint32_t lanes = sizeof(R) / sizeof(T);
    const uint32_t whole = count - count % lanes;

    for (uint32_t offset = 0; offset < whole; offset += lanes) {
        auto coord = asc::te::make_coord(offset);
        auto mask = asc::te::experimental::all_mask<T>();
        auto a = asc::te::experimental::load(src, coord).with_mask(mask);
        asc::te::experimental::store(dst, coord, asc::te::experimental::leaky_relu(a, slope));
    }

    const uint32_t tail = count - whole;
    if (tail != 0) {
        uint32_t mask_count = tail;
        auto mask = asc::te::experimental::update_mask<T>(mask_count);
        auto all = asc::te::experimental::all_mask<Index>();
        auto index = asc::te::experimental::min(asc::te::experimental::expand<Index>(all),
                                                static_cast<Index>(tail - 1));
        auto coord = asc::te::make_coord(whole);
        auto a = asc::te::experimental::load_gather<asc::te::experimental::gather_mode::element>(
            src, coord, index, mask);
        asc::te::experimental::store(dst, coord, asc::te::experimental::leaky_relu(a, slope));
    }
}

template <typename Dst, typename Src, typename Scalar>
__aicore__ inline void PyAscTeLeakyRelu(Dst dst, Src src, Scalar slope, uint32_t count)
{
    auto layout = asc::te::make_layout(asc::te::make_shape(count));
    auto d = asc::te::make_tensor(dst.data(), layout);
    auto a = asc::te::make_tensor(src.data(), layout);
    PyAscTeLeakyReluVF<PyAscTeLeakyReluTag>(d, a, slope, count);
}

// ``axpy`` folds a scalar times a source into the destination accumulator, so its
// body loads dst as well as src - the accumulator rule - and takes the factor as
// a value rather than a view.
template <typename Dst, typename Src, typename Scalar>
__simd_vf__ inline void PyAscTeAxpyVF(Dst dst, Src src, Scalar scale, uint32_t count)
{
    using T = typename Src::data_type;
    using R = typename asc::te::experimental::reg_tensor<T>::reg_type;
    using Index = typename PyAscTeGatherIndex<sizeof(T)>::type;
    constexpr uint32_t lanes = sizeof(R) / sizeof(T);
    const uint32_t whole = count - count % lanes;

    for (uint32_t offset = 0; offset < whole; offset += lanes) {
        auto coord = asc::te::make_coord(offset);
        auto mask = asc::te::experimental::all_mask<T>();
        auto accum = asc::te::experimental::load(dst, coord).with_mask(mask);
        auto x = asc::te::experimental::load(src, coord).with_mask(mask);
        asc::te::experimental::store(dst, coord, asc::te::experimental::axpy(accum, x, scale));
    }

    const uint32_t tail = count - whole;
    if (tail != 0) {
        uint32_t mask_count = tail;
        auto mask = asc::te::experimental::update_mask<T>(mask_count);
        auto all = asc::te::experimental::all_mask<Index>();
        auto index = asc::te::experimental::min(asc::te::experimental::expand<Index>(all),
                                                static_cast<Index>(tail - 1));
        auto coord = asc::te::make_coord(whole);
        auto accum = asc::te::experimental::load_gather<asc::te::experimental::gather_mode::element>(
            dst, coord, index, mask);
        auto x = asc::te::experimental::load_gather<asc::te::experimental::gather_mode::element>(
            src, coord, index, mask);
        asc::te::experimental::store(dst, coord, asc::te::experimental::axpy(accum, x, scale));
    }
}

template <typename Dst, typename Src, typename Scalar>
__aicore__ inline void PyAscTeAxpy(Dst dst, Src src, Scalar scale, uint32_t count)
{
    auto layout = asc::te::make_layout(asc::te::make_shape(count));
    auto d = asc::te::make_tensor(dst.data(), layout);
    auto a = asc::te::make_tensor(src.data(), layout);
    PyAscTeAxpyVF(d, a, scale, count);
}

// ``cast`` takes its options as a *non-type template parameter*
// (``cast<Dst, opt>(src)``, where ``opt`` is ``const cast_options&``), so they
// cannot be a runtime argument. A reference template parameter must name an
// object with static storage duration, which is why these are namespace-scope
// constexpr objects rather than a local - the same shape the devkit's own gtest
// uses.
//
// The object is named ``PyAscTeCastOpt_<layout>_<round>_<sat>``; the lowering
// builds that name from the op's three attributes, so every combination the
// verifier admits must exist here or the kernel names an undeclared identifier.
// The full product is generated rather than only the pairs the current table
// instantiates: ``layout`` is what a widening cast has to select (PART_EVEN /
// PART_ODD), so restricting it to ``unknown`` is what made a ``zero`` cast fail
// to compile.
// Both the type and the three enumerators need their full namespace here: the
// vector-helper block is emitted without a ``using namespace``.
#define PYASC_TE_CAST_OPT(layout, round, sat)                                                       \
    constexpr asc::te::experimental::cast_options PyAscTeCastOpt_##layout##_##round##_##sat{        \
        asc::te::experimental::cast_layout::layout, asc::te::experimental::cast_round_mode::round,  \
        asc::te::experimental::cast_sat_mode::sat}

#define PYASC_TE_CAST_OPTS_FOR_ROUND(layout, round)      \
    PYASC_TE_CAST_OPT(layout, round, unknown);           \
    PYASC_TE_CAST_OPT(layout, round, not_sat);           \
    PYASC_TE_CAST_OPT(layout, round, sat)

#define PYASC_TE_CAST_OPTS_FOR_LAYOUT(layout)             \
    PYASC_TE_CAST_OPTS_FOR_ROUND(layout, unknown);        \
    PYASC_TE_CAST_OPTS_FOR_ROUND(layout, rint);           \
    PYASC_TE_CAST_OPTS_FOR_ROUND(layout, round);          \
    PYASC_TE_CAST_OPTS_FOR_ROUND(layout, floor);          \
    PYASC_TE_CAST_OPTS_FOR_ROUND(layout, ceil);           \
    PYASC_TE_CAST_OPTS_FOR_ROUND(layout, trunc);          \
    PYASC_TE_CAST_OPTS_FOR_ROUND(layout, odd);            \
    PYASC_TE_CAST_OPTS_FOR_ROUND(layout, hybrid)

PYASC_TE_CAST_OPTS_FOR_LAYOUT(unknown);
PYASC_TE_CAST_OPTS_FOR_LAYOUT(zero);
PYASC_TE_CAST_OPTS_FOR_LAYOUT(one);
PYASC_TE_CAST_OPTS_FOR_LAYOUT(two);
PYASC_TE_CAST_OPTS_FOR_LAYOUT(three);

#undef PYASC_TE_CAST_OPTS_FOR_LAYOUT
#undef PYASC_TE_CAST_OPTS_FOR_ROUND
#undef PYASC_TE_CAST_OPT

// Whole-register/tail split as elsewhere, but the two element types differ: the
// cast converts T -> U where sizeof(T) == sizeof(U), so the lane count is shared
// and one ``count`` is meaningful for both sides.
template <typename DstType, const asc::te::experimental::cast_options& OPT, typename Dst, typename Src>
__simd_vf__ inline void PyAscTeCastVF(Dst dst, Src src, uint32_t count)
{
    using T = typename Src::data_type;
    using R = typename asc::te::experimental::reg_tensor<T>::reg_type;
    using Index = typename PyAscTeGatherIndex<sizeof(T)>::type;
    constexpr uint32_t lanes = sizeof(R) / sizeof(T);
    const uint32_t whole = count - count % lanes;

    for (uint32_t offset = 0; offset < whole; offset += lanes) {
        auto coord = asc::te::make_coord(offset);
        auto mask = asc::te::experimental::all_mask<T>();
        auto a = asc::te::experimental::load(src, coord).with_mask(mask);
        asc::te::experimental::store(dst, coord, asc::te::experimental::cast<DstType, OPT>(a));
    }

    const uint32_t tail = count - whole;
    if (tail != 0) {
        uint32_t mask_count = tail;
        auto mask = asc::te::experimental::update_mask<T>(mask_count);
        auto all = asc::te::experimental::all_mask<Index>();
        auto index = asc::te::experimental::min(asc::te::experimental::expand<Index>(all),
                                                static_cast<Index>(tail - 1));
        auto coord = asc::te::make_coord(whole);
        auto a = asc::te::experimental::load_gather<asc::te::experimental::gather_mode::element>(
            src, coord, index, mask);
        asc::te::experimental::store(dst, coord, asc::te::experimental::cast<DstType, OPT>(a));
    }
}

template <typename DstType, const asc::te::experimental::cast_options& OPT, typename Dst, typename Src>
__aicore__ inline void PyAscTeCast(Dst dst, Src src, uint32_t count)
{
    auto layout = asc::te::make_layout(asc::te::make_shape(count));
    auto d = asc::te::make_tensor(dst.data(), layout);
    auto a = asc::te::make_tensor(src.data(), layout);
    PyAscTeCastVF<DstType, OPT>(d, a, count);
}

// Widening cast, ratio 2 (16-bit source -> 32-bit integer destination). A single
// `cast` is not a widening conversion: `layout` selects *source-lane parity*, and
// a dav-3510 measurement of a half->float cast with layout=zero yielded
// dst[i] = src[2i] - the even half of the source, compacted. A full widening
// therefore takes both parities and interleaves them, which is what the
// store_sideband_mode::intlv overload does:
//   dst[2i] = even[i] = src[2i],  dst[2i+1] = odd[i] = src[2i+1].
//
// That interleaved store accepts b4/b8/b16 and int32_t/uint32_t destinations but
// not float (reg_data_store_impl.h), so ratio-2 widening is bound for the integer
// destinations only; half->float stays outstanding for that reason, not the lane
// model.
//
// One iteration reads one source register of elements and writes exactly as many
// destination elements, so `count` must be a whole multiple of the source lane
// count - the interleaved store always writes whole registers, and the lowering
// rejects a remainder rather than writing past the tensor.
template <typename DstType, const asc::te::experimental::cast_options& OPT_EVEN,
          const asc::te::experimental::cast_options& OPT_ODD, typename Dst, typename Src>
__simd_vf__ inline void PyAscTeCastWiden2VF(Dst dst, Src src, uint32_t count)
{
    using T = typename Src::data_type;
    using R = typename asc::te::experimental::reg_tensor<T>::reg_type;
    constexpr uint32_t lanes = sizeof(R) / sizeof(T);

    for (uint32_t offset = 0; offset < count; offset += lanes) {
        auto coord = asc::te::make_coord(offset);
        auto mask = asc::te::experimental::all_mask<T>();
        auto a = asc::te::experimental::load(src, coord).with_mask(mask);
        auto even = asc::te::experimental::cast<DstType, OPT_EVEN>(a);
        auto odd = asc::te::experimental::cast<DstType, OPT_ODD>(a);
        asc::te::experimental::store(dst, coord, even, odd);
    }
}

template <typename DstType, const asc::te::experimental::cast_options& OPT_EVEN,
          const asc::te::experimental::cast_options& OPT_ODD, typename Dst, typename Src>
__aicore__ inline void PyAscTeCastWiden2(Dst dst, Src src, uint32_t count)
{
    auto layout = asc::te::make_layout(asc::te::make_shape(count));
    auto d = asc::te::make_tensor(dst.data(), layout);
    auto a = asc::te::make_tensor(src.data(), layout);
    PyAscTeCastWiden2VF<DstType, OPT_EVEN, OPT_ODD>(d, a, count);
}

// ``expand`` is the reverse pairing of ``select``: the mask goes in, data lanes
// come out. One mask register covers eight elements of a 32-bit destination, so
// the source advances eight elements at a time while the destination advances a
// full register.
template <typename T, typename Dst, typename Cond>
__simd_vf__ inline void PyAscTeExpandVF(Dst dst, Cond cond, uint32_t count)
{
    using R = typename asc::te::experimental::reg_tensor<T>::reg_type;
    constexpr uint32_t lanes = sizeof(R) / sizeof(T);

    for (uint32_t offset = 0; offset < count; offset += lanes) {
        auto coord = asc::te::make_coord(offset);
        auto c = asc::te::experimental::load<bool>(cond, coord);
        asc::te::experimental::store(dst, coord, asc::te::experimental::expand<T>(c));
    }
}

template <typename T, typename Dst, typename Cond>
__aicore__ inline void PyAscTeExpand(Dst dst, Cond cond, uint32_t count)
{
    auto layout = asc::te::make_layout(asc::te::make_shape(count));
    auto d = asc::te::make_tensor(dst.data(), layout);
    auto c = asc::te::make_tensor(cond.data(), layout);
    PyAscTeExpandVF<T>(d, c, count);
}

// ``pack`` narrows and ``unpack`` widens by 16 bits, one element per element.
// The two views therefore advance by different lane counts: the source lane
// count drives the loop, and each iteration moves exactly that many elements.
// `pack` narrows one element per element, but the two *register halves* hold
// different element counts - a 256-byte source register of 16-bit elements
// holds 128, and its narrowed form is 128 bytes, half a destination register.
// `part` selects which half of the destination register is written, so `high`
// lands its results half a register further along: a measured dav-3510 run
// confirmed that reading it as "upper half" leaves the low half zero, while
// reading it as a half-register shift places every element exactly.
template <asc::te::experimental::high_low_part PART, typename DstType, typename SrcType, typename Dst, typename Src>
__simd_vf__ inline void PyAscTePackVF(Dst dst, Src src, uint32_t count)
{
    using T = typename Src::data_type;
    using R = typename asc::te::experimental::reg_tensor<T>::reg_type;
    using D = typename asc::te::experimental::reg_tensor<DstType>::reg_type;
    constexpr uint32_t srcLanes = sizeof(R) / sizeof(T);
    constexpr uint32_t dstLanes = sizeof(D) / sizeof(DstType);
    // One source register yields half a destination register; `high` writes the
    // far half, so its results sit `dstLanes / 2` elements further along.
    constexpr uint32_t half = dstLanes / 2;
    constexpr uint32_t step = dstLanes / 2;
    constexpr uint32_t shift = PART == asc::te::experimental::high_low_part::high ? half : 0;

    for (uint32_t offset = 0; offset + step <= count; offset += step) {
        auto srcCoord = asc::te::make_coord(offset);
        auto dstCoord = asc::te::make_coord(offset + shift);
        auto mask = asc::te::experimental::all_mask<T>();
        auto a = asc::te::experimental::load(src, srcCoord).with_mask(mask);
        uint32_t keep = step;
        asc::te::experimental::store(
            dst, dstCoord,
            asc::te::experimental::pack<PART, SrcType>(a).with_mask(
                asc::te::experimental::update_mask<DstType>(keep)));
    }
}

template <asc::te::experimental::high_low_part PART, typename DstType, typename SrcType, typename Dst, typename Src>
__aicore__ inline void PyAscTePack(Dst dst, Src src, uint32_t count)
{
    auto layout = asc::te::make_layout(asc::te::make_shape(count));
    auto d = asc::te::make_tensor(dst.data(), layout);
    auto a = asc::te::make_tensor(src.data(), layout);
    PyAscTePackVF<PART, DstType, SrcType>(d, a, count);
}

// `unpack` is the reverse ratio: one source register of 8-bit elements holds
// 256, of which `unpack` widens 128 into the destination register, so the loop
// advances by the destination lane count. A 512-element dav-3510 run came back
// exact once the step matched that count rather than the source's. Only the low
// half is bound, for the same reason as `pack`.
template <asc::te::experimental::high_low_part PART, typename DstType, typename SrcType, typename Dst, typename Src>
__simd_vf__ inline void PyAscTeUnpackVF(Dst dst, Src src, uint32_t count)
{
    using T = typename Src::data_type;
    using D = typename asc::te::experimental::reg_tensor<DstType>::reg_type;
    constexpr uint32_t dstLanes = sizeof(D) / sizeof(DstType);

    for (uint32_t offset = 0; offset + dstLanes <= count; offset += dstLanes) {
        auto coord = asc::te::make_coord(offset);
        auto mask = asc::te::experimental::all_mask<T>();
        auto a = asc::te::experimental::load(src, coord).with_mask(mask);
        asc::te::experimental::store(dst, coord, asc::te::experimental::unpack<PART, SrcType>(a));
    }
}

template <asc::te::experimental::high_low_part PART, typename DstType, typename SrcType, typename Dst, typename Src>
__aicore__ inline void PyAscTeUnpack(Dst dst, Src src, uint32_t count)
{
    auto layout = asc::te::make_layout(asc::te::make_shape(count));
    auto d = asc::te::make_tensor(dst.data(), layout);
    auto a = asc::te::make_tensor(src.data(), layout);
    PyAscTeUnpackVF<PART, DstType, SrcType>(d, a, count);
}

// ``fill_`` is `asc_duplicate_scalar` over a whole tensor: one scalar broadcast
// to every lane. It is the register-level fill, distinct from the L1-side
// `te.fill`.
template <typename T, typename Dst, typename Scalar>
__simd_vf__ inline void PyAscTeRegFillVF(Dst dst, Scalar value, uint32_t count)
{
    using R = typename asc::te::experimental::reg_tensor<T>::reg_type;
    constexpr uint32_t lanes = sizeof(R) / sizeof(T);

    for (uint32_t offset = 0; offset < count; offset += lanes) {
        auto coord = asc::te::make_coord(offset);
        // The value form is `fill<N, T>(value)`; N is the register count and must
        // be named because T is deduced but N defaults the other way round.
        asc::te::experimental::store(dst, coord, asc::te::experimental::fill<1, T>(value));
    }
}

template <typename T, typename Dst, typename Scalar>
__aicore__ inline void PyAscTeRegFill(Dst dst, Scalar value, uint32_t count)
{
    auto layout = asc::te::make_layout(asc::te::make_shape(count));
    auto d = asc::te::make_tensor(dst.data(), layout);
    PyAscTeRegFillVF<T>(d, value, count);
}

template <int16_t OFFSET, typename T, typename Dst, typename Src>
__simd_vf__ inline void PyAscTeMoveMaskVF(Dst dst, Src src)
{
    auto coord = asc::te::make_coord(0);
    auto mask = asc::te::experimental::all_mask<T>();
    auto a = asc::te::experimental::load(src, coord).with_mask(mask);
    uint32_t words = 8;
    asc::te::experimental::store(
        dst, coord,
        asc::te::experimental::move_mask<OFFSET>(a).with_mask(
            asc::te::experimental::update_mask<uint32_t>(words)));
}

template <int16_t OFFSET, typename T, typename Dst, typename Src>
__aicore__ inline void PyAscTeMoveMask(Dst dst, Src src)
{
    auto d = asc::te::make_tensor(dst.data(), asc::te::make_layout(asc::te::make_shape(8)));
    auto a = asc::te::make_tensor(src.data(), asc::te::make_layout(asc::te::make_shape(8)));
    PyAscTeMoveMaskVF<OFFSET, T>(d, a);
}

// `histograms` options. The bin half and counting mode are template arguments
// naming one of these objects; the intrinsic takes them by reference, so a
// namespace-scope constant is required rather than a temporary.
#define PYASC_TE_HISTOGRAM_OPT(half, mode)                                                  \
    constexpr asc::te::experimental::histogram_options PyAscTeHistogramOpt_##half##_##mode{ \
        asc::te::experimental::histogram_half::half, asc::te::experimental::histogram_mode::mode}

PYASC_TE_HISTOGRAM_OPT(low, frequency);
PYASC_TE_HISTOGRAM_OPT(low, cumulative);
PYASC_TE_HISTOGRAM_OPT(high, frequency);
PYASC_TE_HISTOGRAM_OPT(high, cumulative);

#undef PYASC_TE_HISTOGRAM_OPT

// A 256-byte uint16 register holds 128 bins, so the accumulator is read and
// written whole each iteration rather than per source lane. `count` is the
// source element count.
template <const asc::te::experimental::histogram_options& OPTIONS, typename Dst, typename Src>
__simd_vf__ inline void PyAscTeHistogramsVF(Dst dst, Src src, uint32_t count)
{
    using U = typename Src::data_type;
    using T = typename Dst::data_type;
    using SR = typename asc::te::experimental::reg_tensor<U>::reg_type;
    constexpr uint32_t srcLanes = sizeof(SR) / sizeof(U);
    constexpr uint32_t bins = 128;

    for (uint32_t offset = 0; offset < count; offset += srcLanes) {
        auto coord = asc::te::make_coord(offset);
        // The register is 256 lanes whatever the tensor length, and the intrinsic
        // counts every lane whose mask bit is set - so a short tail would count
        // its uninitialised lanes into bin 0. A measured 32-element source
        // returned bin 0 = 224, exactly the 256 - 32 lanes that were read but
        // never written. The tail therefore needs an explicit lane mask.
        const uint32_t remaining = count - offset;
        const uint32_t active = remaining < srcLanes ? remaining : srcLanes;
        auto mask = asc::te::experimental::all_mask<U>();
        auto a = asc::te::experimental::load(src, coord).with_mask(mask);
        if (active != srcLanes) {
            uint32_t activeCount = active;
            a = a.with_mask(asc::te::experimental::update_mask<U>(activeCount));
        }
        auto binCoord = asc::te::make_coord(0);
        uint32_t readBins = bins;
        auto acc = asc::te::experimental::load(dst, binCoord).with_mask(
            asc::te::experimental::update_mask<T>(readBins));
        uint32_t writeBins = bins;
        asc::te::experimental::store(dst, binCoord,
                                     asc::te::experimental::histograms<OPTIONS, T>(acc, a).with_mask(
                                         asc::te::experimental::update_mask<T>(writeBins)));
    }
}

template <const asc::te::experimental::histogram_options& OPTIONS, typename Dst, typename Src>
__aicore__ inline void PyAscTeHistograms(Dst dst, Src src, uint32_t count)
{
    auto srcLayout = asc::te::make_layout(asc::te::make_shape(count));
    auto dstLayout = asc::te::make_layout(asc::te::make_shape(128));
    auto d = asc::te::make_tensor(dst.data(), dstLayout);
    auto a = asc::te::make_tensor(src.data(), srcLayout);
    PyAscTeHistogramsVF<OPTIONS>(d, a, count);
}

template <typename T, typename Dst, typename Src, typename Cond>
__simd_vf__ inline void PyAscTeCompressVF(Dst dst, Src src, Cond cond, uint32_t count)
{
    using R = typename asc::te::experimental::reg_tensor<T>::reg_type;
    constexpr uint32_t lanes = sizeof(R) / sizeof(T);
    for (uint32_t offset = 0; offset < count; offset += lanes) {
        auto coord = asc::te::make_coord(offset);
        auto mask = asc::te::experimental::all_mask<T>();
        auto a = asc::te::experimental::load(src, coord).with_mask(mask);
        auto c = asc::te::experimental::load<bool>(cond, coord);
        // `compress` carries the source mask onto its result, and `store`
        // honours that mask - so storing it unchanged writes the compacted
        // values back to the lanes they came from, which measures as "the input,
        // unchanged". The result already zero-fills every lane past the selected
        // prefix, so an all-lanes store writes exactly the documented layout:
        // compacted values low, zeros after.
        auto compacted = asc::te::experimental::compress<T>(a.with_mask(c));
        asc::te::experimental::store(dst, coord, compacted.with_mask(asc::te::experimental::all_mask<T>()));
    }
}

template <typename T, typename Dst, typename Src, typename Cond>
__aicore__ inline void PyAscTeCompress(Dst dst, Src src, Cond cond, uint32_t count)
{
    auto layout = asc::te::make_layout(asc::te::make_shape(count));
    auto d = asc::te::make_tensor(dst.data(), layout);
    auto a = asc::te::make_tensor(src.data(), layout);
    auto c = asc::te::make_tensor(cond.data(), layout);
    PyAscTeCompressVF<T>(d, a, c, count);
}

// ``move`` merges the mask-selected elements of src into dst: everything the
// condition does not select keeps its destination value, so the destination is
// loaded, merged, and stored back.
template <typename T, typename Dst, typename Src, typename Cond>
__simd_vf__ inline void PyAscTeMoveVF(Dst dst, Src src, Cond cond, uint32_t count)
{
    using R = typename asc::te::experimental::reg_tensor<T>::reg_type;
    constexpr uint32_t lanes = sizeof(R) / sizeof(T);

    for (uint32_t offset = 0; offset < count; offset += lanes) {
        auto coord = asc::te::make_coord(offset);
        auto mask = asc::te::experimental::all_mask<T>();
        auto a = asc::te::experimental::load(src, coord).with_mask(mask);
        // `move(dst, src)` takes no mask argument: the selection rides on src's
        // own mask, which is where the condition register goes.
        auto c = asc::te::experimental::load<bool>(cond, coord);
        auto current = asc::te::experimental::load(dst, coord).with_mask(mask);
        asc::te::experimental::store(dst, coord, asc::te::experimental::move<T>(current, a.with_mask(c)));
    }
}

template <typename T, typename Dst, typename Src, typename Cond>
__aicore__ inline void PyAscTeMove(Dst dst, Src src, Cond cond, uint32_t count)
{
    auto layout = asc::te::make_layout(asc::te::make_shape(count));
    auto d = asc::te::make_tensor(dst.data(), layout);
    auto a = asc::te::make_tensor(src.data(), layout);
    auto c = asc::te::make_tensor(cond.data(), layout);
    PyAscTeMoveVF<T>(d, a, c, count);
}

// The carry pair returns a data register and a mask register. The data half
// stores densely; the carry half stores as the packed eight-word view a mask
// takes, exactly like make_mask writes it.
template <typename T, typename Dst, typename Carry, typename A, typename B>
__simd_vf__ inline void PyAscTeCarryVF(Dst dst, Carry carry, A a, B b, uint32_t count, bool isAdd)
{
    using R = typename asc::te::experimental::reg_tensor<T>::reg_type;
    constexpr uint32_t lanes = sizeof(R) / sizeof(T);

    for (uint32_t offset = 0; offset < count; offset += lanes) {
        auto coord = asc::te::make_coord(offset);
        auto mask = asc::te::experimental::all_mask<T>();
        auto x = asc::te::experimental::load(a, coord).with_mask(mask);
        auto y = asc::te::experimental::load(b, coord).with_mask(mask);
        auto pair = isAdd ? asc::te::experimental::add_carry<T>(x, y)
                          : asc::te::experimental::sub_carry<T>(x, y);
        asc::te::experimental::store(dst, coord, pair.first);
        // One carry register covers a whole 32-byte block of mask bits, so it
        // is written once per data register, at the same element coordinate.
        // A measured dav-3510 run puts the k-th register's carry word at word
        // k, i.e. bit j of word w is the carry of element 8w+j.
        uint32_t carry_words = 8;
        asc::te::experimental::store(
            carry, coord,
            pair.second.with_mask(asc::te::experimental::update_mask<uint32_t>(carry_words)));
    }
}

template <typename T, typename Dst, typename Carry, typename A, typename B>
__aicore__ inline void PyAscTeAddCarry(Dst dst, Carry carry, A a, B b, uint32_t count)
{
    auto layout = asc::te::make_layout(asc::te::make_shape(count));
    // One 32-byte mask register accompanies each data register. For 32-bit data
    // a register holds eight elements, which is exactly the eight words a mask
    // occupies, so the carry view is as wide as the data view in elements.
    auto d = asc::te::make_tensor(dst.data(), layout);
    auto c = asc::te::make_tensor(carry.data(), asc::te::make_layout(asc::te::make_shape(count)));
    auto x = asc::te::make_tensor(a.data(), layout);
    auto y = asc::te::make_tensor(b.data(), layout);
    PyAscTeCarryVF<T>(d, c, x, y, count, true);
}

template <typename T, typename Dst, typename Carry, typename A, typename B>
__aicore__ inline void PyAscTeSubCarry(Dst dst, Carry carry, A a, B b, uint32_t count)
{
    auto layout = asc::te::make_layout(asc::te::make_shape(count));
    auto d = asc::te::make_tensor(dst.data(), layout);
    auto c = asc::te::make_tensor(carry.data(), asc::te::make_layout(asc::te::make_shape(count)));
    auto x = asc::te::make_tensor(a.data(), layout);
    auto y = asc::te::make_tensor(b.data(), layout);
    PyAscTeCarryVF<T>(d, c, x, y, count, false);
}

// ``select`` takes its condition as a packed uint32 view, which is the only
// tensor form a mask register has. The helper loads it once per iteration and
// feeds it to the register select; a set bit picks src0.
template <typename T, typename Dst, typename Cond, typename A, typename B>
__simd_vf__ inline void PyAscTeSelectVF(Dst dst, Cond cond, A a, B b, uint32_t count)
{
    using R = typename asc::te::experimental::reg_tensor<T>::reg_type;
    constexpr uint32_t lanes = sizeof(R) / sizeof(T);

    for (uint32_t offset = 0; offset < count; offset += lanes) {
        auto coord = asc::te::make_coord(offset);
        auto mask = asc::te::experimental::all_mask<T>();
        auto x = asc::te::experimental::load(a, coord).with_mask(mask);
        auto y = asc::te::experimental::load(b, coord).with_mask(mask);
        auto c = asc::te::experimental::load<bool>(cond, coord);
        asc::te::experimental::store(dst, coord, asc::te::experimental::select<T>(c, x, y));
    }
}

template <typename T, typename Dst, typename Cond, typename A, typename B>
__aicore__ inline void PyAscTeSelect(Dst dst, A a, B b, Cond cond, uint32_t count)
{
    auto layout = asc::te::make_layout(asc::te::make_shape(count));
    auto d = asc::te::make_tensor(dst.data(), layout);
    auto x = asc::te::make_tensor(a.data(), layout);
    auto y = asc::te::make_tensor(b.data(), layout);
    auto c = asc::te::make_tensor(cond.data(), layout);
    PyAscTeSelectVF<T>(d, c, x, y, count);
}

// ``make_mask`` writes a register mask out to an eight-word packed view. The
// pattern and the lane-granularity dtype are template arguments because the
// mask width follows the element width: a mask selecting half lanes and one
// selecting float lanes are different bitmaps of the same 256-bit register.
template <asc::te::experimental::mask_pattern PATTERN, typename DType, typename Dst>
__simd_vf__ inline void PyAscTeMakeMaskVF(Dst dst)
{
    auto coord = asc::te::make_coord(0);
    // The register holds 256 bits, whatever the lane width, so a mask always
    // occupies the same eight words.
    uint32_t word_count = 8;
    asc::te::experimental::store(
        dst, coord,
        asc::te::experimental::make_mask<PATTERN, DType>().with_mask(
            asc::te::experimental::update_mask<uint32_t>(word_count)));
}

template <asc::te::experimental::mask_pattern PATTERN, typename DType, typename Dst>
__aicore__ inline void PyAscTeMakeMask(Dst dst)
{
    auto layout = asc::te::make_layout(asc::te::make_shape(8));
    auto d = asc::te::make_tensor(dst.data(), layout);
    PyAscTeMakeMaskVF<PATTERN, DType>(d);
}

// ``muls_cast`` is float -> half with a scalar factor. It has two peculiarities
// that a measurement on dav-3510 settled:
//
//   * its result type is a template parameter that appears nowhere in its
//     signature, so `half` must be named explicitly;
//   * `layout` selects a *destination* parity - it converts the whole eight-lane
//     float source and returns the eight halves in the EVEN positions of a
//     sixteen-lane half register, zeroing the odd ones. A direct store therefore
//     writes alternating values and zeros (measured).
//
// Deinterleaving the register against itself compacts those even lanes back
// into eight contiguous halves, which is what a dense store needs. The store is
// masked to `lanes` so the tail of the destination tensor is not written; the
// caller requires `count` to be a whole multiple of the source lane count, so
// no remainder is left over.
template <typename Dst, typename Src, typename Scalar>
__simd_vf__ inline void PyAscTeMulsCastVF(Dst dst, Src src, Scalar scale, uint32_t count)
{
    using T = typename Src::data_type;
    using R = typename asc::te::experimental::reg_tensor<T>::reg_type;
    constexpr uint32_t lanes = sizeof(R) / sizeof(T);

    for (uint32_t offset = 0; offset < count; offset += lanes) {
        auto coord = asc::te::make_coord(offset);
        auto mask = asc::te::experimental::all_mask<T>();
        auto a = asc::te::experimental::load(src, coord).with_mask(mask);
        auto converted = asc::te::experimental::muls_cast<asc::te::experimental::cast_layout::zero, half>(a, scale);
        auto halves = asc::te::experimental::deinterleave<half>(converted, converted);
        uint32_t store_count = lanes;
        asc::te::experimental::store(
            dst, coord, halves.first.with_mask(asc::te::experimental::update_mask<half>(store_count)));
    }
}

template <typename Dst, typename Src, typename Scalar>
__aicore__ inline void PyAscTeMulsCast(Dst dst, Src src, Scalar scale, uint32_t count)
{
    auto layout = asc::te::make_layout(asc::te::make_shape(count));
    auto d = asc::te::make_tensor(dst.data(), layout);
    auto a = asc::te::make_tensor(src.data(), layout);
    PyAscTeMulsCastVF(d, a, scale, count);
}

// Reductions. The intrinsics leave their result in lane 0 (element scope) or in
// the low eight lanes (datablock scope) with the rest zeroed, so the helper
// folds one register's worth of reduction per iteration into a running
// accumulator and finally writes only the result lanes.
//
// Combining is register-wise and safe for both scopes because the unused lanes
// are neutral for every op: they are zero for sum, and the header's own note
// makes masked-off lanes neutral for max/min ("unselected lanes are treated as
// -inf" / "max(-0, +0)"). That is also what lets the tail gather fold in
// without a special case.
template <asc::te::experimental::reduce_scope SCOPE, typename DstType, typename SrcType, typename Dst, typename Src>
__simd_vf__ inline void PyAscTeReduceSumVF(Dst dst, Src src, uint32_t count)
{
    using T = typename Src::data_type;
    using R = typename asc::te::experimental::reg_tensor<T>::reg_type;
    using Index = typename PyAscTeGatherIndex<sizeof(T)>::type;
    constexpr uint32_t lanes = sizeof(R) / sizeof(T);
    constexpr uint32_t resultLanes = SCOPE == asc::te::experimental::reduce_scope::element ? 1U : 8U;
    const uint32_t whole = count - count % lanes;

    auto full = asc::te::experimental::all_mask<T>();
    auto coord0 = asc::te::make_coord(0);
    asc::te::experimental::reg_tensor<DstType> acc;

    if (whole != 0) {
        acc = asc::te::experimental::reduce_sum<SCOPE, DstType>(
            asc::te::experimental::load(src, coord0).with_mask(full));
        for (uint32_t offset = lanes; offset < whole; offset += lanes)
            acc = acc + asc::te::experimental::reduce_sum<SCOPE, DstType>(
                            asc::te::experimental::load(src, asc::te::make_coord(offset)).with_mask(full));
    }

    const uint32_t tail = count - whole;
    if (tail != 0) {
        uint32_t mask_count = tail;
        auto mask = asc::te::experimental::update_mask<T>(mask_count);
        auto all = asc::te::experimental::all_mask<Index>();
        auto index = asc::te::experimental::min(asc::te::experimental::expand<Index>(all),
                                                static_cast<Index>(tail - 1));
        auto partial = asc::te::experimental::reduce_sum<SCOPE, DstType>(
            asc::te::experimental::load_gather<asc::te::experimental::gather_mode::element>(
                src, asc::te::make_coord(whole), index, mask));
        acc = whole == 0 ? partial : acc + partial;
    }

    // update_mask() takes its count by non-const reference (it advances it for
    // the next call), so the result lane count cannot be a constexpr.
    uint32_t result_count = resultLanes;
    asc::te::experimental::store(dst, coord0,
                                 acc.with_mask(asc::te::experimental::update_mask<DstType>(result_count)));
}

template <asc::te::experimental::reduce_scope SCOPE, typename DataType, typename Dst, typename Src>
__simd_vf__ inline void PyAscTeReduceMaxVF(Dst dst, Src src, uint32_t count)
{
    using T = DataType;
    using R = typename asc::te::experimental::reg_tensor<T>::reg_type;
    using Index = typename PyAscTeGatherIndex<sizeof(T)>::type;
    constexpr uint32_t lanes = sizeof(R) / sizeof(T);
    constexpr uint32_t resultLanes = SCOPE == asc::te::experimental::reduce_scope::element ? 1U : 8U;
    const uint32_t whole = count - count % lanes;

    auto full = asc::te::experimental::all_mask<T>();
    auto coord0 = asc::te::make_coord(0);
    asc::te::experimental::reg_tensor<DataType> acc;

    if (whole != 0) {
        acc = asc::te::experimental::reduce_max<SCOPE>(asc::te::experimental::load(src, coord0).with_mask(full));
        for (uint32_t offset = lanes; offset < whole; offset += lanes)
            acc = asc::te::experimental::max(
                acc, asc::te::experimental::reduce_max<SCOPE>(
                         asc::te::experimental::load(src, asc::te::make_coord(offset)).with_mask(full)));
    }

    const uint32_t tail = count - whole;
    if (tail != 0) {
        uint32_t mask_count = tail;
        auto mask = asc::te::experimental::update_mask<T>(mask_count);
        auto all = asc::te::experimental::all_mask<Index>();
        auto index = asc::te::experimental::min(asc::te::experimental::expand<Index>(all),
                                                static_cast<Index>(tail - 1));
        auto partial = asc::te::experimental::reduce_max<SCOPE>(
            asc::te::experimental::load_gather<asc::te::experimental::gather_mode::element>(
                src, asc::te::make_coord(whole), index, mask));
        acc = whole == 0 ? partial : asc::te::experimental::max(acc, partial);
    }

    uint32_t result_count = resultLanes;
    asc::te::experimental::store(dst, coord0,
                                 acc.with_mask(asc::te::experimental::update_mask<DataType>(result_count)));
}

template <asc::te::experimental::reduce_scope SCOPE, typename DataType, typename Dst, typename Src>
__simd_vf__ inline void PyAscTeReduceMinVF(Dst dst, Src src, uint32_t count)
{
    using T = DataType;
    using R = typename asc::te::experimental::reg_tensor<T>::reg_type;
    using Index = typename PyAscTeGatherIndex<sizeof(T)>::type;
    constexpr uint32_t lanes = sizeof(R) / sizeof(T);
    constexpr uint32_t resultLanes = SCOPE == asc::te::experimental::reduce_scope::element ? 1U : 8U;
    const uint32_t whole = count - count % lanes;

    auto full = asc::te::experimental::all_mask<T>();
    auto coord0 = asc::te::make_coord(0);
    asc::te::experimental::reg_tensor<DataType> acc;

    if (whole != 0) {
        acc = asc::te::experimental::reduce_min<SCOPE>(asc::te::experimental::load(src, coord0).with_mask(full));
        for (uint32_t offset = lanes; offset < whole; offset += lanes)
            acc = asc::te::experimental::min(
                acc, asc::te::experimental::reduce_min<SCOPE>(
                         asc::te::experimental::load(src, asc::te::make_coord(offset)).with_mask(full)));
    }

    const uint32_t tail = count - whole;
    if (tail != 0) {
        uint32_t mask_count = tail;
        auto mask = asc::te::experimental::update_mask<T>(mask_count);
        auto all = asc::te::experimental::all_mask<Index>();
        auto index = asc::te::experimental::min(asc::te::experimental::expand<Index>(all),
                                                static_cast<Index>(tail - 1));
        auto partial = asc::te::experimental::reduce_min<SCOPE>(
            asc::te::experimental::load_gather<asc::te::experimental::gather_mode::element>(
                src, asc::te::make_coord(whole), index, mask));
        acc = whole == 0 ? partial : asc::te::experimental::min(acc, partial);
    }

    uint32_t result_count = resultLanes;
    asc::te::experimental::store(dst, coord0,
                                 acc.with_mask(asc::te::experimental::update_mask<DataType>(result_count)));
}

template <asc::te::experimental::reduce_scope SCOPE, typename DstType, typename SrcType, typename Dst, typename Src>
__aicore__ inline void PyAscTeReduceSum(Dst dst, Src src, uint32_t count)
{
    constexpr uint32_t resultSpan = SCOPE == asc::te::experimental::reduce_scope::element ? 1U : 8U;
    auto srcLayout = asc::te::make_layout(asc::te::make_shape(count));
    auto s = asc::te::make_tensor(src.data(), srcLayout);
    // The destination holds only the result lanes, not `count` elements, so it
    // gets a rank-1 view wide enough for exactly those.
    auto dstLayout = asc::te::make_layout(asc::te::make_shape(resultSpan));
    auto d = asc::te::make_tensor(dst.data(), dstLayout);
    PyAscTeReduceSumVF<SCOPE, DstType, SrcType>(d, s, count);
}

template <asc::te::experimental::reduce_scope SCOPE, typename DataType, typename Dst, typename Src>
__aicore__ inline void PyAscTeReduceMax(Dst dst, Src src, uint32_t count)
{
    constexpr uint32_t resultSpan = SCOPE == asc::te::experimental::reduce_scope::element ? 1U : 8U;
    auto srcLayout = asc::te::make_layout(asc::te::make_shape(count));
    auto s = asc::te::make_tensor(src.data(), srcLayout);
    auto dstLayout = asc::te::make_layout(asc::te::make_shape(resultSpan));
    auto d = asc::te::make_tensor(dst.data(), dstLayout);
    PyAscTeReduceMaxVF<SCOPE, DataType>(d, s, count);
}

template <asc::te::experimental::reduce_scope SCOPE, typename DataType, typename Dst, typename Src>
__aicore__ inline void PyAscTeReduceMin(Dst dst, Src src, uint32_t count)
{
    constexpr uint32_t resultSpan = SCOPE == asc::te::experimental::reduce_scope::element ? 1U : 8U;
    auto srcLayout = asc::te::make_layout(asc::te::make_shape(count));
    auto s = asc::te::make_tensor(src.data(), srcLayout);
    auto dstLayout = asc::te::make_layout(asc::te::make_shape(resultSpan));
    auto d = asc::te::make_tensor(dst.data(), dstLayout);
    PyAscTeReduceMinVF<SCOPE, DataType>(d, s, count);
}

// Ternary (fma). Whole-register and tail bodies both evaluate the register
// expression against three loaded operands.
template <typename Dst, typename A, typename B, typename C>
__simd_vf__ inline void PyAscTeFmaVF(Dst dst, A a, B b, C c, uint32_t count)
{
    using T = typename A::data_type;
    using R = typename asc::te::experimental::reg_tensor<T>::reg_type;
    using Index = typename PyAscTeGatherIndex<sizeof(T)>::type;
    constexpr uint32_t lanes = sizeof(R) / sizeof(T);
    const uint32_t whole = count - count % lanes;

    for (uint32_t offset = 0; offset < whole; offset += lanes) {
        auto coord = asc::te::make_coord(offset);
        auto mask = asc::te::experimental::all_mask<T>();
        auto x = asc::te::experimental::load(a, coord).with_mask(mask);
        auto y = asc::te::experimental::load(b, coord).with_mask(mask);
        auto z = asc::te::experimental::load(c, coord).with_mask(mask);
        asc::te::experimental::store(dst, coord, PyAscTeApply<PyAscTeFmaTag>::run(x, y, z));
    }

    const uint32_t tail = count - whole;
    if (tail != 0) {
        uint32_t mask_count = tail;
        auto mask = asc::te::experimental::update_mask<T>(mask_count);
        auto all = asc::te::experimental::all_mask<Index>();
        auto index = asc::te::experimental::min(asc::te::experimental::expand<Index>(all),
                                                static_cast<Index>(tail - 1));
        auto coord = asc::te::make_coord(whole);
        auto x = asc::te::experimental::load_gather<asc::te::experimental::gather_mode::element>(
            a, coord, index, mask);
        auto y = asc::te::experimental::load_gather<asc::te::experimental::gather_mode::element>(
            b, coord, index, mask);
        auto z = asc::te::experimental::load_gather<asc::te::experimental::gather_mode::element>(
            c, coord, index, mask);
        asc::te::experimental::store(dst, coord, PyAscTeApply<PyAscTeFmaTag>::run(x, y, z));
    }
}

template <typename Dst, typename A, typename B, typename C>
__aicore__ inline void PyAscTeFma(Dst dst, A a, B b, C c, uint32_t count)
{
    auto layout = asc::te::make_layout(asc::te::make_shape(count));
    auto d = asc::te::make_tensor(dst.data(), layout);
    auto x = asc::te::make_tensor(a.data(), layout);
    auto y = asc::te::make_tensor(b.data(), layout);
    auto z = asc::te::make_tensor(c.data(), layout);
    PyAscTeFmaVF(d, x, y, z, count);
}

// Accumulator composites (``madd`` / ``mula``). These differ from the binary
// bodies in one way: the destination is also an input. Upstream takes the
// accumulator ``reg_tensor`` by non-const reference and folds the sources into
// it, reading ``dst.mask`` rather than ``src0.mask``, so both the loop body and
// the tail load dst first and hand the loaded value to the register call as an
// lvalue.
template <typename Operation, typename Dst, typename A, typename B>
__simd_vf__ inline void PyAscTeAccumulateVF(Dst dst, A a, B b, uint32_t count)
{
    using T = typename A::data_type;
    using R = typename asc::te::experimental::reg_tensor<T>::reg_type;
    using Index = typename PyAscTeGatherIndex<sizeof(T)>::type;
    constexpr uint32_t lanes = sizeof(R) / sizeof(T);
    const uint32_t whole = count - count % lanes;

    for (uint32_t offset = 0; offset < whole; offset += lanes) {
        auto coord = asc::te::make_coord(offset);
        auto mask = asc::te::experimental::all_mask<T>();
        auto accum = asc::te::experimental::load(dst, coord).with_mask(mask);
        auto x = asc::te::experimental::load(a, coord).with_mask(mask);
        auto y = asc::te::experimental::load(b, coord).with_mask(mask);
        asc::te::experimental::store(dst, coord, PyAscTeApply<Operation>::accumulate(accum, x, y));
    }

    const uint32_t tail = count - whole;
    if (tail != 0) {
        uint32_t mask_count = tail;
        auto mask = asc::te::experimental::update_mask<T>(mask_count);
        auto all = asc::te::experimental::all_mask<Index>();
        auto index = asc::te::experimental::min(asc::te::experimental::expand<Index>(all),
                                                static_cast<Index>(tail - 1));
        auto coord = asc::te::make_coord(whole);
        auto accum = asc::te::experimental::load_gather<asc::te::experimental::gather_mode::element>(
            dst, coord, index, mask);
        auto x = asc::te::experimental::load_gather<asc::te::experimental::gather_mode::element>(
            a, coord, index, mask);
        auto y = asc::te::experimental::load_gather<asc::te::experimental::gather_mode::element>(
            b, coord, index, mask);
        asc::te::experimental::store(dst, coord, PyAscTeApply<Operation>::accumulate(accum, x, y));
    }
}

template <typename Operation, typename Dst, typename A, typename B>
__aicore__ inline void PyAscTeAccumulate(Dst dst, A a, B b, uint32_t count)
{
    auto layout = asc::te::make_layout(asc::te::make_shape(count));
    auto d = asc::te::make_tensor(dst.data(), layout);
    auto x = asc::te::make_tensor(a.data(), layout);
    auto y = asc::te::make_tensor(b.data(), layout);
    PyAscTeAccumulateVF<Operation>(d, x, y, count);
}

#define PYASC_TE_ACCUMULATOR_WRAPPER(name, tag)                   \
    template <typename Dst, typename A, typename B>               \
    __aicore__ inline void name(Dst dst, A a, B b, uint32_t count) \
    {                                                             \
        PyAscTeAccumulate<tag>(dst, a, b, count);                 \
    }

PYASC_TE_ACCUMULATOR_WRAPPER(PyAscTeMadd, PyAscTeMaddTag)
PYASC_TE_ACCUMULATOR_WRAPPER(PyAscTeMula, PyAscTeMulaTag)

#undef PYASC_TE_ACCUMULATOR_WRAPPER


// Reorder pair: one register call producing two results, stored into two
// destinations. The register op is src0/src1 -> (dst0, dst1); the tail uses the
// same gather as the other bodies because load() reads a whole register.
template <bool INTERLEAVE, typename Dst0, typename Dst1, typename A, typename B>
__simd_vf__ inline void PyAscTeReorderVF(Dst0 dst0, Dst1 dst1, A a, B b, uint32_t count)
{
    using T = typename A::data_type;
    using R = typename asc::te::experimental::reg_tensor<T>::reg_type;
    using Index = typename PyAscTeGatherIndex<sizeof(T)>::type;
    constexpr uint32_t lanes = sizeof(R) / sizeof(T);
    const uint32_t whole = count - count % lanes;

    for (uint32_t offset = 0; offset < whole; offset += lanes) {
        auto coord = asc::te::make_coord(offset);
        auto mask = asc::te::experimental::all_mask<T>();
        auto x = asc::te::experimental::load(a, coord).with_mask(mask);
        auto y = asc::te::experimental::load(b, coord).with_mask(mask);
        auto pair = INTERLEAVE ? asc::te::experimental::interleave(x, y)
                               : asc::te::experimental::deinterleave(x, y);
        asc::te::experimental::store(dst0, coord, pair.first);
        asc::te::experimental::store(dst1, coord, pair.second);
    }

    const uint32_t tail = count - whole;
    if (tail != 0) {
        uint32_t mask_count = tail;
        auto mask = asc::te::experimental::update_mask<T>(mask_count);
        auto all = asc::te::experimental::all_mask<Index>();
        auto index = asc::te::experimental::min(asc::te::experimental::expand<Index>(all),
                                                static_cast<Index>(tail - 1));
        auto coord = asc::te::make_coord(whole);
        auto x = asc::te::experimental::load_gather<asc::te::experimental::gather_mode::element>(
            a, coord, index, mask);
        auto y = asc::te::experimental::load_gather<asc::te::experimental::gather_mode::element>(
            b, coord, index, mask);
        auto pair = INTERLEAVE ? asc::te::experimental::interleave(x, y)
                               : asc::te::experimental::deinterleave(x, y);
        asc::te::experimental::store(dst0, coord, pair.first);
        asc::te::experimental::store(dst1, coord, pair.second);
    }
}

template <bool INTERLEAVE, typename Dst0, typename Dst1, typename A, typename B>
__aicore__ inline void PyAscTeReorder(Dst0 dst0, Dst1 dst1, A a, B b, uint32_t count)
{
    auto layout = asc::te::make_layout(asc::te::make_shape(count));
    auto d0 = asc::te::make_tensor(dst0.data(), layout);
    auto d1 = asc::te::make_tensor(dst1.data(), layout);
    auto x = asc::te::make_tensor(a.data(), layout);
    auto y = asc::te::make_tensor(b.data(), layout);
    PyAscTeReorderVF<INTERLEAVE>(d0, d1, x, y, count);
}

#define PYASC_TE_REORDER_WRAPPER(name, flag)                                    \
    template <typename Dst0, typename Dst1, typename A, typename B>             \
    __aicore__ inline void name(Dst0 dst0, Dst1 dst1, A a, B b, uint32_t count) \
    {                                                                           \
        PyAscTeReorder<flag>(dst0, dst1, a, b, count);                          \
    }

PYASC_TE_REORDER_WRAPPER(PyAscTeInterleave, true)
PYASC_TE_REORDER_WRAPPER(PyAscTeDeinterleave, false)

#undef PYASC_TE_REORDER_WRAPPER

// ``mull`` is the odd member of the two-destination family: its halves are the
// low and high 32-bit words of the 64-bit product, so they are stored exactly
// like the reorder pair's. Only the register call differs.
template <typename Dst0, typename Dst1, typename A, typename B>
__simd_vf__ inline void PyAscTeMullVF(Dst0 dst0, Dst1 dst1, A a, B b, uint32_t count)
{
    using T = typename A::data_type;
    using R = typename asc::te::experimental::reg_tensor<T>::reg_type;
    using Index = typename PyAscTeGatherIndex<sizeof(T)>::type;
    constexpr uint32_t lanes = sizeof(R) / sizeof(T);
    const uint32_t whole = count - count % lanes;

    for (uint32_t offset = 0; offset < whole; offset += lanes) {
        auto coord = asc::te::make_coord(offset);
        auto mask = asc::te::experimental::all_mask<T>();
        auto x = asc::te::experimental::load(a, coord).with_mask(mask);
        auto y = asc::te::experimental::load(b, coord).with_mask(mask);
        auto pair = asc::te::experimental::mull(x, y);
        asc::te::experimental::store(dst0, coord, pair.first);
        asc::te::experimental::store(dst1, coord, pair.second);
    }

    const uint32_t tail = count - whole;
    if (tail != 0) {
        uint32_t mask_count = tail;
        auto mask = asc::te::experimental::update_mask<T>(mask_count);
        auto all = asc::te::experimental::all_mask<Index>();
        auto index = asc::te::experimental::min(asc::te::experimental::expand<Index>(all),
                                                static_cast<Index>(tail - 1));
        auto coord = asc::te::make_coord(whole);
        auto x = asc::te::experimental::load_gather<asc::te::experimental::gather_mode::element>(
            a, coord, index, mask);
        auto y = asc::te::experimental::load_gather<asc::te::experimental::gather_mode::element>(
            b, coord, index, mask);
        auto pair = asc::te::experimental::mull(x, y);
        asc::te::experimental::store(dst0, coord, pair.first);
        asc::te::experimental::store(dst1, coord, pair.second);
    }
}

template <typename Dst0, typename Dst1, typename A, typename B>
__aicore__ inline void PyAscTeMull(Dst0 dst0, Dst1 dst1, A a, B b, uint32_t count)
{
    auto layout = asc::te::make_layout(asc::te::make_shape(count));
    auto d0 = asc::te::make_tensor(dst0.data(), layout);
    auto d1 = asc::te::make_tensor(dst1.data(), layout);
    auto x = asc::te::make_tensor(a.data(), layout);
    auto y = asc::te::make_tensor(b.data(), layout);
    PyAscTeMullVF(d0, d1, x, y, count);
}
"""

_STATIC_HELPERS = r"""using namespace asc::te;

// ``block_idx`` is the compiler builtin AIC-level block index; the sub-block
// accessors are the Tensor API's own (see tensor_api/utils/utils.h). Together
// they keep the retired AscendC::GetBlockIdx() contract: a global AIV index of
// ``block_idx * get_sub_block_num() + get_sub_block_id()``, and the plain
// ``block_idx`` on AIC, where there is one sub-block. The id is only read when
// a core actually has several sub-blocks, so a single-sub-block AIC never
// depends on the sub-block-id register.
__aicore__ inline int32_t PyAscTeBlockIdx()
{
    const int64_t sub_num = get_sub_block_num();
    const int64_t sub_id = sub_num > 1 ? get_sub_block_id() : 0;
    return static_cast<int32_t>(block_idx * sub_num + sub_id);
}

template <typename Tensor, typename Coord, typename Shape>
__aicore__ inline auto PyAscTeSlice(Tensor tensor, Coord coord, Shape shape)
{
    return slice(tensor, coord, shape);
}

template <typename Shape>
__aicore__ inline auto PyAscTeSizeShape(Shape shape)
{
    return size(make_layout(shape));
}

template <typename Layout>
__aicore__ inline auto PyAscTeSizeLayout(Layout layout)
{
    return size(layout);
}

template <typename Tensor>
__aicore__ inline auto PyAscTeSizeTensor(Tensor tensor)
{
    return tensor.size();
}

template <typename Atom, typename Params>
__aicore__ inline auto PyAscTeWith(Atom atom, Params params)
{
    return atom.with(params);
}

template <cache_mode CACHE_MODE, typename Tensor>
__aicore__ inline void PyAscTeSetL2CacheHint(Tensor& tensor)
{
    tensor.set_l2_cache_hint(CACHE_MODE);
}

template <typename Layout>
__aicore__ inline void PyAscTePrintLayout(Layout layout)
{
    print_layout(layout);
}

__aicore__ inline auto PyAscTeMmadParams(uint32_t m, uint32_t n, uint32_t k, uint32_t unitFlag, bool cmatrixInitVal)
{
    return mmad_params{static_cast<uint16_t>(m), static_cast<uint16_t>(n), static_cast<uint16_t>(k),
                       static_cast<unit_flag_mode>(unitFlag), cmatrixInitVal};
}

__aicore__ inline auto PyAscTeFixpipeParams(uint32_t unitFlag, uint32_t subBlockId)
{
    return l0c_to_ub_params{static_cast<unit_flag_mode>(unitFlag), static_cast<uint8_t>(subBlockId)};
}

__aicore__ inline auto PyAscTeGmToUbParams(uint32_t leftPadding, uint32_t rightPadding, bool constantPad)
{
    return gm_to_ub_params{static_cast<uint8_t>(leftPadding), static_cast<uint8_t>(rightPadding), constantPad};
}

template <typename Atom>
__aicore__ inline auto PyAscTeWith(Atom atom, l0c_to_ub_params params)
{
    return atom.with(params.unit_flag);
}

template <typename Atom>
__aicore__ inline auto PyAscTeWithL0C2UB(Atom atom, l0c_to_ub_params params)
{
    return atom.with(params);
}

#define PYASC_TE_DEFINE_ASYNC_TOKEN(RESOURCE, PIPE)                       \
    struct PyAscTeToken##RESOURCE {};                                     \
    __aicore__ inline auto PyAscTeIssueToken##RESOURCE()                  \
    {                                                                     \
        return PyAscTeToken##RESOURCE{};                                  \
    }                                                                     \
    template <typename... Tokens>                                         \
    __aicore__ inline auto PyAscTeJoinToken##RESOURCE(Tokens...)          \
    {                                                                     \
        return PyAscTeToken##RESOURCE{};                                  \
    }                                                                     \
    __aicore__ inline void PyAscTeWaitToken##RESOURCE(                    \
        const PyAscTeToken##RESOURCE&)                                    \
    {                                                                     \
        sync_pipe(pipe_t::PIPE);                                          \
    }

PYASC_TE_DEFINE_ASYNC_TOKEN(MTE1, PIPE_MTE1)
PYASC_TE_DEFINE_ASYNC_TOKEN(MTE2, PIPE_MTE2)
PYASC_TE_DEFINE_ASYNC_TOKEN(MTE3, PIPE_MTE3)
PYASC_TE_DEFINE_ASYNC_TOKEN(FIX, PIPE_FIX)
PYASC_TE_DEFINE_ASYNC_TOKEN(CUBE, PIPE_M)
PYASC_TE_DEFINE_ASYNC_TOKEN(V, PIPE_V)
#undef PYASC_TE_DEFINE_ASYNC_TOKEN

struct PyAscTeMmadTraitDefault
{
    using TraitType = mmad_trait;
    static constexpr const TraitType value = TraitType{};
};

template <int32_t FM_OFFSET, bool K_DIRECTION_ALIGN, bool CMATRIX_SOURCE, bool DISABLE_GEMV, mmad_type TYPE>
struct PyAscTeMmadTrait
{
    using TraitType = mmad_trait;
    static constexpr const TraitType value = TraitType{FM_OFFSET, K_DIRECTION_ALIGN, CMATRIX_SOURCE, DISABLE_GEMV, TYPE};
};

__aicore__ inline auto PyAscTeMakeMmad()
{
    return make_mmad(mmad_operation{});
}

template <typename Trait>
__aicore__ inline auto PyAscTeMakeMmad(Trait trait)
{
    return make_mmad(mmad_operation{}, trait);
}
"""

# #te.copy_trait field -> the (C++ template parameter type, name) the Tensor API
# trait struct declares for it. The route's trait_args list gives the order, which
# is the same order te-to-emitasc puts into emitasc.call_opaque template_args.
_TRAIT_ARG_CPP = {
    "transposed": ("bool", "TRANSPOSED"),
    "roundMode": ("round_mode", "ROUND_MODE"),
    "enableRelu": ("bool", "RELU"),
    "enableChannelSplit": ("bool", "CHANNEL_SPLIT"),
    "dualDst": ("dual_dst_mode", "DUAL_DST_CTL"),
}


def _route_cpp_type(route) -> str:
    """Snake-case asc::te atom type for one route (`copy_gm_to_l1`)."""
    return route["cpp_type"]


def _route_trait_type(route) -> str:
    """Snake-case trait type for one route (`gm_to_l1_trait`)."""
    cpp_type = _route_cpp_type(route)
    if cpp_type == "mmad_operation":
        return "mmad_trait"
    if cpp_type.startswith("copy_"):
        return cpp_type[len("copy_"):] + "_trait"
    return cpp_type + "_trait"


def _copy_trait_wrapper(route) -> str:
    """The Tensor API trait struct te-to-emitasc names for one copy route."""
    trait_type = _route_trait_type(route)
    params = [_TRAIT_ARG_CPP[field] for field in route["trait_args"]]
    header = ""
    if params:
        header = "template <" + ", ".join(f"{ty} {name}" for ty, name in params) + ">\n"
    # NOTE: L1→L0* traits are empty structs; the transpose is inferred from the
    # dst/src layout patterns, not carried in the trait. The TRANSPOSED template
    # parameter is kept for call-site compatibility but the value must be
    # default-constructed, otherwise bisheng reports "excess elements in struct
    # initializer".
    if route["trait_kind"] == "Fixpipe":
        init = "{" + ", ".join(name for _, name in params) + "}"
    else:
        init = "{}"
    return (f"{header}struct {route['trait_callee']}\n"
            "{\n"
            f"    using TraitType = {trait_type};\n"
            f"    static constexpr const TraitType value = TraitType{init};\n"
            "};\n")


def _copy_factory(route) -> str:
    """The make_copy factory pair te-to-emitasc calls for one copy route."""
    cpp_type = _route_cpp_type(route)
    return (f"__aicore__ inline auto {route['make_callee']}()\n"
            "{\n"
            f"    return make_copy({cpp_type}{{}});\n"
            "}\n"
            "\n"
            "template <typename Trait>\n"
            f"__aicore__ inline auto {route['make_callee']}(Trait trait)\n"
            "{\n"
            f"    return make_copy({cpp_type}{{}}, trait);\n"
            "}\n")


def _route_helpers() -> str:
    blocks = ["// Generated from experimental/te/include/te/Dialect/Te/IR/TeRoutes.td."]
    for route in _route_data.COPY_ROUTES:
        blocks.append(_copy_trait_wrapper(route))
        blocks.append(_copy_factory(route))
    return "\n".join(blocks)


_TENSOR_API_HELPERS = _STATIC_HELPERS + "\n" + _route_helpers()

_TUPLE_KINDS = {"make_shape": "shape", "make_coord": "coord", "make_stride": "stride"}


def emit_tuple(func_name: str, values: Sequence):
    return _require_structured("tuple").te_make_tuple(_TUPLE_KINDS.get(func_name, "shape"), list(values))


def emit_layout(layout: Layout):
    return _require_structured("layout").te_make_layout(layout)


def _coerce_te_layout(st, layout):
    from . import _te_values
    if isinstance(layout, _te_values.TeLayout):
        return layout
    if isinstance(layout, Layout):
        return st.te_make_layout(layout)
    raise TypeError(f"expected a te Layout descriptor or TeLayout, got {layout.__class__.__name__}")


def emit_composition(outer, inner):
    st = _require_structured("composition")
    return st.te_composition(_coerce_te_layout(st, outer), _coerce_te_layout(st, inner))


def emit_logical_divide(layout, divisor):
    st = _require_structured("logical_divide")
    return st.te_logical_divide(_coerce_te_layout(st, layout), _coerce_te_layout(st, divisor))


def emit_coalesce(layout):
    st = _require_structured("coalesce")
    return st.te_coalesce(_coerce_te_layout(st, layout))


def emit_complement(layout, codomain=None):
    st = _require_structured("complement")
    return st.te_complement(_coerce_te_layout(st, layout), codomain)


def emit_blocked_product(block, grid):
    st = _require_structured("blocked_product")
    return st.te_blocked_product(_coerce_te_layout(st, block), _coerce_te_layout(st, grid))


def make_gm_pointer(addr: GlobalAddress, dtype=None):
    dtype = dtype or addr.dtype
    return _require_structured("make_mem_ptr").te_make_pointer(addr, AddressSpace.gm, dtype)


def make_local_pointer(engine: AddressSpace, dtype, offset=0):
    if engine == AddressSpace.gm:
        raise ValueError("GM pointers must be created from a GlobalAddress")
    return _require_structured("make_local_mem_ptr").te_make_local_pointer(engine, dtype, offset)


def emit_make_tensor(ptr, layout):
    return _require_structured("make_tensor").te_make_tensor(ptr, layout)


def emit_slice(tensor, coord, info):
    return _require_structured("slice").te_slice(tensor, coord, info)


def emit_size(value):
    return _require_structured("size").te_size(value)


def emit_set_l2_cache_hint(tensor, mode) -> None:
    """Emit ``te.set_l2_cache_hint`` for a GM tensor (asc::te)."""
    if tensor.engine is not AddressSpace.gm:
        raise ValueError(f"set_l2_cache_hint is only valid on a GM GlobalTensor, got engine {tensor.engine_name}")
    _require_structured("set_l2_cache_hint").te_set_l2_cache_hint(tensor, mode)


def emit_print_layout(layout) -> None:
    """Emit ``te.print_layout`` (asc::te::print_layout, CANN 9.3.0)."""
    _require_structured("print_layout").te_print_layout(layout)


def emit_make_single_batch_sub_tensor(tensor, batch_idx):
    return _require_structured("make_single_batch_sub_tensor").te_make_single_batch_sub_tensor(tensor, batch_idx)


def emit_make_copy(atom):
    return _require_structured("make_copy").te_make_copy(atom)


def emit_make_mmad(atom):
    return _require_structured("make_mmad").te_make_mmad(atom)


def emit_with(atom, params):
    return _require_structured("with").te_with_params(atom, params)


def emit_copy(atom, dst, src, *params, dst_coord=None, src_coord=None, copy_shape=None, return_token=False):
    trace = _require_structured("copy")
    if return_token:
        return trace.te_copy_async(atom, dst, src, *params)
    trace.te_copy(atom, dst, src, *params, dst_coord=dst_coord, src_coord=src_coord, copy_shape=copy_shape)
    return None


def emit_mmad(atom, c, a, b, *, bias=None, params=None, return_token=False):
    trace = _require_structured("mmad")
    if return_token:
        return trace.te_mmad_async(atom, c, a, b, bias=bias, params=params)
    trace.te_mmad(atom, c, a, b, bias=bias, params=params)
    return None


def _token_handle(token):
    handle = getattr(token, "_handle", None)
    if handle is None:
        raise TypeError("token has no structured completion handle")
    return handle


def emit_wait(token) -> None:
    _require_structured("wait").te_wait(_token_handle(token))


def emit_join(*tokens):
    return _require_structured("join").te_join(*(_token_handle(token) for token in tokens))


def emit_printf(fmt: str, operands) -> None:
    """Emit the native Tensor API ``asc::te::print`` on the active TeTrace.

    ``fmt`` is a device string literal and ``operands`` are integer scalars; the
    trace converts booleans to i32 so they match C-style integer conversions.
    """
    _require_structured("printf").te_printf(fmt, operands)


def emit_print_tensor(tensor, *, desc: int = 0, dump_size=None, verbose: bool = False, print_type: bool = True) -> None:
    """Emit the native Tensor API ``asc::te::print_tensor`` on the active TeTrace.

    ``print_type`` selects whether the Tensor API prints the tensor's pointer and
    layout ahead of the elements. ``desc`` / ``dump_size`` / ``verbose`` belong to
    host-side rendering and have no device-side effect.
    """
    _require_structured("print_tensor").te_print_tensor(tensor, desc=desc, dump_size=dump_size, verbose=verbose,
                                                        print_type=print_type)


_EMIT_HANDLERS = {
    "sync_pipe":
    lambda pipe: _require_structured("sync_pipe")._emit_sync_pipe(pipe.value),
    "mutex_lock":
    lambda handle: _require_structured("mutex_lock").te_mutex(handle, acquire=True),
    "mutex_unlock":
    lambda handle: _require_structured("mutex_unlock").te_mutex(handle, acquire=False),
    "sync_block_arrive":
    lambda pipe, flag_id: _require_structured("sync_block_arrive").te_block_sync("sync_block_arrive", pipe.value,
                                                                                flag_id),
    "sync_block_wait":
    lambda pipe, flag_id: _require_structured("sync_block_wait").te_block_sync("sync_block_wait", pipe.value,
                                                                              flag_id),
    "sync_intra_arrive":
    lambda pipe, sync_id: _require_structured("sync_intra_arrive").te_block_sync("sync_intra_arrive", pipe.value,
                                                                                sync_id),
    "sync_intra_wait":
    lambda pipe, sync_id: _require_structured("sync_intra_wait").te_block_sync("sync_intra_wait", pipe.value,
                                                                              sync_id),
    "sync_inter_arrive":
    lambda pipe, flag_id: _require_structured("sync_inter_arrive").te_block_sync("sync_inter_arrive", pipe.value,
                                                                                flag_id),
    "sync_inter_wait":
    lambda pipe, flag_id: _require_structured("sync_inter_wait").te_block_sync("sync_inter_wait", pipe.value,
                                                                              flag_id),
    "sync_subblock_arrive":
    lambda pipe, flag_id: _require_structured("sync_subblock_arrive").te_block_sync("sync_subblock_arrive",
                                                                                    pipe.value, flag_id),
    "sync_subblock_wait":
    lambda pipe, flag_id: _require_structured("sync_subblock_wait").te_block_sync("sync_subblock_wait", pipe.value,
                                                                                  flag_id),
    "sync_data_barrier":
    lambda scope: _require_structured("sync_data_barrier").te_data_barrier(scope.value),
    "set_dma_atomic":
    lambda kind, dtype_cpp: _require_structured("set_dma_atomic").te_set_dma_atomic(kind.value, dtype_cpp),
    "disable_dma_atomic":
    lambda: _require_structured("disable_dma_atomic").te_disable_dma_atomic(),
    "datacache_clean_and_invalid":
    lambda target: _require_structured("datacache_clean_and_invalid").te_datacache_clean_and_invalid(target.value),
    "datacache_clean":
    lambda: _require_structured("datacache_clean").te_datacache_clean(),
    "set_copy_pad_val":
    lambda dtype_cpp, value: _require_structured("set_copy_pad_val").te_set_copy_pad_val(dtype_cpp, value),
    "fill":
    lambda dst, value: _require_structured("fill").te_fill(dst, value),
    "fill_params":
    lambda dst, params: _require_structured("fill_params").te_fill_params(dst, params),
    "add":
    lambda dst, lhs, rhs: _require_structured("add").te_add(dst, lhs, rhs),
    "mul":
    lambda dst, lhs, rhs: _require_structured("mul").te_mul(dst, lhs, rhs),
    "sub":
    lambda dst, lhs, rhs: _require_structured("sub").te_sub(dst, lhs, rhs),
    "div":
    lambda dst, lhs, rhs: _require_structured("div").te_div(dst, lhs, rhs),
    "max":
    lambda dst, lhs, rhs: _require_structured("max").te_max(dst, lhs, rhs),
    "min":
    lambda dst, lhs, rhs: _require_structured("min").te_min(dst, lhs, rhs),
    "abs":
    lambda dst, src: _require_structured("abs").te_unary("te.abs", dst, src),
    "neg":
    lambda dst, src: _require_structured("neg").te_unary("te.neg", dst, src),
    "relu":
    lambda dst, src: _require_structured("relu").te_unary("te.relu", dst, src),
    "exp":
    lambda dst, src: _require_structured("exp").te_unary("te.exp", dst, src),
    "ln":
    lambda dst, src: _require_structured("ln").te_unary("te.ln", dst, src),
    "log":
    lambda dst, src: _require_structured("log").te_unary("te.log", dst, src),
    "log2":
    lambda dst, src: _require_structured("log2").te_unary("te.log2", dst, src),
    "sqrt":
    lambda dst, src: _require_structured("sqrt").te_unary("te.sqrt", dst, src),
    "trunc":
    lambda dst, src: _require_structured("trunc").te_unary("te.trunc", dst, src),
    "log10":
    lambda dst, src: _require_structured("log10").te_unary("te.log10", dst, src),
    "abs_diff":
    lambda dst, lhs, rhs: _require_structured("abs_diff").te_abs_diff(dst, lhs, rhs),
    "bitwise_not":
    lambda dst, src: _require_structured("bitwise_not").te_unary("te.bitwise_not", dst, src),
    "bitwise_and":
    lambda dst, lhs, rhs: _require_structured("bitwise_and").te_bitwise("te.bitwise_and", dst, lhs, rhs),
    "bitwise_or":
    lambda dst, lhs, rhs: _require_structured("bitwise_or").te_bitwise("te.bitwise_or", dst, lhs, rhs),
    "bitwise_xor":
    lambda dst, lhs, rhs: _require_structured("bitwise_xor").te_bitwise("te.bitwise_xor", dst, lhs, rhs),
    "shift_left":
    lambda dst, src, shift: _require_structured("shift_left").te_shift("te.shift_left", dst, src, shift),
    "shift_right":
    lambda dst, src, shift: _require_structured("shift_right").te_shift("te.shift_right", dst, src, shift),
    "prelu":
    lambda dst, src, slope: _require_structured("prelu").te_binary3("te.prelu", dst, src, slope),
    "fill_":
    lambda dst, value: _require_structured("fill_").te_reg_fill(dst, value),
    "histograms":
    lambda dst, src, half="low", mode="frequency": _require_structured("histograms").te_histograms(
        dst, src, half, mode),
    "move_mask":
    lambda dst, src, offset=0: _require_structured("move_mask").te_move_mask(dst, src, offset),
    "compress":
    lambda dst, src, cond: _require_structured("compress").te_compress(dst, src, cond),
    "move":
    lambda dst, src, cond: _require_structured("move").te_move(dst, src, cond),
    "pack":
    lambda dst, src, part="low": _require_structured("pack").te_pack("te.pack", dst, src, part),
    "unpack":
    lambda dst, src, part="low": _require_structured("unpack").te_pack("te.unpack", dst, src, part),
    "expand":
    lambda dst, cond: _require_structured("expand").te_expand(dst, cond),
    "add_carry":
    lambda dst, carry, src0, src1: _require_structured("add_carry").te_carry("te.add_carry", dst, carry, src0, src1),
    "sub_carry":
    lambda dst, carry, src0, src1: _require_structured("sub_carry").te_carry("te.sub_carry", dst, carry, src0, src1),
    "select_":
    lambda dst, cond, src0, src1: _require_structured("select_").te_select(dst, cond, src0, src1),
    "make_mask":
    lambda dst, pattern="all", dtype="float": _require_structured("make_mask").te_make_mask(dst, pattern, dtype),
    "muls_cast":
    lambda dst, src, scale: _require_structured("muls_cast").te_muls_cast(dst, src, scale),
    "leaky_relu":
    lambda dst, src, slope: _require_structured("leaky_relu").te_leaky_relu(dst, src, slope),
    "axpy":
    lambda dst, src, scale: _require_structured("axpy").te_axpy(dst, src, scale),
    "iota":
    lambda dst, start=0, order="increase": _require_structured("iota").te_iota(dst, start, order),
    "reduce_sum":
    lambda dst, src, scope="element": _require_structured("reduce_sum").te_reduce("te.reduce_sum", dst, src, scope),
    "reduce_max":
    lambda dst, src, scope="element": _require_structured("reduce_max").te_reduce("te.reduce_max", dst, src, scope),
    "reduce_min":
    lambda dst, src, scope="element": _require_structured("reduce_min").te_reduce("te.reduce_min", dst, src, scope),
    "exp_diff":
    lambda dst, lhs, rhs: _require_structured("exp_diff").te_exp_diff(dst, lhs, rhs),
    "cast":
    lambda dst, src, layout="unknown", round="unknown", sat="unknown": \
        _require_structured("cast").te_cast(dst, src, layout, round, sat),
    "madd":
    lambda dst, src0, src1: _require_structured("madd").te_accumulate("te.madd", dst, src0, src1),
    "mula":
    lambda dst, src0, src1: _require_structured("mula").te_accumulate("te.mula", dst, src0, src1),
    "fma":
    lambda dst, a, b, c: _require_structured("fma").te_fma(dst, a, b, c),
    "interleave":
    lambda dst0, dst1, lhs, rhs: _require_structured("interleave").te_reorder("te.interleave", dst0, dst1, lhs, rhs),
    "deinterleave":
    lambda dst0, dst1, lhs, rhs: _require_structured("deinterleave").te_reorder("te.deinterleave", dst0, dst1, lhs,
                                                                                rhs),
    "mull":
    lambda dst0, dst1, lhs, rhs: _require_structured("mull").te_reorder("te.mull", dst0, dst1, lhs, rhs),
    "make_shape":
    lambda dims, **_k: emit_tuple("make_shape", dims),
    "make_coord":
    lambda coords, **_k: emit_tuple("make_coord", coords),
    "make_stride":
    lambda dims, **_k: emit_tuple("make_stride", dims),
    "layout":
    emit_layout,
    "make_layout":
    emit_layout,
    "composition":
    emit_composition,
    "logical_divide":
    emit_logical_divide,
    "coalesce":
    emit_coalesce,
    "complement":
    lambda layout, codomain=None, **_k: emit_complement(layout, codomain),
    "blocked_product":
    emit_blocked_product,
    "get_vf_len":
    lambda: _require_structured("get_vf_len").get_vf_len(),
    "get_phy_buf_addr":
    lambda offset: _require_structured("get_phy_buf_addr").get_phy_buf_addr(offset),
    "init_soc_state":
    lambda: _require_structured("init_soc_state").emit_init_soc_state(),
    "make_mem_ptr":
    lambda addr, dtype=None, **_k: make_gm_pointer(addr, dtype),
    "make_local_mem_ptr":
    lambda engine, dtype, offset=0, **_k: make_local_pointer(engine, dtype, offset),
    "make_tensor":
    emit_make_tensor,
    "slice":
    emit_slice,
    "size":
    emit_size,
    "set_l2_cache_hint":
    emit_set_l2_cache_hint,
    "print_layout":
    emit_print_layout,
    "make_single_batch_sub_tensor":
    emit_make_single_batch_sub_tensor,
    "make_copy":
    emit_make_copy,
    "make_mmad":
    emit_make_mmad,
    "with_params":
    emit_with,
    "copy":
    lambda atom, dst, src, *params, return_token=False, dst_coord=None, src_coord=None, copy_shape=None, **_k:
    emit_copy(atom, dst, src, *params, dst_coord=dst_coord, src_coord=src_coord, copy_shape=copy_shape, return_token=
              return_token),
    "mmad":
    lambda atom, c, a, b, bias=None, params=None, return_token=False, **_k: emit_mmad(
        atom, c, a, b, bias=bias, params=params, return_token=return_token),
    "wait":
    lambda token, **_k: emit_wait(token),
    "join":
    lambda *tokens, **_k: emit_join(*tokens),
    "printf":
    lambda fmt, operands, **_k: emit_printf(fmt, operands),
    "print_tensor":
    lambda tensor, desc=0, dump_size=None, verbose=False, print_type=True, **_k: emit_print_tensor(
        tensor, desc=desc, dump_size=dump_size, verbose=verbose, print_type=print_type),
}
