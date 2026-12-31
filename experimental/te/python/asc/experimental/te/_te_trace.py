# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Structured ``te`` emission trace (Phase E / E-1).

``TeTrace`` builds a ``func.func`` / ``scf`` / ``arith`` / ``te`` ``ModuleOp``
with the project-maintained ``asc._C`` / libpyasc pybind11 bindings. Structured
``te.*`` ops are created through generic ``Builder.create_op`` plus InferType;
types and attributes are parsed from their dialect spellings. This is the only
Tensor API frontend for ``@asc.jit``.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Sequence

from asc._C import ir, passes

from . import _routes, _te_values as tv
from ._arch import npu_arch_id
from .atom import (
    DataCopyTrait,
    FixpipeParams,
    GmToUbParams,
    FixpipeTrait,
    LoadDataTrait,
    MmadParams,
    MmadTrait,
)
from .core import DynamicInt
from .dtype import _DTYPE_TO_MLIR
from .errors import UnsupportedFeatureError
from .layout import Layout
from .memory import AddressSpace

# Public Tensor API debug header. ``tensor_api/tensor.h`` does not pull it in,
# and it must follow tensor.h: print.h participates in the same
# ASCENDC_TENSOR_API_INCLUDE_COMPILER_INTERNAL_HEADERS save/restore as the
# core headers and including it first leaves that state unbalanced.
_PRINT_INCLUDE = "tensor_api/utils/print.h"
# String literals are passed to asc::te::print(__gm__ const char*, ...).
_PRINT_FORMAT_TYPE = '!emitc.ptr<!emitc.opaque<"__gm__ const char">>'
# Pipeline selectors for asc::te::sync_pipe(pipe_t) and the sync_pipe argument
# type. ``pipe_t`` is provided by the toolchain; only the enumerators are named
# from Python.
_SYNC_PIPE_TYPE = '!emitc.opaque<"pipe_t">'
# Integral element types of ``set_copy_pad_val<T>`` / ``fill_params<T>``. A
# literal for one of these is emitted as an integer cast; the floating types
# (half / bfloat16 / float) take a float cast so the template argument, not the
# literal's default type, decides the interpretation.
_PAD_VALUE_INT_TYPE_NAMES = frozenset({"int8_t", "uint8_t", "int16_t", "uint16_t", "int32_t", "uint32_t"})
# ``HardEvent`` names its pair as ``SRC_DST``; each side maps to its pipeline.
_EVENT_PIPE = {
    "S": "PIPE_S",
    "V": "PIPE_V",
    "M": "PIPE_M",
    "MTE1": "PIPE_MTE1",
    "MTE2": "PIPE_MTE2",
    "MTE3": "PIPE_MTE3",
    "FIX": "PIPE_FIX",
}
# Legal same-core source/destination pairs in asc-devkit's dav-3510
# asc_sync_notify/asc_sync_wait implementation. Cross-core combinations such as
# M<->V and MTE1<->V deliberately retain the conservative PIPE_ALL fallback.
_PRECISE_EVENT_PAIRS = {
    ("PIPE_S", "PIPE_MTE2"),
    ("PIPE_S", "PIPE_MTE3"),
    ("PIPE_S", "PIPE_FIX"),
    ("PIPE_S", "PIPE_V"),
    ("PIPE_M", "PIPE_MTE1"),
    ("PIPE_M", "PIPE_MTE2"),
    ("PIPE_M", "PIPE_FIX"),
    ("PIPE_MTE1", "PIPE_M"),
    ("PIPE_MTE1", "PIPE_MTE2"),
    ("PIPE_MTE1", "PIPE_MTE3"),
    ("PIPE_MTE1", "PIPE_FIX"),
    ("PIPE_MTE2", "PIPE_S"),
    ("PIPE_MTE2", "PIPE_M"),
    ("PIPE_MTE2", "PIPE_MTE1"),
    ("PIPE_MTE2", "PIPE_MTE3"),
    ("PIPE_MTE2", "PIPE_FIX"),
    ("PIPE_MTE2", "PIPE_V"),
    ("PIPE_MTE3", "PIPE_S"),
    ("PIPE_MTE3", "PIPE_MTE1"),
    ("PIPE_MTE3", "PIPE_MTE2"),
    ("PIPE_MTE3", "PIPE_FIX"),
    ("PIPE_MTE3", "PIPE_V"),
    ("PIPE_FIX", "PIPE_S"),
    ("PIPE_FIX", "PIPE_M"),
    ("PIPE_FIX", "PIPE_MTE1"),
    ("PIPE_FIX", "PIPE_MTE2"),
    ("PIPE_FIX", "PIPE_MTE3"),
    ("PIPE_V", "PIPE_S"),
    ("PIPE_V", "PIPE_MTE2"),
    ("PIPE_V", "PIPE_MTE3"),
}
# Block index accessor. The Tensor API has no block-index function: the official
# examples read the compiler builtin ``block_idx``, which ``jit._STATIC_HELPERS``
# wraps as the global AIV index ``PyAscTeBlockIdx``.
_BLOCK_IDX_CALLEE = "PyAscTeBlockIdx"


def _event_pipes(event_int: int) -> tuple[str, str]:
    from asc.language.core.enums import HardEvent

    try:
        name = HardEvent(int(event_int)).name
    except (TypeError, ValueError) as exc:
        raise UnsupportedFeatureError(f"unknown HardEvent id {event_int!r}") from exc
    src, _, dst = name.partition("_")
    if src not in _EVENT_PIPE or dst not in _EVENT_PIPE:
        raise UnsupportedFeatureError(f"HardEvent {name} has no Tensor API pipeline sync")
    return _EVENT_PIPE[src], _EVENT_PIPE[dst]


def _wait_pipe(event_int: int) -> str:
    """Pipeline selector for events that still require ``sync_pipe``."""
    src, dst = _event_pipes(event_int)
    return dst if src == dst else "PIPE_ALL"


def _is_i32_kernel_arg(spec) -> bool:
    """``trace_te_module`` uses the string ``\"i32\"`` for a runtime integer kernel argument."""
    if isinstance(spec, dict):
        return spec.get("kind") == "i32"
    return spec == "i32"


def _normalize_kernel_spec(spec, name: Optional[str] = None) -> Dict[str, Any]:
    if isinstance(spec, dict):
        out = dict(spec)
        out.setdefault("kind", "ptr")
        if name is not None:
            out.setdefault("name", name)
        return out
    if spec == "i32":
        return {"kind": "i32", "name": name}
    return {"kind": "ptr", "dtype": spec, "name": name}


def _is_dyn_host_extent(value) -> bool:
    return not (isinstance(value, int) and not isinstance(value, bool))


def _dynamic_extent_count(spec: Dict[str, Any]) -> int:
    if spec.get("kind") != "tensor" or not spec.get("dynamic"):
        return 0
    frame = spec.get("frame_args")
    if frame is not None:
        return sum(1 for value in frame if _is_dyn_host_extent(value))
    return (_count_dynamic_shape_leaves(spec.get("shape", ())) + _count_dynamic_shape_leaves(spec.get("stride", ())))


def _count_dynamic_shape_leaves(node) -> int:
    if isinstance(node, (list, tuple)):
        return sum(_count_dynamic_shape_leaves(child) for child in node)
    return 1 if _is_dyn_host_extent(node) else 0


def _tuple_has_runtime_leaf(node) -> bool:
    if isinstance(node, tv.TeTuple):
        node = node.entries
    if isinstance(node, (list, tuple)):
        return any(_tuple_has_runtime_leaf(entry) for entry in node)
    return isinstance(node, tv.TraceInt)


def dtype_to_mlir_elem(dtype) -> str:
    key = getattr(dtype, "name", None) or str(dtype)
    if key in _DTYPE_TO_MLIR:
        return _DTYPE_TO_MLIR[key]
    raise KeyError(f"no MLIR element type known for te dtype {dtype!r} (key={key!r})")


def _reraise_if_version_gated(dtype, spelling: str, exc: Exception) -> None:
    """Re-raise a parse failure as ``UnsupportedFeatureError`` when the dtype's
    real MLIR spelling postdates the running toolchain (``DType.mlir_min_version``).
    """
    from .dtype import as_dtype
    try:
        dt = as_dtype(dtype)
    except ValueError:
        return
    if dt.mlir_min_version is not None:
        major, minor = dt.mlir_min_version
        raise UnsupportedFeatureError(f"dtype {dt.name!r} uses the upstream MLIR builtin type {spelling!r}, which the "
                                      f"MLIR builtin type parser only accepts since LLVM/MLIR {major}.{minor}; the "
                                      f"running libpyasc toolchain is built against an older MLIR. No look-alike "
                                      f"type is substituted — upgrade the MLIR toolchain to trace this "
                                      f"dtype.") from exc


def _elem_type_from_spelling(builder, spelling: str):
    if spelling == "f16":
        return builder.get_f16_type()
    if spelling == "f32":
        return builder.get_f32_type()
    if spelling == "bf16":
        return builder.get_bf16_type()
    if spelling == "f64":
        return builder.get_f64_type()
    signed = {"i4": 4, "i8": 8, "i16": 16, "i32": 32, "i64": 64}
    if spelling in signed:
        return builder.get_int_type(signed[spelling])
    unsigned = {"ui8": 8, "ui16": 16, "ui32": 32, "ui64": 64}
    if spelling in unsigned:
        return builder.get_uint_type(unsigned[spelling])
    return builder.parse_type(spelling)


_PARSE_CTX = None


def _parse_ctx():
    """Process-wide context for dtype probes that are not attached to a TeTrace.

    The context is kept alive for the process lifetime precisely so the parsed
    ``ir.Type`` handles stay valid. Types handed out from here belong to this
    detached context: they are for spelling/capability probes only and must
    never be used as operands, results, or attributes inside a ``TeTrace``
    (cross-context MLIR types are undefined behavior).
    """
    global _PARSE_CTX
    if _PARSE_CTX is None:
        ctx = ir.Context()
        ir.load_dialects(ctx)
        from ._mlir_ctx import load_te_dialects

        load_te_dialects(ctx)
        _PARSE_CTX = ctx
    return _PARSE_CTX


def mlir_elem_type(dtype, builder=None):
    """Builtin MLIR element type via libpyasc constructors or ``Type.parse``.

    With ``builder`` the type is built in the trace's own context (the only
    form usable in emitted IR). Without a builder the type is parsed in the
    detached probe context (see ``_parse_ctx``) and must only be inspected,
    never embedded into a trace.

    When the running toolchain predates the upstream spelling (see
    ``DType.mlir_min_version``), the parse failure is re-raised as an
    ``UnsupportedFeatureError`` naming the required MLIR/LLVM version.
    """
    spelling = dtype_to_mlir_elem(dtype)
    try:
        if builder is not None:
            return _elem_type_from_spelling(builder, spelling)
        return ir.Type.parse(spelling, _parse_ctx())
    except Exception as exc:
        _reraise_if_version_gated(dtype, spelling, exc)
        raise


def _int_tuple_attr_str(entries) -> str:
    """``#te.int_tuple<[...]>`` form for a flat list of ``(value, static_flag)`` leaf pairs."""
    leaves = ", ".join(f"#te.int_tuple<#te.int<{int(v)}, 32, {'true' if s else 'false'}>>" for v, s in entries)
    return f"#te.int_tuple<[{leaves}]>"


def _leaf_int_tuple_str(value: int, static_flag: bool) -> str:
    return f"#te.int_tuple<#te.int<{int(value)}, 32, {'true' if static_flag else 'false'}>>"


def _int_tuple_nested_str(node) -> str:
    """``#te.int_tuple<...>`` for a HIERARCHICAL (nested) static shape/stride."""
    if isinstance(node, (list, tuple)):
        return "#te.int_tuple<[" + ", ".join(_int_tuple_nested_str(c) for c in node) + "]>"
    return _leaf_int_tuple_str(int(node), True)


def _nested_int_tuple_mixed(node):
    """Walk a possibly nested shape/stride and return ``(attr_str, dynamic_leaves)``."""
    if isinstance(node, tv.TeTuple):
        node = node.entries
    if isinstance(node, (list, tuple)):
        parts = []
        dyns = []
        for child in node:
            attr, child_dyns = _nested_int_tuple_mixed(child)
            parts.append(attr)
            dyns.extend(child_dyns)
        return "#te.int_tuple<[" + ", ".join(parts) + "]>", dyns
    if isinstance(node, tv.TraceInt):
        return _leaf_int_tuple_str(0, False), [node]
    return _leaf_int_tuple_str(int(node), True), []


def _cpp_bool(v) -> str:
    return "true" if v else "false"


_TRAIT_KIND_CLASSES = {
    "DataCopy": DataCopyTrait,
    "LoadData": LoadDataTrait,
    "Fixpipe": FixpipeTrait,
}

_CMPI = {
    "eq": ir.CmpIPredicate.eq,
    "ne": ir.CmpIPredicate.ne,
    "slt": ir.CmpIPredicate.slt,
    "sle": ir.CmpIPredicate.sle,
    "sgt": ir.CmpIPredicate.sgt,
    "sge": ir.CmpIPredicate.sge,
}


class TeTrace:
    """Eager structured-``te`` trace for a single Tensor API kernel."""

    structured = True

    def __init__(self, func_name: str, arg_dtypes: Sequence, helpers: Optional[str] = None,
                 arg_names: Optional[Sequence[str]] = None):
        self.func_name = func_name
        self._has_vector_helpers = False
        self._has_mixed_helpers = False
        self._has_mutex_helpers = False
        self._has_event_helpers = False
        self._active_mutexes = {}
        # Initialized up front: the except path below calls close(), which reads them.
        self._ip_stack: List[Any] = []
        self._finalized = False
        self._closed = False
        self._debug_enabled = False
        self.arg_specs = [
            _normalize_kernel_spec(spec, None if arg_names is None or i >= len(arg_names) else arg_names[i])
            for i, spec in enumerate(arg_dtypes)
        ]
        self._ctx = ir.Context()
        ir.load_dialects(self._ctx)
        from ._mlir_ctx import load_te_dialects

        load_te_dialects(self._ctx)
        self._b = ir.Builder(self._ctx)
        try:
            self._i32 = self._b.get_i32_type()
            self._i1 = self._b.get_i1_type()
            self._index = self._b.get_index_type()
            self.module = self._b.create_ModuleOp()
            self._b.set_insertion_point_to_start(self.module.get_body())
            self._b.create_emitc_IncludeOp("tensor_api/tensor.h")
            self._b.create_emitc_IncludeOp(_PRINT_INCLUDE)
            if helpers:
                self._b.create_emitasc_VerbatimOp(helpers)
            arg_types = []
            loc_names: List[str] = []
            for spec in self.arg_specs:
                name = spec.get("name") or "arg"
                if spec["kind"] == "i32":
                    arg_types.append(self._i32)
                    loc_names.append(name)
                else:
                    dtype = spec["dtype"] if spec["kind"] == "tensor" else spec.get("dtype", spec)
                    arg_types.append(self._gm_memref_type(dtype_to_mlir_elem(dtype)))
                    loc_names.append(name)
                extra = _dynamic_extent_count(spec)
                for i in range(extra):
                    arg_types.append(self._i32)
                    loc_names.append(f"{name}_ext{i}")
            func_ty = self._b.get_function_type(arg_types, [])
            self.func = self._b.create_func_FuncOp(func_name, func_ty)
            self.func.make_aicore()
            self.func.make_global()
            self._block = self.func.add_entry_block()
            use_names = loc_names if arg_names is not None or any(
                spec.get("kind") == "tensor" and spec.get("dynamic") for spec in self.arg_specs) else None
            if use_names is not None:
                self.func.set_arg_names(use_names)
            self._b.set_insertion_point_to_start(self._block)
            # Native Tensor API entry point: the official examples call it
            # before touching any tensor or pipeline (CANN 9.3.0
            # tensor_api/utils/utils.h).
            self.te_cpp_call("init_soc_state", [])
        except BaseException:
            self.close()
            raise

    @property
    def _ip(self):
        """Kept so mixed-tile / tests can name the current insertion site."""
        return self._b

    def kernel_args(self):
        return list(self._block.get_arguments())

    def _mlir_dtype(self, dtype):
        return mlir_elem_type(dtype, self._b)

    def _gm_memref_type(self, spelling: str):
        return ir.get_memref_type(_elem_type_from_spelling(self._b, spelling), [ir.dynshape], 22)

    def _te_enum(self, kind: str, name: str):
        last = None
        for text in (f"#te<{kind} {name}>", f"#te.{kind}<{name}>"):
            try:
                return self._b.parse_attr(text)
            except Exception as exc:
                last = exc
        raise last if last is not None else RuntimeError(f"failed to parse te enum {kind} {name}")

    def _parse_attr(self, text: str):
        return self._b.parse_attr(text)

    def _parse_type(self, text: str):
        return self._b.parse_type(text)

    def _type_attr(self, ty):
        return ir.get_type_attr(ty)

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError(f"TeTrace for {self.func_name!r} is closed; no further IR emission is allowed")

    def _create(self, name: str, operands=None, types=None, attributes=None, regions: int = 0):
        self._check_open()
        attrs = None if not attributes else {k: v for k, v in attributes.items() if v is not None}
        return self._b.create_op(name, operands, types, attrs, regions)

    def _result(self, op, index: int = 0):
        return op.get_result(index)

    def _push_block(self, block):
        self._ip_stack.append(self._b.save_insertion_point())
        self._b.set_insertion_point_to_start(block)

    def _pop_block(self):
        self._b.restore_insertion_point(self._ip_stack.pop())

    def const_i32(self, value: int):
        return self._b.get_i32(int(value))

    def const_bool(self, value: bool):
        return self._b.get_i1(bool(value))

    def _const_index(self, value: int):
        return self._b.get_index(int(value))

    def _loop_bound_index(self, value):
        if isinstance(value, tv.TraceInt):
            return self._b.create_arith_IndexCastOp(value.value, self._index)
        return self._const_index(value)

    def _val(self, x):
        """Coerce a Python / wrapper value to a raw libpyasc ``ir.Value``."""
        if isinstance(x, (tv.TraceInt, tv.TraceBool, tv.TeValueBase)):
            return x.value
        if isinstance(x, bool):
            return self.const_bool(x)
        if isinstance(x, int):
            return self.const_i32(x)
        if hasattr(x, "to_ir"):
            return x.to_ir()
        return x

    def muli(self, a, b):
        return tv.TraceInt(self._b.create_arith_MulIOp(self._val(a), self._val(b)), self)

    def addi(self, a, b):
        return tv.TraceInt(self._b.create_arith_AddIOp(self._val(a), self._val(b)), self)

    def subi(self, a, b):
        return tv.TraceInt(self._b.create_arith_SubIOp(self._val(a), self._val(b)), self)

    def remsi(self, a, b):
        return tv.TraceInt(self._b.create_arith_RemSIOp(self._val(a), self._val(b)), self)

    def divsi(self, a, b):
        return tv.TraceInt(self._b.create_arith_DivSIOp(self._val(a), self._val(b)), self)

    def cmpi_eq(self, a, b):
        return tv.TraceBool(self._b.create_arith_CmpIOp(_CMPI["eq"], self._val(a), self._val(b)), self)

    def cmpi_ne(self, a, b):
        return tv.TraceBool(self._b.create_arith_CmpIOp(_CMPI["ne"], self._val(a), self._val(b)), self)

    def cmpi_slt(self, a, b):
        return tv.TraceBool(self._b.create_arith_CmpIOp(_CMPI["slt"], self._val(a), self._val(b)), self)

    def cmpi_sle(self, a, b):
        return tv.TraceBool(self._b.create_arith_CmpIOp(_CMPI["sle"], self._val(a), self._val(b)), self)

    def cmpi_sgt(self, a, b):
        return tv.TraceBool(self._b.create_arith_CmpIOp(_CMPI["sgt"], self._val(a), self._val(b)), self)

    def cmpi_sge(self, a, b):
        return tv.TraceBool(self._b.create_arith_CmpIOp(_CMPI["sge"], self._val(a), self._val(b)), self)

    def andi(self, a, b):
        return tv.TraceBool(self._b.create_arith_AndIOp(self._val(a), self._val(b)), self)

    def ori(self, a, b):
        return tv.TraceBool(self._b.create_arith_OrIOp(self._val(a), self._val(b)), self)

    def xori(self, a, b):
        return tv.TraceBool(self._b.create_arith_XOrIOp(self._val(a), self._val(b)), self)

    def get_block_idx(self):
        return tv.TraceInt(self.te_cpp_call(_BLOCK_IDX_CALLEE, [], result_type="int"), self)

    def _sub_block_accessor(self, callee: str) -> tv.TraceInt:
        """Call a native ``int64_t`` sub-block accessor and narrow it to ``i32``."""
        value = self.te_cpp_call(callee, [], result_type="int64_t")
        return tv.TraceInt(self._b.create_arith_TruncIOp(value, self._i32), self)

    def get_sub_block_id(self) -> tv.TraceInt:
        """Return the AIV sub-block index (0 or 1) as an ``i32`` trace value."""
        return self._sub_block_accessor("asc::te::get_sub_block_id")

    def get_sub_block_num(self) -> tv.TraceInt:
        """Return the number of sub-blocks in the current core as an ``i32`` trace value."""
        return self._sub_block_accessor("asc::te::get_sub_block_num")

    def get_vf_len(self) -> tv.TraceInt:
        """Return the vector register length in bytes as an ``i32`` trace value.

        ``asc::te::get_vf_len()`` is ``constexpr int64_t`` and always 256 on
        dav-3510; it is narrowed like the sub-block accessors so arithmetic on it
        stays in the same integer width as every other traced extent.
        """
        return self._sub_block_accessor("asc::te::get_vf_len")

    def get_phy_buf_addr(self, offset) -> tv.TraceInt:
        """Return the physical buffer address for a byte offset, as ``ui64``.

        ``asc::te::get_phy_buf_addr(uint64_t)`` returns the *physical* address of
        on-chip memory, which is not a Tensor pointer or a GM virtual address.
        The result keeps the full 64-bit width the header returns: truncating it
        to i32 would silently alias two different physical pages.
        """
        value = self.te_cpp_call("asc::te::get_phy_buf_addr", [self._val(offset)], result_type="uint64_t")
        return tv.TraceInt(value, self)

    def emit_init_soc_state(self) -> None:
        """Emit ``asc::te::init_soc_state()`` a second time, on request.

        The trace already emits one at kernel entry, which is where the official
        examples put it. This exists for a kernel that returns to a known state
        after a scalar section has changed hardware flags.
        """
        self.te_cpp_call("init_soc_state", [])

    def emit_flag(self, mnemonic: str, event_int: int, event_id) -> None:
        """Lower a HardEvent without widening legal same-core events to PIPE_ALL."""
        if not mnemonic.endswith(("set_flag", "wait_flag")):
            raise ValueError(f"unknown flag op mnemonic: {mnemonic}")
        if isinstance(event_id, bool) or (isinstance(event_id, int) and not 0 <= event_id <= 7):
            raise UnsupportedFeatureError("HardEvent event_id must be a runtime integer or an integer in [0, 7]")
        src, dst = _event_pipes(event_int)
        if src == dst or (src, dst) not in _PRECISE_EVENT_PAIRS:
            if mnemonic.endswith("wait_flag"):
                self._emit_sync_pipe(_wait_pipe(event_int))
            return
        if not self._has_event_helpers:
            from .sync import _EVENT_HELPERS
            saved = self._b.save_insertion_point()
            self._b.set_insertion_point(self.func)
            self._b.create_emitasc_VerbatimOp(_EVENT_HELPERS)
            self._b.restore_insertion_point(saved)
            self._has_event_helpers = True
        action = "Notify" if mnemonic.endswith("set_flag") else "Wait"
        self.te_cpp_call(f"PyAscTeEvent{action}<pipe_t::{src}, pipe_t::{dst}>", [event_id])

    def _emit_sync_pipe(self, pipe: str) -> None:
        selector = self._b.create_emitc_ConstantOp(self._b.get_opaque_attr(f"pipe_t::{pipe}"),
                                                   self._parse_type(_SYNC_PIPE_TYPE))
        self.te_cpp_call("sync_pipe", [selector])

    def te_mutex(self, handle, *, acquire):
        block = self._b.get_insertion_block()
        if acquire:
            for held in self._active_mutexes:
                if not isinstance(handle.id, int) or not isinstance(held.id, int) or held.id == handle.id:
                    raise ValueError("mutex locks with the same or potentially aliasing runtime ID cannot nest")
            self._active_mutexes[handle] = block
        else:
            if handle not in self._active_mutexes:
                raise ValueError("mutex unlock has no matching lock on this handle")
            if self._active_mutexes[handle] != block:
                raise ValueError("mutex lock and unlock must be in the same control-flow block; use lock_guard")
            del self._active_mutexes[handle]
        if not self._has_mutex_helpers:
            from .sync import _HELPERS
            saved = self._b.save_insertion_point()
            self._b.set_insertion_point(self.func)
            self._b.create_emitasc_VerbatimOp(_HELPERS)
            self._b.restore_insertion_point(saved)
            self._has_mutex_helpers = True
        action = "Lock" if acquire else "Unlock"
        value = handle.id.value if isinstance(handle.id, tv.TraceInt) else self.const_i32(handle.id)
        self.te_cpp_call(f"PyAscTeMutex{action}<pipe_t::{handle.pipe.value}>", [value])

    def te_make_tuple(self, kind: str, entries) -> tv.TeTuple:
        return tv.TeTuple(kind, list(entries))

    def te_make_pointer(self, addr, engine, dtype) -> tv.TePointer:
        v = self._result(
            self._create(
                "te.make_pointer",
                operands=[self._val(addr)],
                attributes={
                    "engine": self._te_enum("address_space", engine.value),
                    "elem_type": self._type_attr(self._mlir_dtype(dtype)),
                },
            ))
        return tv.TePointer(v)

    def te_make_local_pointer(self, engine, dtype, offset) -> tv.TePointer:
        if isinstance(offset, int) and not -(1 << 31) <= offset < (1 << 31):
            raise UnsupportedFeatureError(
                "local byte offset literal must fit signed i32; integer truncation is unsupported")
        v = self._result(
            self._create(
                "te.make_local_pointer",
                operands=[self._val(offset)],
                attributes={
                    "engine": self._te_enum("address_space", engine.value),
                    "elem_type": self._type_attr(self._mlir_dtype(dtype)),
                },
            ))
        return tv.TePointer(v)

    def _layout_trait_attr(self, trait):
        if trait is None:
            return None
        kw = dtype_to_mlir_elem(trait.dtype) if trait.dtype is not None else "f32"
        try:
            return self._parse_attr(f"#te.layout_trait<dtype = {kw}, c0 = {int(trait.c0_element)}>")
        except Exception as exc:
            _reraise_if_version_gated(trait.dtype, kw, exc)
            raise

    def te_make_layout(self, layout: Layout) -> tv.TeLayout:
        self._reject_dyn_placeholder(layout.shape, "layout shape")
        self._reject_dyn_placeholder(layout.stride, "layout stride")
        if layout.frame_args is not None:
            self._reject_dyn_placeholder(layout.frame_args, "frame layout")
        trait_attr = self._layout_trait_attr(layout.trait)
        host_shape, host_stride = layout.shape, layout.stride
        pattern_attr = self._te_enum("layout_pattern", layout.pattern.name) if layout.pattern is not None else None
        if layout.frame_args is not None and layout.pattern is not None:
            dims = [self._extent_operand(a, "frame layout") for a in layout.frame_args]
            v = self._result(
                self._create(
                    "te.make_frame_layout",
                    operands=dims,
                    attributes={"pattern": pattern_attr, "trait": trait_attr},
                ))
            return tv.TeLayout(v, host_shape=host_shape, host_stride=host_stride)
        if _tuple_has_runtime_leaf(layout.shape) or _tuple_has_runtime_leaf(layout.stride):
            shape = self._make_int_tuple_value(layout.shape, "shape")
            stride = self._make_int_tuple_value(layout.stride, "stride")
        else:
            shape = self._nested_int_tuple(layout.shape, "shape")
            stride = self._nested_int_tuple(layout.stride, "stride")
        v = self._result(
            self._create(
                "te.make_layout",
                operands=[shape, stride],
                attributes={"pattern": pattern_attr, "trait": trait_attr},
            ))
        return tv.TeLayout(v, host_shape=host_shape, host_stride=host_stride)

    def _extent_operand(self, value, what: str):
        if isinstance(value, int) and not -(1 << 31) <= value < (1 << 31):
            raise UnsupportedFeatureError(
                f"{what} extent literal must fit signed i32; integer truncation is unsupported")
        if isinstance(value, DynamicInt):
            raise UnsupportedFeatureError(
                f"te.dyn is a host-only placeholder and cannot be used as a {what} inside @asc.jit; "
                "pass a runtime i32 (kernel int argument or a traced value) instead")
        return self._val(value)

    def _nested_int_tuple(self, node, kind):
        attr = self._parse_attr(_int_tuple_nested_str(node))
        name = "te.make_shape" if kind == "shape" else "te.make_stride"
        return self._result(self._create(name, operands=[], attributes={"static_value": attr}))

    def te_composition(self, outer: tv.TeLayout, inner: tv.TeLayout) -> tv.TeLayout:
        return tv.TeLayout(self._result(self._create("te.composition", operands=[outer.value, inner.value])))

    def te_logical_divide(self, layout: tv.TeLayout, divisor: tv.TeLayout) -> tv.TeLayout:
        return tv.TeLayout(self._result(self._create("te.logical_divide", operands=[layout.value, divisor.value])))

    def te_coalesce(self, layout: tv.TeLayout) -> tv.TeLayout:
        return tv.TeLayout(self._result(self._create("te.coalesce", operands=[layout.value])))

    def te_complement(self, layout: tv.TeLayout, codomain=None) -> tv.TeLayout:
        attr = None if codomain is None else self._b.get_i64_attr(int(codomain))
        return tv.TeLayout(
            self._result(self._create("te.complement", operands=[layout.value], attributes={"codomain": attr})))

    def te_blocked_product(self, block: tv.TeLayout, grid: tv.TeLayout) -> tv.TeLayout:
        return tv.TeLayout(self._result(self._create("te.blocked_product", operands=[block.value, grid.value])))

    def te_make_tensor(self, ptr: tv.TePointer, layout) -> tv.TeTensor:
        layout_val = layout if isinstance(layout, tv.TeLayout) else self.te_make_layout(layout)
        v = self._result(self._create("te.make_tensor", operands=[ptr.value, layout_val.value]))
        return tv.TeTensor(
            v,
            host_shape=getattr(layout_val, "_host_shape", None),
            host_stride=getattr(layout_val, "_host_stride", None),
        )

    def _tuple_entries(self, t):
        if isinstance(t, tv.TeTuple):
            return list(t.entries)
        if isinstance(t, (list, tuple)):
            return list(t)
        return [t]

    def _make_shape_value(self, entries):
        return self._make_int_tuple_value(entries, "shape")

    def _make_int_tuple_value(self, entries, kind: str):
        if isinstance(entries, tv.TeTuple):
            entries = entries.entries
        self._reject_dyn_placeholder(entries, kind)
        attr_str, dyns = _nested_int_tuple_mixed(entries)
        name = {"shape": "te.make_shape", "stride": "te.make_stride"}.get(kind, "te.make_coord")
        return self._result(
            self._create(name, operands=[self._val(leaf) for leaf in dyns],
                         attributes={"static_value": self._parse_attr(attr_str)}))

    def _reject_dyn_placeholder(self, entries, what: str) -> None:

        def walk(node):
            if isinstance(node, tv.TeTuple):
                for entry in node.entries:
                    walk(entry)
                return
            if isinstance(node, (list, tuple)):
                for entry in node:
                    walk(entry)
                return
            if isinstance(node, DynamicInt):
                raise UnsupportedFeatureError(
                    f"te.dyn is a host-only placeholder and cannot be used as a {what} inside @asc.jit; "
                    "pass a runtime i32 (kernel int argument or a traced value) instead")

        walk(entries)

    def te_slice(self, tensor: tv.TeTensor, coord, info) -> tv.TeTensor:
        coord_entries = self._tuple_entries(coord)
        any_dyn = any(isinstance(e, tv.TraceInt) for e in coord_entries)
        if any_dyn:
            operands = [tensor.value] + [self._val(e) for e in coord_entries]
            static_coord = None
        else:
            operands = [tensor.value]
            static_coord = self._parse_attr(_int_tuple_attr_str([(e, True) for e in coord_entries]))
        info_entries = self._tuple_entries(info)
        shape = self._make_shape_value(info_entries)
        operands.append(shape)
        op = self._create("te.slice", operands=operands, attributes={"static_coord": static_coord})
        return tv.TeTensor(
            self._result(op),
            host_shape=tuple(info_entries),
            host_stride=getattr(tensor, "_host_stride", None),
        )

    def te_size(self, value) -> tv.TraceInt:
        if isinstance(value, (tv.TeTensor, tv.TeLayout)):
            operand = value.value
        else:
            operand = self._make_shape_value(self._tuple_entries(value))
        return tv.TraceInt(self._result(self._create("te.size", operands=[operand])), self)

    def te_make_single_batch_sub_tensor(self, tensor: tv.TeTensor, batch_idx) -> tv.TeTensor:
        v = self._result(self._create("te.make_single_batch_sub_tensor", operands=[tensor.value, self._val(batch_idx)]))
        return tv.TeTensor(v)

    def _copy_trait_attr(self, arch: str, trait):
        kind = _routes.trait_kind_for_arch(arch)
        if kind is None:
            raise UnsupportedFeatureError(f"no Tensor API copy route for arch {arch}")
        expected_cls = _TRAIT_KIND_CLASSES[kind]
        if trait is not None and not isinstance(trait, expected_cls):
            raise TypeError(f"{type(trait).__name__} is not valid for Copy{arch}")
        if kind == "LoadData":
            transposed = trait.transposed if isinstance(trait, LoadDataTrait) else False
            return self._parse_attr(f"#te.copy_trait<kind = LoadData, transposed = {_cpp_bool(transposed)}, "
                                    "roundMode = DEFAULT, enableRelu = false, enableChannelSplit = false, "
                                    "dualDst = DUAL_DST_DISABLE>")
        if kind == "Fixpipe":
            t = trait if isinstance(trait, FixpipeTrait) else FixpipeTrait()
            return self._parse_attr(
                f"#te.copy_trait<kind = Fixpipe, transposed = false, roundMode = {t.round_mode.name}, "
                f"enableRelu = {_cpp_bool(t.enable_relu)}, "
                f"enableChannelSplit = {_cpp_bool(t.enable_channel_split)}, "
                f"dualDst = {t.dual_dst_ctl.name}>")
        return self._parse_attr("#te.copy_trait<kind = DataCopy, transposed = false, roundMode = DEFAULT, "
                                "enableRelu = false, enableChannelSplit = false, dualDst = DUAL_DST_DISABLE>")

    def te_make_copy(self, atom) -> tv.TeAtom:
        arch = str(atom.arch)
        trait_arg = atom.traits.args[0] if getattr(atom, "traits", None) is not None and atom.traits.args else None
        v = self._result(
            self._create(
                "te.make_copy",
                attributes={
                    "arch": self._te_enum("copy_arch", arch),
                    "trait": self._copy_trait_attr(arch, trait_arg),
                },
            ))
        return tv.TeAtom(v)

    def _mmad_trait_attr(self, trait):
        if isinstance(trait, MmadTrait):
            return self._parse_attr(f"#te.mmad_trait<fmOffset = {int(trait.fm_offset)}, "
                                    f"kDirectionAlign = {_cpp_bool(trait.k_direction_align)}, "
                                    f"cmatrixSource = {_cpp_bool(trait.cmatrix_source)}, "
                                    f"disableGemv = {_cpp_bool(trait.disable_gemv)}, "
                                    f"mmadType = {trait.mmad_type.name}>")
        return self._parse_attr("#te.mmad_trait<fmOffset = 0, kDirectionAlign = false, cmatrixSource = false, "
                                "disableGemv = true, mmadType = NORMAL>")

    def te_make_mmad(self, atom) -> tv.TeAtom:
        trait_arg = atom.traits.args[0] if getattr(atom, "traits", None) is not None and atom.traits.args else None
        v = self._result(self._create("te.make_mmad", attributes={"trait": self._mmad_trait_attr(trait_arg)}))
        return tv.TeAtom(v)

    def te_make_mmad_params(self, params: MmadParams) -> tv.TeValueBase:
        ty = self._parse_type("!te.mmad_params")
        cmatrix = params.cmatrix_init_val
        if any(isinstance(value, tv.TraceInt) for value in (params.m, params.n, params.k)):
            init = (self._b.create_arith_ExtUIOp(cmatrix.value, self._i32)
                    if isinstance(cmatrix, tv.TraceBool) else self._val(int(bool(cmatrix))))
            operands = [
                self._extent_operand(value, "mmad") for value in (params.m, params.n, params.k, params.unit_flag)
            ]
            return tv.TeValueBase(
                self._result(self._create("te.make_mmad_params", operands=[*operands, init], types=[ty])))
        if isinstance(cmatrix, tv.TraceBool):
            ext = self._b.create_arith_ExtUIOp(cmatrix.value, self._i32)
            attr = self._parse_attr(f"#te.mmad_params<m = {int(params.m)}, n = {int(params.n)}, k = {int(params.k)}, "
                                    f"unitFlag = {int(params.unit_flag)}, cmatrixInit = false>")
            v = self._result(
                self._create("te.make_mmad_params", operands=[ext], types=[ty], attributes={"params": attr}))
        else:
            attr = self._parse_attr(f"#te.mmad_params<m = {int(params.m)}, n = {int(params.n)}, k = {int(params.k)}, "
                                    f"unitFlag = {int(params.unit_flag)}, cmatrixInit = {_cpp_bool(cmatrix)}>")
            v = self._result(self._create("te.make_mmad_params", operands=[], types=[ty], attributes={"params": attr}))
        return tv.TeValueBase(v)

    def te_make_fixpipe_params(self, params: FixpipeParams) -> tv.TeValueBase:
        attr = self._parse_attr(f"#te.fixpipe_params<unitFlag = {int(params.unit_flag)}, "
                                f"subBlockId = {int(params.sub_block_id)}>")
        v = self._result(
            self._create(
                "te.make_fixpipe_params",
                operands=[],
                types=[self._parse_type("!te.fixpipe_params")],
                attributes={"params": attr},
            ))
        return tv.TeValueBase(v)

    def te_make_gm_to_ub_params(self, params: GmToUbParams) -> tv.TeValueBase:
        attr = self._parse_attr(f"#te.gm_to_ub_params<leftPadding = {int(params.left_padding_count)}, "
                                f"rightPadding = {int(params.right_padding_count)}, "
                                f"constantPad = {_cpp_bool(params.enable_constant_pad)}>")
        v = self._result(
            self._create(
                "te.make_gm_to_ub_params",
                operands=[],
                types=[self._parse_type("!te.gm_to_ub_params")],
                attributes={"params": attr},
            ))
        return tv.TeValueBase(v)

    def te_with_params(self, atom: tv.TeAtom, params) -> tv.TeAtom:
        if isinstance(params, tv.TeValueBase):
            params_val = params
        elif isinstance(params, MmadParams):
            params_val = self.te_make_mmad_params(params)
        elif isinstance(params, FixpipeParams):
            params_val = self.te_make_fixpipe_params(params)
        elif isinstance(params, GmToUbParams):
            params_val = self.te_make_gm_to_ub_params(params)
        else:
            raise TypeError(f"Unsupported atom params: {params.__class__.__name__}")
        v = self._result(self._create("te.with_params", operands=[atom.value, params_val.value]))
        return tv.TeAtom(v)

    def _ensure_vector_helpers(self) -> None:
        if self._has_vector_helpers:
            return
        from .jit import _VECTOR_HELPERS
        saved = self._b.save_insertion_point()
        self._b.set_insertion_point(self.func)
        self._b.create_emitasc_VerbatimOp(_VECTOR_HELPERS)
        self._b.restore_insertion_point(saved)
        self._has_vector_helpers = True

    def te_add(self, dst: tv.TeTensor, lhs: tv.TeTensor, rhs: tv.TeTensor) -> None:
        self._ensure_vector_helpers()
        self._create("te.add", operands=[dst.value, lhs.value, rhs.value])

    def te_mul(self, dst: tv.TeTensor, lhs: tv.TeTensor, rhs: tv.TeTensor) -> None:
        self._ensure_vector_helpers()
        self._create("te.mul", operands=[dst.value, lhs.value, rhs.value])

    def te_sub(self, dst: tv.TeTensor, lhs: tv.TeTensor, rhs: tv.TeTensor) -> None:
        self._ensure_vector_helpers()
        self._create("te.sub", operands=[dst.value, lhs.value, rhs.value])

    def te_div(self, dst: tv.TeTensor, lhs: tv.TeTensor, rhs: tv.TeTensor) -> None:
        self._ensure_vector_helpers()
        self._create("te.div", operands=[dst.value, lhs.value, rhs.value])

    def te_max(self, dst: tv.TeTensor, lhs: tv.TeTensor, rhs: tv.TeTensor) -> None:
        self._ensure_vector_helpers()
        self._create("te.max", operands=[dst.value, lhs.value, rhs.value])

    def te_min(self, dst: tv.TeTensor, lhs: tv.TeTensor, rhs: tv.TeTensor) -> None:
        self._ensure_vector_helpers()
        self._create("te.min", operands=[dst.value, lhs.value, rhs.value])

    def te_unary(self, op_name: str, dst: tv.TeTensor, src: tv.TeTensor) -> None:
        """Emit one unary elementwise Vector op (``te.abs`` … ``te.sqrt``).

        One ``te.*`` op per operation rather than a shared op with a mode
        attribute: the operand contract is identical to ``te.add`` and each
        element type set differs, so a dedicated op keeps the verifier and the
        emitted callee one-to-one.
        """
        self._ensure_vector_helpers()
        self._create(op_name, operands=[dst.value, src.value])

    def te_abs_diff(self, dst: tv.TeTensor, lhs: tv.TeTensor, rhs: tv.TeTensor) -> None:
        """Emit ``te.abs_diff``: elementwise |lhs - rhs| (half / float only)."""
        self._ensure_vector_helpers()
        self._create("te.abs_diff", operands=[dst.value, lhs.value, rhs.value])

    def te_bitwise(self, op_name: str, dst: tv.TeTensor, lhs: tv.TeTensor, rhs: tv.TeTensor) -> None:
        """Emit one binary bitwise Vector op (``te.bitwise_and`` / ``or`` / ``xor``).

        Integer-only with one element type across all three views: the register
        operators live in ``experimental/arch/vector/logical_compute.h`` and
        their ``supports_and_v`` / ``supports_or_v`` / ``supports_xor_v`` traits
        exclude both float types.
        """
        self._ensure_vector_helpers()
        self._create(op_name, operands=[dst.value, lhs.value, rhs.value])

    def te_binary3(self, op_name: str, dst: tv.TeTensor, src: tv.TeTensor, slope: tv.TeTensor) -> None:
        """Emit a two-source op whose second source is a per-element parameter.

        ``te.prelu`` is the only member: ``slope`` is a tensor of the same shape
        and element type, not a scalar, so it is an ordinary operands entry.
        """
        self._ensure_vector_helpers()
        self._create(op_name, operands=[dst.value, src.value, slope.value])

    def te_leaky_relu(self, dst: tv.TeTensor, src: tv.TeTensor, slope: float) -> None:
        """Emit ``te.leaky_relu``: the slope is a scalar attribute, not a tensor."""
        self._ensure_vector_helpers()
        self._create("te.leaky_relu", operands=[dst.value, src.value],
                     attributes={"slope": self._b.get_f64_attr(float(slope))})

    def te_axpy(self, dst: tv.TeTensor, src: tv.TeTensor, scale: float) -> None:
        """Emit ``te.axpy``: dst is an in/out accumulator and scale is an attribute."""
        self._ensure_vector_helpers()
        self._create("te.axpy", operands=[dst.value, src.value],
                     attributes={"scale": self._b.get_f64_attr(float(scale))})

    def te_reg_fill(self, dst: tv.TeTensor, value: float) -> None:
        """Emit ``te.fill_``: a scalar broadcast over every lane."""
        self._ensure_vector_helpers()
        self._create("te.fill_", operands=[dst.value], attributes={"value": self._b.get_f64_attr(float(value))})

    def te_histograms(self, dst: tv.TeTensor, src: tv.TeTensor, half: str, mode: str) -> None:
        self._ensure_vector_helpers()
        self._create("te.histograms", operands=[dst.value, src.value],
                     attributes={"half": self._b.get_str_attr(half), "mode": self._b.get_str_attr(mode)})

    def te_move_mask(self, dst: tv.TeTensor, src: tv.TeTensor, offset: int) -> None:
        self._ensure_vector_helpers()
        self._create("te.move_mask", operands=[dst.value, src.value],
                     attributes={"offset": self._b.get_i32_attr(int(offset))})

    def te_compress(self, dst: tv.TeTensor, src: tv.TeTensor, cond: tv.TeTensor) -> None:
        self._ensure_vector_helpers()
        self._create("te.compress", operands=[dst.value, cond.value, src.value])

    def te_move(self, dst: tv.TeTensor, src: tv.TeTensor, cond: tv.TeTensor) -> None:
        """Emit ``te.move``: merges mask-selected elements into dst."""
        self._ensure_vector_helpers()
        self._create("te.move", operands=[dst.value, cond.value, src.value])

    def te_pack(self, op_name: str, dst: tv.TeTensor, src: tv.TeTensor, part: str) -> None:
        """Emit ``te.pack`` / ``te.unpack``: two element types and a part selector."""
        self._ensure_vector_helpers()
        self._create(op_name, operands=[dst.value, src.value], attributes={"part": self._b.get_str_attr(part)})

    def te_expand(self, dst: tv.TeTensor, cond: tv.TeTensor) -> None:
        """Emit ``te.expand``: a packed mask in, per-lane prefix counts out."""
        self._ensure_vector_helpers()
        self._create("te.expand", operands=[dst.value, cond.value])

    def te_carry(self, op_name: str, dst: tv.TeTensor, carry: tv.TeTensor, src0: tv.TeTensor,
                 src1: tv.TeTensor) -> None:
        """Emit a carry op: the destination is a data view plus a packed mask view."""
        self._ensure_vector_helpers()
        self._create(op_name, operands=[dst.value, carry.value, src0.value, src1.value])

    def te_select(self, dst: tv.TeTensor, cond: tv.TeTensor, src0: tv.TeTensor, src1: tv.TeTensor) -> None:
        """Emit ``te.select``: cond is a packed uint32 mask view, not a data tensor."""
        self._ensure_vector_helpers()
        self._create("te.select", operands=[dst.value, cond.value, src0.value, src1.value])

    def te_make_mask(self, dst: tv.TeTensor, pattern: str, dtype: str) -> None:
        """Emit ``te.make_mask``: a packed mask view, no source tensor."""
        self._ensure_vector_helpers()
        self._create("te.make_mask", operands=[dst.value],
                     attributes={"pattern": self._b.get_str_attr(pattern), "dtype": self._b.get_str_attr(dtype)})

    def te_muls_cast(self, dst: tv.TeTensor, src: tv.TeTensor, scale: float) -> None:
        """Emit ``te.muls_cast``: the destination's element type is always half."""
        self._ensure_vector_helpers()
        self._create("te.muls_cast", operands=[dst.value, src.value],
                     attributes={"scale": self._b.get_f64_attr(float(scale))})

    def te_reduce(self, op_name: str, dst: tv.TeTensor, src: tv.TeTensor, scope: str) -> None:
        """Emit one reduction: the whole source collapses into dst's first element."""
        self._ensure_vector_helpers()
        self._create(op_name, operands=[dst.value, src.value], attributes={"scope": self._b.get_str_attr(scope)})

    def te_exp_diff(self, dst: tv.TeTensor, lhs: tv.TeTensor, rhs: tv.TeTensor) -> None:
        """Emit ``te.exp_diff``: exp(lhs - rhs), float-only."""
        self._ensure_vector_helpers()
        self._create("te.exp_diff", operands=[dst.value, lhs.value, rhs.value])

    def te_cast(self, dst: tv.TeTensor, src: tv.TeTensor, layout: str, round: str, sat: str) -> None:
        """Emit ``te.cast``: the only Vector op whose two tensor types differ."""
        self._ensure_vector_helpers()
        self._create(
            "te.cast", operands=[dst.value, src.value], attributes={
                "layout": self._b.get_str_attr(layout),
                "round": self._b.get_str_attr(round),
                "sat": self._b.get_str_attr(sat),
            })

    def te_iota(self, dst: tv.TeTensor, start: float, order: str) -> None:
        """Emit ``te.iota``: the only Vector op with no source tensor."""
        self._ensure_vector_helpers()
        self._create("te.iota", operands=[dst.value],
                     attributes={"start": self._b.get_f64_attr(float(start)), "order": self._b.get_str_attr(order)})

    def te_shift(self, op_name: str, dst: tv.TeTensor, src: tv.TeTensor, shift: tv.TeTensor) -> None:
        """Emit one register shift (``te.shift_left`` / ``te.shift_right``).

        Unlike the bitwise binary ops the three views do *not* share one dtype:
        the shift amount is the signed integer of the same width as ``src``
        (``supports_shift_pair_v``), which the verifier enforces.
        """
        self._ensure_vector_helpers()
        self._create(op_name, operands=[dst.value, src.value, shift.value])

    def te_accumulate(self, op_name: str, dst: tv.TeTensor, src0: tv.TeTensor, src1: tv.TeTensor) -> None:
        """Emit one accumulator composite (``te.madd`` / ``te.mula``).

        The destination is also an input: upstream folds the sources into the
        accumulator register, so the op declares ``dst`` as both read and
        written and the VF body loads it before the call.
        """
        self._ensure_vector_helpers()
        self._create(op_name, operands=[dst.value, src0.value, src1.value])

    def te_fma(self, dst: tv.TeTensor, a: tv.TeTensor, b: tv.TeTensor, c: tv.TeTensor) -> None:
        """Emit ``te.fma``: elementwise ``a * b + c`` (half / bf16 / float)."""
        self._ensure_vector_helpers()
        self._create("te.fma", operands=[dst.value, a.value, b.value, c.value])

    def te_reorder(self, op_name: str, dst0: tv.TeTensor, dst1: tv.TeTensor, lhs: tv.TeTensor,
                   rhs: tv.TeTensor) -> None:
        """Emit ``te.interleave`` / ``te.deinterleave``.

        Two sources, two destinations, one element type: the register op returns a
        ``reg_pair`` whose halves are stored separately.
        """
        self._ensure_vector_helpers()
        self._create(op_name, operands=[dst0.value, dst1.value, lhs.value, rhs.value])

    # -- arch-level control statements (tensor_api/arch/) ----------------------
    #
    # Every interface below returns nothing and takes no tensor layout, so each
    # is a plain ``call_opaque`` named after the native callee.
    # ``tensor_api/tensor.h`` reaches ``arch/arch.h``, which includes all of
    # atomic/, cache_control/, sync/, vector/set_copy_pad_val.h and
    # cube/data_fill/ - so no extra include is emitted for any of them.

    def _opaque_constant(self, spelling: str, type_spelling: str):
        """A C++ opaque constant, e.g. ``pipe_t::PIPE_MTE3`` typed ``pipe_t``."""
        return self._b.create_emitc_ConstantOp(self._b.get_opaque_attr(spelling),
                                               self._parse_type(f'!emitc.opaque<"{type_spelling}">'))

    def te_block_sync(self, api: str, pipe: str, ident) -> None:
        """Emit one of the eight ``asc::te::sync_{block,intra,inter,subblock}_*`` calls."""
        self.te_cpp_call(api, [self._opaque_constant(f"pipe_t::{pipe}", "pipe_t"), self._val(ident)])

    def te_data_barrier(self, scope: str) -> None:
        """Emit ``asc::te::sync_data_barrier(mem_dsb_t)``."""
        self.te_cpp_call("sync_data_barrier", [self._opaque_constant(f"mem_dsb_t::{scope}", "mem_dsb_t")])

    def te_set_dma_atomic(self, callee: str, dtype_cpp: str) -> None:
        """Emit ``asc::te::set_atomic_{add,max,min}<T>()``."""
        self.te_cpp_call(f"{callee}<{dtype_cpp}>", [])

    def te_disable_dma_atomic(self) -> None:
        self.te_cpp_call("disable_dma_atomic", [])

    def te_datacache_clean_and_invalid(self, target: str) -> None:
        self.te_cpp_call("datacache_clean_and_invalid",
                         [self._opaque_constant(f"clean_target::{target}", "clean_target")])

    def te_datacache_clean(self) -> None:
        self.te_cpp_call("datacache_clean", [])

    def te_set_copy_pad_val(self, dtype_cpp: str, value) -> None:
        """Emit ``asc::te::set_copy_pad_val<T>(T)`` with the literal as an argument."""
        self.te_cpp_call(f"set_copy_pad_val<{dtype_cpp}>", [self._pad_value_literal(dtype_cpp, value)])

    def _pad_value_literal(self, dtype_cpp: str, value):
        """Cast a host literal to the destination element type inside C++.

        The template argument fixes the interpretation (``half`` vs ``uint16_t``
        are the same width), so the cast is emitted rather than relying on an
        integer/float literal to convert implicitly. The literal keeps the shape
        the caller wrote: an ``int`` stays an integer even for a floating
        destination, and a ``float`` keeps its fractional part.
        """
        if isinstance(value, float):
            text = f"static_cast<{dtype_cpp}>({value!r}f)"
        else:
            text = f"static_cast<{dtype_cpp}>({int(value)})"
        return self._opaque_constant(text, dtype_cpp)

    def te_fill(self, dst: tv.TeTensor, value) -> None:
        """Emit ``asc::te::fill(l1Tensor, T)`` on the Cube core.

        The scalar overload takes the value by ``const T&`` and static_asserts it
        matches the destination element type, so the literal is cast to that type
        rather than left as a bare integer or float.
        """
        dtype_cpp = getattr(dst, "dtype", None) or "float"
        self.te_cpp_call("fill", [dst.value, self._pad_value_literal(dtype_cpp, value)])

    def te_fill_params(self, dst: tv.TeTensor, params) -> None:
        """Emit ``asc::te::fill(l1Tensor, fill_params<T>{...})``."""
        dtype_cpp = getattr(dst, "dtype", None) or "float"
        init = params.init_value
        if dtype_cpp in _PAD_VALUE_INT_TYPE_NAMES:
            init_text = f"static_cast<{dtype_cpp}>({int(init)})"
        else:
            init_text = f"static_cast<{dtype_cpp}>({float(init)!r}f)"
        # ``fill_params<T>`` is an aggregate with a defaulted member initializer,
        # so it is initialized with one brace level: ``fill_params<T>{a, b, c, d}``.
        spelling = (f"fill_params<{dtype_cpp}>{{{params.repeat_times}, {params.block_num}, {params.dst_gap}, "
                    f"{init_text}}}")
        self.te_cpp_call("fill", [dst.value, self._opaque_constant(spelling, f"fill_params<{dtype_cpp}>")])

    def te_copy(self, atom: tv.TeAtom, dst: tv.TeTensor, src: tv.TeTensor, *params, dst_coord=None, src_coord=None,
                copy_shape=None) -> None:
        quant = []
        for param in params:
            if isinstance(param, FixpipeParams):
                atom = self.te_with_params(atom, param)
            else:
                quant.append(self._val(param))
        operands = [atom.value, dst.value, src.value, *quant]
        if copy_shape is not None:
            # Region form, appended in upstream's argument order:
            # copy(atom, dst, src[, quant], dst_coord, src_coord, copy_shape).
            # These helpers already return the operand value (te_slice passes
            # _make_shape_value straight through the same way).
            operands.append(self._make_int_tuple_value(self._tuple_entries(dst_coord), "coord"))
            operands.append(self._make_int_tuple_value(self._tuple_entries(src_coord), "coord"))
            operands.append(self._make_shape_value(self._tuple_entries(copy_shape)))
        self._create("te.copy", operands=operands)

    def te_copy_async(self, atom: tv.TeAtom, dst: tv.TeTensor, src: tv.TeTensor, *params) -> tv.TeAsyncToken:
        quant = []
        for param in params:
            if isinstance(param, FixpipeParams):
                atom = self.te_with_params(atom, param)
            else:
                quant.append(self._val(param))
        token = self._result(self._create("te.copy_async", operands=[atom.value, dst.value, src.value, *quant]))
        return tv.TeAsyncToken(token)

    def te_mmad(self, atom: tv.TeAtom, c: tv.TeTensor, a: tv.TeTensor, b: tv.TeTensor, *, bias=None,
                params=None) -> None:
        if params is not None:
            atom = self.te_with_params(atom, params)
        operands = [atom.value, c.value, a.value, b.value]
        if bias is not None:
            operands.append(bias.value)
        self._create("te.mmad", operands=operands)

    def te_mmad_async(self, atom: tv.TeAtom, c: tv.TeTensor, a: tv.TeTensor, b: tv.TeTensor, *, bias=None,
                      params=None) -> tv.TeAsyncToken:
        if params is not None:
            atom = self.te_with_params(atom, params)
        operands = [atom.value, c.value, a.value, b.value]
        if bias is not None:
            operands.append(bias.value)
        token = self._result(self._create("te.mmad_async", operands=operands))
        return tv.TeAsyncToken(token)

    def te_wait(self, token: tv.TeAsyncToken) -> None:
        self._create("te.wait", operands=[token.value])

    def te_join(self, *tokens: tv.TeAsyncToken) -> tv.TeAsyncToken:
        token = self._result(self._create("te.join", operands=[item.value for item in tokens]))
        return tv.TeAsyncToken(token)

    def te_print_layout(self, layout) -> None:
        # A host Layout, not a traced TeLayout, is what the layout factories
        # return; materialize it the same way te_make_tensor does.
        self._enable_debug()
        layout_val = layout if isinstance(layout, tv.TeLayout) else self.te_make_layout(layout)
        self._create("te.print_layout", operands=[layout_val.value])

    def te_set_l2_cache_hint(self, tensor: tv.TeTensor, mode) -> None:
        self._create("te.set_l2_cache_hint", operands=[tensor.value],
                     attributes={"mode": self._te_enum("cache_mode", mode.name)})

    def const_scalar(self, value, c_type: Optional[str] = None):
        if isinstance(value, bool):
            return self.const_bool(value)
        if isinstance(value, int):
            if c_type == "int64_t":
                return self._b.get_i64(int(value))
            if c_type in {"uint64_t", "size_t"}:
                return self._b.get_ui64(int(value))
            return self.const_i32(value)
        if isinstance(value, float):
            spelling = {"half": "f16", "bfloat16_t": "bf16", "double": "f64"}.get(c_type or "", "f32")
            getter = {
                "f16": self._b.get_f16,
                "bf16": self._b.get_bf16,
                "f64": self._b.get_f64,
                "f32": self._b.get_f32,
            }[spelling]
            return getter(float(value))
        raise TypeError(f"cannot materialize {type(value).__name__} as a C++ scalar")

    def _cpp_result_type(self, c_type: str):
        if c_type == "void":
            return None
        signed = {"int": 32, "int8_t": 8, "int16_t": 16, "int32_t": 32, "int64_t": 64}
        unsigned = {"uint8_t": 8, "uint16_t": 16, "uint32_t": 32, "uint64_t": 64, "size_t": 64}
        if c_type == "bool":
            return self._i1
        if c_type in signed:
            return self._b.get_int_type(signed[c_type])
        if c_type in unsigned:
            return self._b.get_uint_type(unsigned[c_type])
        if c_type in {"half", "float", "double", "bfloat16_t"}:
            # Build from the spelling directly: f64 is a valid C++ result type
            # but is not a Tensor API dtype, so the dtype registry cannot name it.
            spelling = {"half": "f16", "float": "f32", "double": "f64", "bfloat16_t": "bf16"}[c_type]
            return _elem_type_from_spelling(self._b, spelling)
        escaped = c_type.replace("\\", "\\\\").replace('"', '\\"')
        return self._parse_type(f'!emitc.opaque<"{escaped}">')

    def te_cpp_call(self, name: str, operands, result_type: str = "void"):
        """Emit a call to a C++ callee by name (``emitasc.call_opaque``).

        ``result_type`` is a C/C++ type spelling, not an Ascend C API contract;
        the caller owns whatever header declares ``name``.
        """
        result_ty = self._cpp_result_type(result_type)
        return self._b.create_emitasc_CallOpaqueOp(name, [self._val(operand) for operand in operands], result_ty)

    @staticmethod
    def _c_string_literal(text: str) -> str:
        out = ['"']
        for char in text:
            if char == "\\":
                out.append("\\\\")
            elif char == '"':
                out.append('\\"')
            elif char == "\n":
                out.append("\\n")
            elif char == "\r":
                out.append("\\r")
            elif char == "\t":
                out.append("\\t")
            elif 32 <= ord(char) < 127:
                out.append(char)
            else:
                out.extend(f"\\{byte:03o}" for byte in char.encode("utf-8"))
        out.append('"')
        return "".join(out)

    def _enable_debug(self) -> None:
        """Mark the module as emitting native debug output.

        The compiler derives ``enable_debug`` from this module attribute and
        passes ``-DASCENDC_DUMP=1`` only when it is set; otherwise it passes
        ``-DASCENDC_DUMP=0`` and the ``asc::te`` print helpers expand to empty
        bodies. The ``ascendc-detect-enable-debug`` pass cannot recover it,
        because the native helpers are ``emitasc.call_opaque`` calls rather than
        ``ascendc.printf`` / ``ascendc.dump_tensor`` ops. The trace therefore
        sets the attribute as soon as a print surface is used, which also covers
        compilation paths that skip the pass pipeline (``run_passes=False``).
        """
        if self._debug_enabled:
            return
        self.module.set_attr(ir.attr.enable_debug, self._b.get_unit_attr())
        self._debug_enabled = True

    def te_printf(self, fmt: str, operands) -> None:
        self._enable_debug()
        vals = []
        for operand in operands:
            if isinstance(operand, tv.TraceBool):
                operand = tv.TraceInt(self._b.create_arith_ExtUIOp(operand.value, self._i32), self)
            vals.append(self._val(operand))
        fmt_val = self._b.create_emitc_ConstantOp(self._b.get_opaque_attr(self._c_string_literal(fmt)),
                                                  self._parse_type(_PRINT_FORMAT_TYPE))
        self.te_cpp_call("print", [fmt_val, *vals])

    def te_print_tensor(self, tensor: tv.TeTensor, *, desc: int = 0, dump_size=None, verbose: bool = False,
                        print_type: bool = True) -> None:
        """Emit ``asc::te::print_tensor`` on the native Tensor API view.

        ``print_type`` selects the metadata line (pointer + layout) ahead of the
        elements. ``desc`` / ``dump_size`` / ``verbose`` belong to the host
        rendering path; they are accepted to keep the caller protocol and have
        no device-side effect.
        """
        if not isinstance(tensor, tv.TeTensor):
            raise TypeError(f"print_tensor inside @asc.jit expects a TeTensor, got {type(tensor).__name__}")
        del desc, dump_size, verbose
        if not isinstance(print_type, bool):
            raise TypeError(f"print_tensor: print_type must be a bool, got {type(print_type).__name__}")
        self._enable_debug()
        self.te_cpp_call("print_tensor", [tensor.value, self.const_bool(print_type)])

    @contextmanager
    def te_if(self, condition):
        """Trace a result-less ``scf.if`` whose body is the ``with`` block.

        ``condition`` may be a traced ``TraceBool`` or a plain Python ``bool``;
        the latter is materialized as an ``i1`` constant. The region has no else
        branch and no results: it models conditional execution only.
        ``create_scf_IfOp`` plants the ``scf.yield`` terminator when it creates
        the then block, so body operations are emitted before that terminator
        and no second yield is added.
        """
        self._check_open()
        if isinstance(condition, tv.TraceBool):
            cond = condition.value
        elif isinstance(condition, bool):
            cond = self.const_bool(condition)
        else:
            raise TypeError(f"te.if_ condition must be a TraceBool or bool, got {type(condition).__name__}")
        if_op = self._b.create_scf_IfOp(cond)
        then_block = if_op.get_then_block()
        terminator = then_block.get_terminator() if then_block.has_terminator() else None
        self._push_block(then_block)
        try:
            if terminator is not None:
                self._b.set_insertion_point(terminator)
            yield
        finally:
            if terminator is None:
                self._b.create_scf_YieldOp()
            self._pop_block()

    def te_range(self, *args):
        if len(args) == 1:
            start, stop, step = 0, args[0], 1
        elif len(args) == 2:
            start, stop, step = args[0], args[1], 1
        else:
            start, stop, step = args[0], args[1], args[2]
        lb = self._loop_bound_index(start)
        ub = self._loop_bound_index(stop)
        st = self._loop_bound_index(step)
        for_op = self._b.create_scf_ForOp(lb, ub, st)
        body = for_op.get_body()
        # C++ scf::ForOp already plants a terminator. Insert before it so the
        # body stays well-formed; do not emit a second scf.yield.
        terminator = body.get_terminator() if body.has_terminator() else None
        self._ip_stack.append(self._b.save_insertion_point())
        if terminator is not None:
            self._b.set_insertion_point(terminator)
        else:
            self._b.set_insertion_point_to_start(body)
        iv_i32 = self._b.create_arith_IndexCastOp(for_op.get_induction_var(), self._i32)
        try:
            yield tv.TraceInt(iv_i32, self)
        finally:
            if terminator is None:
                self._b.create_scf_YieldOp()
            self._pop_block()

    def finalize(self) -> str:
        self._check_open()
        if self._active_mutexes:
            raise ValueError("kernel has an unmatched mutex lock; use lock_guard to pair it")
        if not self._finalized:
            self._b.create_func_ReturnOp([])
            self._finalized = True
        return str(self.module)

    def close(self) -> None:
        """Mark the trace closed; further IR emission raises (idempotent).

        The native context / module are owned by their pybind wrappers and are
        reclaimed by GC once the caller drops the returned module — ``close``
        must not invalidate them here, because ``_run_codegen_te_native`` hands
        ``trace.module`` to the compiler before the trace is closed.
        """
        if self._closed:
            return
        self._closed = True
        self._ip_stack.clear()


def _bind_static_tensor_layout(spec: Dict[str, Any]):
    from .layout import Layout, make_frame_layout

    frame = spec.get("frame_args")
    if frame is not None:
        return make_frame_layout(spec["pattern"], *frame, trait=spec.get("trait"))
    if spec.get("shape") is None or spec.get("stride") is None:
        raise TypeError(f"implicit te tensor argument {spec.get('name')!r} is missing a host layout")
    return Layout(spec["shape"], spec["stride"], pattern=spec.get("pattern"), trait=spec.get("trait"))


def _bind_dynamic_tensor_layout(spec: Dict[str, Any], extents):
    ext_iter = iter(extents)

    def replace(node):
        if isinstance(node, (list, tuple)):
            return tuple(replace(child) for child in node)
        return next(ext_iter) if _is_dyn_host_extent(node) else node

    bound = dict(spec)
    if spec.get("frame_args") is not None:
        bound["frame_args"] = replace(spec["frame_args"])
    else:
        bound["shape"] = replace(spec["shape"])
        bound["stride"] = replace(spec["stride"])
    if next(ext_iter, None) is not None:
        raise ValueError("implicit tensor layout received excess runtime operands")
    return _bind_static_tensor_layout(bound)


def _bind_kernel_arguments(trace: "TeTrace", raw_fn, arg_dtypes, constexprs: Optional[Dict[str, Any]]):
    import inspect

    from asc.language.core.constexpr import ConstExpr
    from asc.language.core.ir_value import GlobalAddress

    constexprs = {name: ConstExpr.unwrap(value) for name, value in (constexprs or {}).items()}
    sig_names = list(inspect.signature(raw_fn).parameters)
    runtime_names = [name for name in sig_names if name not in constexprs]
    specs = trace.arg_specs
    if runtime_names and len(specs) == len(runtime_names):
        for spec, name in zip(specs, runtime_names):
            spec["name"] = name
    func_args = list(trace.kernel_args())
    arg_i = 0
    spec_i = 0
    bound = []
    for name in sig_names:
        if name in constexprs:
            bound.append(constexprs[name])
            continue
        spec = specs[spec_i]
        spec_i += 1
        if spec["kind"] == "i32":
            bound.append(tv.TraceInt(func_args[arg_i], trace))
            arg_i += 1
            continue
        if spec["kind"] == "tensor":
            memref = func_args[arg_i]
            arg_i += 1
            addr = GlobalAddress(handle=memref, dtype=spec["dtype"])
            ptr = trace.te_make_pointer(addr, AddressSpace.gm, spec["dtype"])
            extra = _dynamic_extent_count(spec)
            extents = [tv.TraceInt(func_args[arg_i + i], trace) for i in range(extra)]
            arg_i += extra
            layout = _bind_dynamic_tensor_layout(spec,
                                                 extents) if spec.get("dynamic") else _bind_static_tensor_layout(spec)
            bound.append(trace.te_make_tensor(ptr, layout))
            continue
        bound.append(GlobalAddress(handle=func_args[arg_i], dtype=spec.get("dtype", arg_dtypes[spec_i - 1])))
        arg_i += 1
    if arg_i != len(func_args):
        raise RuntimeError(f"te kernel argument bind left {len(func_args) - arg_i} unused func args")
    return bound


def trace_te_module(raw_fn, arg_dtypes, func_name: Optional[str] = None, constexprs=None) -> "TeTrace":
    """Eager-trace a Tensor API kernel into a structured ``te`` ``ModuleOp`` (returns the live trace)."""
    import inspect

    from . import _ast
    from . import jit as tjit

    name = func_name or raw_fn.__name__
    cx_names = set((constexprs or {}).keys())
    arg_names = [n for n in inspect.signature(raw_fn).parameters if n not in cx_names]
    if constexprs and len(arg_dtypes) == len(list(inspect.signature(raw_fn).parameters)):
        arg_dtypes = [spec for spec, n in zip(arg_dtypes, inspect.signature(raw_fn).parameters) if n not in cx_names]
    trace = TeTrace(name, arg_dtypes, helpers=tjit._TENSOR_API_HELPERS, arg_names=arg_names)
    try:
        fn = _ast.rewrite_te_for(raw_fn, trace.te_range)
        addrs = _bind_kernel_arguments(trace, raw_fn, arg_dtypes, constexprs)
        tjit.set_active_trace(trace)
        try:
            fn(*addrs)
        finally:
            tjit.set_active_trace(None)
    except BaseException:
        trace.close()
        raise
    return trace


def _schedule_buffers(module, pm, options, target):
    """Schedule typed TE actions, before conversion to opaque calls loses their effects."""
    mode = getattr(options, "te_schedule", "manual")
    noalias = getattr(options, "te_noalias", False)
    ring = getattr(options, "te_ring_pages", 0)
    if type(ring) is not int or ring not in (0, 3, 4):
        raise ValueError("te_ring_pages must be 0, 3 or 4")
    if mode == "manual" and ring:
        raise ValueError("a pipeline requires an explicit TE schedule")
    if mode == "manual":
        if noalias:
            raise ValueError("te_noalias requires a buffer schedule")
        return
    if target != "3510" or type(noalias) is not bool:
        raise ValueError("buffer scheduling needs dav-3510 and boolean te_noalias")
    if getattr(options, "auto_sync", False):
        raise ValueError("set auto_sync=False when TE owns synchronization")
    features = ("sink", "reuse", "prefetch", "handoff", "pair")
    if ring:
        if not noalias or mode == "serial":
            raise ValueError("a pipeline requires te_noalias and directed events")
        features = ("sink", "reuse", "pair", "share_first", "share_second")
    choices = mode.split("+") if isinstance(mode, str) else []
    if mode == "auto":
        choices = ["events", "sink", "reuse"] if ring else ["events", "sink", "reuse", "prefetch", "handoff"]
    if mode != "serial" and (not choices or choices[0] != "events" or not set(choices[1:]).issubset(features)):
        raise ValueError("expected manual, serial, auto, or events[+sink][+reuse][+prefetch][+handoff][+pair]")
    if mode != "serial" and not ring:
        from .sync import _EVENT_HELPERS
        builder = ir.Builder(module.op)
        func = next(op for op in module.get_body().get_operations() if op.name == "func.func")
        builder.set_insertion_point(func)
        builder.create_emitasc_VerbatimOp(_EVENT_HELPERS)
    # Hoist pure atoms and descriptors in every arm. Only the TE pass
    # is allowed to lift an effectful copy, after checking the whole loop.
    passes.common.add_licm(pm)
    passes.common.add_cse(pm)
    flags = [f"{name}=true" for name in (*features, "serial") if name in choices]
    if ring:
        flags = [flag.replace("_", "-") for flag in flags]
        flags.append(f"ring-pages={ring}")
    else:
        flags.append("ring-pages=0")
    if noalias:
        flags.append("noalias=true")
    pm.add_pipeline("te-schedule-buffers{target=3510 " + " ".join(flags) + "}")


def lower_te_to_emitasc(module, materialize_layout: bool = False, target: str = "", options=None) -> None:
    """Run the ``te-to-emitasc`` pass in-process on a libpyasc ``ModuleOp``."""
    from asc.experimental.te.runtime import annotate_te_execution_domains
    from ._mlir_ctx import ensure_te_passes_registered

    ensure_te_passes_registered()
    opt = "true" if materialize_layout else "false"
    ctx = module.get_context()
    pm = passes.PassManager(ctx)
    pm.enable_verifier()
    # Optimize while constructors still carry Pure semantics. Once they become
    # emitasc.call_opaque, generic CSE/DCE can no longer distinguish them from
    # hardware actions. Canonicalizing control flow first also prevents dead
    # branches from contributing spurious AIC/AIV execution-domain evidence.
    passes.common.add_canonicalizer(pm)
    passes.common.add_cse(pm)
    pm.run(module)
    annotate_te_execution_domains(module, target)
    pm = passes.PassManager(ctx)
    pm.enable_verifier()
    pm.add_pipeline("te-materialize-layout")
    passes.common.add_canonicalizer(pm)
    passes.common.add_cse(pm)
    _schedule_buffers(module, pm, options, target)
    pm.add_pipeline(f"te-lower-mixed{{target={target}}},"
                    f"te-to-emitasc{{materialize-layout={opt} target={target}}}")
    pm.run(module)


def compile_te_module(module, func_name: str, options=None) -> str:
    """Lower a structured te ``ModuleOp`` to AscendC C++ text, fully in-process."""
    from asc.experimental.te.runtime import TeCompileOptions, TeCompiler, resolve_npu_arch

    resolved = options or TeCompileOptions()
    npu_arch = getattr(resolved, "npu_arch", None)
    if npu_arch is None:
        npu_arch = resolve_npu_arch(resolved)
    lower_te_to_emitasc(module, materialize_layout=False, target=npu_arch_id(npu_arch), options=resolved)
    compiler = TeCompiler(resolved)
    return compiler.lower_translate(module, func_name)
