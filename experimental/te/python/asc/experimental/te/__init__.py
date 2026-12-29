# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Tensor API DSL — Python DSL for Ascend C Tensor API.

Provides an ``asc::te``-compatible declarative programming model (snake-case destkit Tensor API).
Aligns with the PyAsc Tensor API full design document and asc-devkit headers.

Usage:
    The Tensor API ops (``make_tensor`` / ``slice_`` / ``copy`` / ``mmad`` / …) emit
    Ascend C and are therefore **JIT-only** — call them inside an ``@asc.jit`` kernel.
    GM tensors are built from ``GlobalAddress`` kernel parameters via ``make_mem_ptr``;
    on-chip buffers from ``make_local_mem_ptr(AddressSpace, dtype, byte_offset)``::

        import asc

        @asc.jit(kernel_type=asc.KernelType.AIC_ONLY, matmul_cube_only=True,
                 auto_sync=False, npu_arch="dav-3510")
        def gemm_tile(a: asc.GlobalAddress, b: asc.GlobalAddress, c: asc.GlobalAddress):
            te = asc.experimental.te
            gm_a = te.make_tensor(te.make_mem_ptr(a), te.make_nd_ext_layout(16, 16))
            gm_b = te.make_tensor(te.make_mem_ptr(b), te.make_nd_ext_layout(16, 16))
            gm_c = te.make_tensor(te.make_mem_ptr(c), te.make_nd_ext_layout(16, 16))
            l1_a = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l1, dtype="half", offset=0),
                                  te.make_nz_layout(16, 16, dtype="half"))
            l1_b = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l1, dtype="half", offset=16 * 16 * 2),
                                  te.make_nz_layout(16, 16, dtype="half"))
            l0_a = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l0a, dtype="half", offset=0),
                                  te.make_nz_layout(16, 16, dtype="half"))
            l0_b = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l0b, dtype="half", offset=0),
                                  te.make_zn_layout(16, 16, dtype="half"))
            l0_c = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l0c, dtype="float", offset=0),
                                  te.make_l0c_layout(16, 16, dtype="f32"))
            te.copy(te.make_copy(te.CopyGM2L1()), l1_a, gm_a)   # dst-first, like asc::te::copy
            te.copy(te.make_copy(te.CopyGM2L1()), l1_b, gm_b)
            te.copy(te.make_copy(te.CopyL12L0A()), l0_a, l1_a)
            te.copy(te.make_copy(te.CopyL12L0B()), l0_b, l1_b)
            te.mmad(te.make_mmad(te.MmadOperation()), l0_c, l0_a, l0_b,
                    params=te.MmadParams(16, 16, 16, 0, True))
            te.copy(te.make_copy(te.CopyL0C2GM()), gm_c, l0_c)

    See ``examples/tensor_api/06_matmul_tensor_api`` for a complete, runnable kernel.
    Public exports are defined by ``__all__`` below.

    Kernel queries and structured control flow use the native Tensor API too.
    ``te.get_block_idx()`` returns the device ``int32_t`` block index, and
    ``te.get_sub_block_id()`` / ``te.get_sub_block_num()`` return i32 ``TraceInt``
    values from ``asc::te::get_sub_block_id`` / ``get_sub_block_num``.
    ``te.if_(condition)`` is a context manager over a structured ``scf.if`` with
    no ``else`` branch and no results, so device work can be gated to one vector
    sub-core::

        with te.if_((te.get_sub_block_num() > 1) & (te.get_sub_block_id() == 0)):
            te.print_tensor(gm_src, dump_size=16)

    The condition is a ``TraceBool``; comparisons and ``&`` / ``|`` / ``~`` on
    ``TraceInt`` / ``TraceBool`` emit ``arith`` ops on the active trace.

    The name-based ``make_gm_mem_ptr`` / ``make_l1_mem_ptr`` / … factories build
    host-side ``Pointer`` descriptors for inspecting layouts and sizes outside a
    kernel; they cannot be used inside ``@asc.jit`` (use ``make_mem_ptr(addr)`` /
    ``make_local_mem_ptr(engine, dtype, offset)`` there).

Relationship to NVIDIA CuTe DSL
---------------------------------
This DSL mirrors ``asc::te`` (itself a port of NVIDIA CuTe) using CuTe-style
snake_case names (``make_shape``, ``crd2idx``, ``cosize``, ``capacity``,
``composition``, ``coalesce``, ``blocked_product``, …).

Intentional divergences from the CuTe Python DSL, dictated by ``asc::te`` and
Ascend hardware constraints:

- ``copy(atom, dst, src)`` is **dst-first** to match ``asc::te::copy``.
- The matrix-multiply op is ``mmad`` (not ``gemm``), reflecting the Cube engine name.
- ``make_shape`` / ``make_stride`` / ``make_coord`` / ``make_tile`` are real Python
  functions (not compile-time macros).
- Layout construction uses Ascend fractal patterns (ND/DN/NZ/ZN/ZZ/NN/L0C/Scale)
  via ``make_frame_layout`` rather than CuTe's ``Layout<Shape, Stride>`` templates.

Closed element types (FlyDSL ``T.f16`` / CuTe ``Float16``): ``te.f16``,
``te.T.f16``, ``te.as_dtype("f16")``. Every spelling interns to one shared
``asc.language.core.dtype.DataType`` instance per type (``te.f16 is te.T.f16 is te.half is
asc.float16``); ``.name`` is the Pythonic canonical (``"float16"``), ``.cpp``
the AscendC spelling (``"half"``). Unknown names raise ``ValueError``.
Aliases are flattened onto this package, PyTorch/Triton-style.

Normative layout algebra (Phase F): ``composition``, ``logical_divide``,
``logical_product``, ``coalesce``, ``complement``, ``filter``,
``right_inverse``, and ``blocked_product`` fold static host ``Layout``
values at import time; inside ``@asc.jit`` the dialect-backed names emit
``te.*`` algebra ops when a tracing backend is active. ``logical_product``,
``filter``, and ``right_inverse`` stay host folds (no dialect op yet).
CuTe / FlyDSL host helpers ``idx2crd``, ``flatten``, ``make_identity_layout``,
``make_ordered_layout``, and ``recast_layout`` are also host folds.

Static vs dynamic extents follow CuTe DSL: Python ``int`` is compile-time
static; ``te.dyn`` / ``te.DynamicInt`` is a host ``?`` placeholder;
``te.mark_layout_dynamic`` / ``te.mark_compact_shape_dynamic`` rewrite a host
layout; inside ``@asc.jit`` a kernel ``int`` argument or other traced i32 is a
runtime extent (``pretty_str`` renders it as ``?``). ``te.Constexpr`` specializes
the compilation (CuTe ``cutlass.Constexpr``). ``te.from_dlpack`` and a
``te.GlobalTensor`` annotation bind a host NumPy / ``torch.Tensor`` as a GM
tensor. Nested dynamic ``!te.int_tuple`` is supported.

Absent from ``asc::te`` and from this package (whole-tile Cube/Vector model,
not a CuTe thread-value programming model):

- Thread-value partitioning: ``TiledCopy``, ``TiledMma``, ``get_slice``,
  ``partition_S``, ``partition_D``.
- CuTe Python-specific constructs: ``TensorSSA``, ``@struct``, ``cute.arch``.
"""

# Host-side descriptors and folds must import without MLIR or ``jit``. The
# structured emit layer (``jit`` / ``_te_trace``) is loaded only when a
# ``Backend`` is installed by ``@asc.jit``.
import builtins as _builtins
from typing import TYPE_CHECKING

from . import (advanced, algebra, algorithm, arch, atom, capability, core, deferred, errors, layout, memory, tensor,
               typing)
# -- Arch-level control --------------------------------------------------------
from .arch import (AtomicKind, CleanTarget, FillParams, datacache_clean, datacache_clean_and_invalid,
                   disable_dma_atomic, fill, set_atomic_add, set_atomic_max, set_atomic_min, set_copy_pad_val)
# -- Layout algebra (Phase F) --------------------------------------------------
from .algebra import (blocked_product, coalesce, complement, composition, filter, logical_divide, logical_product,
                      right_inverse)
# -- Algorithm -----------------------------------------------------------------
from .algorithm import (abs_, abs_diff, add, add_carry, bitwise_and, bitwise_not, bitwise_or, bitwise_xor, compress,
                        copy, data_copy_from_l1, data_copy_gm2l1, div, exp, fill_, fixpipe, fma, deinterleave,
                        histograms, interleave, ln, axpy, cast, exp_diff, iota, reduce_max, reduce_min, reduce_sum,
                        expand, leaky_relu, make_mask, move, move_mask, muls_cast, none_mask, pack, select_, unpack,
                        sub_carry, load_data, log, log10, log2, madd, make_copy, make_mmad, max, min, mmad, mul, mula,
                        mull, neg, prelu, relu, shift_left, shift_right, sqrt, sub, trunc)
# -- Atom ----------------------------------------------------------------------
from .atom import (CacheMode, CopyAtom, CopyGM2L1,  # Enums; Cube Copy Ops; Vector Copy Ops; Copy Traits / Atom; Mmad
                   CopyGM2UB, CopyL0C2GM, CopyL0C2L1, CopyL0C2UB, CopyL12BT, CopyL12FB, CopyL12L0A, CopyL12L0B,
                   CopyL12L0ScaleA, CopyL12L0ScaleB, CopyL12UB, CopyTraits, CopyUB2GM, CopyUB2L1, CopyUB2UB,
                   DataCopyTrait, DualDstMode, FixpipeParams, GmToUbParams, FixpipeTrait, LoadDataTrait, MmadAtom,
                   MmadOperation, MmadParams, MmadTrait, MmadTraitDefault, MmadTraits, MmadType, RoundMode,
                   UnitFlagMode)
# -- Core ----------------------------------------------------------------------
from .core import (Constexpr, DynamicInt, assume, capacity, const_expr, coshape, cosize, crd2idx, depth, dyn, flatten,
                   get, idx2crd, is_congruent, is_static, is_weakly_congruent, make_coord, make_shape, make_stride,
                   make_tile, pretty_str, print_layout, printf, print_tensor, print_values as print, rank, select, size,
                   squeeze, zero_coord)
from .dtype import DType, T, as_dtype
# -- Layout --------------------------------------------------------------------
from .layout import (FRACTAL_FIXED, Layout, LayoutPattern, LayoutTrait, emit_layout_cpp_expr, get_shape, get_stride,
                     is_layout, make_dn_ext_layout, make_dn_layout, make_frame_layout, make_identity_layout,
                     make_l0c_layout, make_layout, make_nd_ext_layout, make_nd_layout, make_nn_layout, make_nz_layout,
                     make_ordered_layout, make_pattern_layout, make_scale_adn_layout, make_scale_and_layout,
                     make_scale_bdn_layout, make_scale_bnd_layout, make_zn_layout, make_zz_layout,
                     mark_compact_shape_dynamic, mark_layout_dynamic, recast_layout)
# -- Memory --------------------------------------------------------------------
from .memory import (AddressSpace, Pointer, ViewEngine, make_bias_mem_ptr, make_fixbuf_mem_ptr, make_gm_mem_ptr,
                     make_l0a_mem_ptr, make_l0b_mem_ptr, make_l0c_mem_ptr, make_l0scalea_mem_ptr, make_l0scaleb_mem_ptr,
                     make_l1_mem_ptr, make_local_mem_ptr, make_mem_ptr, make_ptr, make_ub_mem_ptr)
# -- Tensor --------------------------------------------------------------------
from .tensor import (GlobalTensor, LocalTensor, TensorSlice, from_dlpack, make_single_batch_sub_tensor, make_tensor,
                     slice_)
from .typing import is_pointer, is_tensor
from .sync import (Pipe, SyncScope, lock_guard, mutex, sync_block_arrive, sync_block_wait, sync_data_barrier,
                   sync_inter_arrive, sync_inter_wait, sync_intra_arrive, sync_intra_wait, sync_pipe,
                   sync_subblock_arrive, sync_subblock_wait)
from .errors import AmbiguousRoutingError, CompilationError, TensorAPIError, TraceError, UnsupportedFeatureError

# Flatten the closed dtype vocabulary onto the package (PyTorch/Triton-style):
# ``te.f16 is te.T.f16``. ``T`` stays as the grouped alias namespace; the loop
# keeps the flat names in sync with ``dtype._SPECS`` automatically.
# Two guards apply:
# - Spellings colliding with a Python builtin (``float`` — the AscendC spelling
#   of ``float32``) are NOT flattened, so ``from te import *`` can never shadow
#   a builtin; the grouped form ``T.float`` stays available.
# - A spelling colliding with an existing te public symbol (``copy``, ``size``,
#   …) fails loudly at import instead of silently overwriting it.
_DTYPE_NAMES = []
for _name in vars(T):
    if _name.startswith("_") or _name in vars(_builtins):
        continue
    if _name in globals():
        raise RuntimeError(f"flattened dtype alias {_name!r} collides with an existing te public symbol")
    _DTYPE_NAMES.append(_name)
del _name
globals().update({name: getattr(T, name) for name in _DTYPE_NAMES})

if TYPE_CHECKING:
    # Static mirror of the flattened dtype aliases so IDEs and type checkers
    # resolve ``te.f16`` & co. (the loop above is runtime-only). Entries follow
    # the live TENSOR registry key order exactly (``float`` is absent: it is a
    # Python builtin and is not flattened).
    # test_dtype.py::test_static_dtype_declarations_match_registry locks this
    # block against the live TENSOR registry keys, order included.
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

from .pipeline import pipeline_store, tile_input

__all__ = [
    "tile_input",
    "pipeline_store",
    # Logical modules
    "typing",
    "core",
    "layout",
    "memory",
    "tensor",
    "atom",
    "algorithm",
    "arch",
    "advanced",
    "algebra",
    "capability",
    "deferred",
    "errors",
    # DType
    "DType",
    "T",
    "as_dtype",
    # Core
    "make_shape",
    "make_stride",
    "make_coord",
    "make_tile",
    "rank",
    "depth",
    "size",
    "squeeze",
    "zero_coord",
    "get",
    "select_",
    "is_static",
    "DynamicInt",
    "dyn",
    "assume",
    "Constexpr",
    "const_expr",
    "is_congruent",
    "is_weakly_congruent",
    "crd2idx",
    "idx2crd",
    "flatten",
    "coshape",
    "cosize",
    "capacity",
    "pretty_str",
    "print",
    "print_layout",
    "printf",
    "print_tensor",
    # Layout
    "Layout",
    "LayoutTrait",
    "LayoutPattern",
    "FRACTAL_FIXED",
    "emit_layout_cpp_expr",
    "make_layout",
    "make_identity_layout",
    "make_ordered_layout",
    "recast_layout",
    "make_pattern_layout",
    "make_frame_layout",
    "make_nd_layout",
    "make_dn_layout",
    "make_nd_ext_layout",
    "make_dn_ext_layout",
    "make_nz_layout",
    "make_zn_layout",
    "make_zz_layout",
    "make_nn_layout",
    "make_l0c_layout",
    "make_scale_adn_layout",
    "make_scale_and_layout",
    "make_scale_bdn_layout",
    "make_scale_bnd_layout",
    "get_shape",
    "get_stride",
    "is_layout",
    "mark_layout_dynamic",
    "mark_compact_shape_dynamic",
    # Memory
    "AddressSpace",
    "Engine",
    "Pointer",
    "ViewEngine",
    "make_mem_ptr",
    "make_ptr",
    "make_local_mem_ptr",
    "make_gm_mem_ptr",
    "make_ub_mem_ptr",
    "make_l1_mem_ptr",
    "make_l0a_mem_ptr",
    "make_l0b_mem_ptr",
    "make_l0c_mem_ptr",
    "make_bias_mem_ptr",
    "make_fixbuf_mem_ptr",
    "make_l0scalea_mem_ptr",
    "make_l0scaleb_mem_ptr",
    # Tensor
    "LocalTensor",
    "GlobalTensor",
    "TensorSlice",
    "make_tensor",
    "from_dlpack",
    "slice_",
    "make_single_batch_sub_tensor",
    "is_tensor",
    "is_pointer",
    # Arch — control interfaces (tensor_api/arch/)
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
    # Atom — Enums
    "CacheMode",
    "MmadType",
    "RoundMode",
    "UnitFlagMode",
    "DualDstMode",
    # Atom — Cube Copy Ops
    "CopyGM2L1",
    "CopyL12UB",
    "CopyL12L0A",
    "CopyL12L0B",
    "CopyL12L0ScaleA",
    "CopyL12L0ScaleB",
    "CopyL12FB",
    "CopyL12BT",
    "CopyL0C2GM",
    "CopyL0C2L1",
    "CopyL0C2UB",
    # Atom — Vector Copy Ops
    "CopyGM2UB",
    "CopyUB2L1",
    "CopyUB2GM",
    "CopyUB2UB",
    # Atom — Copy Traits / Atom
    "DataCopyTrait",
    "LoadDataTrait",
    "FixpipeTrait",
    "FixpipeParams",
    "GmToUbParams",
    "CopyTraits",
    "CopyAtom",
    # Atom — Mmad
    "MmadOperation",
    "MmadTraitDefault",
    "MmadTrait",
    "MmadParams",
    "MmadTraits",
    "MmadAtom",
    # Algorithm
    "add",
    "add_carry",
    "mul",
    "sub",
    "sub_carry",
    "div",
    "max",
    "min",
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
    "fill_",
    "fma",
    "bitwise_not",
    "bitwise_and",
    "bitwise_or",
    "bitwise_xor",
    "madd",
    "move",
    "move_mask",
    "mula",
    "mull",
    "leaky_relu",
    "expand",
    "make_mask",
    "none_mask",
    "select",
    "muls_cast",
    "axpy",
    "histograms",
    "iota",
    "cast",
    "exp_diff",
    "reduce_sum",
    "reduce_max",
    "reduce_min",
    "shift_left",
    "shift_right",
    "pack",
    "prelu",
    "interleave",
    "deinterleave",
    "compress",
    "copy",
    "make_copy",
    "mmad",
    "make_mmad",
    "data_copy_gm2l1",
    "data_copy_from_l1",
    "load_data",
    "fixpipe",
    # Layout algebra (Phase F)
    "composition",
    "logical_divide",
    "logical_product",
    "coalesce",
    "complement",
    "filter",
    "right_inverse",
    "blocked_product",
    # Errors
    "TensorAPIError",
    "UnsupportedFeatureError",
    "AmbiguousRoutingError",
    "TraceError",
    "CompilationError",
]

# Flattened dtype aliases (te.f16, te.half, te.float16, ...).
__all__ += _DTYPE_NAMES
__all__ += [
    "Pipe",
    "SyncScope",
    "mutex",
    "lock_guard",
    "sync_pipe",
    "sync_block_arrive",
    "sync_block_wait",
    "sync_intra_arrive",
    "sync_intra_wait",
    "sync_inter_arrive",
    "sync_inter_wait",
    "sync_subblock_arrive",
    "sync_subblock_wait",
    "sync_data_barrier",
    # Kernel queries and device-state control (tensor_api/utils/utils.h)
    "get_vf_len",
    "get_phy_buf_addr",
    "get_sub_block_id",
    "get_sub_block_num",
    "init_soc_state",
]


def __getattr__(name):
    if name in ("get_block_idx", "get_sub_block_id", "get_sub_block_num", "get_vf_len", "get_phy_buf_addr",
                "init_soc_state", "if_", "set_flag", "wait_flag"):
        from asc.language.core.utils import allow_jit
        from . import jit as _jit
        fn = allow_jit(getattr(_jit, name))
        globals()[name] = fn
        return fn
    # Deprecated aliases this package deliberately does not bind. ``Engine`` is
    # one, and it belongs in ``__all__`` because the contract table and the API
    # index document it as a legacy symbol. Leaving it unbound is what makes
    # memory the single place that can warn about it, including for
    # ``from asc.experimental.te import *``.
    from . import memory as _memory
    if name in getattr(_memory, "_DEPRECATED_ALIASES", {}):
        return getattr(_memory, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _allow_kernel_callables() -> None:
    from asc.language.core.utils import allow_jit
    for name in list(__all__):
        obj = globals().get(name)
        if callable(obj) and not isinstance(obj, type):
            allow_jit(obj)


try:
    _allow_kernel_callables()
    from .jit_select import install as _install_jit_factory
    _install_jit_factory()
except ImportError:
    pass
