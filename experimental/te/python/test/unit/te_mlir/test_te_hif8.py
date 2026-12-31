# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""HiFloat8 (``te.hif8``): the dialect-carried element type for a format upstream MLIR does not represent.

Huawei HiFloat8 is a tapered-precision 8-bit float; no upstream MLIR builtin
type exists at any LLVM version, so the te dialect carries it as ``!te.hif8``
(``include/ascir/Dialect/Te/IR/Types.td``) — an honest spelling, never a
look-alike OCP fp8 substitution. These tests lock:

* the registry entry (``_dtypes.hifloat8``) and its te flattening,
* the MLIR round-trip of ``!te.hif8`` through pointers / tensors / layout traits,
* the route-table rows that distinguish hif8 from the OCP fp8 formats
  (mmad ``f32 <- hif8 x hif8``; fixpipe quant ``hif8 <- f32``), and
* the generated AscendC spelling ``hifloat8_t`` end to end.
"""

import re

import asc
import pytest
from asc.language.core import dtype as _dtypes
from asc.language.core.dtype import half
from asc.experimental.te.runtime import TeCompileOptions
from asc.runtime.config import KernelType
from asc.experimental.te._te_trace import compile_te_module, trace_te_module

te = asc.experimental.te


def _libpyasc_available() -> bool:
    try:
        from asc._C import ir
        ctx = ir.Context()
        ir.load_dialects(ctx)
        from asc.experimental.te._mlir_ctx import load_te_dialects
        load_te_dialects(ctx)
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not _libpyasc_available(),
    reason="asc._C / libpyasc pybind11 bindings not importable",
)

_OPTS = TeCompileOptions(matmul_cube_only=True, kernel_type=KernelType.AIC_ONLY, auto_sync=False, npu_arch="dav-3510")


def _trace(fn, dtypes):
    tr = trace_te_module(fn, dtypes, func_name=fn.__name__)
    try:
        return tr.finalize()
    finally:
        tr.close()


def _ascendc(fn, dtypes):
    tr = trace_te_module(fn, dtypes, func_name=fn.__name__)
    try:
        tr.finalize()
        return compile_te_module(tr.module, fn.__name__, _OPTS)
    finally:
        tr.close()


# ----------------------------------------------------------------------------------
# Registry semantics (host-only)
# ----------------------------------------------------------------------------------
def test_hif8_registry_entry():
    dt = _dtypes.hifloat8
    assert dt.name == "hifloat8"
    assert dt.width_bits == 8
    assert dt.kind is _dtypes.DataType.Kind.Float
    assert dt.cpp == "hifloat8_t"
    assert dt.c0_element == 32  # 1-byte element: 32 / 1, like the fp8 family
    assert dt.mlir == "!te.hif8"
    # Not version-gated: the dialect type parses on the shipping toolchain.
    assert dt.mlir_min_version is None
    assert te.as_dtype("hif8") is dt


def test_hif8_aliases_intern_to_one_instance():
    assert te.as_dtype("hif8") is te.as_dtype("hifloat8") is te.as_dtype("hifloat8_t")
    assert te.T.hif8 is te.T.hifloat8 is te.T.hifloat8_t
    assert te.hif8 is te.T.hif8  # flattened onto the package
    assert _dtypes.as_dtype("hif8") is _dtypes.hifloat8


def test_hif8_mlir_spelling_is_not_a_look_alike_builtin():
    """The dialect spelling must never collide with an OCP fp8 builtin."""
    dt = _dtypes.hifloat8
    assert dt.mlir not in {"f8E4M3FN", "f8E5M2", "f8E8M0FNU", "f8E4M3", "f8E3M4"}
    assert dt.mlir.startswith("!te.")  # dialect-carried, self-describing
    # ... and the OCP fp8 dtypes keep their own upstream spellings.
    assert _dtypes.fp8_e4m3fn.mlir == "f8E4M3FN"
    assert _dtypes.fp8_e5m2.mlir == "f8E5M2"


def test_hif8_mlir_supports_probe():
    assert _dtypes.mlir_supports("hif8")


# ----------------------------------------------------------------------------------
# MLIR round-trip
# ----------------------------------------------------------------------------------
def test_hif8_mlir_type_roundtrip():
    from asc._C import ir

    ctx = ir.Context()
    ir.load_dialects(ctx)
    from asc.experimental.te._mlir_ctx import load_te_dialects
    load_te_dialects(ctx)
    ty = ir.Type.parse("!te.hif8", ctx)
    assert str(ty) == "!te.hif8"
    trait = ir.Attribute.parse("#te.layout_trait<dtype = !te.hif8, c0 = 32>", ctx)
    assert "hif8" in str(trait)


def test_hif8_pointer_tensor_layout_roundtrip():
    from asc.experimental.te._te_trace import TeTrace, mlir_elem_type
    from asc.experimental.te.dtype import dtype_from_mlir

    def k(a: asc.GlobalAddress):
        l1 = te.make_tensor(
            te.make_local_mem_ptr(te.AddressSpace.l1, "hif8", 0),
            te.make_nz_layout(32, 32, dtype="hif8"),
        )
        l0a = te.make_tensor(
            te.make_local_mem_ptr(te.AddressSpace.l0a, "hif8", 1024),
            te.make_nz_layout(32, 32, dtype="hif8"),
        )
        te.load_data(l0a, l1)

    tr = TeTrace("k", [half], helpers=None, arg_names=["a"])
    try:
        (a, ) = tr.kernel_args()
        # The live MLIR type is available while the trace context is open.
        live = mlir_elem_type("hif8")
        assert str(live) == "!te.hif8"
        assert dtype_from_mlir(live) is te.as_dtype("hif8")
        ptr = tr.te_make_local_pointer(te.AddressSpace.l1, "hif8", 0)
        assert ptr.dtype == "hifloat8_t"
        assert str(ptr.element_type) == "!te.hif8"
        del a, ptr
    finally:
        tr.close()

    text = _trace(k, [half])
    assert "!te.hif8" in text
    assert "#te.layout_trait<dtype = !te.hif8, c0 = 32>" in text
    assert re.search(r"!te\.ptr<\s*L1\s*,\s*!te\.hif8\s*>", text)


# ----------------------------------------------------------------------------------
# End-to-end: hif8 matmul with f32 accumulation and f32 -> hif8 fixpipe quant
# ----------------------------------------------------------------------------------
def test_hif8_matmul_end_to_end():
    M, K, N = 128, 64, 256

    def k(a: asc.GlobalAddress, b: asc.GlobalAddress, c: asc.GlobalAddress):
        gm_a = te.make_tensor(te.make_mem_ptr(a, dtype="hif8"), te.make_nd_ext_layout(M, K))
        gm_c = te.make_tensor(te.make_mem_ptr(c, dtype="hif8"), te.make_nd_ext_layout(M, N))
        l1_a = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l1, "hif8", 0),
                              te.make_nz_layout(M, K, dtype="hif8"))
        l1_b = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l1, "hif8", 65536),
                              te.make_zn_layout(K, N, dtype="hif8"))
        l0a = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l0a, "hif8", 0),
                             te.make_nz_layout(M, K, dtype="hif8"))
        l0b = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l0b, "hif8", 0),
                             te.make_zn_layout(K, N, dtype="hif8"))
        l0c = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l0c, "float", 0),
                             te.make_l0c_layout(M, N, dtype="f32"))
        quant = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l1, "float", 131072),
                               te.make_nd_layout(1, N, dtype="float"))
        te.copy(te.make_copy(te.CopyGM2L1()), l1_a, gm_a)
        te.copy(te.make_copy(te.CopyGM2L1()), l1_b, gm_a)  # same GM arg is fine for a trace
        te.load_data(l0a, l1_a)
        te.copy(te.make_copy(te.CopyL12L0B()), l0b, l1_b)
        te.mmad(te.make_mmad(te.MmadOperation()), l0c, l0a, l0b, params=te.MmadParams(M, N, K, 0, True))
        te.fixpipe(gm_c, l0c, quant=quant, params=te.FixpipeParams(te.UnitFlagMode.enable_update, True),
                   trait=te.FixpipeTrait(round_mode=te.RoundMode.HYBRID))

    text = _trace(k, ["hif8", "hif8", "hif8"])
    assert "te.mmad" in text and "!te.hif8" in text

    cpp = _ascendc(k, ["hif8", "hif8", "hif8"])
    # The AscendC spelling of !te.hif8 is hifloat8_t everywhere: the GM kernel
    # parameters (memref element types), local pointers, and layout traits.
    assert "__gm__ hifloat8_t*" in cpp
    assert "make_mem_ptr<location::l1, hifloat8_t>" in cpp
    assert "make_mem_ptr<location::l0a, hifloat8_t>" in cpp
    assert "layout_trait<hifloat8_t, Std::Int<32>>" in cpp
    assert "mmad(" in cpp
    # The f32 accumulator keeps its own spelling — no cross-format aliasing.
    assert "make_mem_ptr<location::l0c, float>" in cpp
    # The fixpipe writeback carries the HYBRID round mode for the F322HIF8 quant.
    assert "round_mode::hybrid" in cpp
    # No OCP fp8 spelling may appear in an hif8 kernel.
    assert "fp8_e4m3fn_t" not in cpp and "fp8_e5m2_t" not in cpp


def test_hif8_mmad_rejects_mixed_fp8_operands():
    """mmad admits only hif8 x hif8 for hif8 — mixing with OCP fp8 is rejected."""

    def k(a: asc.GlobalAddress):
        l0a = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l0a, "hif8", 0),
                             te.make_nz_layout(16, 16, dtype="hif8"))
        l0b = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l0b, "fp8_e4m3fn", 0),
                             te.make_zn_layout(16, 16, dtype="fp8_e4m3fn"))
        l0c = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l0c, "float", 0),
                             te.make_l0c_layout(16, 16, dtype="f32"))
        te.mmad(te.make_mmad(te.MmadOperation()), l0c, l0a, l0b, params=te.MmadParams(16, 16, 16, 0, True))

    tr = trace_te_module(k, [half], func_name="k")
    try:
        tr.finalize()
        with pytest.raises(Exception, match="[Hh]if8|hif8|element types|mmad"):
            compile_te_module(tr.module, "k", _OPTS)
    finally:
        tr.close()


def test_hif8_fixpipe_quant_requires_quant_operand():
    """f32 L0C -> hif8 GM is a quant pair: without a quant operand it is rejected."""

    def k(a: asc.GlobalAddress):
        gm_c = te.make_tensor(te.make_mem_ptr(a, dtype="hif8"), te.make_nd_ext_layout(16, 16))
        l0c = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l0c, "float", 0),
                             te.make_l0c_layout(16, 16, dtype="f32"))
        te.fixpipe(gm_c, l0c, params=te.FixpipeParams(te.UnitFlagMode.enable_update, True), trait=te.FixpipeTrait())

    tr = trace_te_module(k, ["hif8"], func_name="k")
    try:
        tr.finalize()
        with pytest.raises(Exception, match="[Hh]if8|element types|quant"):
            compile_te_module(tr.module, "k", _OPTS)
    finally:
        tr.close()
