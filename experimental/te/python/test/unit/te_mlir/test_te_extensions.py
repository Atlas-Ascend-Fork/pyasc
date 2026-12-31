# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""IR-emission + host tests for the asc.experimental.te API surface added on top of the base port.

Covers ``SetL2CacheHint``, ``MakeSingleBatchSubTensor``, the ``Copy(..., quant)``
overload, and the ``Mmad(..., bias)`` overload. Traces with structured ``TeTrace``
and lowers in-process via ``compile_te_module``.
"""
import re

import asc
import pytest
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


_OPTS = TeCompileOptions(matmul_cube_only=True, kernel_type=KernelType.AIC_ONLY, auto_sync=False, npu_arch="dav-3510")

_emission = pytest.mark.skipif(
    not _libpyasc_available(),
    reason="asc._C / libpyasc pybind11 bindings not importable",
)


def _trace(fn, dtypes):
    tr = trace_te_module(fn, dtypes, func_name=fn.__name__)
    try:
        return tr.finalize()
    finally:
        tr.close()


def _stmt_operand_counts(fn, dtypes, mnemonic):
    """Operand counts of every ``te.{mnemonic}`` in program order."""
    counts = []
    pat = re.compile(rf"\bte\.{re.escape(mnemonic)}\b")
    for line in _trace(fn, dtypes).splitlines():
        if not pat.search(line):
            continue
        head = line.split(":", 1)[0]
        counts.append(head.count("%"))
    return counts


def _ascendc(fn, dtypes):
    tr = trace_te_module(fn, dtypes, func_name=fn.__name__)
    try:
        tr.finalize()
        return compile_te_module(tr.module, fn.__name__, _OPTS)
    finally:
        tr.close()


# ----------------------------------------------------------------------------------
# SetL2CacheHint (GlobalTensor) — emission
# ----------------------------------------------------------------------------------
@_emission
@pytest.mark.parametrize("mode,cpp", [
    (te.CacheMode.NORMAL, "cache_mode::normal"),
    (te.CacheMode.DISABLE, "cache_mode::disable"),
    (te.CacheMode.LAST, "cache_mode::last"),
    (te.CacheMode.PERSISTENT, "cache_mode::persistent"),
])
def test_set_l2_cache_hint_emits_each_mode(mode, cpp):

    def k(a: asc.GlobalAddress):
        gm = te.make_tensor(te.make_mem_ptr(a), te.make_nd_ext_layout(128, 256))
        gm.set_l2_cache_hint(mode)

    text = _trace(k, [half])
    assert "te.set_l2_cache_hint" in text
    mode_name = mode.name
    assert f"#te<cache_mode {mode_name}>" in text, text


@_emission
def test_set_l2_cache_hint_on_gm_slice():

    def k(a: asc.GlobalAddress):
        gm = te.make_tensor(te.make_mem_ptr(a), te.make_nd_ext_layout(128, 256))
        s = te.slice_(gm, te.make_coord(0, 0), te.make_shape(64, 64))
        s.set_l2_cache_hint(te.CacheMode.DISABLE)

    text = _trace(k, [half])
    assert "te.slice" in text
    assert "te.set_l2_cache_hint" in text
    assert "#te<cache_mode DISABLE>" in text


@_emission
def test_set_l2_cache_hint_rejects_local_tensor():

    def k(a: asc.GlobalAddress):
        ub = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.ub, dtype="half", offset=0),
                            te.make_nd_layout(16, 16, dtype="half"))
        ub.set_l2_cache_hint(te.CacheMode.DISABLE)

    with pytest.raises(ValueError, match="GM"):
        _trace(k, [half])


@_emission
def test_set_l2_cache_hint_translates_to_member_call():

    def k(a: asc.GlobalAddress):
        gm = te.make_tensor(te.make_mem_ptr(a), te.make_nd_ext_layout(128, 256))
        gm.set_l2_cache_hint(te.CacheMode.PERSISTENT)

    ascendc = _ascendc(k, [half])
    # Kernel body calls the helper (the tensor.set_l2_cache_hint member call lives in the
    # template body of the verbatim helpers); the cache mode is the template argument.
    assert "PyAscTeSetL2CacheHint<cache_mode::persistent>(" in ascendc
    assert "tensor.set_l2_cache_hint(CACHE_MODE)" in ascendc


# ----------------------------------------------------------------------------------
# MakeSingleBatchSubTensor — emission
# ----------------------------------------------------------------------------------
@_emission
def test_make_single_batch_sub_tensor_emits_callee():

    def k(a: asc.GlobalAddress):
        gm = te.make_tensor(te.make_mem_ptr(a), te.make_nd_ext_layout(128, 256))
        te.make_single_batch_sub_tensor(gm, 1)

    assert "te.make_single_batch_sub_tensor" in _trace(k, [half])


@_emission
def test_make_single_batch_sub_tensor_translates():

    def k(a: asc.GlobalAddress):
        gm = te.make_tensor(te.make_mem_ptr(a), te.make_nd_ext_layout(128, 256))
        te.make_single_batch_sub_tensor(gm, 0)
        te.make_single_batch_sub_tensor(gm, 1)

    text = _trace(k, [half])
    assert text.count("te.make_single_batch_sub_tensor") == 2
    # Unused results DCE in lowering; the structured emit is the contract.


# ----------------------------------------------------------------------------------
# Copy quantization overload — Copy(atom, dst, src, quant)
# ----------------------------------------------------------------------------------
@_emission
def test_copy_with_quant_kwarg_adds_fourth_operand():

    def k(a: asc.GlobalAddress, c: asc.GlobalAddress):
        l0c = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l0c, dtype="float", offset=0),
                             te.make_l0c_layout(128, 256, dtype="f32"))
        gm_c = te.make_tensor(te.make_mem_ptr(c), te.make_nd_ext_layout(128, 256))
        quant = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l1, dtype="float", offset=0),
                               te.make_nd_layout(1, 256, dtype="float"))
        atom = te.make_copy(te.CopyL0C2GM(), te.FixpipeTrait())
        te.copy(atom, gm_c, l0c, quant=quant)

    # te.copy(atom, dst, src, quant) -> 4 SSA operands.
    assert _stmt_operand_counts(k, [half, half], "copy") == [4]


@_emission
def test_copy_without_quant_has_three_operands():

    def k(a: asc.GlobalAddress, c: asc.GlobalAddress):
        l0c = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l0c, dtype="float", offset=0),
                             te.make_l0c_layout(128, 256, dtype="f32"))
        gm_c = te.make_tensor(te.make_mem_ptr(c), te.make_nd_ext_layout(128, 256))
        atom = te.make_copy(te.CopyL0C2GM(), te.FixpipeTrait())
        te.copy(atom, gm_c, l0c)

    assert _stmt_operand_counts(k, [half, half], "copy") == [3]


# ----------------------------------------------------------------------------------
# Mmad bias overload — Mmad(atom, dst, fm, filter, bias)
# ----------------------------------------------------------------------------------
def _mmad_kernel(with_bias):

    def k(a: asc.GlobalAddress):
        l0a = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l0a, dtype="half", offset=0),
                             te.make_nz_layout(128, 64, dtype="half"))
        l0b = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l0b, dtype="half", offset=0),
                             te.make_zn_layout(64, 256, dtype="half"))
        l0c = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l0c, dtype="float", offset=0),
                             te.make_l0c_layout(128, 256, dtype="f32"))
        mma = te.make_mmad(te.MmadOperation(), te.MmadTraitDefault())
        if with_bias:
            bias = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.bias, dtype="float", offset=0),
                                  te.make_nd_layout(1, 256, dtype="float"))
            te.mmad(mma, l0c, l0a, l0b, bias=bias, params=te.MmadParams(128, 256, 64, 0, True))
        else:
            te.mmad(mma, l0c, l0a, l0b, params=te.MmadParams(128, 256, 64, 0, True))

    return k


@_emission
def test_mmad_with_bias_adds_fifth_operand():
    assert _stmt_operand_counts(_mmad_kernel(True), [half], "mmad") == [5]


@_emission
def test_mmad_without_bias_has_four_operands():
    assert _stmt_operand_counts(_mmad_kernel(False), [half], "mmad") == [4]


# ----------------------------------------------------------------------------------
# Host-side behavior (no LLVM): SetL2CacheHint record + LocalTensor has none;
# make_single_batch_sub_tensor is JIT-only.
# ----------------------------------------------------------------------------------
def test_host_global_tensor_records_cache_hint():
    gm = te.make_tensor(te.make_gm_mem_ptr("g", "half"), te.make_nd_layout(16, 16, dtype="half"))
    assert gm.l2_cache_hint is None
    gm.set_l2_cache_hint(te.CacheMode.DISABLE)
    assert gm.l2_cache_hint is te.CacheMode.DISABLE


def test_host_global_tensor_cache_hint_type_checked():
    gm = te.make_tensor(te.make_gm_mem_ptr("g", "half"), te.make_nd_layout(16, 16, dtype="half"))
    with pytest.raises(TypeError):
        gm.set_l2_cache_hint("DISABLE")


def test_host_local_tensor_has_no_cache_hint():
    ub = te.make_tensor(te.make_ub_mem_ptr("u", "half"), te.make_nd_layout(16, 16, dtype="half"))
    assert not hasattr(ub, "set_l2_cache_hint")


def test_make_single_batch_sub_tensor_host_is_jit_only():
    gm = te.make_tensor(te.make_gm_mem_ptr("g", "half"), te.make_nd_layout(16, 16, dtype="half"))
    with pytest.raises(te.UnsupportedFeatureError, match="tracing backend"):
        te.make_single_batch_sub_tensor(gm, 0)
