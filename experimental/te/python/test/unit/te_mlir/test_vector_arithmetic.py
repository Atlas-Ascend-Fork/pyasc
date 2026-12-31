# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Typed, lowering, compile, and opt-in numerical coverage of whole-tile Vector arithmetic."""
import importlib.util
import os
from pathlib import Path

import asc
import pytest
from _toolchain import native_compiler_available
from asc.experimental import te
from asc.experimental.te._te_trace import compile_te_module, trace_te_module
from asc.language.core.dtype import float32, half
from asc.runtime import config
from asc.experimental.te.runtime import TeCompileOptions


def _libpyasc_available():
    try:
        from asc._C import ir
        ctx = ir.Context()
        ir.load_dialects(ctx)
        from asc.experimental.te._mlir_ctx import load_te_dialects
        load_te_dialects(ctx)
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _libpyasc_available(), reason="needs asc._C / libpyasc bindings")
_needs_bisheng = pytest.mark.skipif(
    not native_compiler_available(),
    reason="needs bisheng and current Tensor API headers",
)
_needs_simulator = pytest.mark.skipif(
    not os.environ.get("PYASC_SIM_E2E"),
    reason="set PYASC_SIM_E2E=1 to run the dav-3510 simulator",
)
_ROOT = Path(__file__).resolve().parents[4]
_SAMPLE = _ROOT / "examples/tensor_api/25_vector_arithmetic/vector_arithmetic.py"
_spec = importlib.util.spec_from_file_location("te_vector_arithmetic_sample", _SAMPLE)
_sample = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_sample)
_OPTIONS = dict(kernel_type=config.KernelType.AIV_ONLY, auto_sync=False, npu_arch="dav-3510")


@pytest.mark.parametrize("name", ["vector_arithmetic_matrix", "vector_arithmetic_operations"])
def test_example_cache_key_accepts_shared_trace_helper(name):
    kernel = getattr(_sample, name)
    key = kernel.cache_key
    assert key
    assert kernel.cache_key == key


def _trace_and_lower(fn, dtypes, constexprs=None, **options):
    trace = trace_te_module(fn, dtypes, func_name=fn.__name__, constexprs=constexprs)
    try:
        typed = trace.finalize()
        trace.module.operation.verify()
        cpp = compile_te_module(trace.module, fn.__name__, TeCompileOptions(**(_OPTIONS | options)))
        return typed, cpp
    finally:
        trace.close()


@pytest.mark.parametrize("dtype,element", [("f16", half), ("f32", float32)])
def test_vector_matrix_has_typed_actions_and_masked_c_api_emission(dtype, element):
    typed, cpp = _trace_and_lower(_sample.vector_arithmetic_matrix.fn, [element] * 3, {"dtype": dtype})
    assert typed.count('te.add(') == 32
    assert typed.count('te.mul(') == 32
    assert "PyAscTeAdd" in cpp and "PyAscTeMul" in cpp
    assert "__simd_vf__" in cpp and "update_mask" in cpp
    assert "asc::te::experimental::load(" in cpp and "asc::te::experimental::store(" in cpp
    assert "asc::te::experimental::load_gather<" in cpp
    assert "PyAscTeEventNotify<pipe_t::PIPE_MTE2, pipe_t::PIPE_V>" in cpp
    assert "PyAscTeEventNotify<pipe_t::PIPE_V, pipe_t::PIPE_MTE3>" in cpp
    assert "PyAscTeEventNotify<pipe_t::PIPE_MTE3, pipe_t::PIPE_MTE2>" in cpp


def _vector_contract(a: asc.GlobalAddress, mode: te.Constexpr, operation: te.Constexpr):
    dtype = "i32" if mode == "integer" else "f32"
    lhs_engine = te.AddressSpace.l1 if mode == "not_ub" else te.AddressSpace.ub
    lhs_offset = -32 if mode == "negative_offset" else 2 if mode == "unaligned_offset" else 0
    if mode == "dynamic_offset":
        lhs_offset = asc.experimental.te.get_block_idx() * 32
    count = asc.experimental.te.get_block_idx() + 65 if mode == "dynamic_shape" else 65
    layout = te.make_layout((count, ), stride=(2 if mode == "gapped" else 1, ))
    if mode == "zero_shape":
        layout = te.make_layout((0, ), stride=(1, ))
    elif mode in ("mapping", "dn"):
        layout = te.make_layout((4, 16), stride=(1, 4))
    elif mode == "nd_frame":
        layout = te.make_nd_ext_layout(4, 16)
    elif mode == "dn_frame":
        layout = te.make_dn_ext_layout(4, 16)
    elif mode == "fractal":
        layout = te.make_nz_layout(16, 16, dtype=dtype)
    lhs = te.make_tensor(te.make_local_mem_ptr(lhs_engine, dtype=dtype, offset=lhs_offset), layout)
    rhs_layout = te.make_layout((64, ), stride=(1, )) if mode == "shape" else layout
    if mode == "mapping":
        rhs_layout = te.make_layout((4, 16), stride=(16, 1))
    rhs = te.make_tensor(
        te.make_local_mem_ptr(te.AddressSpace.ub, dtype="f16" if mode == "dtype" else dtype, offset=4096), rhs_layout)
    if mode == "slice":
        rhs = te.slice_(rhs, te.make_coord(0), te.make_shape(65))
    dst_offset = 32 if mode == "partial_overlap" else 8192
    dst = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.ub, dtype=dtype, offset=dst_offset), layout)
    getattr(te, operation)(dst, lhs, rhs)


# Every operation behind te.add shares one verifier and one lowering pattern,
# so each is held to the whole contract rather than to a sample of it: a typo
# in one op's registration would otherwise only surface as a link error.
ARITHMETIC_OPERATIONS = ("add", "mul", "sub", "div", "max", "min")
_ARITHMETIC_CALLEES = {
    "add": "PyAscTeAdd",
    "mul": "PyAscTeMul",
    "sub": "PyAscTeSub",
    "div": "PyAscTeDiv",
    "max": "PyAscTeMax",
    "min": "PyAscTeMin",
}


@pytest.mark.parametrize("operation", ARITHMETIC_OPERATIONS)
@pytest.mark.parametrize("mode,diagnostic", [
    ("not_ub", "requires all operands in UB"),
    ("integer", "supports only f16 and f32"),
    ("dtype", "requires identical operand dtypes"),
    ("negative_offset", "nonnegative static UB offsets aligned to 32 bytes"),
    ("unaligned_offset", "nonnegative static UB offsets aligned to 32 bytes"),
    ("dynamic_offset", "nonnegative static UB offsets aligned to 32 bytes"),
    ("dynamic_shape", "requires a static shape and stride"),
    ("zero_shape", "requires positive shape dimensions"),
    ("gapped", "requires a dense nonoverlapping layout"),
    ("shape", "requires identical operand shapes and physical mappings"),
    ("mapping", "requires identical operand shapes and physical mappings"),
    ("slice", "requires direct local tensor views"),
    ("fractal", "fractal arithmetic is unsupported"),
    ("partial_overlap", "rejects partial destination/input overlap"),
])
def test_vector_contract_rejects_unsupported_operands(mode, diagnostic, operation):
    with pytest.raises(Exception, match=diagnostic):
        _trace_and_lower(_vector_contract, [float32], {"mode": mode, "operation": operation})


@pytest.mark.parametrize("operation", ARITHMETIC_OPERATIONS)
@pytest.mark.parametrize("mode", ["dn", "nd_frame", "dn_frame"])
def test_vector_accepts_matching_dense_physical_mappings(mode, operation):
    _, cpp = _trace_and_lower(_vector_contract, [float32], {"mode": mode, "operation": operation})
    assert _ARITHMETIC_CALLEES[operation] in cpp


@pytest.mark.parametrize("target", ["", "dav-2201"])
def test_vector_requires_explicit_supported_target(target):
    with pytest.raises(Exception, match="requires an explicit supported target"):
        _trace_and_lower(_vector_contract, [float32], {"mode": "valid", "operation": "add"}, npu_arch=target)


def test_vector_rejects_cube_only_execution():
    with pytest.raises(Exception, match="cannot execute AIV actions"):
        _trace_and_lower(_vector_contract, [float32], {"mode": "valid", "operation": "add"},
                         kernel_type=config.KernelType.AIC_ONLY)


@_needs_bisheng
@pytest.mark.parametrize("dtype,element", [("f16", half), ("f32", float32)])
def test_vector_matrix_compiles_through_bisheng(dtype, element, tmp_path, monkeypatch):
    from asc.runtime.jit import MockTensor
    monkeypatch.setenv("PYASC_DRY_RUN", "1")
    monkeypatch.setenv("PYASC_DUMP_PATH", str(tmp_path))
    kernel = asc.jit(always_compile=True, **_OPTIONS)(_sample.vector_arithmetic_matrix.fn)
    kernel[1, None](MockTensor(element), MockTensor(element), MockTensor(element), dtype)
    cpp = (tmp_path / "ascendc.cpp").read_text()
    assert "PyAscTeAdd" in cpp and "PyAscTeMul" in cpp
    assert "__simd_vf__" in cpp


@_needs_bisheng
@_needs_simulator
@pytest.mark.parametrize("dtype", ["f16", "f32"])
def test_vector_matrix_numerical_tails_aliases_and_padding(dtype, monkeypatch):
    monkeypatch.delenv("PYASC_DRY_RUN", raising=False)
    # Exercise the current lowering/helpers even if a previous binary is cached.
    kernel = asc.jit(always_compile=True, **_OPTIONS)(_sample.vector_arithmetic_matrix.fn)
    records = _sample.run_model(dtype, kernel=kernel)
    assert len(records) == 64
    assert {record["length"] for record in records} == {1, 63, 64, 65, 127, 128, 129, 513}
    assert {record["alias"] for record in records} == {"separate", "lhs", "rhs", "both"}
    assert {record["operation"] for record in records} == {"add", "mul"}


@_needs_bisheng
@pytest.mark.parametrize("dtype,element", [("f16", half), ("f32", float32)])
def test_operations_compile_through_bisheng(dtype, element, tmp_path, monkeypatch):
    from asc.runtime.jit import MockTensor
    monkeypatch.setenv("PYASC_DRY_RUN", "1")
    monkeypatch.setenv("PYASC_DUMP_PATH", str(tmp_path))
    kernel = asc.jit(always_compile=True, **_OPTIONS)(_sample.vector_arithmetic_operations.fn)
    kernel[1, None](MockTensor(element), MockTensor(element), MockTensor(element), dtype)
    cpp = (tmp_path / "ascendc.cpp").read_text()
    for callee in ("PyAscTeSub", "PyAscTeDiv", "PyAscTeMax", "PyAscTeMin"):
        assert callee in cpp


@_needs_bisheng
@_needs_simulator
@pytest.mark.parametrize("dtype", ["f16", "f32"])
def test_operations_numerical_tails_and_aliases(dtype, monkeypatch):
    monkeypatch.delenv("PYASC_DRY_RUN", raising=False)
    kernel = asc.jit(always_compile=True, **_OPTIONS)(_sample.vector_arithmetic_operations.fn)
    records = _sample.run_operations_model(dtype, kernel=kernel)
    assert len(records) == _sample.ARITHMETIC_CASE_COUNT
    assert {record["operation"] for record in records} == {"sub", "div", "max", "min"}
    assert {record["alias"] for record in records} == {"separate", "both"}
    assert {record["length"] for record in records} == {65, 128}
