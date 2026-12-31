# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Phase E: the full 06 / 07 / 08 / 09 / 10 / 11 / 12 / 13 / 14 matmul kernels run through the
structured ``te``-native frontend.

E-1 proved the kernels *trace* into structured ``te`` IR (``te.*`` op classes + ``scf.for`` +
``ascendc.*`` + ``arith.*``, no ``emitasc.call_opaque`` strings). E-2 carries that all the way
to AscendC and proves correctness:

* ``te.slice`` carries a first-class shape value that lowers as the third
  ``PyAscTeSlice`` operand, and forwards a dynamic ``cmatrixInit``
  (``k_iter == 0``) operand;
* the structured ``te`` ``ModuleOp`` is lowered + translated entirely in-process
  (``compile_te_module``) -- no text bridge to ``asc._C``;
* the complete 06 / 07 / 08 / 09 / 10 / 11 / 12 / 13 / 14 te-native AscendC BiSheng-compiles for
  dav-3510 (gated on bisheng);
* and runs on the dav_3510 numeric simulator matching numpy exactly (gated on PYASC_SIM_E2E).

08 adds the fused-ReLU fixpipe epilogue plus the ``data_copy_gm2l1`` / ``load_data`` /
``fixpipe`` convenience APIs and slice sugar; 09 adds the two-stage double-buffered
K-loop pipeline with the reverse-direction ``MTE1_MTE2`` buffer-recycling handshake
and multiple event ids per hard event; 10 adds the NT layout convention (B stored
``(N, K)`` row-major, GM -> L1 ``ZN <- DN_EXT`` transposing copy); 11 adds the all-f32
dtype path (f32 fractal C0 = 8); 12 adds the INT8 quantized-inference path (i8 inputs,
widening i32 accumulator, i8 fractal C0 = 32, exact integer numerics).
"""
import importlib.util
import os
import re
import shutil
from pathlib import Path

import pytest
from _toolchain import native_compiler_available

import asc
import asc.experimental.te
from asc.language.core.dtype import float32, half, int8, int32
from asc.experimental.te.runtime import TeCompileOptions
from asc.runtime.config import KernelType
from asc.experimental.te._te_trace import compile_te_module, trace_te_module

_TUT = os.fspath(Path(__file__).resolve().parents[4] / "examples" / "tensor_api")
_KERNEL_06 = os.path.join(_TUT, "06_matmul_tensor_api", "matmul_tensor_api.py")
_KERNEL_07 = os.path.join(_TUT, "07_matmul_bias_tensor_api", "matmul_bias_tensor_api.py")
_KERNEL_08 = os.path.join(_TUT, "08_matmul_relu_tensor_api", "matmul_relu_tensor_api.py")
_KERNEL_09 = os.path.join(_TUT, "09_matmul_pipeline_tensor_api", "matmul_pipeline_tensor_api.py")
_KERNEL_10 = os.path.join(_TUT, "10_matmul_nt_tensor_api", "matmul_nt_tensor_api.py")
_KERNEL_11 = os.path.join(_TUT, "11_matmul_fp32_tensor_api", "matmul_fp32_tensor_api.py")
_KERNEL_12 = os.path.join(_TUT, "12_matmul_int8_tensor_api", "matmul_int8_tensor_api.py")
_KERNEL_13 = os.path.join(_TUT, "13_dynamic_shape_tensor_api", "dynamic_shape_tensor_api.py")
_KERNEL_14 = os.path.join(_TUT, "14_constexpr_tensor_args", "constexpr_tensor_args.py")
_IMPLICIT_F16_16 = {
    "kind": "tensor",
    "dtype": half,
    "shape": (16, 16),
    "stride": (16, 1),
    "dynamic": False,
    "pattern": "ND_EXT",
    "frame_args": (16, 16),
}

_TE_OPTS = dict(matmul_cube_only=True, kernel_type=KernelType.AIC_ONLY, auto_sync=False, npu_arch="dav-3510")


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------------------
# Gates
# --------------------------------------------------------------------------------------
def _have_bisheng() -> bool:
    return shutil.which(os.environ.get("PYASC_COMPILER", "bisheng")) is not None


_SIM_ENABLED = bool(os.environ.get("PYASC_SIM_E2E"))
requires_sim = pytest.mark.skipif(
    not _SIM_ENABLED,
    reason="numeric dav_3510 simulator run; set PYASC_SIM_E2E=1 with the dav_3510 sim libs + "
    "$LLVM_INSTALL_PREFIX/lib on LD_LIBRARY_PATH before the interpreter starts "
    "(see examples/tensor_api/06_matmul_tensor_api/README.md).",
)
requires_bisheng = pytest.mark.skipif(not native_compiler_available(),
                                      reason="needs bisheng and current Tensor API headers")


# --------------------------------------------------------------------------------------
# Trace + AscendC helpers
# --------------------------------------------------------------------------------------
def _trace_06():
    mod = _load(_KERNEL_06, "_tutorial_mm06")
    return trace_te_module(mod.matmul_tensor_api_kernel.fn, [half, half, half], func_name="matmul_tensor_api_kernel")


def _trace_07():
    mod = _load(_KERNEL_07, "_tutorial_mm07")
    return trace_te_module(mod.matmul_bias_tensor_api_kernel.fn, [half, half, float32, half],
                           func_name="matmul_bias_tensor_api_kernel")


def _trace_08():
    mod = _load(_KERNEL_08, "_tutorial_mm08")
    return trace_te_module(mod.matmul_relu_tensor_api_kernel.fn, [half, half, half],
                           func_name="matmul_relu_tensor_api_kernel")


def _trace_09():
    mod = _load(_KERNEL_09, "_tutorial_mm09")
    return trace_te_module(mod.matmul_pipeline_tensor_api_kernel.fn, [half, half, half],
                           func_name="matmul_pipeline_tensor_api_kernel")


def _trace_10():
    mod = _load(_KERNEL_10, "_tutorial_mm10")
    return trace_te_module(mod.matmul_nt_tensor_api_kernel.fn, [half, half, half],
                           func_name="matmul_nt_tensor_api_kernel")


def _trace_11():
    mod = _load(_KERNEL_11, "_tutorial_mm11")
    return trace_te_module(mod.matmul_fp32_tensor_api_kernel.fn, [float32, float32, float32],
                           func_name="matmul_fp32_tensor_api_kernel")


def _trace_12():
    mod = _load(_KERNEL_12, "_tutorial_mm12")
    return trace_te_module(mod.matmul_int8_tensor_api_kernel.fn, [int8, int8, int32],
                           func_name="matmul_int8_tensor_api_kernel")


def _trace_13():
    mod = _load(_KERNEL_13, "_tutorial_mm13")
    return trace_te_module(mod.dynamic_extent_gemm.fn, [half, half, half, "i32", "i32", "i32"],
                           func_name="dynamic_extent_gemm")


def _trace_14():
    mod = _load(_KERNEL_14, "_tutorial_mm14")
    return trace_te_module(mod.constexpr_implicit_gemm.fn, [_IMPLICIT_F16_16, _IMPLICIT_F16_16, _IMPLICIT_F16_16],
                           func_name="constexpr_implicit_gemm", constexprs={"tile": 16})


def _trace_14_nested():
    mod = _load(_KERNEL_14, "_tutorial_mm14_nested")
    return trace_te_module(mod.nested_dynamic_view.fn, [half, "i32"], func_name="nested_dynamic_view")


def _trace_text(trace_fn) -> str:
    trace = trace_fn()
    try:
        text = trace.finalize()
        assert trace.module.operation.verify()
        return text
    finally:
        trace.close()


def _te_native_ascendc(trace_fn, func_name) -> str:
    trace = trace_fn()
    try:
        trace.finalize()
        return compile_te_module(trace.module, func_name, TeCompileOptions(**_TE_OPTS))
    finally:
        trace.close()


# ======================================================================================
# E-1 carry-over: the full 06 traces into structured te IR (no call_opaque)
# ======================================================================================
def test_06_structured_no_call_opaque():
    txt = _trace_text(_trace_06)
    for op in ("te.make_pointer", "te.make_frame_layout", "te.make_tensor", "te.slice", "te.make_copy", "te.copy",
               "te.make_mmad", "te.make_mmad_params", "te.with_params", "te.mmad"):
        assert op in txt, f"missing structured op {op}"
    opaque = [line for line in txt.splitlines() if "call_opaque" in line]
    assert all(
        any(name in line for name in ("init_soc_state", "PyAscTeBlockIdx", "PyAscTeEventNotify", "PyAscTeEventWait",
                                      "PyAscTeMutexLock", "PyAscTeMutexUnlock")) for line in opaque), opaque
    assert 'emitc.opaque<"auto">' not in txt
    assert "MakeFrameLayout<" not in txt


def test_06_emits_scf_for_with_induction_var():
    txt = _trace_text(_trace_06)
    assert "scf.for" in txt
    assert "arith.index_cast" in txt
    assert "te.make_mmad_params" in txt


def test_06_language_ops_are_structured():
    txt = _trace_text(_trace_06)
    assert 'emitasc.call_opaque "PyAscTeBlockIdx"' in txt
    assert "PyAscTeEventNotify" in txt
    assert "PyAscTeEventWait" in txt
    assert "arith.remsi" in txt
    assert "arith.divsi" in txt
    assert "arith.muli" in txt


def test_06_slice_carries_shape_operand():
    txt = _trace_text(_trace_06)
    assert "te.make_shape" in txt
    assert "te.slice_shape" not in txt


def test_06_value_caster_reads_type():
    from asc.language.core.ir_value import GlobalAddress
    from asc.experimental.te import layout as _layout
    from asc.experimental.te import memory as _memory
    from asc.experimental.te._te_trace import TeTrace
    from asc.experimental.te._te_values import TeTensor

    tr = TeTrace("k", [half], helpers=None, arg_names=["a"])
    try:
        (a, ) = tr.kernel_args()
        ptr = tr.te_make_pointer(GlobalAddress(handle=a, dtype=half), _memory.AddressSpace.gm, half)
        host_layout = _layout.make_nd_ext_layout(128, 64)
        tensor = tr.te_make_tensor(ptr, host_layout)
        assert isinstance(tensor, TeTensor)
        assert tensor.engine_name == "GM"
        assert tensor.layout.shape == host_layout.shape
        assert not hasattr(tensor, "slice_shape")
    finally:
        tr.close()


# ======================================================================================
# E-2: te-native AscendC structure (in-process lowering + translation, no text bridge)
# ======================================================================================
def test_06_te_native_ascendc_complete():
    cpp = _te_native_ascendc(_trace_06, "matmul_tensor_api_kernel")
    assert 'extern "C"' in cpp and "__aicore__ void matmul_tensor_api_kernel(__gm__ half*" in cpp
    assert all(token in cpp for token in ("copy_gm_to_l1", "mmad_operation", "block_idx"))
    # block-idx tiling is a real C API block_idx (multi-core ready), not a constant.
    assert "block_idx" in cpp  # the te.slice 2-vs-3 reconcile: PyAscTeSlice now takes the (third) shape operand.
    assert re.search(r"PyAscTeSlice\([^;]*,[^;]*,[^;]*\)", cpp)
    # structured frame layouts with pattern + LayoutTrait template args (no opaque, no !te.*).
    assert "make_frame_layout<nz_layout_ptn, layout_trait<half, Std::Int<16>>>" in cpp
    assert "make_frame_layout<zn_layout_ptn, layout_trait<half, Std::Int<16>>>" in cpp
    assert "make_frame_layout<nz_layout_ptn, layout_trait<float, Std::Int<16>>>" in cpp
    assert "PyAscTeMakeCopyGM2L1" in cpp and "PyAscTeMakeCopyL0C2GM" in cpp
    assert "PyAscTeMmadParams(" in cpp and "mmad(" in cpp
    assert "PyAscTeEventNotify<pipe_t::PIPE_MTE2, pipe_t::PIPE_MTE1>" in cpp
    assert "opaque" not in cpp and "!te." not in cpp


def test_07_te_native_ascendc_complete():
    cpp = _te_native_ascendc(_trace_07, "matmul_bias_tensor_api_kernel")
    assert 'extern "C"' in cpp and "__aicore__ void matmul_bias_tensor_api_kernel(__gm__ half*" in cpp
    # bias vector staged GM -> L1 -> BiasTable, then the bias Mmad overload (5 operands).
    assert "PyAscTeMakeCopyL12BT" in cpp
    assert re.search(r"mmad\([^;]*,[^;]*,[^;]*,[^;]*,[^;]*\)", cpp), "expected the 5-operand bias mmad"
    # set_l2_cache_hint method on the GM output.
    assert "set_l2_cache_hint" in cpp and "cache_mode::persistent" in cpp
    assert "opaque" not in cpp and "!te." not in cpp


# ======================================================================================
# E-1/E-2 carry-over: the 08 (ReLU epilogue) / 09 (two-stage pipeline) tutorials
# ======================================================================================
def test_08_structured_no_call_opaque():
    txt = _trace_text(_trace_08)
    for op in ("te.make_pointer", "te.make_frame_layout", "te.make_tensor", "te.slice", "te.make_copy", "te.copy",
               "te.make_mmad", "te.make_mmad_params", "te.with_params", "te.mmad"):
        assert op in txt, f"missing structured op {op}"
    opaque = [line for line in txt.splitlines() if "call_opaque" in line]
    assert all(
        any(name in line for name in ("init_soc_state", "PyAscTeBlockIdx", "PyAscTeEventNotify", "PyAscTeEventWait",
                                      "PyAscTeMutexLock", "PyAscTeMutexUnlock")) for line in opaque), opaque
    assert 'emitc.opaque<"auto">' not in txt
    assert "MakeFrameLayout<" not in txt


def test_08_te_native_ascendc_complete():
    cpp = _te_native_ascendc(_trace_08, "matmul_relu_tensor_api_kernel")
    assert 'extern "C"' in cpp and "__aicore__ void matmul_relu_tensor_api_kernel(__gm__ half*" in cpp
    assert "block_idx" in cpp  # the fused ReLU epilogue: Fixpipe trait with enableRelu = true.
    assert "PyAscTeFixpipeTraitL0C2GM<round_mode::default_round, true, false>" in cpp
    # the convenience APIs lower to the same atoms as the explicit forms.
    assert "PyAscTeDataCopyTraitGM2L1" in cpp
    assert "PyAscTeLoadDataTraitL12L0A<false>" in cpp
    assert "PyAscTeLoadDataTraitL12L0B<false>" in cpp
    assert "PyAscTeMmadParams(" in cpp and "mmad(" in cpp
    assert "opaque" not in cpp and "!te." not in cpp


def test_09_structured_no_call_opaque():
    txt = _trace_text(_trace_09)
    for op in ("te.make_pointer", "te.make_frame_layout", "te.make_tensor", "te.slice", "te.make_copy", "te.copy",
               "te.make_mmad", "te.make_mmad_params", "te.with_params", "te.mmad"):
        assert op in txt, f"missing structured op {op}"
    assert "scf.for" in txt
    opaque = [line for line in txt.splitlines() if "call_opaque" in line]
    assert all(
        any(name in line for name in ("init_soc_state", "PyAscTeBlockIdx", "PyAscTeEventNotify", "PyAscTeEventWait",
                                      "PyAscTeMutexLock", "PyAscTeMutexUnlock")) for line in opaque), opaque
    assert 'emitc.opaque<"auto">' not in txt
    assert "MakeFrameLayout<" not in txt


def test_09_te_native_ascendc_complete():
    cpp = _te_native_ascendc(_trace_09, "matmul_pipeline_tensor_api_kernel")
    assert 'extern "C"' in cpp and "__aicore__ void matmul_pipeline_tensor_api_kernel(__gm__ half*" in cpp
    assert "block_idx" in cpp  # the pipeline choreography: forward MTE2->MTE1 stage tracking plus the
    # reverse MTE1->MTE2 buffer-recycling handshake, all emitted as C API sync.
    # Pipeline resources are paired through native pipeline mutexes.
    for pipe in ("PIPE_MTE2", "PIPE_MTE1", "PIPE_M", "PIPE_FIX"):
        assert f"PyAscTeMutexLock<pipe_t::{pipe}>" in cpp
        assert f"PyAscTeMutexUnlock<pipe_t::{pipe}>" in cpp
    assert "PyAscTeMmadParams(" in cpp and "mmad(" in cpp
    assert "opaque" not in cpp and "!te." not in cpp


# ======================================================================================
# E-1/E-2 carry-over: the 10 (NT layout) / 11 (FP32) / 12 (INT8) dtype & layout variants
# ======================================================================================
def test_10_structured_no_call_opaque():
    txt = _trace_text(_trace_10)
    for op in ("te.make_pointer", "te.make_frame_layout", "te.make_tensor", "te.slice", "te.make_copy", "te.copy",
               "te.make_mmad", "te.make_mmad_params", "te.with_params", "te.mmad"):
        assert op in txt, f"missing structured op {op}"
    assert "scf.for" in txt
    opaque = [line for line in txt.splitlines() if "call_opaque" in line]
    assert all(
        any(name in line for name in ("init_soc_state", "PyAscTeBlockIdx", "PyAscTeEventNotify", "PyAscTeEventWait",
                                      "PyAscTeMutexLock", "PyAscTeMutexUnlock")) for line in opaque), opaque
    assert 'emitc.opaque<"auto">' not in txt
    assert "MakeFrameLayout<" not in txt


def test_10_te_native_ascendc_complete():
    cpp = _te_native_ascendc(_trace_10, "matmul_nt_tensor_api_kernel")
    assert 'extern "C"' in cpp and "__aicore__ void matmul_nt_tensor_api_kernel(__gm__ half*" in cpp
    assert "block_idx" in cpp  # the transposed-B operand: a DN_EXT view over the (N, K) row-major storage, while
    # the L1/L0B side stays ZN fractal (the GM -> L1 copy absorbs the transpose).
    assert "dn_ext_layout_ptn" in cpp
    assert "make_frame_layout<zn_layout_ptn, layout_trait<half, Std::Int<16>>>" in cpp
    assert "PyAscTeMmadParams(" in cpp and "mmad(" in cpp
    assert "opaque" not in cpp and "!te." not in cpp


def test_11_te_native_ascendc_complete():
    cpp = _te_native_ascendc(_trace_11, "matmul_fp32_tensor_api_kernel")
    assert 'extern "C"' in cpp and "__aicore__ void matmul_fp32_tensor_api_kernel(__gm__ float*" in cpp
    assert "block_idx" in cpp  # the f32 fractal atom carries C0 = 8 (vs f16's 16); the L0C accumulator keeps 16.
    assert "make_frame_layout<nz_layout_ptn, layout_trait<float, Std::Int<8>>>" in cpp
    assert "make_frame_layout<zn_layout_ptn, layout_trait<float, Std::Int<8>>>" in cpp
    assert "make_frame_layout<nz_layout_ptn, layout_trait<float, Std::Int<16>>>" in cpp
    assert "PyAscTeMmadParams(" in cpp and "mmad(" in cpp
    assert "opaque" not in cpp and "!te." not in cpp


def test_12_te_native_ascendc_complete():
    cpp = _te_native_ascendc(_trace_12, "matmul_int8_tensor_api_kernel")
    assert 'extern "C"' in cpp and "__aicore__ void matmul_int8_tensor_api_kernel(__gm__ int8_t*" in cpp
    assert "__gm__ int32_t*" in cpp
    assert "block_idx" in cpp  # the i8 fractal atom carries C0 = 32; the widening accumulator is i32 with C0 = 16.
    assert "make_frame_layout<nz_layout_ptn, layout_trait<int8_t, Std::Int<32>>>" in cpp
    assert "make_frame_layout<zn_layout_ptn, layout_trait<int8_t, Std::Int<32>>>" in cpp
    assert "make_frame_layout<nz_layout_ptn, layout_trait<int32_t, Std::Int<16>>>" in cpp
    assert "PyAscTeMmadParams(" in cpp and "mmad(" in cpp
    assert "opaque" not in cpp and "!te." not in cpp


def test_13_te_native_ascendc_complete():
    cpp = _te_native_ascendc(_trace_13, "dynamic_extent_gemm")
    assert 'extern "C"' in cpp and "__aicore__ void dynamic_extent_gemm(__gm__ half*" in cpp
    assert "make_frame_layout" in cpp
    assert "PyAscTeMmadParams(" in cpp and "mmad(" in cpp
    assert "opaque" not in cpp and "!te." not in cpp


def test_14_te_native_ascendc_complete():
    cpp = _te_native_ascendc(_trace_14, "constexpr_implicit_gemm")
    assert 'extern "C"' in cpp and "__aicore__ void constexpr_implicit_gemm(__gm__ half*" in cpp
    assert "make_frame_layout" in cpp
    assert "PyAscTeMmadParams(" in cpp and "mmad(" in cpp
    assert "opaque" not in cpp and "!te." not in cpp
    # tile=16 is folded; the func has three GM tensors and no runtime i32 tile.
    signature = cpp.split('extern "C"', 1)[1].split("{", 1)[0]
    assert "int32_t" not in signature


def test_14_nested_dynamic_ascendc_complete():
    cpp = _te_native_ascendc(_trace_14_nested, "nested_dynamic_view")
    assert 'extern "C"' in cpp and "__aicore__ void nested_dynamic_view(__gm__ half*" in cpp
    assert "make_shape" in cpp and "make_layout" in cpp
    assert "opaque" not in cpp and "!te." not in cpp


# ======================================================================================
# E-2: BiSheng compile of the complete 06 / 07 te-native kernels for dav-3510
# ======================================================================================
def _bisheng_compile(trace_fn, func_name) -> int:

    cpp = _te_native_ascendc(trace_fn, func_name)
    from asc.experimental.te.runtime import TeCompiler
    opts = TeCompileOptions(bisheng_options=("-mllvm", "-disable-machine-licm"), **_TE_OPTS)
    try:
        compiler = TeCompiler(opts)
    except RuntimeError as e:  # soc / linker not available in this environment
        pytest.skip(f"pyasc Compiler unavailable: {e}")
    compiled = compiler.run_compilation(cpp)
    assert compiled.binary and len(compiled.binary) > 0
    return len(compiled.binary)


@requires_bisheng
def test_06_te_native_compiles_through_bisheng():
    assert _bisheng_compile(_trace_06, "matmul_tensor_api_kernel") > 0


@requires_bisheng
def test_07_te_native_compiles_through_bisheng():
    assert _bisheng_compile(_trace_07, "matmul_bias_tensor_api_kernel") > 0


@requires_bisheng
def test_08_te_native_compiles_through_bisheng():
    assert _bisheng_compile(_trace_08, "matmul_relu_tensor_api_kernel") > 0


@requires_bisheng
def test_09_te_native_compiles_through_bisheng():
    assert _bisheng_compile(_trace_09, "matmul_pipeline_tensor_api_kernel") > 0


@requires_bisheng
def test_10_te_native_compiles_through_bisheng():
    assert _bisheng_compile(_trace_10, "matmul_nt_tensor_api_kernel") > 0


@requires_bisheng
def test_11_te_native_compiles_through_bisheng():
    assert _bisheng_compile(_trace_11, "matmul_fp32_tensor_api_kernel") > 0


@requires_bisheng
def test_12_te_native_compiles_through_bisheng():
    assert _bisheng_compile(_trace_12, "matmul_int8_tensor_api_kernel") > 0


@requires_bisheng
def test_13_te_native_compiles_through_bisheng():
    assert _bisheng_compile(_trace_13, "dynamic_extent_gemm") > 0


@requires_bisheng
def test_14_te_native_compiles_through_bisheng():
    assert _bisheng_compile(_trace_14, "constexpr_implicit_gemm") > 0


@requires_bisheng
def test_14_nested_dynamic_compiles_through_bisheng():
    assert _bisheng_compile(_trace_14_nested, "nested_dynamic_view") > 0


# ======================================================================================
# E-2: numpy==0 on the dav_3510 numeric simulator (opt-in PYASC_SIM_E2E)
# ======================================================================================
@requires_sim
def test_06_e2e_numpy_zero(tmp_path):
    import numpy as np

    import asc.runtime.config as config

    mod = _load(_KERNEL_06, "_tutorial_mm06_sim")
    config.set_platform(config.Backend.Model, None)
    M, K, N = mod.M, mod.K, mod.N
    rng = np.random.default_rng(0)
    a = rng.integers(-10, 10, size=(M, K)).astype(np.float16)
    b = rng.integers(-10, 10, size=(K, N)).astype(np.float16)
    c = np.zeros((M, N), dtype=np.float16)
    golden = np.matmul(a.astype(np.float32), b.astype(np.float32)).astype(np.float16)
    os.environ["PYASC_DUMP_PATH"] = str(tmp_path)
    try:
        mod.matmul_tensor_api_launch(a, b, c)
    finally:
        os.environ.pop("PYASC_DUMP_PATH", None)
    cpp = (tmp_path / "ascendc.cpp").read_text()
    assert all(token in cpp for token in ("copy_gm_to_l1", "mmad_operation", "block_idx"))
    np.testing.assert_allclose(c, golden, atol=0, rtol=0)


@requires_sim
def test_07_e2e_numpy_zero():
    import numpy as np

    import asc.runtime.config as config
    mod = _load(_KERNEL_07, "_tutorial_mm07_sim")
    config.set_platform(config.Backend.Model, None)
    M, K, N = mod.M, mod.K, mod.N
    rng = np.random.default_rng(0)
    a = rng.integers(-10, 10, size=(M, K)).astype(np.float16)
    b = rng.integers(-10, 10, size=(K, N)).astype(np.float16)
    bias = rng.integers(-10, 10, size=(N, )).astype(np.float32)
    c = np.zeros((M, N), dtype=np.float16)
    golden = mod._golden(a, b, bias)
    mod.matmul_bias_tensor_api_launch(a, b, bias, c)
    np.testing.assert_allclose(c, golden, atol=0, rtol=0)


@requires_sim
def test_08_e2e_numpy_zero():
    import numpy as np

    import asc.runtime.config as config
    mod = _load(_KERNEL_08, "_tutorial_mm08_sim")
    config.set_platform(config.Backend.Model, None)
    M, K, N = mod.M, mod.K, mod.N
    rng = np.random.default_rng(0)
    a = rng.integers(-10, 10, size=(M, K)).astype(np.float16)
    b = rng.integers(-10, 10, size=(K, N)).astype(np.float16)
    c = np.zeros((M, N), dtype=np.float16)
    golden = mod._golden(a, b)
    mod.matmul_relu_tensor_api_launch(a, b, c)
    np.testing.assert_allclose(c, golden, atol=0, rtol=0)


@requires_sim
def test_09_e2e_numpy_zero():
    import numpy as np

    import asc.runtime.config as config
    mod = _load(_KERNEL_09, "_tutorial_mm09_sim")
    config.set_platform(config.Backend.Model, None)
    M, K, N = mod.M, mod.K, mod.N
    rng = np.random.default_rng(0)
    a = rng.integers(-10, 10, size=(M, K)).astype(np.float16)
    b = rng.integers(-10, 10, size=(K, N)).astype(np.float16)
    c = np.zeros((M, N), dtype=np.float16)
    golden = np.matmul(a.astype(np.float32), b.astype(np.float32)).astype(np.float16)
    mod.matmul_pipeline_tensor_api_launch(a, b, c)
    np.testing.assert_allclose(c, golden, atol=0, rtol=0)


@requires_sim
def test_10_e2e_numpy_zero():
    import numpy as np

    import asc.runtime.config as config
    mod = _load(_KERNEL_10, "_tutorial_mm10_sim")
    config.set_platform(config.Backend.Model, None)
    M, K, N = mod.M, mod.K, mod.N
    rng = np.random.default_rng(0)
    a = rng.integers(-10, 10, size=(M, K)).astype(np.float16)
    b = rng.integers(-10, 10, size=(N, K)).astype(np.float16)  # (N, K) row-major storage
    c = np.zeros((M, N), dtype=np.float16)
    golden = mod._golden(a, b)
    mod.matmul_nt_tensor_api_launch(a, b, c)
    np.testing.assert_allclose(c, golden, atol=0, rtol=0)


@requires_sim
def test_11_e2e_numpy_zero():
    import numpy as np

    import asc.runtime.config as config
    mod = _load(_KERNEL_11, "_tutorial_mm11_sim")
    config.set_platform(config.Backend.Model, None)
    M, K, N = mod.M, mod.K, mod.N
    rng = np.random.default_rng(0)
    a = rng.integers(-5, 5, size=(M, K)).astype(np.float32)
    b = rng.integers(-5, 5, size=(K, N)).astype(np.float32)
    c = np.zeros((M, N), dtype=np.float32)
    golden = np.matmul(a, b)
    mod.matmul_fp32_tensor_api_launch(a, b, c)
    np.testing.assert_allclose(c, golden, atol=0, rtol=0)


@requires_sim
def test_12_e2e_numpy_zero():
    import numpy as np

    import asc.runtime.config as config
    mod = _load(_KERNEL_12, "_tutorial_mm12_sim")
    config.set_platform(config.Backend.Model, None)
    M, K, N = mod.M, mod.K, mod.N
    rng = np.random.default_rng(0)
    a = rng.integers(-10, 10, size=(M, K)).astype(np.int8)
    b = rng.integers(-10, 10, size=(K, N)).astype(np.int8)
    c = np.zeros((M, N), dtype=np.int32)
    golden = mod._golden(a, b)
    mod.matmul_int8_tensor_api_launch(a, b, c)
    np.testing.assert_array_equal(c, golden)


@requires_sim
def test_13_e2e_numpy_zero():
    import numpy as np

    import asc.runtime.config as config
    mod = _load(_KERNEL_13, "_tutorial_mm13_sim")
    config.set_platform(config.Backend.Model, None)
    m = n = k = mod.TILE
    rng = np.random.default_rng(0)
    a = rng.integers(-10, 10, size=(m, k)).astype(np.float16)
    b = rng.integers(-10, 10, size=(k, n)).astype(np.float16)
    c = np.zeros((m, n), dtype=np.float16)
    golden = np.matmul(a.astype(np.float32), b.astype(np.float32)).astype(np.float16)
    mod.dynamic_extent_gemm_launch(a, b, c, m, n, k)
    np.testing.assert_allclose(c, golden, atol=0, rtol=0)


@requires_sim
def test_14_e2e_numpy_zero():
    import numpy as np

    import asc.runtime.config as config
    mod = _load(_KERNEL_14, "_tutorial_mm14_sim")
    config.set_platform(config.Backend.Model, None)
    m = n = k = mod.TILE
    rng = np.random.default_rng(0)
    a = rng.integers(-10, 10, size=(m, k)).astype(np.float16)
    b = rng.integers(-10, 10, size=(k, n)).astype(np.float16)
    c = np.zeros((m, n), dtype=np.float16)
    golden = np.matmul(a.astype(np.float32), b.astype(np.float32)).astype(np.float16)
    mod.constexpr_implicit_gemm_launch(a, b, c, m)
    np.testing.assert_allclose(c, golden, atol=0, rtol=0)


# ======================================================================================
# Task 11: multi-core block_idx tiling (M=256 -> NUM_BLOCKS=2)
# ======================================================================================
_MC_M, _MC_K, _MC_N = 256, 64, 256
_MC_SCM, _MC_BN, _MC_BK = 128, 256, 64
_MC_BLOCKS = (_MC_M // _MC_SCM) * (_MC_N // _MC_BN)  # 2


@asc.jit(always_compile=True, matmul_cube_only=True, kernel_type=KernelType.AIC_ONLY, auto_sync=False,
         npu_arch="dav-3510")
def _multicore_matmul_kernel(a: asc.GlobalAddress, b: asc.GlobalAddress, c: asc.GlobalAddress):
    block_idx = asc.experimental.te.get_block_idx()
    m_iter_idx = block_idx % (_MC_M // _MC_SCM)
    n_iter_idx = block_idx // (_MC_M // _MC_SCM)
    runtime_m = _MC_SCM + block_idx * 0
    gm_a = asc.experimental.te.make_tensor(asc.experimental.te.make_mem_ptr(a),
                                           asc.experimental.te.make_nd_ext_layout(_MC_M, _MC_K))
    gm_b = asc.experimental.te.make_tensor(asc.experimental.te.make_mem_ptr(b),
                                           asc.experimental.te.make_nd_ext_layout(_MC_K, _MC_N))
    gm_c = asc.experimental.te.make_tensor(asc.experimental.te.make_mem_ptr(c),
                                           asc.experimental.te.make_nd_ext_layout(_MC_M, _MC_N))
    global_a = asc.experimental.te.slice_(gm_a, asc.experimental.te.make_coord(m_iter_idx * _MC_SCM, 0),
                                          asc.experimental.te.make_shape(runtime_m, _MC_K))
    global_b = asc.experimental.te.slice_(gm_b, asc.experimental.te.make_coord(0, n_iter_idx * _MC_BN),
                                          asc.experimental.te.make_shape(_MC_K, _MC_BN))
    global_c = asc.experimental.te.slice_(gm_c, asc.experimental.te.make_coord(m_iter_idx * _MC_SCM,
                                                                               n_iter_idx * _MC_BN),
                                          asc.experimental.te.make_shape(runtime_m, _MC_BN))
    a_elements = asc.experimental.te.size(global_a)
    runtime_padding = asc.experimental.te.size((block_idx + 1, 32))
    l1_a = asc.experimental.te.make_tensor(
        asc.experimental.te.make_local_mem_ptr(asc.experimental.te.AddressSpace.l1, dtype="half", offset=0),
        asc.experimental.te.make_nz_layout(_MC_SCM, _MC_K, dtype="half"))
    l1_b = asc.experimental.te.make_tensor(
        asc.experimental.te.make_local_mem_ptr(asc.experimental.te.AddressSpace.l1, dtype="half",
                                               offset=a_elements * 2 + runtime_padding),
        asc.experimental.te.make_nz_layout(_MC_K, _MC_BN, dtype="half"))
    l0_a = asc.experimental.te.make_tensor(
        asc.experimental.te.make_local_mem_ptr(asc.experimental.te.AddressSpace.l0a, dtype="half", offset=0),
        asc.experimental.te.make_nz_layout(_MC_SCM, _MC_BK, dtype="half"))
    l0_b = asc.experimental.te.make_tensor(
        asc.experimental.te.make_local_mem_ptr(asc.experimental.te.AddressSpace.l0b, dtype="half", offset=0),
        asc.experimental.te.make_zn_layout(_MC_BK, _MC_BN, dtype="half"))
    l0_c = asc.experimental.te.make_tensor(
        asc.experimental.te.make_local_mem_ptr(asc.experimental.te.AddressSpace.l0c, dtype="float", offset=0),
        asc.experimental.te.make_l0c_layout(_MC_SCM, _MC_BN, dtype="f32"))
    copy_gm2l1 = asc.experimental.te.make_copy(asc.experimental.te.CopyGM2L1())
    copy_l12l0a = asc.experimental.te.make_copy(asc.experimental.te.CopyL12L0A())
    copy_l12l0b = asc.experimental.te.make_copy(asc.experimental.te.CopyL12L0B())
    copy_l0c2gm = asc.experimental.te.make_copy(asc.experimental.te.CopyL0C2GM())
    mma = asc.experimental.te.make_mmad(asc.experimental.te.MmadOperation())
    asc.experimental.te.copy(copy_gm2l1, l1_a, global_a)
    asc.experimental.te.copy(copy_gm2l1, l1_b, global_b)
    asc.experimental.te.set_flag(asc.HardEvent.MTE2_MTE1, 0)
    asc.experimental.te.wait_flag(asc.HardEvent.MTE2_MTE1, 0)
    asc.experimental.te.set_flag(asc.HardEvent.M_MTE1, 0)
    for k_iter in range(_MC_K // _MC_BK):
        asc.experimental.te.wait_flag(asc.HardEvent.M_MTE1, 0)
        l1_a_tile = asc.experimental.te.slice_(l1_a, asc.experimental.te.make_coord(0, k_iter * _MC_BK),
                                               asc.experimental.te.make_shape(_MC_SCM, _MC_BK))
        l1_b_tile = asc.experimental.te.slice_(l1_b, asc.experimental.te.make_coord(k_iter * _MC_BK, 0),
                                               asc.experimental.te.make_shape(_MC_BK, _MC_BN))
        asc.experimental.te.copy(copy_l12l0a, l0_a, l1_a_tile)
        asc.experimental.te.copy(copy_l12l0b, l0_b, l1_b_tile)
        asc.experimental.te.set_flag(asc.HardEvent.MTE1_M, 0)
        asc.experimental.te.wait_flag(asc.HardEvent.MTE1_M, 0)
        asc.experimental.te.mmad(mma, l0_c, l0_a, l0_b,
                                 params=asc.experimental.te.MmadParams(_MC_SCM, _MC_BN, _MC_BK, 0, k_iter == 0))
        asc.experimental.te.set_flag(asc.HardEvent.M_MTE1, 0)
    asc.experimental.te.set_flag(asc.HardEvent.M_FIX, 0)
    asc.experimental.te.wait_flag(asc.HardEvent.M_FIX, 0)
    asc.experimental.te.copy(copy_l0c2gm, global_c, l0_c)
    asc.experimental.te.wait_flag(asc.HardEvent.M_MTE1, 0)


def test_multicore_block_idx_tiling_structured():
    """Both cores derive their tile coordinate from the dynamic block index: the te trace
    routes ``block_idx % / //`` through ``arith.remsi`` / ``arith.divsi`` and feeds the
    products as dynamic slice coordinates and carries a runtime-equivalent tile
    extent through ``te.make_shape`` / ``te.size``."""
    tr = trace_te_module(_multicore_matmul_kernel.fn, [half, half, half], func_name="_multicore_matmul_kernel")
    try:
        txt = tr.finalize()
        assert tr.module.operation.verify()
    finally:
        tr.close()
    assert 'emitasc.call_opaque "PyAscTeBlockIdx"' in txt
    assert "arith.remsi" in txt and "arith.divsi" in txt and "arith.muli" in txt
    # the dynamic tile coord feeds te.slice as runtime i32 operands (no static_coord attr there).
    assert re.search(r"te\.slice\(%\w+, %\w+", txt), "expected te.slice with dynamic coord operands"
    assert "te.make_shape" in txt and "te.size" in txt


@requires_sim
def test_multicore_e2e_numpy_zero():
    import numpy as np

    import asc.lib.runtime as rt
    import asc.runtime.config as config
    config.set_platform(config.Backend.Model, None)
    rng = np.random.default_rng(0)
    a = rng.integers(-10, 10, size=(_MC_M, _MC_K)).astype(np.float16)
    b = rng.integers(-10, 10, size=(_MC_K, _MC_N)).astype(np.float16)
    c = np.zeros((_MC_M, _MC_N), dtype=np.float16)
    golden = np.matmul(a.astype(np.float32), b.astype(np.float32)).astype(np.float16)
    _multicore_matmul_kernel[_MC_BLOCKS, rt.current_stream()](a, b, c)
    np.testing.assert_allclose(c, golden, atol=0, rtol=0)
