# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Independent AIC/AIV compilation and opt-in GM-handoff numerical baseline."""
import importlib.util
import os
from pathlib import Path

import asc
import pytest
from _toolchain import native_compiler_available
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
_needs_bisheng = pytest.mark.skipif(not native_compiler_available(),
                                    reason="needs bisheng and current Tensor API headers")
_ROOT = Path(__file__).resolve().parents[4]
_PATH = _ROOT / "examples/tensor_api/26_cube_vector_gm_baseline/cube_vector_gm_baseline.py"
_spec = importlib.util.spec_from_file_location("te_cube_vector_gm_baseline_sample", _PATH)
_sample = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_sample)
_STAGES = [
    ("cube_product", [half, half, float32], config.KernelType.AIC_ONLY),
    ("vector_epilogue", [float32] * 4, config.KernelType.AIV_ONLY),
]


@pytest.mark.parametrize("name,dtypes,domain", _STAGES)
def test_gm_baseline_emits_separate_cube_and_vector_stages(name, dtypes, domain):
    fn = getattr(_sample, name).fn
    trace = trace_te_module(fn, dtypes, func_name=name)
    try:
        typed = trace.finalize()
        trace.module.operation.verify()
        cpp = compile_te_module(
            trace.module, name,
            TeCompileOptions(kernel_type=domain, auto_sync=False, matmul_cube_only=domain == config.KernelType.AIC_ONLY,
                             npu_arch="dav-3510"))
    finally:
        trace.close()
    if domain == config.KernelType.AIC_ONLY:
        assert "te.mmad" in typed and "te.add(" not in typed
        assert "PyAscTeAdd" not in cpp and "PyAscTeMul" not in cpp
        assert "mmad(" in cpp
    else:
        assert "te.add(" in typed and "te.mul(" in typed and "te.mmad" not in typed
        assert "PyAscTeAdd" in cpp and "PyAscTeMul" in cpp
        assert "dn_ext_layout_ptn" in cpp
        assert "PyAscTeEventNotify<pipe_t::PIPE_MTE2, pipe_t::PIPE_V>" in cpp
        assert "PyAscTeEventNotify<pipe_t::PIPE_V, pipe_t::PIPE_MTE3>" in cpp


@_needs_bisheng
@pytest.mark.parametrize("name,dtypes,domain", _STAGES)
def test_gm_baseline_stages_compile(name, dtypes, domain, tmp_path, monkeypatch):
    from asc.runtime.jit import MockTensor
    monkeypatch.setenv("PYASC_DRY_RUN", "1")
    monkeypatch.setenv("PYASC_DUMP_PATH", str(tmp_path))
    kernel = asc.jit(always_compile=True, kernel_type=domain, auto_sync=False,
                     matmul_cube_only=domain == config.KernelType.AIC_ONLY, npu_arch="dav-3510")(getattr(_sample,
                                                                                                         name).fn)
    kernel[1, None](*(MockTensor(dtype) for dtype in dtypes))
    assert (tmp_path / "ascendc.cpp").is_file()


@_needs_bisheng
@pytest.mark.skipif(not os.environ.get("PYASC_SIM_E2E"), reason="set PYASC_SIM_E2E=1 for dav-3510 simulation")
def test_gm_baseline_numerical_cube_then_dense_dn_vector(monkeypatch):
    monkeypatch.delenv("PYASC_DRY_RUN", raising=False)
    result = _sample.run_model()
    assert result.shape == (32, 32)
