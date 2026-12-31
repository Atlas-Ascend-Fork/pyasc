# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""IR + AscendC + optional dav-3510 sim tests for callable Layout / TeLayout (crd2idx)."""
import inspect
import os
import subprocess
import sys
import tempfile

import asc
import pytest
from asc.language.core.dtype import half
from asc.runtime.config import KernelType
from asc.experimental.te.runtime import TeCompileOptions
from asc.experimental.te._te_trace import compile_te_module, trace_te_module
from asc.experimental.te._te_values import TeLayout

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


def _trace(fn, dtypes=(half, )):
    tr = trace_te_module(fn, list(dtypes), func_name=fn.__name__)
    try:
        return tr.finalize()
    finally:
        tr.close()


def _ascendc(fn, dtypes=(half, )):
    tr = trace_te_module(fn, list(dtypes), func_name=fn.__name__)
    try:
        tr.finalize()
        return compile_te_module(tr.module, fn.__name__, _OPTS)
    finally:
        tr.close()


def test_telayout_call_is_not_deferred():
    src = inspect.getsource(TeLayout.__call__)
    assert "Phase F+" not in src
    assert "NotImplementedError" not in src


def test_layout_call_static_inlines():

    def k(a: asc.GlobalAddress):
        layout = te.make_layout((5, 4), stride=(4, 1))
        te.printf("idx {}", layout(2, 3))
        te.printf("packed {}", layout((2, 3)))
        te.printf("coord {}", layout(te.make_coord(2, 3)))

    text = _trace(k)
    assert 'idx 11' in text
    assert 'packed 11' in text
    assert 'coord 11' in text


def test_layout_call_traceint_emits_arith():

    def k(a: asc.GlobalAddress):
        layout = te.make_layout((5, 4), stride=(4, 1))
        idx = asc.experimental.te.get_block_idx()
        te.printf("idx {}", layout(idx, 3))

    text = _trace(k)
    assert "arith.muli" in text
    assert "arith.addi" in text
    assert 'idx %d' in text
    assert 'emitasc.call_opaque "PyAscTeBlockIdx"' in text


def test_layout_call_reaches_ascendc_source():

    def k(a: asc.GlobalAddress):
        layout = te.make_layout((5, 4), stride=(4, 1))
        te.printf("idx {}", layout(2, 3))

    cpp = _ascendc(k)
    assert '"idx 11\\n"' in cpp
    assert "print(" in cpp


@pytest.mark.skipif(
    not os.environ.get("PYASC_SIM_E2E"),
    reason="end-to-end dav_3510 simulator run; set PYASC_SIM_E2E=1 with the dav_3510 sim libs + "
    "$LLVM_INSTALL_PREFIX/lib on LD_LIBRARY_PATH. A wrong-arch sim aborts the process, "
    "so this only runs on opt-in.",
)
def test_layout_call_runs_on_dav3510_simulator():
    """Static and TraceInt layout(coord) printf reach the host console on dav_3510."""
    script = r"""
import numpy as np

import asc
import asc.lib.runtime as rt
import asc.runtime.config as config
from asc.runtime.config import KernelType

te = asc.experimental.te


def kernel(a: asc.GlobalAddress):
    layout = te.make_layout((5, 4), stride=(4, 1))
    idx = asc.experimental.te.get_block_idx()
    te.printf("layout_call static {} dyn {}", layout(2, 3), layout(idx, 3))


jit_kernel = asc.jit(always_compile=True, matmul_cube_only=True, kernel_type=KernelType.AIC_ONLY,
                     auto_sync=False, npu_arch="dav-3510")(kernel)
config.set_platform(config.Backend.Model, config.Platform.Ascend910B1)
a = np.zeros((8, 8), dtype=np.float16)
jit_kernel[1, rt.current_stream()](a)
"""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(script)
        script_path = f.name
    try:
        proc = subprocess.run([sys.executable, script_path], capture_output=True, text=True, timeout=600)
    finally:
        os.unlink(script_path)
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "layout_call static 11 dyn 3" in proc.stdout
