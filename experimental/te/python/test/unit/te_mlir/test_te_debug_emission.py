# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""IR-level + AscendC-text tests for the te debugging helpers ``pretty_str`` / ``printf`` / ``print_tensor``.

``pretty_str`` on traced values reads metadata back from the ``te`` types (a plain
host string, no op). ``printf`` lowers to native ``asc::te::print`` with dynamic
scalars as integer operands. ``print_tensor`` reaches ``asc::te::print_tensor``.
Companion: te/test_debug_tools.py (host side).
"""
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


# ----------------------------------------------------------------------------------
# pretty_str on traced values: static metadata read back from the te types
# ----------------------------------------------------------------------------------
def test_pretty_str_traced_tensor_reads_type_metadata():

    def k(a: asc.GlobalAddress):
        t = te.make_tensor(te.make_mem_ptr(a), te.make_nd_ext_layout(128, 64))
        te.printf("t={}", t)

    text = _trace(k)
    # The tensor layout is fully static, so the whole message is inlined into the
    # format string and no operand is needed.
    assert 't=GM tensor<half> ((1,128),(1,64)):((0,64),(0,1))' in text
    assert 'emitasc.call_opaque "print"' in text


def test_pretty_str_traced_layout_and_pointer():

    def k(a: asc.GlobalAddress):
        layout = te.make_nz_layout(128, 64, dtype="f16")
        ptr = te.make_mem_ptr(a)
        te.printf("L={} P={}", layout, ptr)

    text = _trace(k)
    assert "L=((16,8),(16,4)):((16,256),(1,2048))" in text
    assert "P=ptr<GM, half>" in text


def test_pretty_str_dynamic_leaf_is_marked():

    def k(a: asc.GlobalAddress):
        idx = asc.experimental.te.get_block_idx()
        shape = te.make_shape(128, idx)
        te.printf("shape={}", shape)

    text = _trace(k)
    # The dynamic leaf renders as "?" in the pretty string; the traced value itself
    # is not a printf operand here (pretty_str is a trace-time string).
    assert 'shape=(128,?)' in text


# ----------------------------------------------------------------------------------
# printf: dynamic scalars become %d operands of ascendc.printf
# ----------------------------------------------------------------------------------
def test_printf_dynamic_scalar_emits_operand():

    def k(a: asc.GlobalAddress):
        idx = asc.experimental.te.get_block_idx()
        te.printf("block {}", idx)

    text = _trace(k)
    assert 'block %d' in text
    assert 'emitasc.call_opaque "print"' in text
    assert 'emitasc.call_opaque "PyAscTeBlockIdx"' in text


def test_printf_c_style_and_multiple_operands():

    def k(a: asc.GlobalAddress):
        idx = asc.experimental.te.get_block_idx()
        te.printf("tile %d of %d", idx, 8)

    text = _trace(k)
    # The static second argument inlines; only the traced block index is an operand.
    assert 'tile %d of 8' in text


def test_printf_direct_mode_with_label():

    def k(a: asc.GlobalAddress):
        idx = asc.experimental.te.get_block_idx()
        te.printf("checkpoint", idx)

    text = _trace(k)
    assert 'checkpoint %d' in text


def test_printf_bool_widened_to_i32():

    def k(a: asc.GlobalAddress):
        idx = asc.experimental.te.get_block_idx()
        te.printf("small {}", idx < 4)

    text = _trace(k)
    # i1 has no CANN printf conversion; the operand is zero-extended to i32.
    assert "arith.extui" in text
    assert 'small %d' in text


def test_printf_float_conversion_rejected_for_traced_scalar():

    def k(a: asc.GlobalAddress):
        idx = asc.experimental.te.get_block_idx()
        te.printf("x=%f", idx)

    with pytest.raises(TypeError, match="integer"):
        _trace(k)


def test_printf_static_only_needs_no_operand():

    def k(a: asc.GlobalAddress):
        te.printf("start n=%d", 8)

    text = _trace(k)
    assert 'start n=8' in text


# ----------------------------------------------------------------------------------
# End-to-end lowering: ascendc.printf reaches the generated AscendC source
# ----------------------------------------------------------------------------------
def test_print_tensor_emits_ascendc_dump_tensor():

    def k(a: asc.GlobalAddress):
        t = te.make_tensor(te.make_mem_ptr(a), te.make_nd_ext_layout(8, 8))
        te.print_tensor(t)

    text = _trace(k)
    assert 'emitasc.call_opaque "print_tensor"' in text
    assert "te.make_tensor" in text
    assert "arith.constant true" in text
    assert 'emitc.include "tensor_api/utils/print.h"' in text


def test_print_tensor_dumps_ub_tile():

    def k(a: asc.GlobalAddress):
        gm = te.make_tensor(te.make_mem_ptr(a), te.make_nd_ext_layout(8, 8))
        ub = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.ub, dtype=te.f16, offset=0),
                            te.make_nd_ext_layout(8, 8))
        te.copy(te.CopyGM2UB(), ub, gm)
        te.print_tensor(ub, desc=7, dump_size=16)

    text = _trace(k)
    assert 'emitasc.call_opaque "print_tensor"' in text
    assert "te.make_tensor" in text


def test_print_tensor_rejects_language_dump_on_te_tensor():

    def k(a: asc.GlobalAddress):
        t = te.make_tensor(te.make_mem_ptr(a), te.make_nd_ext_layout(8, 8))
        asc.dump_tensor(t, 0, 8)

    with pytest.raises(NotImplementedError, match="Tensor API"):
        _trace(k)


def test_tpipe_rejects_construction_on_the_te_stack():
    # TPipe is not @require_jit, so it used to fail with an AttributeError on
    # None ('NoneType' object has no attribute 'create_asc_PipeOp') instead of
    # naming the mixed stack.
    def k(a: asc.GlobalAddress):
        t = te.make_tensor(te.make_mem_ptr(a), te.make_nd_ext_layout(8, 8))
        asc.TPipe()
        te.copy(te.CopyGM2UB(), t, t)

    with pytest.raises(NotImplementedError, match="TPipe"):
        _trace(k)


def test_print_tensor_rejects_non_tensor_inside_jit():

    def k(a: asc.GlobalAddress):
        te.print_tensor(te.make_nd_ext_layout(8, 8))

    with pytest.raises(TypeError, match="te tensor"):
        _trace(k)


def test_print_tensor_supports_l0a_engine():

    def k(a: asc.GlobalAddress):
        t = te.make_tensor(
            te.make_local_mem_ptr(te.AddressSpace.l0a, dtype=te.f16, offset=0),
            te.make_nz_layout(16, 16, dtype=te.f16),
        )
        te.print_tensor(t)

    text = _trace(k)
    assert 'emitasc.call_opaque "print_tensor"' in text


def test_print_layout_renders_the_table_on_the_host(capsys):
    te.print_layout(te.make_nd_layout(2, 3, dtype="f16"))
    assert capsys.readouterr().out == "0 1 2\n3 4 5\n"
    # DN is column-major, so the same shape walks down the columns.
    te.print_layout(te.make_dn_layout(2, 3, dtype="f16"))
    assert capsys.readouterr().out == "0 2 4\n1 3 5\n"


def test_print_layout_rejects_a_non_rank_two_layout():
    with pytest.raises(ValueError, match="rank-2"):
        te.print_layout(te.make_layout((2, 3, 4)))


def test_print_layout_rejects_a_non_layout():
    with pytest.raises(TypeError, match="te layout"):
        te.print_layout("not a layout")


def test_print_layout_reaches_ascendc_source():

    def k(a: asc.GlobalAddress):
        t = te.make_tensor(te.make_mem_ptr(a), te.make_nd_ext_layout(8, 8))
        te.print_layout(te.make_nd_layout(3, 4, dtype=te.f16))
        te.print_tensor(t, desc=1, dump_size=8)

    cpp = _ascendc(k)
    assert "PyAscTePrintLayout(" in cpp
    # asc::te::print_layout is declared in utils/print.h, which
    # tensor_api/tensor.h does not pull in.
    assert '#include "tensor_api/utils/print.h"' in cpp
    # It must follow tensor.h: both participate in the internal-header
    # save/restore, and including print.h first leaves that state unbalanced.
    assert cpp.index('#include "tensor_api/tensor.h"') < cpp.index('#include "tensor_api/utils/print.h"')


def test_a_kernel_without_print_layout_has_no_print_layout_op():

    def k(a: asc.GlobalAddress):
        t = te.make_tensor(te.make_mem_ptr(a), te.make_nd_ext_layout(8, 8))
        # GM2L1 is an AIC/MTE2 route, matching this module's AIC_ONLY options.
        l1 = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l1, dtype=te.f16, offset=0),
                            te.make_nz_layout(8, 8, dtype=te.f16))
        te.copy(l1, t)

    text = _trace(k)
    assert "te.print_layout" not in text


def test_print_tensor_reaches_ascendc_source():

    def k(a: asc.GlobalAddress):
        t = te.make_tensor(te.make_mem_ptr(a), te.make_nd_ext_layout(8, 8))
        te.print_tensor(t, desc=3, dump_size=16)

    cpp = _ascendc(k)
    assert "print_tensor(" in cpp
    assert '#include "tensor_api/utils/print.h"' in cpp


def test_printf_reaches_ascendc_source():

    def k(a: asc.GlobalAddress):
        idx = asc.experimental.te.get_block_idx()
        te.printf("block {} layout {}", idx, te.make_nd_ext_layout(8, 8))

    cpp = _ascendc(k)
    assert '"block %d layout ((1,8),(1,8)):((0,8),(0,1))\\n"' in cpp
    assert "print(" in cpp


# ----------------------------------------------------------------------------------
# Optional end-to-end run on the dav_3510 simulator (opt-in; see
# examples/tensor_api/06_matmul_tensor_api/README.md for the required LD_LIBRARY_PATH setup)
# ----------------------------------------------------------------------------------
@pytest.mark.skipif(
    not os.environ.get("PYASC_SIM_E2E"),
    reason="end-to-end dav_3510 simulator run; set PYASC_SIM_E2E=1 with the dav_3510 sim libs + "
    "$LLVM_INSTALL_PREFIX/lib on LD_LIBRARY_PATH. A wrong-arch sim aborts the process, "
    "so this only runs on opt-in.",
)
def test_printf_runs_on_dav3510_simulator():
    """Device printf from a te kernel reaches the host console on the dav_3510 simulator.

    Runs in a subprocess: the simulator runtime caches the process stdout at load
    time, so in-process fd capture (capfd) cannot see device output.
    """
    script = r"""
import numpy as np

import asc
import asc.lib.runtime as rt
import asc.runtime.config as config
from asc.runtime.config import KernelType

te = asc.experimental.te


def kernel(a: asc.GlobalAddress):
    idx = asc.experimental.te.get_block_idx()
    t = te.make_tensor(te.make_mem_ptr(a), te.make_nd_ext_layout(8, 8))
    te.printf("pyasc block {} t={}", idx, t)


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
    assert "pyasc block 0 t=GM tensor<half> ((1,8),(1,8)):((0,8),(0,1))" in proc.stdout


@pytest.mark.skipif(
    not os.environ.get("PYASC_SIM_E2E"),
    reason="end-to-end dav_3510 simulator run; set PYASC_SIM_E2E=1 with the dav_3510 sim libs + "
    "$LLVM_INSTALL_PREFIX/lib on LD_LIBRARY_PATH. A wrong-arch sim aborts the process, "
    "so this only runs on opt-in.",
)
def test_print_tensor_runs_on_dav3510_simulator():
    """Device print_tensor metadata + DumpTensor reach the host console on dav_3510.

    Runs in a subprocess: the simulator runtime caches the process stdout at load
    time, so in-process fd capture (capfd) cannot see device output.
    """
    script = r"""
import numpy as np

import asc
import asc.lib.runtime as rt
import asc.runtime.config as config
from asc.runtime.config import KernelType

te = asc.experimental.te


def kernel(a: asc.GlobalAddress):
    t = te.make_tensor(te.make_mem_ptr(a), te.make_nd_ext_layout(8, 8))
    te.print_tensor(t, desc=1, dump_size=16)


jit_kernel = asc.jit(always_compile=True, matmul_cube_only=True, kernel_type=KernelType.AIC_ONLY,
                     auto_sync=False, npu_arch="dav-3510")(kernel)
config.set_platform(config.Backend.Model, config.Platform.Ascend910B1)
a = np.arange(8 * 8, dtype=np.int16).astype(np.float16).reshape(8, 8)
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
    assert "GM tensor<half> ((1,8),(1,8)):((0,8),(0,1))" in proc.stdout
