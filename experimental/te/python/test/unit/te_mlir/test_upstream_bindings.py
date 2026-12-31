# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Structured TeTrace cube kernels: in-process compile + optional dav_3510 simulator.

The leftover community-``mlir`` text bridge (``_upstream.py``) is gone. These kernels
are the product path: structured ``te.*`` via ``asc._mlir``, then
``TeCompiler.run`` / ``@asc.jit``.
"""
import os

import pytest

import asc
import asc.experimental.te
from asc.language.core.dtype import half
from asc.experimental.te.runtime import TeCompileOptions
from asc.runtime.config import KernelType
from asc.experimental.te._te_trace import compile_te_module, trace_te_module

_MM_OPTS = dict(always_compile=True, matmul_cube_only=True, kernel_type=KernelType.AIC_ONLY, auto_sync=False,
                npu_arch="dav-3510")


def _mlir_available() -> bool:
    try:
        import asc._mlir.ir  # noqa: F401
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not _mlir_available(),
    reason="asc._mlir Python Bindings not importable",
)


def _kernel_body(a: asc.GlobalAddress, b: asc.GlobalAddress, c: asc.GlobalAddress):
    """A pure Tensor API cube kernel exercising make_tensor / slice_ / copy / mmad."""
    gm_a = asc.experimental.te.make_tensor(asc.experimental.te.make_mem_ptr(a),
                                           asc.experimental.te.make_nd_ext_layout(128, 64))
    gm_b = asc.experimental.te.make_tensor(asc.experimental.te.make_mem_ptr(b),
                                           asc.experimental.te.make_nd_ext_layout(64, 256))
    gm_c = asc.experimental.te.make_tensor(asc.experimental.te.make_mem_ptr(c),
                                           asc.experimental.te.make_nd_ext_layout(128, 256))
    l1_a = asc.experimental.te.make_tensor(
        asc.experimental.te.make_local_mem_ptr(asc.experimental.te.AddressSpace.l1, dtype="half", offset=0),
        asc.experimental.te.make_nz_layout(128, 64, dtype="half"))
    l0_a = asc.experimental.te.make_tensor(
        asc.experimental.te.make_local_mem_ptr(asc.experimental.te.AddressSpace.l0a, dtype="half", offset=0),
        asc.experimental.te.make_nz_layout(128, 64, dtype="half"))
    l0_b = asc.experimental.te.make_tensor(
        asc.experimental.te.make_local_mem_ptr(asc.experimental.te.AddressSpace.l0b, dtype="half", offset=0),
        asc.experimental.te.make_zn_layout(64, 256, dtype="half"))
    l0_c = asc.experimental.te.make_tensor(
        asc.experimental.te.make_local_mem_ptr(asc.experimental.te.AddressSpace.l0c, dtype="float", offset=0),
        asc.experimental.te.make_l0c_layout(128, 256, dtype="f32"))
    a_tile = asc.experimental.te.slice_(gm_a, asc.experimental.te.make_coord(0, 0),
                                        asc.experimental.te.make_shape(128, 64))
    c_tile = asc.experimental.te.slice_(gm_c, asc.experimental.te.make_coord(0, 0),
                                        asc.experimental.te.make_shape(128, 256))
    asc.experimental.te.copy(asc.experimental.te.make_copy(asc.experimental.te.CopyGM2L1()), l1_a, a_tile)
    asc.experimental.te.copy(asc.experimental.te.make_copy(asc.experimental.te.CopyGM2L1()), l1_a, gm_b)
    asc.experimental.te.copy(
        asc.experimental.te.make_copy(asc.experimental.te.CopyL12L0A(),
                                      asc.experimental.te.LoadDataTrait(transposed=True)), l0_a, l1_a)
    asc.experimental.te.copy(asc.experimental.te.make_copy(asc.experimental.te.CopyL12L0B()), l0_b, l1_a)
    mma = asc.experimental.te.make_mmad(
        asc.experimental.te.MmadOperation(),
        asc.experimental.te.MmadTrait(disable_gemv=True, mmad_type=asc.experimental.te.MmadType.NORMAL))
    asc.experimental.te.mmad(mma, l0_c, l0_a, l0_b, params=asc.experimental.te.MmadParams(128, 256, 64, 0, True))
    asc.experimental.te.fixpipe(
        c_tile, l0_c, params=asc.experimental.te.FixpipeParams(asc.experimental.te.UnitFlagMode.enable_update, True),
        trait=asc.experimental.te.FixpipeTrait(enable_relu=True))


def _mm_sync_body(a: asc.GlobalAddress, b: asc.GlobalAddress, c: asc.GlobalAddress):
    """A single-tile cube matmul with MANUAL synchronization (asc.set_flag / wait_flag)."""
    M, K, N = 128, 64, 256
    gm_a = asc.experimental.te.make_tensor(asc.experimental.te.make_mem_ptr(a),
                                           asc.experimental.te.make_nd_ext_layout(M, K))
    gm_b = asc.experimental.te.make_tensor(asc.experimental.te.make_mem_ptr(b),
                                           asc.experimental.te.make_nd_ext_layout(K, N))
    gm_c = asc.experimental.te.make_tensor(asc.experimental.te.make_mem_ptr(c),
                                           asc.experimental.te.make_nd_ext_layout(M, N))
    l1_a = asc.experimental.te.make_tensor(
        asc.experimental.te.make_local_mem_ptr(asc.experimental.te.AddressSpace.l1, dtype="half", offset=0),
        asc.experimental.te.make_nz_layout(M, K, dtype="half"))
    l1_b = asc.experimental.te.make_tensor(
        asc.experimental.te.make_local_mem_ptr(asc.experimental.te.AddressSpace.l1, dtype="half", offset=M * K * 2),
        asc.experimental.te.make_nz_layout(K, N, dtype="half"))
    l0_a = asc.experimental.te.make_tensor(
        asc.experimental.te.make_local_mem_ptr(asc.experimental.te.AddressSpace.l0a, dtype="half", offset=0),
        asc.experimental.te.make_nz_layout(M, K, dtype="half"))
    l0_b = asc.experimental.te.make_tensor(
        asc.experimental.te.make_local_mem_ptr(asc.experimental.te.AddressSpace.l0b, dtype="half", offset=0),
        asc.experimental.te.make_zn_layout(K, N, dtype="half"))
    l0_c = asc.experimental.te.make_tensor(
        asc.experimental.te.make_local_mem_ptr(asc.experimental.te.AddressSpace.l0c, dtype="float", offset=0),
        asc.experimental.te.make_l0c_layout(M, N, dtype="f32"))
    asc.experimental.te.copy(asc.experimental.te.make_copy(asc.experimental.te.CopyGM2L1()), l1_a, gm_a)
    asc.experimental.te.copy(asc.experimental.te.make_copy(asc.experimental.te.CopyGM2L1()), l1_b, gm_b)
    asc.experimental.te.set_flag(asc.HardEvent.MTE2_MTE1, 0)
    asc.experimental.te.wait_flag(asc.HardEvent.MTE2_MTE1, 0)
    asc.experimental.te.copy(asc.experimental.te.make_copy(asc.experimental.te.CopyL12L0A()), l0_a, l1_a)
    asc.experimental.te.copy(asc.experimental.te.make_copy(asc.experimental.te.CopyL12L0B()), l0_b, l1_b)
    asc.experimental.te.set_flag(asc.HardEvent.MTE1_M, 0)
    asc.experimental.te.wait_flag(asc.HardEvent.MTE1_M, 0)
    asc.experimental.te.mmad(asc.experimental.te.make_mmad(asc.experimental.te.MmadOperation()), l0_c, l0_a, l0_b,
                             params=asc.experimental.te.MmadParams(M, N, K, 0, True))
    asc.experimental.te.set_flag(asc.HardEvent.M_FIX, 0)
    asc.experimental.te.wait_flag(asc.HardEvent.M_FIX, 0)
    asc.experimental.te.copy(asc.experimental.te.make_copy(asc.experimental.te.CopyL0C2GM()), gm_c, l0_c)


def _compile_body(fn, name):
    opts = TeCompileOptions(matmul_cube_only=True, kernel_type=KernelType.AIC_ONLY, auto_sync=False,
                            npu_arch="dav-3510")
    tr = trace_te_module(fn, [half, half, half], func_name=name)
    try:
        tr.finalize()
        return compile_te_module(tr.module, name, opts)
    finally:
        tr.close()


def test_structured_kernel_compiles_inprocess():
    cpp = _compile_body(_kernel_body, "_kernel_body")
    assert 'extern "C"' in cpp and "__aicore__ void _kernel_body" in cpp
    assert "mmad(" in cpp and "make_frame_layout<nz_layout_ptn" in cpp


def test_structured_matmul_with_sync_compiles_inprocess():
    cpp = _compile_body(_mm_sync_body, "_mm_sync_body")
    assert "asc_sync_notify(PIPE_MTE2, PIPE_MTE1" in cpp
    assert cpp.count("asc_sync_notify") == 3
    assert "SetFlag" not in cpp
    assert "mmad(" in cpp


def _single_core_matmul(a: asc.GlobalAddress, b: asc.GlobalAddress, c: asc.GlobalAddress):
    """Single-core cube matmul written entirely with the Tensor API plus manual sync."""
    M, K, N = 128, 64, 256
    gm_a = asc.experimental.te.make_tensor(asc.experimental.te.make_mem_ptr(a),
                                           asc.experimental.te.make_nd_ext_layout(M, K))
    gm_b = asc.experimental.te.make_tensor(asc.experimental.te.make_mem_ptr(b),
                                           asc.experimental.te.make_nd_ext_layout(K, N))
    gm_c = asc.experimental.te.make_tensor(asc.experimental.te.make_mem_ptr(c),
                                           asc.experimental.te.make_nd_ext_layout(M, N))
    l1_a = asc.experimental.te.make_tensor(
        asc.experimental.te.make_local_mem_ptr(asc.experimental.te.AddressSpace.l1, dtype="half", offset=0),
        asc.experimental.te.make_nz_layout(M, K, dtype="half"))
    l1_b = asc.experimental.te.make_tensor(
        asc.experimental.te.make_local_mem_ptr(asc.experimental.te.AddressSpace.l1, dtype="half", offset=M * K * 2),
        asc.experimental.te.make_nz_layout(K, N, dtype="half"))
    l0_a = asc.experimental.te.make_tensor(
        asc.experimental.te.make_local_mem_ptr(asc.experimental.te.AddressSpace.l0a, dtype="half", offset=0),
        asc.experimental.te.make_nz_layout(M, K, dtype="half"))
    l0_b = asc.experimental.te.make_tensor(
        asc.experimental.te.make_local_mem_ptr(asc.experimental.te.AddressSpace.l0b, dtype="half", offset=0),
        asc.experimental.te.make_zn_layout(K, N, dtype="half"))
    l0_c = asc.experimental.te.make_tensor(
        asc.experimental.te.make_local_mem_ptr(asc.experimental.te.AddressSpace.l0c, dtype="float", offset=0),
        asc.experimental.te.make_l0c_layout(M, N, dtype="f32"))
    asc.experimental.te.copy(asc.experimental.te.make_copy(asc.experimental.te.CopyGM2L1()), l1_a, gm_a)
    asc.experimental.te.copy(asc.experimental.te.make_copy(asc.experimental.te.CopyGM2L1()), l1_b, gm_b)
    asc.experimental.te.set_flag(asc.HardEvent.MTE2_MTE1, 0)
    asc.experimental.te.wait_flag(asc.HardEvent.MTE2_MTE1, 0)
    asc.experimental.te.copy(asc.experimental.te.make_copy(asc.experimental.te.CopyL12L0A()), l0_a, l1_a)
    asc.experimental.te.copy(asc.experimental.te.make_copy(asc.experimental.te.CopyL12L0B()), l0_b, l1_b)
    asc.experimental.te.set_flag(asc.HardEvent.MTE1_M, 0)
    asc.experimental.te.wait_flag(asc.HardEvent.MTE1_M, 0)
    asc.experimental.te.mmad(asc.experimental.te.make_mmad(asc.experimental.te.MmadOperation()), l0_c, l0_a, l0_b,
                             params=asc.experimental.te.MmadParams(M, N, K, 0, True))
    asc.experimental.te.set_flag(asc.HardEvent.M_FIX, 0)
    asc.experimental.te.wait_flag(asc.HardEvent.M_FIX, 0)
    asc.experimental.te.copy(asc.experimental.te.make_copy(asc.experimental.te.CopyL0C2GM()), gm_c, l0_c)


@pytest.mark.skipif(
    not os.environ.get("PYASC_SIM_E2E"),
    reason="end-to-end dav_3510 simulator run; set PYASC_SIM_E2E=1 with the dav_3510 sim libs + "
    "$LLVM_INSTALL_PREFIX/lib on LD_LIBRARY_PATH (see examples/tensor_api/06_matmul_tensor_api/README.md). "
    "A wrong-arch sim aborts the process, so this only runs on opt-in.",
)
def test_structured_matmul_runs_on_dav3510_simulator():
    """End-to-end: structured TeTrace + in-process compile + dav_3510 simulator == numpy."""
    import numpy as np

    import asc.lib.runtime as rt
    import asc.runtime.config as config

    M, K, N = 128, 64, 256
    kernel = asc.jit(**_MM_OPTS)(_single_core_matmul)
    config.set_platform(config.Backend.Model, config.Platform.Ascend910B1)
    rng = np.random.default_rng(0)
    a = rng.integers(-5, 5, size=(M, K)).astype(np.float16)
    b = rng.integers(-5, 5, size=(K, N)).astype(np.float16)
    c = np.zeros((M, N), dtype=np.float16)
    golden = np.matmul(a.astype(np.float32), b.astype(np.float32)).astype(np.float16)
    kernel[1, rt.current_stream()](a, b, c)
    np.testing.assert_array_equal(c, golden)
