# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""In-process passes + AscendC translation on the self-contained ``asc._mlir``.

  * **B1**: the pure-Python in-process shim (``asc.runtime.inprocess_passes``) must
    build a textually identical pass pipeline to the legacy ``asc._C.passes`` path.
  * **Structured compile**: a live ``TeTrace`` ``ModuleOp`` lowers in-process via
    ``compile_te_module`` (no print-then-``parse_module`` text seam).
"""
import pytest

from asc.runtime.compiler import Compiler, CompileOptions
from asc.runtime.config import KernelType
from asc.experimental.te.runtime import TeCompileOptions, TeCompiler


def _options_from_kwargs(opts_kw):
    if "npu_arch" in opts_kw:
        return TeCompileOptions(**opts_kw)
    return CompileOptions(**opts_kw)


def _inprocess_available() -> bool:
    try:
        from asc._mlir import ir  # noqa: F401
        from asc.runtime import inprocess_passes  # noqa: F401
        return True
    except Exception:
        return False


requires_inprocess = pytest.mark.skipif(
    not _inprocess_available(),
    reason="asc._mlir + asc.runtime.inprocess_passes not importable",
)

_B3_OPTS = dict(matmul_cube_only=True, kernel_type=KernelType.AIC_ONLY, auto_sync=False, npu_arch="dav-3510")


def _strip_ws(s: str) -> str:
    return "".join(s.split())


def _schedule_driver(options, passes_provider):
    from asc.runtime import inprocess_passes as inprocess_mod
    if passes_provider is inprocess_mod:
        drv = TeCompiler.__new__(TeCompiler)
        drv.options = options
        drv._passes = passes_provider
        return drv, "te"
    drv = Compiler.__new__(Compiler)
    drv.options = options
    return drv, "language"


def _pipeline_str(passes_provider, ctx, options) -> str:
    drv, kind = _schedule_driver(options, passes_provider)
    pm = passes_provider.PassManager(ctx)
    if kind == "language":
        drv.schedule_passes(pm)
    else:
        drv._schedule_passes(pm, passes_provider)
    return pm.get_pipeline_str()


_PARITY_OPTS = [
    dict(),
    dict(insert_sync=True),
    dict(insert_sync=False),
    dict(matmul_cube_only=True),
    dict(matmul_cube_only=False),
    dict(verify_sync=True),
    dict(strip_loc=True),
    dict(insert_sync=True, matmul_cube_only=True, verify_sync=True, strip_loc=True),
    dict(insert_sync=False, matmul_cube_only=True, kernel_type=KernelType.AIC_ONLY, auto_sync=False,
         npu_arch="dav-3510"),
]


@requires_inprocess
@pytest.mark.parametrize("opts_kw", _PARITY_OPTS)
def test_pipeline_parity(opts_kw):
    from asc._C import ir as cir
    from asc._C import passes as legacy_passes
    from asc._mlir import ir as uir
    from asc.runtime import inprocess_passes as shim

    legacy_str = _pipeline_str(legacy_passes, cir.Context(), _options_from_kwargs(opts_kw))
    shim_str = _pipeline_str(shim, uir.Context(), _options_from_kwargs(opts_kw))

    assert _strip_ws(legacy_str), f"legacy pipeline is empty for opts={opts_kw!r}"
    assert _strip_ws(legacy_str) == _strip_ws(shim_str), (
        f"in-process pipeline diverges from legacy for opts={opts_kw!r}\n"
        f"  legacy: {legacy_str}\n  shim  : {shim_str}")


def _kernel_body(a, b, c):
    import asc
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


def _mm_sync_body(a, b, c):
    import asc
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


@requires_inprocess
def test_structured_trace_compiles_inprocess():
    """A live TeTrace ModuleOp lowers in-process; no text-bridge parse_module."""
    from asc.language.core.dtype import half
    from asc.experimental.te._te_trace import compile_te_module, trace_te_module

    tr = trace_te_module(_kernel_body, [half, half, half], func_name="_kernel_body")
    try:
        tr.finalize()
        cpp = compile_te_module(tr.module, "_kernel_body", TeCompileOptions(**_B3_OPTS))
    finally:
        tr.close()
    assert 'extern "C"' in cpp
    assert "mmad(" in cpp
    assert "make_frame_layout<nz_layout_ptn" in cpp


@requires_inprocess
def test_structured_trace_sync_compiles_inprocess():
    from asc.language.core.dtype import half
    from asc.experimental.te._te_trace import compile_te_module, trace_te_module

    tr = trace_te_module(_mm_sync_body, [half, half, half], func_name="_mm_sync_body")
    try:
        tr.finalize()
        cpp = compile_te_module(tr.module, "_mm_sync_body", TeCompileOptions(**_B3_OPTS))
    finally:
        tr.close()
    assert "asc_sync_notify(PIPE_MTE2, PIPE_MTE1" in cpp
    assert cpp.count("asc_sync_notify") == 3
    assert "SetFlag" not in cpp
