# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Phase F / DoD F1c: the matmul *algebra variant* end-to-end.

examples/tensor_api/06_matmul_algebra_tensor_api builds the four NZ/ZN input layouts with the core
layout algebra (``asc.experimental.te.blocked_product`` over block/grid base layouts, the oracle recipe)
instead of ``make_nz/zn``. The f32 accumulator uses ``make_l0c_layout`` for its pinned C0. This test proves:

* the kernel traces into structured ``te`` IR carrying ``te.blocked_product`` algebra ops;
* ``te-materialize-layout`` (now wired immediately before ``te-to-emitasc`` in the in-process
  pipeline) folds + re-tags the algebra ops so the fractal layouts reach AscendC as
  ``MakeFrameLayout<NZ/ZN, LayoutTrait<...>>`` -- the compilable path, NOT a raw
  ``MakeLayout(MakeShape, MakeStride)`` (P-D1);
* the emitted AscendC matches the hand-fractal builder kernel (examples/tensor_api/06) call sequence +
  template args -- i.e. the algebra route inherits the builder's proven numeric correctness;
* and (PYASC_SIM_E2E) the algebra variant runs on the dav_3510 numeric simulator matching numpy
  with ``max abs diff == 0``.
"""
import importlib.util
import os
import re

import numpy as np
import pytest

from asc.language.core.dtype import half
from asc.experimental.te.runtime import TeCompileOptions
from asc.runtime.config import KernelType
from asc.experimental.te._te_trace import compile_te_module, trace_te_module

_HERE = os.path.dirname(__file__)
_TUT = os.fspath(__import__("pathlib").Path(__file__).resolve().parents[4] / "examples" / "tensor_api")
_KERNEL_ALG = os.path.join(_TUT, "06_matmul_algebra_tensor_api", "matmul_algebra.py")
_KERNEL_06 = os.path.join(_TUT, "06_matmul_tensor_api", "matmul_tensor_api.py")

_TE_OPTS = dict(matmul_cube_only=True, kernel_type=KernelType.AIC_ONLY, auto_sync=False, npu_arch="dav-3510")

_SIM_ENABLED = bool(os.environ.get("PYASC_SIM_E2E"))
requires_sim = pytest.mark.skipif(
    not _SIM_ENABLED,
    reason="numeric dav_3510 simulator run; set PYASC_SIM_E2E=1 with the dav_3510 sim libs + "
    "$LLVM_INSTALL_PREFIX/lib on LD_LIBRARY_PATH before the interpreter starts.",
)


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _trace_alg():
    mod = _load(_KERNEL_ALG, "_tut_mm_alg")
    return trace_te_module(mod.matmul_algebra_kernel.fn, [half, half, half], func_name="matmul_algebra_kernel")


def _native_ascendc(trace_fn, func_name) -> str:
    trace = trace_fn()
    try:
        trace.finalize()
        return compile_te_module(trace.module, func_name, TeCompileOptions(**_TE_OPTS))
    finally:
        trace.close()


# ======================================================================================
# Structure: the algebra variant traces blocked_product algebra ops.
# ======================================================================================
def test_algebra_traces_blocked_product():
    trace = _trace_alg()
    try:
        txt = trace.finalize()
        assert trace.module.operation.verify()
    finally:
        trace.close()
    assert "te.blocked_product" in txt, "expected layout-algebra blocked_product ops in the trace"
    assert "te.make_tensor" in txt
    # The NZ and ZN input layouts are materialized only after
    # te-materialize-layout. The accumulator uses the pinned L0C builder.
    assert "MakeFrameLayout<" not in txt
    opaque = [line for line in txt.splitlines() if "call_opaque" in line]
    assert all(
        any(name in line for name in ("init_soc_state", "PyAscTeBlockIdx", "PyAscTeEventNotify", "PyAscTeEventWait",
                                      "PyAscTeMutexLock", "PyAscTeMutexUnlock")) for line in opaque), opaque


# ======================================================================================
# Task 9: the Layout value-caster wrapper methods and the asc.experimental.te.* free functions emit
# the matching te.* algebra ops on the active structured trace.
# ======================================================================================
def test_layout_algebra_wrapper_methods_and_free_functions():
    import asc
    from asc.experimental.te import jit as _jit
    from asc.experimental.te._te_trace import TeTrace
    from asc.experimental.te._te_values import TeLayout

    tr = TeTrace("k", [half], helpers=None, arg_names=["a"])
    _jit.set_active_trace(tr)
    try:
        trait = asc.experimental.te.LayoutTrait("half", c0=16)
        block = asc.experimental.te.make_pattern_layout("ND", trait, (16, 16), (16, 1))
        grid = asc.experimental.te.make_layout((2, 4), stride=(1, 2))

        # wrapper methods: coerce the block descriptor to a TeLayout, then chain.
        block_te = tr.te_make_layout(block)
        nz = block_te.blocked_product(grid)
        assert isinstance(nz, TeLayout)
        co = nz.coalesce()
        assert isinstance(co, TeLayout)

        # free functions return the same wrapper type.
        nz2 = asc.experimental.te.blocked_product(block, grid)
        assert isinstance(nz2, TeLayout)
        comp = asc.experimental.te.composition(nz2, asc.experimental.te.make_layout((4, ), stride=(1, )))
        assert isinstance(comp, TeLayout)
        div = asc.experimental.te.logical_divide(block_te, asc.experimental.te.make_layout((16, 16), stride=(16, 1)))
        assert isinstance(div, TeLayout)
        cmpl = asc.experimental.te.complement(block_te, codomain=4096)
        assert isinstance(cmpl, TeLayout)

        txt = tr.finalize()
        assert tr.module.operation.verify()
    finally:
        _jit.set_active_trace(None)
        tr.close()

    for op in ("te.blocked_product", "te.coalesce", "te.composition", "te.logical_divide", "te.complement"):
        assert op in txt, f"missing emitted algebra op {op}"


# ======================================================================================
# F1c P-D1: materialized algebra fractal -> MakeFrameLayout<NZ/ZN>, not raw MakeLayout.
# ======================================================================================
def test_algebra_ascendc_is_frame_layout_not_raw():
    cpp = _native_ascendc(_trace_alg, "matmul_algebra_kernel")
    assert 'extern "C"' in cpp and "__aicore__ void matmul_algebra_kernel(__gm__ half*" in cpp
    # the algebra ops are fully lowered away; nothing algebraic or raw survives.
    assert "blocked_product" not in cpp and "composition" not in cpp
    assert "MakeNz" not in cpp and "make_nz" not in cpp
    assert not re.search(r"MakeLayout\(MakeShape", cpp), "fractal must not lower to a raw MakeLayout"
    # the fractal layouts reach C++ as the same MakeFrameLayout templates as the builder kernel.
    for tok in ("make_frame_layout<nz_layout_ptn, layout_trait<half, Std::Int<16>>>",
                "make_frame_layout<zn_layout_ptn, layout_trait<half, Std::Int<16>>>",
                "make_frame_layout<nz_layout_ptn, layout_trait<float, Std::Int<16>>>"):
        assert tok in cpp, f"missing fractal frame layout {tok!r}"
    assert "opaque" not in cpp and "!te." not in cpp


_KEY_CALLS = ("make_mem_ptr", "make_frame_layout", "make_tensor", "slice(", "PyAscTeMakeCopy", "PyAscTeMakeMmad",
              "PyAscTeWith", "PyAscTeMmadParams", "copy(", "mmad(", "asc_sync_notify", "asc_sync_wait", "block_idx")
_KEY_TEMPLATES = ("make_frame_layout<nz_layout_ptn, layout_trait<half, Std::Int<16>>>",
                  "make_frame_layout<zn_layout_ptn, layout_trait<half, Std::Int<16>>>",
                  "make_frame_layout<nz_layout_ptn, layout_trait<float, Std::Int<16>>>",
                  "make_mem_ptr<location::l0a, half>", "make_mem_ptr<location::l0c, float>")


def _call_sequence(src: str) -> list:
    body = src.split('extern "C"')[-1]
    seq = []
    for ln in body.splitlines():
        if "inline" in ln or "#define" in ln or "return MakeMmad" in ln:
            continue
        for k in _KEY_CALLS:
            if k in ln:
                seq.append(k)
    return seq


def test_algebra_ascendc_matches_builder():
    """The algebra variant emits the identical te-operation call sequence + the identical
    fractal template args as the hand-fractal builder kernel (examples/tensor_api/06), so it inherits the
    builder's proven (numpy==0) numeric correctness."""
    builder = _load(_KERNEL_06, "_tut_mm06_cmp")
    builder_cpp = _native_ascendc(
        lambda: trace_te_module(builder.matmul_tensor_api_kernel.fn, [half, half, half], func_name=
                                "matmul_tensor_api_kernel"), "matmul_tensor_api_kernel")
    algebra_cpp = _native_ascendc(_trace_alg, "matmul_algebra_kernel")
    assert _call_sequence(builder_cpp) == _call_sequence(algebra_cpp), \
        "algebra variant diverges from the hand-fractal builder call sequence"
    for tok in _KEY_TEMPLATES:
        assert (tok in builder_cpp) == (tok in algebra_cpp), f"template-arg mismatch for {tok!r}"
        assert tok in algebra_cpp, f"missing template arg {tok!r}"


# ======================================================================================
# F1c core: dav_3510 numeric simulator, max abs diff == 0 (opt-in PYASC_SIM_E2E).
# ======================================================================================
@requires_sim
def test_algebra_e2e_numpy_zero():
    import asc.runtime.config as config

    mod = _load(_KERNEL_ALG, "_tut_mm_alg_sim")
    config.set_platform(config.Backend.Model, None)
    M, K, N = mod.M, mod.K, mod.N
    rng = np.random.default_rng(0)
    a = rng.integers(-10, 10, size=(M, K)).astype(np.float16)
    b = rng.integers(-10, 10, size=(K, N)).astype(np.float16)
    c = np.zeros((M, N), dtype=np.float16)
    golden = np.matmul(a.astype(np.float32), b.astype(np.float32)).astype(np.float16)
    mod.matmul_algebra_launch(a, b, c)
    np.testing.assert_allclose(c, golden, atol=0, rtol=0)
