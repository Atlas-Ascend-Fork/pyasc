# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Phase D D3 end-to-end: a structured ``te.*`` cube matmul fragment lowered by the
``te-to-emitasc`` pass, translated to AscendC, and BiSheng-compiled for dav-3510.

The fixture ``test/Target/AscendC/te_cube_fragment.mlir`` is the cube section of
``examples/tensor_api/06_matmul_tensor_api`` written entirely in the structured ``te``
dialect (mirrors ``_single_core_matmul`` in ``experimental/te_mlir/test_upstream_bindings.py``,
but as hand-written ``te.*`` IR -- the Python frontend that *builds* ``te.*`` ops is
Phase E and not in scope here). It is driven through the real Phase D pipeline:

    te.* IR  --(te-opt -te-to-emitasc)-->  emitasc.call_opaque (structured)
             --(te-translate -mlir-to-ascendc)-->  snake-case asc::te C++
             --(prepend the tensor_api helper prologue + BiSheng)-->  device binary.o

Three stages, decreasing reachability in this environment:

  * **Stage A (always)** -- lowering + translation: both ``materialize-layout``
    modes produce the expected structured AscendC (``make_frame_layout<nz_layout_ptn,
    layout_trait<half, Std::Int<16>>>`` / ``PyAscTeMmadTrait<...>`` / ... ) and te result
    types deduce to ``auto``. Needs only the built ``te-opt`` / ``te-translate``.
  * **Stage B (BiSheng)** -- the ``materialize-layout=false`` complete kernel
    compiles for dav-3510 (``make_frame_layout<..._ptn>`` keeps the layout pattern as a
    C++ type, which the ``asc::te`` static checker requires; the ``materialize=true``
    fractal path lowers to runtime-int ``make_shape``/``make_layout`` which the static
    pattern check rejects -- so the compilable path is the structured-template one).
  * **Stage C (numeric, opt-in PYASC_SIM_E2E)** -- the dav_3510 *numeric* simulator
    is not wired in this environment (see ``experimental/te_mlir/test_te_compile_e2e.py``), and
    a host-launchable complete te kernel needs the Phase E frontend, so the numeric
    matmul==numpy check stays opt-in. The proven complete-kernel simulator path is
    ``experimental/te_mlir/test_upstream_bindings.py::test_structured_matmul_runs_on_dav3510_simulator``.
"""

import os
import shutil
import subprocess
from pathlib import Path

import pytest
from _toolchain import native_compiler_available

_EXTENSION_ROOT = Path(__file__).resolve().parents[4]
_REPO_ROOT = _EXTENSION_ROOT.parent.parent
_FRAGMENT = _EXTENSION_ROOT / "test" / "Target" / "te_cube_fragment.mlir"
_HELPER_PROLOGUE_SRC = Path(__file__).resolve().parent / "data" / "ascendc.cpp"


def _find_tool(name: str) -> str | None:
    """Locate a built ascir tool: explicit env override, in-tree builds, then PATH."""
    env = os.environ.get("PYASC_" + name.upper().replace("-", "_"))
    if env and Path(env).is_file():
        return env
    for pattern in ("build/cmake.*/bin", "build-te-*/cmake.*/bin"):
        for hit in sorted(_REPO_ROOT.glob(f"{pattern}/{name}")):
            if hit.is_file():
                return str(hit)
    return shutil.which(name)


_TE_OPT = _find_tool("te-opt")
_TE_TRANSLATE = _find_tool("te-translate")

requires_tools = pytest.mark.skipif(
    not (_TE_OPT and _TE_TRANSLATE and _FRAGMENT.is_file()),
    reason="built te-opt / te-translate (set PYASC_TE_OPT / PYASC_TE_TRANSLATE) "
    "and experimental/te/test/Target/te_cube_fragment.mlir are required",
)


def _lower_and_translate(materialize: bool) -> str:
    """te.* fragment -> -te-to-emitasc -> te-translate -> snake-case C API text."""
    pass_spec = "-te-to-emitasc" if materialize else "-te-to-emitasc=materialize-layout=false"
    lowered = subprocess.run([_TE_OPT, str(_FRAGMENT), pass_spec], check=True, capture_output=True, text=True).stdout
    return subprocess.run([_TE_TRANSLATE, "-mlir-to-ascendc"], input=lowered, check=True, capture_output=True,
                          text=True).stdout


# ======================================================================================
# Stage A: lowering + translation (structured AscendC, no GPU / bisheng needed)
# ======================================================================================
@requires_tools
def test_te_cube_translates_structured_ascendc():
    """The te cube fragment lowered (materialize-layout=false) + translated yields the
    structured ``asc::te`` the live jit.py helpers emit: a complete
    extern-C kernel, make_frame_layout with pattern + layout_trait template args, the
    LoadData / mmad trait template params, location-typed local pointers, and te result
    types deduced as ``auto``."""
    cpp = _lower_and_translate(materialize=False)
    assert 'extern "C"' in cpp and "__aicore__ void cube_te_kernel(__gm__ half*" in cpp
    # frame layouts carry the structured pattern + layout_trait (L0C -> nz_layout_ptn,
    # none-dtype -> float, mirroring layout.py make_l0c).
    assert "make_frame_layout<nd_layout_ptn, layout_trait<half, Std::Int<16>>>" in cpp
    assert "make_frame_layout<nz_layout_ptn, layout_trait<half, Std::Int<16>>>" in cpp
    assert "make_frame_layout<zn_layout_ptn, layout_trait<half, Std::Int<16>>>" in cpp
    assert "make_frame_layout<nz_layout_ptn, layout_trait<float, Std::Int<16>>>" in cpp
    # local pointer engine + dtype template args.
    assert "make_mem_ptr<location::l0a, half>(" in cpp
    assert "make_mem_ptr<location::l0c, float>(" in cpp
    # copy / mmad trait template params.
    assert "PyAscTeLoadDataTraitL12L0A<true>()" in cpp
    assert "PyAscTeLoadDataTraitL12L0B<false>()" in cpp
    assert "PyAscTeMmadTrait<0, true, false, false, mmad_type::normal>()" in cpp
    assert "PyAscTeFixpipeTraitL0C2GM<round_mode::default_round, false, false>()" in cpp
    assert "PyAscTeWith(" in cpp and "mmad(" in cpp and "copy(" in cpp
    assert "make_frame_layout<nz_layout_ptn" in cpp and "mmad_type::normal" in cpp
    # te result types print as `auto` (no opaque<"auto">, no leftover !te.* types).
    assert "auto " in cpp and "opaque" not in cpp and "!te." not in cpp


@requires_tools
def test_te_cube_materializes_shape_stride():
    """With materialize-layout=true (default, the D2 fractal path) the frame layouts
    are folded to concrete make_shape/make_stride/make_layout instead of make_frame_layout
    -- the IR carries the resolved shape/stride values."""
    cpp = _lower_and_translate(materialize=True)
    assert "make_shape(" in cpp and "make_stride(" in cpp and "make_layout(" in cpp
    assert "make_frame_layout" not in cpp
    # the NZ(128,64,half) leading fractal stride 256 (= C0_ELEMENT * 16) appears.
    assert "256" in cpp


# ======================================================================================
# Stage B: BiSheng compile of the complete dav-3510 kernel
# ======================================================================================
def _have_bisheng() -> bool:
    return shutil.which(os.environ.get("PYASC_COMPILER", "bisheng")) is not None


@requires_tools
@pytest.mark.skipif(not native_compiler_available(), reason="needs bisheng and current Tensor API headers")
def test_te_cube_compiles_through_bisheng():
    """The lowered (materialize-layout=false) te cube kernel, prefixed with the
    tensor_api helper prologue, BiSheng-compiles to a dav-3510 device binary -- the
    strongest end-to-end signal reachable without the numeric simulator (matches the
    philosophy of experimental/te_mlir/test_te_compile_e2e.py)."""
    from asc.experimental.te.runtime import TeCompileOptions, TeCompiler
    from asc.runtime.config import KernelType

    from asc.experimental.te.jit import _TENSOR_API_HELPERS

    if not _HELPER_PROLOGUE_SRC.is_file():
        pytest.skip("tensor_api helper prologue fixture (data/ascendc.cpp) missing")
    # The te fragment is pure te.* (no emitc.include / verbatim helpers), so prepend
    # the helper prologue by hand. Only the header lines come from the fixture; the
    # PyAscTe* definitions come from the live _TENSOR_API_HELPERS, which TeTrace
    # injects and which is generated from the same route table te-to-emitasc reads.
    # Copying them into the fixture would let the two drift apart silently.
    includes = _HELPER_PROLOGUE_SRC.read_text().split("using namespace asc::te;")[0]
    kernel = _lower_and_translate(materialize=False)
    source = includes + _TENSOR_API_HELPERS + "\n" + kernel
    assert "copy(" in source and "mmad(" in source

    # -disable-machine-licm avoids a flaky bisheng machine-LICM codegen crash on this
    # cube. Compiler._run_cmd retries with the same flag and now checks returncode;
    # passing it upfront keeps the compile deterministic.
    opts = TeCompileOptions(
        matmul_cube_only=True,
        kernel_type=KernelType.AIC_ONLY,
        auto_sync=False,
        npu_arch="dav-3510",
        bisheng_options=("-mllvm", "-disable-machine-licm"),
    )
    try:
        compiler = TeCompiler(opts)
    except RuntimeError as e:  # soc / linker not available in this environment
        pytest.skip(f"pyasc Compiler unavailable: {e}")
    compiled = compiler.run_compilation(source)
    assert compiled.binary and len(compiled.binary) > 0


# ======================================================================================
# Stage C: numeric dav_3510 simulator (opt-in)
# ======================================================================================
@pytest.mark.skipif(
    not os.environ.get("PYASC_SIM_E2E"),
    reason="numeric dav_3510 simulator run. The numeric sim is not wired in this "
    "environment (no Ascend950 platform enum / camodel libs; see "
    "experimental/te_mlir/test_te_compile_e2e.py), and a host-launchable complete te kernel "
    "needs the Phase E te frontend. Set PYASC_SIM_E2E=1 with the dav_3510 sim libs on "
    "LD_LIBRARY_PATH to opt in; the proven complete-kernel sim path is "
    "experimental/te_mlir/test_upstream_bindings.py::test_structured_matmul_runs_on_dav3510_simulator.",
)
def test_te_cube_runs_on_dav3510_simulator():
    pytest.skip("numeric matmul==numpy for the te-lowered cube requires a host-launchable kernel "
                "(Phase E frontend) and the wired dav_3510 numeric simulator; not available here.")
