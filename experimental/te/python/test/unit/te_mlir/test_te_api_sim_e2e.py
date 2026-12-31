# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Simulation-mode end-to-end coverage for the public Tensor API surface.

Compile path always runs when MLIR + bisheng are present (``PYASC_DRY_RUN=1``).
Numeric dav-3510 simulation is opt-in via ``PYASC_SIM_E2E=1``.
"""
import os
import re
import shutil

import pytest
from _toolchain import native_compiler_available

import asc
import asc.experimental.te
from asc.experimental import te as _te
from asc.language.core.dtype import half
from asc.runtime.config import KernelType

_OPTS = dict(
    always_compile=True,
    matmul_cube_only=True,
    kernel_type=KernelType.AIC_ONLY,
    auto_sync=False,
    npu_arch="dav-3510",
)
_AIV_OPTS = {**_OPTS, "matmul_cube_only": False, "kernel_type": KernelType.AIV_ONLY}


def _libpyasc_available() -> bool:
    try:
        from asc._C import ir
        from asc._C.libpyasc import te

        ctx = ir.Context()
        ir.load_dialects(ctx)
        te.ir.load_dialects(ctx)
        return True
    except Exception:
        return False


def _have_bisheng() -> bool:
    return shutil.which(os.environ.get("PYASC_COMPILER", "bisheng")) is not None


pytestmark = pytest.mark.skipif(
    not (_libpyasc_available() and native_compiler_available()),
    reason="needs asc._C / libpyasc, bisheng, and current Tensor API headers",
)

_SIM_ENABLED = bool(os.environ.get("PYASC_SIM_E2E"))
requires_sim = pytest.mark.skipif(
    not _SIM_ENABLED,
    reason="numeric dav_3510 simulator run; set PYASC_SIM_E2E=1 with the dav_3510 sim libs + "
    "$LLVM_INSTALL_PREFIX/lib on LD_LIBRARY_PATH before the interpreter starts",
)


def _surface_gemm(a: asc.GlobalAddress, b: asc.GlobalAddress, c: asc.GlobalAddress):
    """16x16x16 GEMM exercising the core public action surface."""
    te = asc.experimental.te
    tile = 16
    half = te.as_dtype("f16")
    gm_a = te.make_tensor(te.make_ptr(half, engine=te.AddressSpace.gm, addr=a), te.make_nd_ext_layout(tile, tile))
    gm_b = te.make_tensor(te.make_mem_ptr(b), te.make_nd_ext_layout(tile, tile))
    gm_c = te.make_tensor(te.make_mem_ptr(c), te.make_nd_ext_layout(tile, tile))
    l1_a = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l1, dtype=te.f16, offset=0),
                          te.make_nz_layout(tile, tile, dtype=te.f16))
    l1_b = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l1, dtype=te.f16, offset=tile * tile * 2),
                          te.make_nz_layout(tile, tile, dtype=te.f16))
    l0_a = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l0a, dtype=te.f16, offset=0),
                          te.make_nz_layout(tile, tile, dtype=te.f16))
    l0_b = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l0b, dtype=te.f16, offset=0),
                          te.make_zn_layout(tile, tile, dtype=te.f16))
    l0_c = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l0c, dtype=te.f32, offset=0),
                          te.make_l0c_layout(tile, tile, dtype=te.f32))
    te.data_copy_gm2l1(l1_a, gm_a)
    te.copy(te.make_copy(te.CopyGM2L1()), l1_b, gm_b)
    asc.experimental.te.set_flag(asc.HardEvent.MTE2_MTE1, 0)
    asc.experimental.te.wait_flag(asc.HardEvent.MTE2_MTE1, 0)
    te.load_data(l0_a, l1_a)
    te.copy(te.CopyL12L0B(), l0_b, l1_b)
    asc.experimental.te.set_flag(asc.HardEvent.MTE1_M, 0)
    asc.experimental.te.wait_flag(asc.HardEvent.MTE1_M, 0)
    te.mmad(te.make_mmad(te.MmadOperation()), l0_c, l0_a, l0_b, params=te.MmadParams(tile, tile, tile, 0, True))
    asc.experimental.te.set_flag(asc.HardEvent.M_FIX, 0)
    asc.experimental.te.wait_flag(asc.HardEvent.M_FIX, 0)
    te.fixpipe(gm_c, l0_c)


def _implicit_copy_gemm(a: asc.GlobalAddress, b: asc.GlobalAddress, c: asc.GlobalAddress):
    """The surface GEMM written with CANN 9.3.0's implicit-atom ``copy(dst, src)``.

    Every copy that ``_surface_gemm`` spells with an explicit atom is left to
    the route table here, so running this against the same golden is what shows
    the inferred atoms are the ones the explicit form would have named.
    """
    te = asc.experimental.te
    tile = 16
    gm_a = te.make_tensor(te.make_mem_ptr(a), te.make_nd_ext_layout(tile, tile))
    gm_b = te.make_tensor(te.make_mem_ptr(b), te.make_nd_ext_layout(tile, tile))
    gm_c = te.make_tensor(te.make_mem_ptr(c), te.make_nd_ext_layout(tile, tile))
    l1_a = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l1, dtype=te.f16, offset=0),
                          te.make_nz_layout(tile, tile, dtype=te.f16))
    l1_b = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l1, dtype=te.f16, offset=tile * tile * 2),
                          te.make_nz_layout(tile, tile, dtype=te.f16))
    l0_a = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l0a, dtype=te.f16, offset=0),
                          te.make_nz_layout(tile, tile, dtype=te.f16))
    l0_b = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l0b, dtype=te.f16, offset=0),
                          te.make_zn_layout(tile, tile, dtype=te.f16))
    l0_c = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l0c, dtype=te.f32, offset=0),
                          te.make_l0c_layout(tile, tile, dtype=te.f32))
    te.copy(l1_a, gm_a)
    te.copy(l1_b, gm_b)
    asc.experimental.te.set_flag(asc.HardEvent.MTE2_MTE1, 0)
    asc.experimental.te.wait_flag(asc.HardEvent.MTE2_MTE1, 0)
    te.copy(l0_a, l1_a)
    te.copy(l0_b, l1_b)
    asc.experimental.te.set_flag(asc.HardEvent.MTE1_M, 0)
    asc.experimental.te.wait_flag(asc.HardEvent.MTE1_M, 0)
    te.mmad(te.make_mmad(te.MmadOperation()), l0_c, l0_a, l0_b, params=te.MmadParams(tile, tile, tile, 0, True))
    asc.experimental.te.set_flag(asc.HardEvent.M_FIX, 0)
    asc.experimental.te.wait_flag(asc.HardEvent.M_FIX, 0)
    te.fixpipe(gm_c, l0_c)


def _region_copy_kernel(a: asc.GlobalAddress, c: asc.GlobalAddress):
    """Move a (4, 4) sub-region of an 8x8 tile through UB, leaving the rest alone.

    Exercises CANN 9.3.0's region copy on both routes it uses, so a wrong
    coordinate, shape or argument order shows up as a wrong rectangle.
    """
    te = asc.experimental.te
    gm_src = te.make_tensor(te.make_mem_ptr(a), te.make_nd_ext_layout(8, 8))
    gm_dst = te.make_tensor(te.make_mem_ptr(c), te.make_nd_ext_layout(8, 8))
    ub = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.ub, dtype=te.f16, offset=0), te.make_nd_ext_layout(8, 8))
    te.copy(te.make_copy(te.CopyGM2UB()), ub, gm_src, (0, 0), te.zero_coord, (4, 4))
    te.copy(te.make_copy(te.CopyUB2GM()), gm_dst, ub, (0, 0), (0, 0), (4, 4))


def _vector_and_l0c_paths(a: asc.GlobalAddress):
    te = asc.experimental.te
    gm = te.make_tensor(te.make_mem_ptr(a), te.make_nd_ext_layout(16, 16))
    ub_src = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.ub, dtype=te.f16, offset=0),
                            te.make_nd_ext_layout(16, 16))
    ub_dst = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.ub, dtype=te.f16, offset=512),
                            te.make_nd_ext_layout(16, 16))
    l1_nd = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l1, dtype=te.f16, offset=0),
                           te.make_nd_ext_layout(16, 16))
    l1_nz = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l1, dtype=te.f16, offset=1024),
                           te.make_nz_layout(16, 16, dtype=te.f16))
    l0c = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l0c, dtype=te.f32, offset=0),
                         te.make_l0c_layout(16, 16, dtype=te.f32))
    te.copy(te.CopyGM2UB(), ub_src, gm)
    te.copy(te.CopyUB2UB(), ub_dst, ub_src)
    te.copy(te.CopyUB2L1(), l1_nd, ub_dst)
    te.copy(te.CopyL12UB(), ub_src, l1_nd)
    te.copy(te.CopyUB2GM(), gm, ub_src)
    te.copy(te.CopyL0C2L1(), l1_nz, l0c, te.FixpipeParams(0, False))


def _advanced_and_slice(a: asc.GlobalAddress):
    te = asc.experimental.te
    gm = te.make_tensor(te.make_mem_ptr(a), te.make_nd_ext_layout(32, 16))
    tile = te.slice_(gm, te.make_coord(0, 0), te.make_shape(16, 16))
    first = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l1, dtype=te.f16, offset=0),
                           te.make_nz_layout(16, 16, dtype=te.f16))
    second = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l1, dtype=te.f16, offset=512),
                            te.make_nz_layout(16, 16, dtype=te.f16))
    t0 = te.advanced.copy(te.CopyGM2L1(), first, tile)
    t1 = te.advanced.copy(te.CopyGM2L1(), second, tile)
    te.advanced.wait(te.advanced.join(t0, t1))


def _algebra_host_then_kernel(a: asc.GlobalAddress, b: asc.GlobalAddress, c: asc.GlobalAddress):
    te = asc.experimental.te
    block = te.make_pattern_layout("ND", te.LayoutTrait("half", c0=16), (16, 16), (16, 1))
    nz = te.blocked_product(block, te.make_layout((1, 1), stride=(1, 1)))
    zn = te.make_zn_layout(16, 16, dtype="half")
    gm_a = te.make_tensor(te.make_mem_ptr(a), te.make_nd_ext_layout(16, 16))
    gm_b = te.make_tensor(te.make_mem_ptr(b), te.make_nd_ext_layout(16, 16))
    gm_c = te.make_tensor(te.make_mem_ptr(c), te.make_nd_ext_layout(16, 16))
    l1_a = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l1, dtype="half", offset=0), nz)
    l1_b = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l1, dtype="half", offset=512),
                          te.make_nz_layout(16, 16, dtype="half"))
    l0_a = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l0a, dtype="half", offset=0), nz)
    l0_b = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l0b, dtype="half", offset=0), zn)
    l0_c = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l0c, dtype="float", offset=0),
                          te.make_l0c_layout(16, 16, dtype="f32"))
    te.copy(te.CopyGM2L1(), l1_a, gm_a)
    te.copy(te.CopyGM2L1(), l1_b, gm_b)
    asc.experimental.te.set_flag(asc.HardEvent.MTE2_MTE1, 0)
    asc.experimental.te.wait_flag(asc.HardEvent.MTE2_MTE1, 0)
    te.load_data(l0_a, l1_a)
    te.copy(te.CopyL12L0B(), l0_b, l1_b)
    asc.experimental.te.set_flag(asc.HardEvent.MTE1_M, 0)
    asc.experimental.te.wait_flag(asc.HardEvent.MTE1_M, 0)
    te.mmad(te.MmadOperation(), l0_c, l0_a, l0_b, params=te.MmadParams(16, 16, 16, 0, True))
    asc.experimental.te.set_flag(asc.HardEvent.M_FIX, 0)
    asc.experimental.te.wait_flag(asc.HardEvent.M_FIX, 0)
    te.fixpipe(gm_c, l0_c)


def _compile(fn, tmp_path, args, options=None):
    os.environ["PYASC_DRY_RUN"] = "1"
    os.environ["PYASC_DUMP_PATH"] = str(tmp_path)
    try:
        kernel = asc.jit(**(_OPTS if options is None else options))(fn)
        kernel[1, None](*args)
    finally:
        os.environ.pop("PYASC_DRY_RUN", None)
        os.environ.pop("PYASC_DUMP_PATH", None)
    return (tmp_path / "ascendc.cpp").read_text()


def _compile_decorated(kernel, tmp_path, args):
    """Dump the sample's own ``@asc.jit`` (AIV samples must not be re-wrapped as AIC)."""
    os.environ["PYASC_DRY_RUN"] = "1"
    os.environ["PYASC_DUMP_PATH"] = str(tmp_path)
    try:
        kernel[1, None](*args)
    finally:
        os.environ.pop("PYASC_DRY_RUN", None)
        os.environ.pop("PYASC_DUMP_PATH", None)
    return (tmp_path / "ascendc.cpp").read_text()


# Three routes had no coverage past "the tag reaches te.make_copy": CopyL12FB,
# CopyL12L0ScaleA and CopyL12L0ScaleB. Every other route is exercised by a
# sample or a simulator test. These are the ones whose only precondition is a
# Cube-side copy, so each is taken all the way through bisheng here.
#
# CopyL12L0ScaleB needs its layout_trait dtype pinned: make_nn_layout defaults
# to "fp8" (e8m0), whose MLIR builtin f8E8M0FNU the pinned LLVM/MLIR 19.1.7
# parser rejects (next_work.md item 1). fp8_e4m3fn is on the route's dtype pair
# list and parses on 19.1.7, so it reaches the same helper.
def _l12fb_kernel(a: asc.GlobalAddress):
    te = asc.experimental.te
    # A pattern-tagged frame, not a bare make_layout: the devkit routes
    # copy_l1_to_fixbuf on (nd_ext_layout_ptn, nd_ext_layout_ptn) and falls
    # through to an ignore variant otherwise.
    layout = te.make_nd_ext_layout(8, 16)
    src = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l1, dtype=te.u64, offset=0), layout)
    dst = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.fixbuf, dtype=te.u64, offset=0), layout)
    te.copy(te.CopyL12FB(), dst, src)


def _l12l0scalea_kernel(a: asc.GlobalAddress):
    te = asc.experimental.te
    layout = te.make_zz_layout(16, 16)
    src = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l1, dtype="fp8_e8m0", offset=0), layout)
    dst = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l0scalea, dtype="fp8_e8m0", offset=0), layout)
    te.copy(te.CopyL12L0ScaleA(), dst, src)


def _l12l0scaleb_kernel(a: asc.GlobalAddress):
    te = asc.experimental.te
    layout = te.make_nn_layout(16, 16, dtype="fp8_e8m0")
    src = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l1, dtype="fp8_e8m0", offset=0), layout)
    dst = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l0scaleb, dtype="fp8_e8m0", offset=0), layout)
    te.copy(te.CopyL12L0ScaleB(), dst, src)


def test_l12fb_compiles_through_bisheng(tmp_path):
    """L1 -> FIXBUF had no coverage past the tag reaching te.make_copy.

    It needs a *pattern-tagged* frame: the devkit routes copy_l1_to_fixbuf on
    (nd_ext_layout_ptn, nd_ext_layout_ptn) and (nd_layout_ptn, nd_layout_ptn),
    and falls through to copy_l1_to_fixbuf_ignore for anything else. A bare
    te.make_layout emits no pattern at all, so it lands on the ignore variant -
    whose own static_assert is malformed in 9.3.0
    (`Std::is_same_v<Args..., void>` expands into a two-parameter template),
    so the build fails with "too many template arguments for variable template
    'is_same_v'" rather than with anything that names the missing pattern.
    """
    from asc.runtime.jit import MockTensor

    cpp = _compile(_l12fb_kernel, tmp_path, (MockTensor(half), ))
    assert "PyAscTeMakeCopyL12FB" in cpp
    assert "copy_l1_to_fixbuf" in cpp
    # The action itself, not just the helper definition in the verbatim block.
    assert re.search(r"\bcopy\(.*\)\s*;", cpp), "no copy() call was emitted"


@pytest.mark.parametrize("arch", ["L12L0ScaleA", "L12L0ScaleB"])
def test_l1_to_l0scale_routes_declare_the_dtype_the_device_requires(arch):
    """The MX scale routes carry the MX scale type, spelled as te's own.

    The devkit's copy implementation accepts exactly one payload:

        static_assert(Std::is_one_of_v<tuple<DstElem, DstPtr>,
                                       tuple<__fp8e8m0, __cbuf__ __fp8e8m0>>,
                      "The data type is not supported.")

    and l1_to_l0scalea/copy_impl/instruction.h reinterprets the buffers as
    fp8_e8m0_t*. te's row declared f8E4M3FN instead, which let a caller build a
    tensor pair that passed route validation and then failed inside the
    toolkit. Nothing declared it either way - the comment above the row cited a
    CheckGm2L1ScaleDataType that does not exist in the installed devkit - so the
    implementation is the authority.

    The spelling is !te.fp8_e8m0 rather than the f8E8M0FNU builtin, for the
    same reason hif8 is spelled !te.hif8: upstream carries e8m0 as a builtin
    only from MLIR 20, and this pins 19.1.7. It emits as AscendC fp8_e8m0_t
    either way, which is what the devkit wants.
    """
    from asc.experimental.te._route_data import COPY_ROUTES

    row = next(route for route in COPY_ROUTES if route["arch"] == arch)
    assert tuple(tuple(pair) for pair in row["dtypes"]) == (("!te.fp8_e8m0", "!te.fp8_e8m0"), )


@pytest.mark.parametrize("kernel,location", [
    (_l12l0scalea_kernel, "l0scalea"),
    (_l12l0scaleb_kernel, "l0scaleb"),
])
def test_l1_to_l0scale_routes_compile_through_bisheng(kernel, location, tmp_path):
    """The MX scale routes are reachable now, and this is what says so.

    They were unusable for two independent reasons, both fixed: te had no
    L0ScaleA / L0ScaleB address space, and it declared the payload as
    fp8_e4m3fn where the device accepts only (fp8_e8m0, fp8_e8m0). The second
    was blocked in turn by the toolchain pin, because MLIR carries that type
    only as the builtin f8E8M0FNU and this checkout pins 19.1.7 - so te now
    carries it as its own element type, !te.fp8_e8m0, the way it carries hif8.

    This test replaced two expected-failure tests, one per blocker, each
    written to fail when its blocker lifted. Both did.
    """
    from asc.runtime.jit import MockTensor

    cpp = _compile(kernel, tmp_path, (MockTensor(half), ))
    assert f"location::{location}" in cpp, f"the destination is not location::{location}"
    assert "fp8_e8m0_t" in cpp, "the payload did not emit as fp8_e8m0_t"
    assert re.search(r"\bcopy\(.*\)\s*;", cpp), "no copy() call was emitted"


def test_surface_gemm_compiles_through_bisheng(tmp_path):
    from asc.runtime.jit import MockTensor

    cpp = _compile(_surface_gemm, tmp_path, (MockTensor(half), MockTensor(half), MockTensor(half)))
    assert "copy_gm_to_l1" in cpp or "CopyGM2L1" in cpp or "PyAscTeMakeCopyGM2L1" in cpp
    assert "mmad(" in cpp


def test_unscoped_vector_and_l0c_paths_require_handoff_protocol(tmp_path):
    from asc.runtime.jit import MockTensor

    # The old route-smoke combined AIC and AIV actions without participants.
    # Compiling a stub/no-op path is not evidence that this can execute.
    with pytest.raises(_te.CompilationError, match="use stage.publish inside te.advanced.cube_vector_tile"):
        _compile(_vector_and_l0c_paths, tmp_path, (MockTensor(half), ))


def test_advanced_and_slice_compile(tmp_path):
    from asc.runtime.jit import MockTensor

    cpp = _compile(_advanced_and_slice, tmp_path, (MockTensor(half), ))
    assert "JoinToken" in cpp or "join" in cpp.lower()
    assert "slice" in cpp.lower() or "PyAscTeSlice" in cpp


def test_algebra_host_kernel_compiles(tmp_path):
    from asc.runtime.jit import MockTensor

    cpp = _compile(_algebra_host_then_kernel, tmp_path, (MockTensor(half), MockTensor(half), MockTensor(half)))
    assert "mmad(" in cpp
    assert "make_frame_layout" in cpp


def _print_tensor_kernel(a: asc.GlobalAddress):
    te = asc.experimental.te
    gm = te.make_tensor(te.make_mem_ptr(a), te.make_nd_ext_layout(8, 8))
    ub = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.ub, dtype=te.f16, offset=0), te.make_nd_ext_layout(8, 8))
    te.copy(te.CopyGM2UB(), ub, gm)
    te.print_tensor(gm, desc=1, dump_size=16)
    te.print_tensor(ub, desc=2, dump_size=16)


def test_print_tensor_compiles(tmp_path):
    from asc.runtime.jit import MockTensor

    cpp = _compile(_print_tensor_kernel, tmp_path, (MockTensor(half), ), options=_AIV_OPTS)
    assert "DumpTensor" in cpp
    assert "kernel_operator_dump_tensor_intf.h" in cpp


def _layout_call_kernel(a: asc.GlobalAddress):
    te = asc.experimental.te
    layout = te.make_layout((5, 4), stride=(4, 1))
    idx = asc.experimental.te.get_block_idx()
    te.printf("layout_call static {} dyn {}", layout(2, 3), layout(idx, 3))


def test_layout_call_compiles(tmp_path):
    from asc.runtime.jit import MockTensor

    cpp = _compile(_layout_call_kernel, tmp_path, (MockTensor(half), ))
    assert "layout_call static 11 dyn" in cpp
    assert "%d" in cpp


@requires_sim
def test_surface_gemm_runs_on_dav3510_simulator(tmp_path):
    import numpy as np

    import asc.runtime.config as config

    with _te.capability.use_target_profile(_te.capability.TargetProfile("dav-3510", test_level="simulator")):
        assert _te.capability.is_supported(_te.mmad)
        config.set_platform(config.Backend.Model, None)
        kernel = asc.jit(**{**_OPTS, "always_compile": True})(_surface_gemm)
        rng = np.random.default_rng(1)
        a = rng.integers(-8, 8, size=(16, 16)).astype(np.float16)
        b = rng.integers(-8, 8, size=(16, 16)).astype(np.float16)
        c = np.zeros((16, 16), dtype=np.float16)
        golden = np.matmul(a.astype(np.float32), b.astype(np.float32)).astype(np.float16)
        os.environ["PYASC_DUMP_PATH"] = str(tmp_path)
        try:
            kernel[1, None](a, b, c)
        finally:
            os.environ.pop("PYASC_DUMP_PATH", None)
        np.testing.assert_allclose(c, golden, atol=0, rtol=0)


@requires_sim
def test_implicit_copy_gemm_runs_on_dav3510_simulator(tmp_path):
    import numpy as np

    import asc.runtime.config as config

    with _te.capability.use_target_profile(_te.capability.TargetProfile("dav-3510", test_level="simulator")):
        config.set_platform(config.Backend.Model, None)
        kernel = asc.jit(**{**_OPTS, "always_compile": True})(_implicit_copy_gemm)
        rng = np.random.default_rng(3)
        a = rng.integers(-8, 8, size=(16, 16)).astype(np.float16)
        b = rng.integers(-8, 8, size=(16, 16)).astype(np.float16)
        c = np.zeros((16, 16), dtype=np.float16)
        golden = np.matmul(a.astype(np.float32), b.astype(np.float32)).astype(np.float16)
        os.environ["PYASC_DUMP_PATH"] = str(tmp_path)
        try:
            kernel[1, None](a, b, c)
        finally:
            os.environ.pop("PYASC_DUMP_PATH", None)
        np.testing.assert_allclose(c, golden, atol=0, rtol=0)


@requires_sim
def test_region_copy_moves_only_the_requested_rectangle():
    import numpy as np

    import asc.runtime.config as config

    config.set_platform(config.Backend.Model, None)
    kernel = asc.jit(**{**_AIV_OPTS, "always_compile": True})(_region_copy_kernel)
    src = np.arange(64, dtype=np.float16).reshape(8, 8)
    dst = np.full((8, 8), np.float16(-1), dtype=np.float16)
    kernel[1, None](src, dst)
    expected = np.full((8, 8), np.float16(-1), dtype=np.float16)
    expected[:4, :4] = src[:4, :4]
    np.testing.assert_array_equal(dst, expected)


@requires_sim
def test_algebra_host_kernel_runs_on_dav3510_simulator():
    import numpy as np

    import asc.runtime.config as config

    config.set_platform(config.Backend.Model, None)
    kernel = asc.jit(**{**_OPTS, "always_compile": True})(_algebra_host_then_kernel)
    rng = np.random.default_rng(2)
    a = rng.integers(-8, 8, size=(16, 16)).astype(np.float16)
    b = rng.integers(-8, 8, size=(16, 16)).astype(np.float16)
    c = np.zeros((16, 16), dtype=np.float16)
    golden = np.matmul(a.astype(np.float32), b.astype(np.float32)).astype(np.float16)
    kernel[1, None](a, b, c)
    np.testing.assert_allclose(c, golden, atol=0, rtol=0)


# Action surface covered by valid kernels or explicit invalid-domain diagnostics.
# Listing an API here does not claim numeric coverage for its route.
_E2E_KERNEL_APIS = (
    "copy",
    "make_copy",
    "mmad",
    "make_mmad",
    "data_copy_gm2l1",
    "load_data",
    "fixpipe",
    "make_tensor",
    "make_ptr",
    "make_mem_ptr",
    "make_local_mem_ptr",
    "make_nd_ext_layout",
    "make_nz_layout",
    "make_zn_layout",
    "make_l0c_layout",
    "CopyGM2L1",
    "CopyL12L0B",
    "CopyGM2UB",
    "CopyUB2UB",
    "CopyUB2L1",
    "CopyL12UB",
    "CopyUB2GM",
    "CopyL0C2L1",
    "MmadOperation",
    "MmadParams",
    "FixpipeParams",
    "slice_",
    "make_coord",
    "make_shape",
    "advanced.copy",
    "advanced.join",
    "advanced.wait",
    "blocked_product",
    "make_pattern_layout",
    "f16",
    "as_dtype",
)


def _load_sample(rel, name):
    import importlib.util
    from pathlib import Path

    path = os.fspath(Path(__file__).resolve().parents[4] / "examples" / "tensor_api" / rel)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_layout_algebra_sample_host_and_compile(tmp_path):
    from asc.runtime.jit import MockTensor

    mod = _load_sample("15_layout_algebra_cute_fly/layout_algebra_cute_fly.py", "_sample15")
    nz = mod._demo_host_cute_fly_layout_algebra()
    assert _te.size(nz) == 16 * 16
    cpp = _compile(mod.layout_algebra_gemm.fn, tmp_path, (MockTensor(half), MockTensor(half), MockTensor(half)))
    assert "mmad(" in cpp
    assert "make_frame_layout" in cpp


def test_identity_copy_sample_host_and_compile(tmp_path):
    from asc.runtime.jit import MockTensor

    mod = _load_sample("16_copy_identity_tensor_api/copy_identity_tensor_api.py", "_sample16")
    mod._demo_host_copy_layouts()
    os.environ["PYASC_DRY_RUN"] = "1"
    os.environ["PYASC_DUMP_PATH"] = str(tmp_path)
    try:
        mod.identity_copy[1, None](MockTensor(half), MockTensor(half))
    finally:
        os.environ.pop("PYASC_DRY_RUN", None)
        os.environ.pop("PYASC_DUMP_PATH", None)
    cpp = (tmp_path / "ascendc.cpp").read_text()
    assert "UB2UB" in cpp or "ub2ub" in cpp or "PyAscTeMakeCopyUB2UB" in cpp
    assert "GM2UB" in cpp or "gm2ub" in cpp or "PyAscTeMakeCopyGM2UB" in cpp


@requires_sim
def test_layout_algebra_sample_runs_on_dav3510_simulator():
    import numpy as np

    import asc.runtime.config as config

    mod = _load_sample("15_layout_algebra_cute_fly/layout_algebra_cute_fly.py", "_sample15_sim")
    config.set_platform(config.Backend.Model, None)
    mod._demo_host_cute_fly_layout_algebra()
    rng = np.random.default_rng(5)
    a = rng.integers(-8, 8, size=(16, 16)).astype(np.float16)
    b = rng.integers(-8, 8, size=(16, 16)).astype(np.float16)
    c = np.zeros((16, 16), dtype=np.float16)
    golden = np.matmul(a.astype(np.float32), b.astype(np.float32)).astype(np.float16)
    kernel = asc.jit(**{**_OPTS, "always_compile": True})(mod.layout_algebra_gemm.fn)
    kernel[1, None](a, b, c)
    np.testing.assert_allclose(c, golden, atol=0, rtol=0)


@requires_sim
def test_identity_copy_sample_runs_on_dav3510_simulator():
    import numpy as np

    import asc.runtime.config as config

    mod = _load_sample("16_copy_identity_tensor_api/copy_identity_tensor_api.py", "_sample16_sim")
    config.set_platform(config.Backend.Model, None)
    src = np.arange(16 * 16, dtype=np.int16).astype(np.float16).reshape(16, 16)
    dst = np.zeros((16, 16), dtype=np.float16)
    mod.identity_copy[1, None](src, dst)
    np.testing.assert_array_equal(dst, src)


def test_vector_roundtrip_sample_host_and_compile(tmp_path):
    from asc.runtime.jit import MockTensor

    mod = _load_sample("17_vector_roundtrip_tensor_api/vector_roundtrip_tensor_api.py", "_sample17")
    mod._demo_host_roundtrip_layouts()
    cpp = _compile(mod.gemm_relu.fn, tmp_path, (MockTensor(half), MockTensor(half), MockTensor(half)))
    assert "mmad(" in cpp
    assert "enableRelu = true" in cpp or "enable_relu" in cpp or "RELU" in cpp


def test_mlp_two_layer_sample_host_and_compile(tmp_path):
    from asc.runtime.jit import MockTensor

    mod = _load_sample("18_mlp_two_layer_tensor_api/mlp_two_layer_tensor_api.py", "_sample18")
    args = (MockTensor(half), MockTensor(half), MockTensor(half))
    cpp1 = _compile(mod.mlp_fc1_relu.fn, tmp_path, args)
    assert "mmad(" in cpp1
    cpp2 = _compile(mod.mlp_fc2.fn, tmp_path, args)
    assert "mmad(" in cpp2


@requires_sim
def test_vector_roundtrip_sample_runs_on_dav3510_simulator():
    import numpy as np

    import asc.runtime.config as config

    mod = _load_sample("17_vector_roundtrip_tensor_api/vector_roundtrip_tensor_api.py", "_sample17_sim")
    config.set_platform(config.Backend.Model, None)
    rng = np.random.default_rng(17)
    x = rng.integers(-8, 8, size=(16, 16)).astype(np.float16)
    w = rng.integers(-8, 8, size=(16, 16)).astype(np.float16)
    y = np.zeros((16, 16), dtype=np.float16)
    kernel = asc.jit(**{**_OPTS, "always_compile": True})(mod.gemm_relu.fn)
    kernel[1, None](x, w, y)
    np.testing.assert_allclose(y, mod._golden(x, w), atol=1e-3, rtol=1e-3)


@requires_sim
def test_mlp_two_layer_sample_runs_on_dav3510_simulator():
    import numpy as np

    import asc.runtime.config as config

    mod = _load_sample("18_mlp_two_layer_tensor_api/mlp_two_layer_tensor_api.py", "_sample18_sim")
    config.set_platform(config.Backend.Model, None)
    rng = np.random.default_rng(18)
    x = rng.integers(-8, 8, size=(16, 16)).astype(np.float16)
    w1 = rng.integers(-8, 8, size=(16, 16)).astype(np.float16)
    w2 = rng.integers(-8, 8, size=(16, 16)).astype(np.float16)
    hidden = np.zeros((16, 16), dtype=np.float16)
    y = np.zeros((16, 16), dtype=np.float16)
    kernel1 = asc.jit(**{**_OPTS, "always_compile": True})(mod.mlp_fc1_relu.fn)
    kernel2 = asc.jit(**{**_OPTS, "always_compile": True})(mod.mlp_fc2.fn)
    kernel1[1, None](x, w1, hidden)
    kernel2[1, None](hidden, w2, y)
    np.testing.assert_allclose(y, mod._golden(x, w1, w2), atol=1e-3, rtol=1e-3)


def test_l1_ub_roundtrip_sample_host_and_compile(tmp_path):
    from asc.language.core.dtype import float32
    from asc.runtime.jit import MockTensor

    mod = _load_sample("19_l1_ub_roundtrip_tensor_api/l1_ub_roundtrip_tensor_api.py", "_sample19")
    mod._demo_host_l1_ub_layouts()
    cpp = _compile_decorated(mod.l1_ub_roundtrip, tmp_path, (MockTensor(float32), MockTensor(float32)))
    assert "PyAscTeMixedPublishL1<3>" in cpp
    ir = (tmp_path / "codegen.mlir").read_text()
    assert "ascendc.if_aic" in ir and "ascendc.if_aiv" in ir
    assert 'asc.te_mixed_protocol = "cube_vector_epilogue_v1"' in ir


def test_l0c_to_ub_sample_host_and_compile(tmp_path):
    from asc.runtime.jit import MockTensor

    mod = _load_sample("20_l0c_to_ub_tensor_api/l0c_to_ub_tensor_api.py", "_sample20")
    cpp = _compile(mod.gemm_l0c_to_ub.fn, tmp_path, (MockTensor(half), MockTensor(half), MockTensor(half)))
    assert "mmad(" in cpp
    # A bare AIC fixpipe into AIV-owned UB has no consumer or handoff protocol.
    with pytest.raises(_te.CompilationError, match="use stage.publish inside te.advanced.cube_vector_tile"):
        _compile(mod.l0c_to_ub_scratch.fn, tmp_path, (MockTensor(half), ))
    cpp_l1 = _compile(mod.l0c_to_l1_scratch.fn, tmp_path, (MockTensor(half), ))
    assert "L0C2L1" in cpp_l1 or "l0c_to_l1" in cpp_l1 or "PyAscTeMakeCopyL0C2L1" in cpp_l1


def test_print_tensor_sample_host_and_compile(tmp_path):
    from asc.runtime.jit import MockTensor

    mod = _load_sample("21_print_tensor_api/print_tensor_api.py", "_sample21")
    mod._demo_host_print_and_layout_call()
    cpp = _compile_decorated(mod.print_and_copy, tmp_path, (MockTensor(half), MockTensor(half)))
    assert "DumpTensor" in cpp
    assert "layout_call static" in cpp


def test_advanced_tokens_sample_host_and_compile(tmp_path):
    from asc.runtime.jit import MockTensor

    mod = _load_sample("22_advanced_tokens_tensor_api/advanced_tokens_tensor_api.py", "_sample22")
    cpp = _compile(mod.advanced_token_gemm.fn, tmp_path, (MockTensor(half), MockTensor(half), MockTensor(half)))
    assert "JoinToken" in cpp or "join" in cpp.lower()
    assert "mmad(" in cpp


def test_bf16_matmul_sample_host_and_compile(tmp_path):
    from asc.language.core.dtype import bfloat16, float32
    from asc.runtime.jit import MockTensor

    mod = _load_sample("23_matmul_bf16_tensor_api/matmul_bf16_tensor_api.py", "_sample23")
    cpp = _compile(mod.matmul_bf16.fn, tmp_path, (MockTensor(bfloat16), MockTensor(bfloat16), MockTensor(float32)))
    assert "mmad(" in cpp
    assert "bfloat16" in cpp or "bf16" in cpp


def test_host_factories_sample_host_and_compile(tmp_path):
    from asc.runtime.jit import MockTensor

    mod = _load_sample("24_host_factories_tensor_api/host_factories_tensor_api.py", "_sample24")
    mod._demo_host_destkit_factories()
    cpp = _compile_decorated(mod.host_factory_identity, tmp_path, (MockTensor(half), MockTensor(half)))
    assert "UB2UB" in cpp or "ub2ub" in cpp or "PyAscTeMakeCopyUB2UB" in cpp
    assert "GM2UB" in cpp or "gm2ub" in cpp or "PyAscTeMakeCopyGM2UB" in cpp


@requires_sim
def test_l1_ub_roundtrip_sample_runs_on_dav3510_simulator():
    import numpy as np

    import asc.runtime.config as config

    mod = _load_sample("19_l1_ub_roundtrip_tensor_api/l1_ub_roundtrip_tensor_api.py", "_sample19_sim")
    config.set_platform(config.Backend.Model, config.Platform.Ascend950PR_9599)
    src = (np.arange(32 * 32, dtype=np.float32) / 8 - 19).reshape(32, 32)
    dst = np.full((32, 32), -91, dtype=np.float32)
    mod.l1_ub_roundtrip[1, None](src, dst)
    np.testing.assert_array_equal(dst, src)


@requires_sim
def test_sample20_gm_reference_runs_on_dav3510_simulator():
    import numpy as np

    import asc.runtime.config as config

    mod = _load_sample("20_l0c_to_ub_tensor_api/l0c_to_ub_tensor_api.py", "_sample20_sim")
    config.set_platform(config.Backend.Model, None)
    rng = np.random.default_rng(20)
    a = rng.integers(-8, 8, size=(16, 16)).astype(np.float16)
    b = rng.integers(-8, 8, size=(16, 16)).astype(np.float16)
    c = np.zeros((16, 16), dtype=np.float16)
    kernel = asc.jit(**{**_OPTS, "always_compile": True})(mod.gemm_l0c_to_ub.fn)
    kernel[1, None](a, b, c)
    np.testing.assert_allclose(c, mod._golden(a, b), atol=1e-3, rtol=1e-3)


@requires_sim
def test_advanced_tokens_sample_runs_on_dav3510_simulator():
    import numpy as np

    import asc.runtime.config as config

    mod = _load_sample("22_advanced_tokens_tensor_api/advanced_tokens_tensor_api.py", "_sample22_sim")
    config.set_platform(config.Backend.Model, None)
    rng = np.random.default_rng(22)
    a = rng.integers(-8, 8, size=(16, 16)).astype(np.float16)
    b = rng.integers(-8, 8, size=(16, 16)).astype(np.float16)
    c = np.zeros((16, 16), dtype=np.float16)
    kernel = asc.jit(**{**_OPTS, "always_compile": True})(mod.advanced_token_gemm.fn)
    kernel[1, None](a, b, c)
    np.testing.assert_allclose(c, mod._golden(a, b), atol=1e-3, rtol=1e-3)


@requires_sim
def test_print_tensor_sample_runs_on_dav3510_simulator():
    import numpy as np

    import asc.runtime.config as config

    mod = _load_sample("21_print_tensor_api/print_tensor_api.py", "_sample21_sim")
    config.set_platform(config.Backend.Model, None)
    src = np.arange(16 * 16, dtype=np.int16).astype(np.float16).reshape(16, 16)
    dst = np.zeros((16, 16), dtype=np.float16)
    mod.print_and_copy[1, None](src, dst)
    np.testing.assert_array_equal(dst, src)


@requires_sim
def test_bf16_matmul_sample_runs_on_dav3510_simulator():
    import asc.runtime.config as config

    mod = _load_sample("23_matmul_bf16_tensor_api/matmul_bf16_tensor_api.py", "_sample23_sim")
    config.set_platform(config.Backend.Model, None)
    mod._run_model_backend()


@requires_sim
def test_host_factories_sample_runs_on_dav3510_simulator():
    import numpy as np

    import asc.runtime.config as config

    mod = _load_sample("24_host_factories_tensor_api/host_factories_tensor_api.py", "_sample24_sim")
    config.set_platform(config.Backend.Model, None)
    src = np.arange(16 * 16, dtype=np.int16).astype(np.float16).reshape(16, 16)
    dst = np.full((16, 16), -91, dtype=np.float16)
    mod.host_factory_identity[1, None](src, dst)
    np.testing.assert_array_equal(dst, src)


def test_compile_and_diagnostic_kernels_name_the_action_surface():
    sources = (_surface_gemm.__code__.co_names + _vector_and_l0c_paths.__code__.co_names +
               _advanced_and_slice.__code__.co_names + _algebra_host_then_kernel.__code__.co_names)
    text = " ".join(sources)
    missing = [name.split(".")[-1] for name in _E2E_KERNEL_APIS if name.split(".")[-1] not in text]
    assert not missing, f"e2e kernels no longer mention {missing}"
