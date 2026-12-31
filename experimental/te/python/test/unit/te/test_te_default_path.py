# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Tensor API kernels default to structured TeTrace + in-process compile.

Covers auto-detect of ``asc.experimental.te`` use, leftover-path removal, and PEP 562
lazy ``import asc`` so a missing ``asc._mlir`` does not break the rest of the package.
"""
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import asc
import pytest
from _toolchain import native_compiler_available

from asc.codegen.function import Function
from asc.codegen.function_visitor import CodegenOptions
from asc.experimental.te.runtime import kernel_uses_tensor_api, uses_inprocess_te_path


def _node(fn):
    return Function.get_function_node(fn)


def test_import_asc_te_module():
    import asc.experimental.te as te_mod
    from asc.experimental import te

    assert te_mod is te
    assert te.make_shape(2, 4) == (2, 4)


def test_detects_asc_te_attribute():

    def kernel(a):
        gm = asc.experimental.te.make_tensor(asc.experimental.te.make_mem_ptr(a),
                                             asc.experimental.te.make_nd_ext_layout(8, 8))
        return gm

    assert kernel_uses_tensor_api(kernel, _node(kernel))


def test_detects_local_te_alias():

    def kernel(a):
        te = asc.experimental.te
        return te.make_nd_ext_layout(8, 8)

    assert kernel_uses_tensor_api(kernel, _node(kernel))


def test_language_kernel_is_not_detected():
    import asc
    from asc.runtime.jit import JITFunction
    from asc.experimental.te.runtime import TeJITFunction

    def add(x, y):
        return x + y

    assert not kernel_uses_tensor_api(add, _node(add))
    assert not uses_inprocess_te_path(CodegenOptions(), add, _node(add))

    @asc.jit
    def language_add(x, y):
        return x + y

    assert isinstance(language_add, JITFunction)
    assert not isinstance(language_add, TeJITFunction)


def test_te_upstream_flag_forces_inprocess_without_te_use():

    def add(x, y):
        return x + y

    assert uses_inprocess_te_path(SimpleNamespace(te_upstream=True), add, _node(add))


def test_auto_detect_selects_inprocess_for_te_kernel():

    def kernel(a):
        return asc.experimental.te.make_nd_ext_layout(8, 8)

    assert uses_inprocess_te_path(CodegenOptions(), kernel, _node(kernel))


def test_leftover_paths_are_removed():
    from asc.experimental.te import jit as te_jit

    te_root = Path(__file__).resolve().parents[4] / "python" / "asc" / "experimental" / "te"
    assert not (te_root / "_upstream.py").exists()
    assert not hasattr(te_jit, "TeValue")
    assert not hasattr(te_jit, "emit_call")
    assert not hasattr(te_jit, "TEVALUE_REMOVAL_DATE")
    src = (te_root / "jit.py").read_text(encoding="utf-8")
    assert "create_emitasc_CallOpaqueOp" not in src
    with pytest.raises(ModuleNotFoundError):
        import asc.experimental.te._upstream  # noqa: F401


def test_import_asc_is_lazy_for_te_and_mlir():
    """``import asc`` must not load ``asc.experimental.te`` or ``asc._mlir`` (PEP 562)."""
    code = textwrap.dedent("""
        import sys
        import asc
        assert "experimental" not in asc.__dict__, sorted(asc.__dict__)
        assert "asc.experimental" not in sys.modules
        assert "asc.experimental.te" not in sys.modules
        assert "asc._mlir" not in sys.modules
        assert hasattr(asc, "jit")
        te = asc.experimental.te
        assert te is not None
        assert "asc.experimental.te" in sys.modules
        assert te.__file__.replace("\\\\", "/").endswith("asc/experimental/te/__init__.py")
        """)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(asc.__file__).resolve().parents[1])
    subprocess.check_call([sys.executable, "-c", code], env=env)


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


def _have_bisheng() -> bool:
    return shutil.which(os.environ.get("PYASC_COMPILER", "bisheng")) is not None


@pytest.mark.skipif(
    not (_libpyasc_available() and native_compiler_available()),
    reason="needs asc._C / libpyasc, bisheng, and current Tensor API headers",
)
def test_te_kernel_without_flag_compiles_inprocess(tmp_path):
    import asc
    from asc.language.core.dtype import half
    from asc.runtime.config import KernelType
    from asc.runtime.jit import MockTensor

    @asc.jit(always_compile=True, matmul_cube_only=True, kernel_type=KernelType.AIC_ONLY, auto_sync=False,
             npu_arch="dav-3510")
    def kernel(a: asc.GlobalAddress):
        te = asc.experimental.te
        gm = te.make_tensor(te.make_mem_ptr(a), te.make_nd_ext_layout(16, 16))
        l1 = te.make_tensor(
            te.make_local_mem_ptr(te.AddressSpace.l1, dtype="half", offset=0),
            te.make_nz_layout(16, 16, dtype="half"),
        )
        te.copy(te.make_copy(te.CopyGM2L1()), l1, gm)

    os.environ["PYASC_DRY_RUN"] = "1"
    os.environ["PYASC_DUMP_PATH"] = str(tmp_path)
    try:
        kernel[1, None](MockTensor(half))
    finally:
        os.environ.pop("PYASC_DRY_RUN", None)
        os.environ.pop("PYASC_DUMP_PATH", None)

    from asc.experimental.te.runtime import TeJITFunction
    assert isinstance(kernel, TeJITFunction)
    assert kernel._te_inprocess is True
    mlir = (tmp_path / "codegen.mlir").read_text()
    assert "call_opaque" in mlir or "MakeMemPtr" in mlir
    assert (tmp_path / "ascendc.cpp").is_file()
