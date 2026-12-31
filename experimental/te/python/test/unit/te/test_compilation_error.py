# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""TE-path compile failures raise ``te.CompilationError``; language-only does not.

Mocks the compiler. Does not require BiSheng or a device.
"""

from unittest.mock import MagicMock

import pytest

from asc.experimental import te
from asc.runtime.jit import JITFunction
from asc.experimental.te.runtime import TeCompileOptions, TeJITFunction, _reraise_te_compile_failure


def _te_kernel(a):
    layout = te.make_nd_ext_layout(8, 8)
    return layout


def _language_kernel(x):
    return x


class _MissingBisheng:

    def __init__(self, options):
        raise RuntimeError("Compiler executable is not found, check PYASC_COMPILER environment variable")


class _FailingInprocess:

    def __init__(self, options):
        pass

    def run(self, mod, name):
        raise RuntimeError("compile failed")


def test_te_path_missing_bisheng_raises_compilation_error():
    jf = TeJITFunction(_te_kernel)
    jf.compiler = _MissingBisheng
    with pytest.raises(te.CompilationError, match="Compiler executable is not found") as exc:
        jf._run_compiler(MagicMock(), TeCompileOptions())
    assert isinstance(exc.value.__cause__, RuntimeError)


def test_te_path_run_inprocess_raises_compilation_error():
    jf = TeJITFunction(_te_kernel)
    jf.compiler = _FailingInprocess
    with pytest.raises(te.CompilationError, match="compile failed") as exc:
        jf._run_compiler(MagicMock(), TeCompileOptions())
    assert isinstance(exc.value.__cause__, RuntimeError)


def test_te_codegen_runtime_error_raises_compilation_error(monkeypatch):
    from asc.codegen.function_visitor import CodegenOptions
    from asc.codegen.specialization import Specialization

    jf = TeJITFunction(_te_kernel)
    monkeypatch.setattr(
        jf, "_run_codegen_te_native", lambda spec, options, npu_arch=None:
        (_ for _ in ()).throw(RuntimeError("te-to-emitasc lowering failed verify()")))
    with pytest.raises(te.CompilationError, match="te-to-emitasc lowering failed verify") as exc:
        jf._run_codegen(Specialization({}, {}), CodegenOptions())
    assert isinstance(exc.value.__cause__, RuntimeError)


def test_language_path_compile_failure_stays_runtime_error():
    jf = JITFunction(_language_kernel)
    jf.compiler = _MissingBisheng
    with pytest.raises(RuntimeError, match="Compiler executable is not found"):
        jf._run_compiler(MagicMock(), TeCompileOptions())


def test_compilation_error_is_tensor_api_error_not_runtime_error():
    assert issubclass(te.CompilationError, te.TensorAPIError)
    assert not issubclass(te.CompilationError, RuntimeError)


def test_te_codegen_not_implemented_stays_not_implemented(monkeypatch):
    from asc.codegen.function_visitor import CodegenOptions
    from asc.codegen.specialization import Specialization

    jf = TeJITFunction(_te_kernel)
    monkeypatch.setattr(
        jf, "_run_codegen_te_native", lambda spec, options, npu_arch=None:
        (_ for _ in ()).throw(NotImplementedError("float64 kernel argument")))
    with pytest.raises(NotImplementedError, match="float64 kernel argument"):
        jf._run_codegen(Specialization({}, {}), CodegenOptions())


def test_te_path_mlir_error_raises_compilation_error():

    class MLIRError(Exception):
        pass

    class _FailingMlir:

        def __init__(self, options):
            pass

        def run(self, mod, name):
            raise MLIRError("pass failed")

    jf = TeJITFunction(_te_kernel)
    jf.compiler = _FailingMlir
    with pytest.raises(te.CompilationError, match="pass failed") as exc:
        jf._run_compiler(MagicMock(), TeCompileOptions())
    assert type(exc.value.__cause__).__name__ == "MLIRError"


def test_reraise_keeps_unrelated_exceptions():
    with pytest.raises(ValueError, match="not a compile failure"):
        _reraise_te_compile_failure(ValueError("not a compile failure"))
