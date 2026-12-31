# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

from pathlib import Path

import pytest

from asc.runtime.compiler import CompilationTarget
from asc.runtime.config import CompilationArch, KernelType, Platform
from asc.experimental.te.runtime import TeCompileOptions, TeCompiler, resolve_npu_arch


def test_resolve_npu_arch_prefers_explicit():
    opts = TeCompileOptions(npu_arch="dav-3510", compilation_arch=CompilationArch.C220)
    assert resolve_npu_arch(opts) == "dav-3510"


def test_resolve_npu_arch_maps_c310_option():
    assert resolve_npu_arch(TeCompileOptions(compilation_arch=CompilationArch.C310)) == "dav-3510"
    assert resolve_npu_arch(TeCompileOptions(compilation_arch=CompilationArch.C220)) is None


def test_aiv_keeps_vec_isa_when_npu_arch_is_dav3510():
    compiler = TeCompiler.__new__(TeCompiler)
    compiler.arch = CompilationArch.C220
    compiler.compiler = "bisheng"
    compiler.enable_debug = False
    compiler.options = TeCompileOptions(kernel_type=KernelType.AIV_ONLY, npu_arch="dav-3510")
    target = compiler._compilation_target()
    language = CompilationTarget.get(KernelType.AIV_ONLY, CompilationArch.C310)
    assert target.common_arch == language.common_arch == "dav-c310-vec"
    cmd = compiler._get_compiler_cmd(target.common_arch, Path("input.cce"), Path("out.o"), [])
    assert "--cce-aicore-arch=dav-c310-vec" in cmd
    assert "--npu-arch=dav-3510" in cmd
    assert any(flag.startswith("-fcce-vf-vl=") for flag in cmd)


def test_aic_still_uses_npu_arch_dav3510():
    compiler = TeCompiler.__new__(TeCompiler)
    compiler.arch = CompilationArch.C310
    compiler.options = TeCompileOptions(kernel_type=KernelType.AIC_ONLY, npu_arch="dav-3510")
    target = compiler._compilation_target()
    assert target.common_arch == "dav-3510"


def test_resolve_npu_arch_infers_c310_from_soc(monkeypatch):
    monkeypatch.setattr("asc.runtime.config.rt.get_soc_version", lambda: Platform.Ascend950PR_9589)
    assert resolve_npu_arch(TeCompileOptions()) == "dav-3510"


def test_preprocess_module_reraises_ir_errors():
    from asc._C import ir

    compiler = TeCompiler.__new__(TeCompiler)
    compiler.arch = CompilationArch.C220
    compiler.soc_version = Platform.Ascend910B1
    compiler.options = TeCompileOptions()

    ctx = ir.Context()
    ir.load_dialects(ctx)
    real = ir.parse_module("module {}", ctx)

    class _Boom:
        op = real.op

        def set_attr(self, *args, **kwargs):
            raise RuntimeError("attr write failed")

    with pytest.raises(RuntimeError, match="attr write failed"):
        compiler.preprocess_module(_Boom())
