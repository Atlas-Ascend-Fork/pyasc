# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Branch coverage for the ``asc.runtime.te`` Tensor API runtime surface.

Exercises the AST detector edges, compiler-option branch matrix, and launch
argument helpers that the end-to-end suites only touch on their happy paths.
"""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import asc
from asc.codegen.function import Function
from asc.codegen.function_visitor import CodegenOptions
from asc.runtime.config import CompilationArch, KernelType, Platform
from asc.experimental.te.runtime import (
    TeCompileOptions,
    TeCompiler,
    _is_array_like,
    _is_implicit_te_tensor,
    _is_mock_tensor,
    _is_te_tensor_annotation,
    annotate_te_execution_domains,
    kernel_uses_tensor_api,
    resolve_npu_arch,
    select_te_jit,
    uses_inprocess_te_path,
)

# Module-level binding target for the global-reference detector test.
_GLOBAL_TE_REF = None

# ----------------------------------------------------------------------------------
# kernel_uses_tensor_api / uses_inprocess_te_path / select_te_jit
# ----------------------------------------------------------------------------------


def _uses_te(fn):
    return kernel_uses_tensor_api(fn, Function.get_function_node(fn))


def test_ast_detector_plain_function_is_negative():

    def k(a):
        return a + 1

    assert not _uses_te(k)


def test_ast_detector_attribute_use():

    def k(a):
        return asc.experimental.te.make_layout((4, 4))

    assert _uses_te(k)


def test_ast_detector_from_import():

    def k(a):
        from asc.experimental import te as te_local
        return te_local.make_layout((4, 4))

    assert _uses_te(k)


def test_ast_detector_plain_import():

    def k(a):
        import asc.experimental.te
        return asc.experimental.te.make_layout((4, 4))

    assert _uses_te(k)


def test_ast_detector_from_import_te_module():

    def k(a):
        from asc.experimental.te import make_layout
        return make_layout((4, 4))

    assert _uses_te(k)


def test_ast_detector_assigned_local():

    def k(a):
        t = asc.experimental.te
        return t.make_layout((4, 4))

    assert _uses_te(k)


def test_ast_detector_global_bound_to_te_module():
    import asc.experimental.te as te_mod

    def k(a):
        return _GLOBAL_TE_REF.make_layout((4, 4))

    globals()["_GLOBAL_TE_REF"] = te_mod
    try:
        assert _uses_te(k)
    finally:
        globals()["_GLOBAL_TE_REF"] = None


def test_ast_detector_unrelated_import_is_negative():

    def k(a):
        import os.path
        return os.path.join("a", "b")

    assert not _uses_te(k)


def test_ast_detector_unrelated_from_import_is_negative():

    def k(a):
        from os.path import join
        return join("a", "b")

    assert not _uses_te(k)


def test_uses_inprocess_te_path_flag_wins():

    def k(a):
        return a

    node = Function.get_function_node(k)
    assert uses_inprocess_te_path(SimpleNamespace(te_upstream=True), k, node)
    assert not uses_inprocess_te_path(CodegenOptions(), k, node)


def test_select_te_jit_falls_back_when_source_unavailable():
    assert select_te_jit(len, {"te_upstream": True}) is True
    assert select_te_jit(len, {}) is False


def test_select_te_jit_detects_te_kernel():

    def k(a):
        return asc.experimental.te.make_layout((4, 4))

    assert select_te_jit(k, {}) is True


# ----------------------------------------------------------------------------------
# resolve_npu_arch / TeCompiler construction
# ----------------------------------------------------------------------------------
def test_resolve_npu_arch_swallows_infer_errors(monkeypatch):
    monkeypatch.setattr("asc.experimental.te.runtime.infer_compilation_arch", lambda:
                        (_ for _ in ()).throw(ValueError("x")))
    assert resolve_npu_arch(TeCompileOptions()) is None


def test_compiler_init_tolerates_arch_inference_failure(monkeypatch):
    monkeypatch.setattr("asc.runtime.config.rt.get_soc_version", lambda: Platform.Ascend950PR_9589)
    # Leave compilation_arch unset after Compiler.__init__ so TeCompiler's own
    # inference block runs, and make that inference fail.
    monkeypatch.setattr("asc.runtime.compiler.platform_to_arch", lambda soc: None)
    monkeypatch.setattr("asc.experimental.te.runtime.infer_compilation_arch", lambda soc:
                        (_ for _ in ()).throw(ValueError("x")))
    compiler = TeCompiler(TeCompileOptions())
    # Inference failure is swallowed; the arch stays unset for later resolution.
    assert compiler.options.compilation_arch is None
    assert compiler.arch is None


def _bare_compiler(**option_kwargs):
    compiler = TeCompiler.__new__(TeCompiler)
    compiler.arch = CompilationArch.C220
    compiler.options = TeCompileOptions(**option_kwargs)
    compiler.compiler = "bisheng"
    compiler.linker = "ld.lld"
    compiler.enable_debug = False
    return compiler


# ----------------------------------------------------------------------------------
# _compilation_target
# ----------------------------------------------------------------------------------
def test_compilation_target_without_npu_arch_passthrough():
    compiler = _bare_compiler(kernel_type=KernelType.AIV_ONLY)
    target = compiler._compilation_target()
    assert target.common_arch == "dav-c220-vec"


def test_compilation_target_aiv_with_non_3510_npu_arch_keeps_target():
    compiler = _bare_compiler(kernel_type=KernelType.AIV_ONLY, npu_arch="dav-2201")
    target = compiler._compilation_target()
    assert target.common_arch == "dav-c220-vec"


def test_compilation_target_cube_with_npu_arch_overrides_arches():
    compiler = _bare_compiler(kernel_type=KernelType.AIC_ONLY, npu_arch="dav-2201")
    target = compiler._compilation_target()
    assert target.common_arch == "dav-2201"
    assert target.vec_arch == "dav-2201"
    assert target.cube_arch == "dav-2201"


# ----------------------------------------------------------------------------------
# _devkit_roots / _extra_include_dirs
# ----------------------------------------------------------------------------------
def test_devkit_roots_env_and_dedup(monkeypatch, tmp_path):
    monkeypatch.setenv("ASC_DEVKIT_PATH", str(tmp_path))
    monkeypatch.setenv("ASCEND_DEVKIT_PATH", str(tmp_path))
    roots = TeCompiler._devkit_roots()
    assert str(tmp_path) in roots
    assert roots.count(str(tmp_path)) == 1  # deduplicated


def test_extra_include_dirs_from_env_devkit(monkeypatch, tmp_path):
    include = tmp_path / "include"
    (include / "c_api").mkdir(parents=True)
    (tmp_path / "impl" / "c_api").mkdir(parents=True)
    monkeypatch.setenv("ASC_DEVKIT_PATH", str(tmp_path))
    compiler = _bare_compiler()
    dirs = compiler._extra_include_dirs(str(tmp_path))
    for path in (include, tmp_path):
        index = dirs.index(str(path))
        assert index > 0 and dirs[index - 1] == "-I"


# ----------------------------------------------------------------------------------
# _gen_dst_kernel branch matrix (commands recorded, nothing executes)
# ----------------------------------------------------------------------------------
def _recorded_dst_kernel(compiler, tmp_path):
    commands = []
    compiler._run_cmd = lambda command, action: commands.append((command, action))
    source = tmp_path / "input.cce"
    source.write_text("// compile-command test\n", encoding="utf-8")
    with patch("asc.lib.utils.get_ascend_path", return_value=tmp_path), \
         patch.object(compiler, "_extra_include_dirs", return_value=[]), \
         patch.object(compiler, "_validate_native_devkit", return_value=None):
        compiler._gen_dst_kernel(str(tmp_path), source, tmp_path / "binary.o")
    return commands


def test_gen_dst_kernel_mix_without_npu_arch_compiles_cube_and_vec(tmp_path):
    compiler = _bare_compiler(kernel_type=KernelType.MIX_AIC_1_2)
    commands = _recorded_dst_kernel(compiler, tmp_path)
    assert [action for _, action in commands] == ["compile", "compile", "link"]
    assert str(tmp_path / "output_cube.o") in commands[0][0]
    assert str(tmp_path / "output_vec.o") in commands[1][0]
    link_cmd = commands[2][0]
    assert any("output_cube.o" in arg for arg in link_cmd)
    assert any("output_vec.o" in arg for arg in link_cmd)


@pytest.mark.parametrize("kind,obj", [(KernelType.MIX_AIC_1_0, "output_mix_aic.o"),
                                      (KernelType.MIX_AIC_HARD_SYNC, "output_mix_aic.o"),
                                      (KernelType.MIX_AIV_1_0, "output_mix_aiv.o"),
                                      (KernelType.MIX_AIV_HARD_SYNC, "output_mix_aiv.o")])
def test_gen_dst_kernel_mix_single_object_variants(tmp_path, kind, obj):
    compiler = _bare_compiler(kernel_type=kind)
    commands = _recorded_dst_kernel(compiler, tmp_path)
    assert [action for _, action in commands] == ["compile", "link"]
    assert str(tmp_path / obj) in commands[0][0]
    assert str(tmp_path / obj) in commands[1][0]


def test_gen_dst_kernel_plain_single_compile_and_link(tmp_path):
    compiler = _bare_compiler(kernel_type=KernelType.AIV_ONLY)
    commands = _recorded_dst_kernel(compiler, tmp_path)
    assert [action for _, action in commands] == ["compile", "link"]


# ----------------------------------------------------------------------------------
# _get_compiler_cmd flags
# ----------------------------------------------------------------------------------
def test_compiler_cmd_debug_and_auto_sync_log():
    compiler = _bare_compiler(kernel_type=KernelType.AIV_ONLY, debug=True, auto_sync=True, auto_sync_log="sync.log")
    compiler.enable_debug = True
    cmd = compiler._get_compiler_cmd("dav-c220-vec", Path("in.cce"), Path("out.o"), [])
    assert "-DASCENDC_DUMP=1" in cmd
    assert "-g" in cmd and "--cce-aicore-jump-expand=true" in cmd
    assert "--cce-auto-sync" in cmd and "-cce-auto-sync-log=sync.log" in cmd


def test_compiler_cmd_mix_aic_1_1_ratio_macro():
    compiler = _bare_compiler(kernel_type=KernelType.MIX_AIC_1_1)
    cmd = compiler._get_compiler_cmd("dav-c220", Path("in.cce"), Path("out.o"), [])
    assert "-cce-enable-mix" in cmd
    assert "-D__MIX_CORE_AIC_RATION__=1" in cmd


def test_compiler_cmd_npu_arch_flag_for_non_npu_common_arch():
    compiler = _bare_compiler(kernel_type=KernelType.AIV_ONLY, npu_arch="dav-2201")
    cmd = compiler._get_compiler_cmd("dav-c220-vec", Path("in.cce"), Path("out.o"), [])
    assert "--npu-arch=dav-2201" in cmd
    assert "--cce-aicore-arch=dav-c220-vec" in cmd


# ----------------------------------------------------------------------------------
# in-process wrapper methods
# ----------------------------------------------------------------------------------
def test_inprocess_wrappers_delegate():
    compiler = _bare_compiler()
    calls = []
    compiler.lower_translate = lambda mod, name: calls.append(("lower", name)) or "src"
    compiler.run = lambda mod, name: calls.append(("run", name)) or "kernel"
    assert compiler.lower_translate_inprocess("mod", "fn") == "src"
    assert compiler.run_inprocess("mod", "fn") == "kernel"
    assert calls == [("lower", "fn"), ("run", "fn")]


# ----------------------------------------------------------------------------------
# launch argument helpers (module-level functions)
# ----------------------------------------------------------------------------------
def test_is_te_tensor_annotation_forms():
    from asc.experimental import te

    assert _is_te_tensor_annotation("GlobalTensor")
    assert _is_te_tensor_annotation("te.GlobalTensor")
    assert not _is_te_tensor_annotation("Tensor")
    assert not _is_te_tensor_annotation(object)
    assert not _is_te_tensor_annotation(None)
    assert _is_te_tensor_annotation(te.GlobalTensor)


def test_is_array_like_and_mock_tensor():
    import numpy as np
    from asc.language.core.dtype import half
    from asc.runtime.jit import MockTensor

    assert _is_array_like(np.zeros((2, 2)))
    assert not _is_array_like(np.float32(1.0))  # 0-d arrays are not tiles
    assert not _is_array_like(object())
    assert _is_mock_tensor(MockTensor(half))
    assert not _is_mock_tensor(object())
    assert _is_implicit_te_tensor(np.zeros((2, 2)), "GlobalTensor")
    assert not _is_implicit_te_tensor(np.zeros((2, 2)), "GlobalAddress")


def test_is_array_like_torch_tensor_path(monkeypatch):
    import sys

    class _FakeTorchTensor:

        def dim(self):
            return 2

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(Tensor=_FakeTorchTensor))
    assert _is_array_like(_FakeTorchTensor())

    class _FakeScalarTensor:

        def dim(self):
            return 0

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(Tensor=_FakeScalarTensor))
    assert not _is_array_like(_FakeScalarTensor())


def _jit_kernel():
    from asc.runtime.config import KernelType as _KT

    def k(a: asc.GlobalAddress):
        asc.experimental.te.make_tensor(asc.experimental.te.make_mem_ptr(a),
                                        asc.experimental.te.make_nd_ext_layout(16, 16))

    return asc.jit(always_compile=True, kernel_type=_KT.AIC_ONLY, auto_sync=False, npu_arch="dav-3510")(k)


def test_tensor_arg_type_from_mock_tensor():
    from asc.language.core.dtype import half
    from asc.runtime.jit import MockTensor

    arg = asc.experimental.te.runtime._tensor_arg_type(MockTensor(half))
    assert arg.dynamic is False
    assert arg.pattern is asc.experimental.te.LayoutPattern.ND_EXT


def test_tensor_arg_type_from_numpy():
    import numpy as np

    arg = asc.experimental.te.runtime._tensor_arg_type(np.zeros((4, 8), dtype=np.float16))
    assert arg.shape == ((1, 4), (1, 8))  # ND_EXT framing of a 4x8 tile
    assert arg.dynamic is False


# ----------------------------------------------------------------------------------
# annotate_te_execution_domains error branches
# ----------------------------------------------------------------------------------
def _annotate(module, target="3510"):
    annotate_te_execution_domains(module, target)


def _trace_module(fn, dtypes=("f32", )):
    from asc.experimental.te._te_trace import trace_te_module

    trace = trace_te_module(fn, list(dtypes))
    trace.finalize()
    return trace


def _mixed_stage(src):
    from asc.experimental import te

    ub = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.ub, te.f32, 0), te.make_nd_ext_layout(16, 32))
    l0c = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l0c, te.f32, 0),
                         te.make_l0c_layout(32, 32, dtype=te.f32))
    with te.advanced.cube_vector_tile() as stage:
        with stage.cube():
            stage.publish(ub, l0c)
        with stage.vector():
            te.add(ub, ub, ub)


def test_annotate_rejects_mixed_tile_on_unknown_target():
    trace = _trace_module(_mixed_stage)
    try:
        with pytest.raises(RuntimeError, match="requires the dav-3510 target"):
            _annotate(trace.module, target="")
    finally:
        trace.close()


def test_annotate_rejects_unsupported_mixed_protocol():
    from asc._C import ir

    trace = _trace_module(_mixed_stage)
    try:
        stage = next(op for op in trace.func.get_region(0).get_block(0).get_operations() if op.name == "te.mixed_tile")
        stage.set_attr("protocol", ir.get_string_attr(trace.module.get_context(), "bogus_protocol"))
        with pytest.raises(RuntimeError, match="unsupported protocol"):
            _annotate(trace.module)
    finally:
        trace.close()


def test_annotate_rejects_single_region_mixed_tile():
    from asc._C import ir

    ctx = ir.Context()
    ir.load_dialects(ctx)
    from asc.experimental.te._mlir_ctx import load_te_dialects
    load_te_dialects(ctx)
    builder = ir.Builder(ctx)
    module = builder.create_ModuleOp()
    builder.set_insertion_point_to_start(module.get_body())
    op = builder.create_op(
        "te.mixed_tile",
        attributes={
            "ready_flag": builder.get_i64_attr(3),
            "release_flag": builder.get_i64_attr(4),
            "ack_flag": builder.get_i64_attr(7),
            "protocol": builder.get_str_attr("cube_vector_epilogue_v1"),
        },
        regions=1,
    )
    op.get_region(0).append_block()
    with pytest.raises(RuntimeError, match="two top-level Cube/Vector participant regions"):
        _annotate(module)


def _aic_copy_inside_vector_region(src):
    from asc.experimental import te

    gm = te.make_tensor(te.make_mem_ptr(src), te.make_nd_ext_layout(16, 16))
    l1 = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l1, te.f16, 0), te.make_nd_ext_layout(16, 16))
    ub = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.ub, te.f32, 0), te.make_nd_ext_layout(16, 32))
    l0c = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l0c, te.f32, 0),
                         te.make_l0c_layout(32, 32, dtype=te.f32))
    with te.advanced.cube_vector_tile() as stage:
        with stage.cube():
            stage.publish(ub, l0c)
        with stage.vector():
            te.copy(te.CopyGM2L1(), l1, gm)  # AIC-routed copy inside the AIV region


def test_annotate_rejects_participant_domain_mismatch():
    trace = _trace_module(_aic_copy_inside_vector_region, ("f16", ))
    try:
        with pytest.raises(RuntimeError, match="inside the AIV participant region"):
            _annotate(trace.module)
    finally:
        trace.close()


def _mixed_with_unscoped_action(src):
    from asc.experimental import te

    ub = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.ub, te.f32, 0), te.make_nd_ext_layout(16, 32))
    l0c = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l0c, te.f32, 0),
                         te.make_l0c_layout(32, 32, dtype=te.f32))
    te.add(ub, ub, ub)  # unscoped AIV action outside any participant region
    with te.advanced.cube_vector_tile() as stage:
        with stage.cube():
            stage.publish(ub, l0c)
        with stage.vector():
            te.add(ub, ub, ub)


def test_annotate_rejects_unscoped_actions_alongside_mixed_tile():
    trace = _trace_module(_mixed_with_unscoped_action)
    try:
        with pytest.raises(RuntimeError, match="inside participant regions"):
            _annotate(trace.module)
    finally:
        trace.close()
