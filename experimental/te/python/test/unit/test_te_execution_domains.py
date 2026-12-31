# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Regression coverage for typed execution domains surviving opaque lowering."""

from unittest.mock import patch

import pytest

from asc.experimental import te
from asc.runtime.config import CompilationArch, KernelType
from asc.experimental.te.runtime import TeCompileOptions, TeCompiler, annotate_te_execution_domains


def _cube_copy(src):
    gm = te.make_tensor(te.make_mem_ptr(src), te.make_nd_ext_layout(16, 16))
    local = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l1, dtype=te.f16, offset=0),
                           te.make_nd_ext_layout(16, 16))
    te.copy(te.CopyGM2L1(), local, gm)


def _vector_copy(src):
    gm = te.make_tensor(te.make_mem_ptr(src), te.make_nd_ext_layout(16, 16))
    local = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.ub, dtype=te.f16, offset=0),
                           te.make_nd_ext_layout(16, 16))
    te.make_copy(te.CopyGM2L1())  # An unused atom must not require AIC participation.
    te.copy(te.CopyGM2UB(), local, gm)


def _cube_async(src):
    gm = te.make_tensor(te.make_mem_ptr(src), te.make_nd_ext_layout(16, 16))
    local = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l1, dtype=te.f16, offset=0),
                           te.make_nd_ext_layout(16, 16))
    te.advanced.copy(te.CopyGM2L1(), local, gm)


def _cube_mmad(src):
    a = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l0a, dtype=te.f16, offset=0), te.make_nz_layout(16, 16))
    b = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l0b, dtype=te.f16, offset=0), te.make_zn_layout(16, 16))
    c = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l0c, dtype=te.f32, offset=0), te.make_l0c_layout(16, 16))
    te.mmad(te.MmadOperation(), c, a, b, params=te.MmadParams(16, 16, 16, 0, True))


def _mixed_copies(src):
    gm = te.make_tensor(te.make_mem_ptr(src), te.make_nd_ext_layout(16, 16))
    l1 = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l1, dtype=te.f16, offset=0),
                        te.make_nd_ext_layout(16, 16))
    ub = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.ub, dtype=te.f16, offset=0),
                        te.make_nd_ext_layout(16, 16))
    te.copy(te.CopyGM2L1(), l1, gm)
    te.copy(te.CopyGM2UB(), ub, gm)


def _vector_add(src):
    layout = te.make_nd_ext_layout(1, 64)
    a = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.ub, te.f32, 0), layout)
    b = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.ub, te.f32, 256), layout)
    c = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.ub, te.f32, 512), layout)
    te.add(c, a, b)


def _vector_mul(src):
    layout = te.make_nd_ext_layout(1, 64)
    a = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.ub, te.f32, 0), layout)
    b = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.ub, te.f32, 256), layout)
    c = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.ub, te.f32, 512), layout)
    te.mul(c, a, b)


def _bare_l1_to_ub(src):
    layout = te.make_nd_ext_layout(16, 16)
    a = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l1, te.f16, 0), layout)
    b = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.ub, te.f16, 0), layout)
    te.copy(te.CopyL12UB(), b, a)


def _bare_l0c_to_ub(src):
    a = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l0c, te.f32, 0), te.make_l0c_layout(16, 16))
    b = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.ub, te.f32, 0), te.make_nd_ext_layout(16, 16))
    te.copy(te.CopyL0C2UB(), b, a)


def _mixed_stage(src):
    producer = te.make_nd_ext_layout(32, 32)
    consumer = te.make_nd_ext_layout(16, 32)
    gm = te.make_tensor(te.make_mem_ptr(src), producer)
    l1 = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l1, te.f32, 0), producer)
    ub = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.ub, te.f32, 0), consumer)
    with te.advanced.cube_vector_tile() as stage:
        with stage.cube():
            te.copy(te.CopyGM2L1(), l1, gm)
            stage.publish(ub, l1)
        with stage.vector():
            row = stage.sub_block_id() * 16
            te.add(ub, ub, ub)
            te.copy(te.CopyUB2GM(), gm.slice((row, 0), (16, 32)), ub)


@pytest.fixture
def traced():
    from asc._C import ir
    try:
        ir.load_dialects(ir.Context())
    except Exception as exc:
        pytest.skip(f"asc._C / libpyasc not importable: {exc}")
    from asc.experimental.te._te_trace import trace_te_module
    traces = []

    def create(fn, dtypes=("f16", )):
        trace = trace_te_module(fn, list(dtypes))
        trace.finalize()
        traces.append(trace)
        return trace.module

    yield create
    for trace in reversed(traces):
        trace.close()


def _compiler(kernel_type=None):
    compiler = TeCompiler.__new__(TeCompiler)
    compiler.arch = CompilationArch.C220
    compiler.options = TeCompileOptions(kernel_type=kernel_type, npu_arch="dav-3510")
    compiler.compiler = "bisheng"
    compiler.linker = "ld.lld"
    compiler.enable_debug = False
    return compiler


@pytest.mark.parametrize("fn,expected,spelling", [
    (_cube_copy, KernelType.AIC_ONLY, "cube"),
    (_vector_copy, KernelType.AIV_ONLY, "vector"),
    (_cube_async, KernelType.AIC_ONLY, "cube"),
    (_cube_mmad, KernelType.AIC_ONLY, "cube"),
    (_vector_add, KernelType.AIV_ONLY, "vector"),
    (_vector_mul, KernelType.AIV_ONLY, "vector"),
])
def test_inference_survives_opaque_lowering_and_asc_detection(traced, fn, expected, spelling):
    from asc._C import ir, passes
    from asc.experimental.te._te_trace import lower_te_to_emitasc

    mod = traced(fn)
    lower_te_to_emitasc(mod, materialize_layout=False, target="3510")
    annotate_te_execution_domains(mod, "3510")  # Repeated analysis keeps preserved facts.
    compiler = _compiler()
    compiler._resolve_te_kernel_type(mod)
    pm = passes.PassManager(mod.get_context())
    passes.ascendc.add_detect_kernel_type(pm)
    pm.run(mod)
    assert compiler.options.kernel_type == expected
    assert mod.op.get_str_attr(ir.attr.kernel_type) == spelling


@pytest.mark.parametrize("fn,configured,route", [
    (_cube_copy, KernelType.AIV_ONLY, "CopyGM2L1"),
    (_vector_copy, KernelType.AIC_ONLY, "CopyGM2UB"),
])
def test_explicit_wrong_domain_reports_action(traced, fn, configured, route):
    mod = traced(fn)
    annotate_te_execution_domains(mod, "3510")
    with pytest.raises(RuntimeError, match=route):
        _compiler(configured)._resolve_te_kernel_type(mod)


@pytest.mark.parametrize("configured", [None, KernelType.MIX_AIC_1_2])
def test_mixed_actions_require_participant_protocol(traced, configured):
    mod = traced(_mixed_copies)
    annotate_te_execution_domains(mod, "3510")
    with pytest.raises(RuntimeError, match="participant and data-handoff protocol"):
        _compiler(configured)._resolve_te_kernel_type(mod)


def test_unknown_target_does_not_apply_3510_domain_rules(traced):
    mod = traced(_cube_copy)
    annotate_te_execution_domains(mod, "")
    compiler = _compiler(KernelType.AIV_ONLY)
    compiler._resolve_te_kernel_type(mod)
    assert compiler.options.kernel_type == KernelType.AIV_ONLY


@pytest.mark.parametrize("kind", [KernelType.MIX_AIC_1_1, KernelType.MIX_AIC_1_2])
def test_dav3510_mix_compiles_one_combined_object_and_links_once(tmp_path, kind):
    compiler = _compiler(kind)
    commands = []
    compiler._run_cmd = lambda command, action: commands.append((command, action))
    source = tmp_path / "input.cce"
    source.write_text("// compile-command test\n", encoding="utf-8")
    with patch("asc.lib.utils.get_ascend_path", return_value=tmp_path), \
         patch.object(compiler, "_extra_include_dirs", return_value=[]), \
         patch.object(compiler, "_validate_native_devkit", return_value=None):
        compiler._gen_dst_kernel(str(tmp_path), source, tmp_path / "binary.o")
    assert [action for _, action in commands] == ["compile", "link"]
    compile_cmd, link_cmd = commands[0][0], commands[1][0]
    assert "--npu-arch=dav-3510" in compile_cmd
    assert "-cce-enable-mix" in compile_cmd
    assert "-fcce-vf-vl=256" in compile_cmd
    assert str(tmp_path / "output_mix.o") in link_cmd
    assert not any("output_cube.o" in arg or "output_vec.o" in arg for arg in link_cmd)


def test_preprocess_vf_length_uses_module_context_without_ambient_context():
    from types import SimpleNamespace
    from asc._C import ir

    context = ir.Context()
    ir.load_dialects(context)
    module = ir.parse_module("module {}", context)
    compiler = _compiler()
    compiler.soc_version = SimpleNamespace(value="Ascend950PR_9589")
    compiler.options.vf_vec_len = 256
    compiler.preprocess_module(module)
    assert module.op.get_integer_attr(ir.attr.vf_vec_len) == 256


@pytest.mark.parametrize("fn", [_cube_copy, _vector_copy])
@pytest.mark.parametrize("configured", [KernelType.MIX_AIC_1_1, KernelType.MIX_AIC_1_2])
def test_explicit_mix_for_single_domain_still_requires_protocol(traced, fn, configured):
    mod = traced(fn)
    annotate_te_execution_domains(mod, "3510")
    with pytest.raises(RuntimeError, match="participant and data-handoff protocol"):
        _compiler(configured)._resolve_te_kernel_type(mod)


def test_module_marker_alone_cannot_authorize_mixed_actions(traced):
    from asc._C import ir

    mod = traced(_mixed_copies)
    mod.operation.set_attr("asc.te_mixed_protocol", ir.get_string_attr(mod.get_context(), "cube_vector_epilogue_v1"))
    annotate_te_execution_domains(mod, "3510")
    with pytest.raises(RuntimeError, match="participant and data-handoff protocol"):
        _compiler()._resolve_te_kernel_type(mod)


@pytest.mark.parametrize("fn", [_bare_l1_to_ub, _bare_l0c_to_ub])
def test_cross_participant_copy_requires_publish_protocol(traced, fn):
    mod = traced(fn)
    with pytest.raises(RuntimeError, match="use stage.publish inside te.advanced.cube_vector_tile"):
        annotate_te_execution_domains(mod, "3510")


@pytest.mark.parametrize("configured", [None, KernelType.MIX_AIC_1_2])
def test_verified_mixed_stage_retains_participants_after_lowering(traced, configured):
    from asc._C import ir
    from asc.experimental.te._te_trace import lower_te_to_emitasc

    mod = traced(_mixed_stage, ["f32"])
    lower_te_to_emitasc(mod, materialize_layout=False, target="3510")
    compiler = _compiler(configured)
    compiler._resolve_te_kernel_type(mod)
    assert compiler.options.kernel_type == KernelType.MIX_AIC_1_2
    assert mod.op.get_str_attr(ir.attr.kernel_type) == "mixed"


def test_two_vector_participant_protocol_rejects_mix_one_one(traced):
    mod = traced(_mixed_stage, ["f32"])
    annotate_te_execution_domains(mod, "3510")
    with pytest.raises(RuntimeError, match="requires MIX_AIC_1_2"):
        _compiler(KernelType.MIX_AIC_1_1)._resolve_te_kernel_type(mod)
