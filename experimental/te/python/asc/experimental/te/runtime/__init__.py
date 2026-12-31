# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Tensor API runtime subclasses on the PR 157 compile / launch model.

``TeJITFunction`` owns structured ``TeTrace`` codegen. ``TeCompiler`` owns the
in-process libpyasc pass schedule and translation. The language
``JITFunction`` / ``Compiler`` path is left as PR 157 wrote it.
"""

from __future__ import annotations

import ast
import os
import platform
import re
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Callable, Dict, List, NoReturn, Optional, Type

from asc._C import ir, passes
from asc.codegen.function import Function
from asc.codegen.function_visitor import CodegenOptions
from asc.codegen.specialization import PointerArgType, PlainArgType, Specialization
from asc.runtime.compiler import CompileOptions, CompiledKernel, CompilationTarget, Compiler
from asc.lib import runtime as _rt
from asc.runtime.config import CompilationArch, KernelType, platform_to_arch
from asc.runtime.jit import CompilePrereqs, JITFunction

from .prepared import prepare_torch_launch
from .tensor_args import TensorArgType


def infer_compilation_arch(soc_version: Optional[Any] = None) -> CompilationArch:
    """Map the current (or given) SoC onto a ``CompilationArch``."""
    if soc_version is None:
        soc_version = _rt.get_soc_version()
    return platform_to_arch(soc_version)


_TE_MODULE_NAMES = frozenset({"asc.experimental.te"})
_TE_EXECUTION_DOMAINS = "asc.te_execution_domains"
_TE_EXECUTION_EVIDENCE = "asc.te_execution_evidence"
_TE_EXECUTION_TARGET = "asc.te_execution_target"
_TE_MIXED_PROTOCOL = "asc.te_mixed_protocol"
# Add a protocol only alongside its participant/data-handoff verifier and lowering.
_TE_SUPPORTED_MIXED_PROTOCOLS: frozenset[str] = frozenset({"cube_vector_epilogue_v1", "tile_pipeline_v1"})

# Native Tensor API debug calls. Anything here makes the launcher append its
# dump buffer, so the kernel ABI must grow the matching ``dump_addr`` argument.
_NATIVE_DEBUG_CALLEES = frozenset({"print", "print_tensor", "print_layout", "PyAscTePrintLayout"})

_NATIVE_PRINT_INCLUDE = '#include "tensor_api/utils/print.h"'
_NATIVE_VECTOR_INCLUDE = '#include "tensor_api/experimental/vector_ops.h"'


def _operation_uses_native_debug(operation) -> bool:
    """True when a lowered op calls the native ``asc::te`` print surface."""
    op = getattr(operation, "operation", None) or getattr(operation, "op", None) or operation
    if op.name == "emitasc.call_opaque":
        callee = op.get_str_attr("callee") or ""
        if callee in _NATIVE_DEBUG_CALLEES or callee.startswith("PyAscTePrint"):
            return True
    for index in range(op.get_num_regions()):
        region = op.get_region(index)
        for block_index in range(region.size()):
            for child in region.get_block(block_index).get_operations():
                if _operation_uses_native_debug(child):
                    return True
    return False


def annotate_te_execution_domains(module, target: str = "") -> None:
    """Preserve target-specific issue domains before TE actions become opaque calls.

    This records domains of executed actions, not allocated address spaces or
    merely constructed atoms. Unknown targets retain the existing deferred
    checking policy of the generated route table.
    """
    from asc.experimental.te._route_data import COPY_ROUTES, MMAD_ROUTES
    from asc.experimental.te._te_values import TeAtom

    copy_routes = {route["arch"]: route for route in COPY_ROUTES}
    split_targets = {arch for route in COPY_ROUTES for arch in route["domain_targets"]}
    target = str(target or "").removeprefix("dav-")
    evidence: Dict[str, set[str]] = {}
    unscoped_actions: set[str] = set()
    mixed_protocols: set[str] = set()
    saw_action = False

    def record_domain(domain, label, participant):
        evidence.setdefault(domain, set()).add(label)
        if participant is None:
            unscoped_actions.add(label)
        elif participant != domain:
            raise RuntimeError(
                f"Tensor API {label} requires {domain}, but is inside the {participant} participant region.")

    def record(route, label, participant):
        if target in route["domain_targets"]:
            record_domain(route["issue_domain"], label, participant)

    def _op(operation):
        return getattr(operation, "operation", None) or getattr(operation, "op", None) or operation

    def _walk_region(region, visitor, participant):
        for index in range(region.size()):
            for child in region.get_block(index).get_operations():
                visitor(child, participant)

    def visit(operation, participant=None):
        nonlocal saw_action
        op = _op(operation)
        if op.name == "te.pipeline_store":
            if participant is not None or target != "3510":
                raise RuntimeError("pipeline_store requires a top-level dav-3510 program")
            saw_action = True
            mixed_protocols.add("tile_pipeline_v1")
            for role in ("AIC", "AIV"):
                evidence.setdefault(role, set()).add("te.pipeline_store")
            return
        if op.name == "te.mixed_tile":
            saw_action = True
            if target != "3510":
                raise RuntimeError("Tensor API mixed_tile requires the dav-3510 target.")
            protocol = op.get_str_attr("protocol") or ""
            if protocol != "cube_vector_epilogue_v1":
                raise RuntimeError(f"Tensor API mixed_tile has unsupported protocol {protocol!r}.")
            if participant is not None or op.get_num_regions() != 2:
                raise RuntimeError("Tensor API mixed_tile requires two top-level Cube/Vector participant regions.")
            mixed_protocols.add(protocol)
            for domain, index in zip(("AIC", "AIV"), range(2)):
                evidence.setdefault(domain, set()).add(f"te.mixed_tile({domain} participant)")
                _walk_region(op.get_region(index), visit, domain)
            return
        if op.name in ("te.copy", "te.copy_async"):
            saw_action = True
            arch = TeAtom(op.operands[0]).copy_arch
            if target == "3510" and arch in ("L12UB", "L0C2UB"):
                raise RuntimeError(
                    f"Tensor API Copy{arch} requires an AIC-to-AIV data handoff; "
                    "use stage.publish inside te.advanced.cube_vector_tile so participant ownership and synchronization are defined."
                )
            record(copy_routes[arch], f"{op.name}(Copy{arch})", participant)
        elif op.name == "emitasc.call_opaque" and (op.get_str_attr("callee") or "").startswith("PyAscTeMutex"):
            # These calls survive lowering. Do not let them trigger replacement
            # of earlier domain evidence once the tensor actions are opaque.
            callee = op.get_str_attr("callee")
            if target != "3510":
                raise RuntimeError("native Tensor API mutex requires the dav-3510 target")
            pipe = callee.split("::")[-1].rstrip(">")
            if pipe in ("PIPE_M", "PIPE_MTE1", "PIPE_FIX"):
                record_domain("AIC", f"mutex({pipe})", participant)
            elif pipe in ("PIPE_V", "PIPE_MTE3"):
                record_domain("AIV", f"mutex({pipe})", participant)
        elif op.name in ("te.mmad", "te.mmad_async"):
            saw_action = True
            for route in MMAD_ROUTES:
                record(route, op.name, participant)
        elif op.name in ("te.add", "te.mul", "te.sub", "te.div", "te.max", "te.min"):
            saw_action = True
            if target in split_targets:
                record_domain("AIV", op.name, participant)
        elif op.name == "te.publish":
            saw_action = True
            if target in split_targets:
                record_domain("AIC", op.name, participant)
        for index in range(op.get_num_regions()):
            _walk_region(op.get_region(index), visit, participant)

    root = _op(module)
    visit(root)
    # Repeated lowering/translation must not erase facts after actions are opaque.
    if not saw_action and root.has_attr(_TE_EXECUTION_DOMAINS):
        return
    if len(mixed_protocols) > 1:
        raise RuntimeError("incompatible mixed protocols")
    if mixed_protocols and unscoped_actions:
        raise RuntimeError("Tensor API mixed_tile requires hardware actions inside participant regions; "
                           f"unscoped actions: {', '.join(sorted(unscoped_actions))}.")
    ctx = module.get_context()
    if mixed_protocols:
        root.set_attr(_TE_MIXED_PROTOCOL, ir.get_string_attr(ctx, next(iter(mixed_protocols))))
    elif root.has_attr(_TE_MIXED_PROTOCOL):
        root.remove_attr(_TE_MIXED_PROTOCOL)
    root.set_attr(_TE_EXECUTION_DOMAINS, ir.get_str_array_attr(ctx, sorted(evidence)))
    root.set_attr(_TE_EXECUTION_EVIDENCE,
                  ir.get_str_dict_attr(ctx, {domain: ", ".join(sorted(labels))
                                             for domain, labels in evidence.items()}))
    root.set_attr(_TE_EXECUTION_TARGET, ir.get_string_attr(ctx, target))


@dataclass
class TeCompileOptions(CompileOptions):
    """Tensor API compile knobs layered on the upstream ``CompileOptions``."""

    # Scheduling is opt-in. Existing kernels own their own event IDs.
    te_schedule: str = "manual"
    te_noalias: bool = False
    te_ring_pages: int = 0
    npu_arch: Optional[str] = None
    compilation_arch: Optional[CompilationArch] = None


def resolve_npu_arch(options: CompileOptions, compilation_arch: Optional[CompilationArch] = None) -> Optional[str]:
    """NPU arch spelling for te-to-emitasc / ``--npu-arch``.

    Prefer the explicit ``TeCompileOptions.npu_arch`` field. Otherwise map
    ``compilation_arch`` or the SoC-inferred arch (C310 → ``dav-3510``).
    """
    npu_arch = getattr(options, "npu_arch", None)
    if npu_arch:
        return npu_arch
    arch = compilation_arch or getattr(options, "compilation_arch", None)
    if arch is None:
        try:
            arch = infer_compilation_arch()
        except (ValueError, AttributeError, TypeError):
            arch = None
    if arch == CompilationArch.C310:
        return "dav-3510"
    return None


def _is_mlir_error(exc: BaseException) -> bool:
    if type(exc).__name__ == "MLIRError":
        return True
    candidate = getattr(ir, "MLIRError", None)
    return candidate is not None and isinstance(exc, candidate)


def _reraise_te_compile_failure(exc: BaseException) -> NoReturn:
    """Wrap TE-path compile failures; keep ``NotImplementedError`` as-is."""
    if isinstance(exc, NotImplementedError):
        raise exc
    if isinstance(exc, RuntimeError) or _is_mlir_error(exc):
        from asc.experimental.te.errors import CompilationError
        raise CompilationError(str(exc)) from exc
    raise exc


def kernel_uses_tensor_api(fn: Callable, node: ast.AST) -> bool:
    """True if ``fn``'s body uses the Tensor API (``asc.experimental.te``)."""
    globals_ = getattr(fn, "__globals__", None) or {}
    te_ids = set()
    for obj in globals_.values():
        name = getattr(obj, "__name__", None)
        if name in _TE_MODULE_NAMES:
            te_ids.add(id(obj))
        mod = getattr(obj, "__module__", "") or ""
        if mod == "asc.experimental.te" or mod.startswith("asc.experimental.te."):
            te_ids.add(id(obj))

    assigned_te_locals: set[str] = set()

    def _is_asc_te_attr(value: ast.AST) -> bool:
        # ``asc.experimental.te`` — Attribute(te) <- Attribute(experimental) <- Name(asc)
        if not (isinstance(value, ast.Attribute) and value.attr == "te"):
            return False
        inner = value.value
        return (isinstance(inner, ast.Attribute) and inner.attr == "experimental" and isinstance(inner.value, ast.Name)
                and inner.value.id == "asc")

    class _Finder(ast.NodeVisitor):
        found = False

        def visit_Attribute(self, n: ast.Attribute) -> None:
            if _is_asc_te_attr(n):
                self.found = True
                return
            self.generic_visit(n)

        def visit_Name(self, n: ast.Name) -> None:
            if self.found:
                return
            if n.id in assigned_te_locals:
                self.found = True
                return
            obj = globals_.get(n.id)
            if obj is not None and id(obj) in te_ids:
                self.found = True

        def visit_Assign(self, n: ast.Assign) -> None:
            self.visit(n.value)
            if self.found:
                return
            if _is_asc_te_attr(n.value):
                for target in n.targets:
                    if isinstance(target, ast.Name):
                        assigned_te_locals.add(target.id)
            for target in n.targets:
                self.visit(target)

        def visit_ImportFrom(self, n: ast.ImportFrom) -> None:
            module = n.module or ""
            if module == "asc.experimental":
                for alias in n.names:
                    if alias.name == "te":
                        assigned_te_locals.add(alias.asname or alias.name)
                        self.found = True
            elif module in _TE_MODULE_NAMES:
                for alias in n.names:
                    assigned_te_locals.add(alias.asname or alias.name)
                    self.found = True
            if not self.found:
                self.generic_visit(n)

        def visit_Import(self, n: ast.Import) -> None:
            for alias in n.names:
                if alias.name in _TE_MODULE_NAMES:
                    assigned_te_locals.add(alias.asname or alias.name.rsplit(".", 1)[-1])
                    self.found = True
            if not self.found:
                self.generic_visit(n)

    finder = _Finder()
    finder.visit(node)
    return finder.found


def uses_inprocess_te_path(options: CodegenOptions, fn: Callable, node: ast.AST) -> bool:
    """Select the Tensor API subclass when the flag is set or the kernel uses ``asc.experimental.te``."""
    if getattr(options, "te_upstream", False):
        return True
    return kernel_uses_tensor_api(fn, node)


def select_te_jit(fn: Callable, options: Dict[str, Any]) -> bool:
    """Return True when a registered jit factory should instantiate ``TeJITFunction``."""
    if options.get("te_upstream"):
        return True
    codegen_kwargs = {f.name: options[f.name] for f in fields(CodegenOptions) if f.name in options}
    codegen_options = CodegenOptions(**codegen_kwargs)
    try:
        node = Function.get_function_node(fn)
    except Exception:
        return bool(getattr(codegen_options, "te_upstream", False))
    return uses_inprocess_te_path(codegen_options, fn, node)


class TeCompiler(Compiler):
    """In-process Tensor API compiler: libpyasc passes + translation + BiSheng."""

    options_cls: Type[TeCompileOptions] = TeCompileOptions

    def __init__(self, options: Optional[TeCompileOptions] = None):
        super().__init__(options)
        arch = getattr(self.options, "compilation_arch", None)
        if arch is None:
            try:
                arch = infer_compilation_arch(self.soc_version)
            except (ValueError, AttributeError, TypeError):
                arch = None
            else:
                if "compilation_arch" in getattr(self.options, "__dataclass_fields__", {}):
                    self.options.compilation_arch = arch
        if arch is not None:
            self.arch = arch

    def preprocess_module(self, mod) -> None:
        super().preprocess_module(mod)
        self._resolve_te_kernel_type(mod)

    def _resolve_te_kernel_type(self, mod) -> None:
        from asc.experimental.te._arch import npu_arch_id

        op = getattr(mod, "op", None) or getattr(mod, "operation", None) or mod
        if not op.has_attr(_TE_EXECUTION_DOMAINS):
            annotate_te_execution_domains(mod, npu_arch_id(resolve_npu_arch(self.options, self.arch)))
        domains = set(op.get_str_array_attr(_TE_EXECUTION_DOMAINS) or [])
        if not domains:
            return
        target = op.get_str_attr(_TE_EXECUTION_TARGET) or ""
        evidence = op.get_attr(_TE_EXECUTION_EVIDENCE)
        details = "" if evidence is None else str(evidence)
        configured = self.options.kernel_type
        allowed = {
            KernelType.AIC_ONLY: {"AIC"},
            KernelType.MIX_AIC_1_0: {"AIC"},
            KernelType.MIX_AIC_HARD_SYNC: {"AIC"},
            KernelType.AIV_ONLY: {"AIV"},
            KernelType.MIX_AIV_1_0: {"AIV"},
            KernelType.MIX_AIV_HARD_SYNC: {"AIV"},
            KernelType.MIX_AIC_1_1: {"AIC", "AIV"},
            KernelType.MIX_AIC_1_2: {"AIC", "AIV"},
        }
        if configured is not None and not domains.issubset(allowed[configured]):
            raise RuntimeError(f"Tensor API kernel_type={configured.name} cannot execute {', '.join(sorted(domains))} "
                               f"actions on dav-{target}: {details}. Select a compatible execution domain.")
        if len(domains) > 1 or configured in (KernelType.MIX_AIC_1_1, KernelType.MIX_AIC_1_2):
            protocol = op.get_str_attr(_TE_MIXED_PROTOCOL) or ""
            if protocol not in _TE_SUPPORTED_MIXED_PROTOCOLS:
                raise RuntimeError(f"Tensor API mixed execution on dav-{target}: {details}. "
                                   "A MIX kernel requires a supported participant and data-handoff protocol; "
                                   "kernel_type alone does not establish cross-core ownership or synchronization.")
            if configured is not None and configured != KernelType.MIX_AIC_1_2:
                raise RuntimeError(
                    f"Tensor API protocol {protocol} requires MIX_AIC_1_2 (one AIC and two AIV participants), "
                    f"not {configured.name}.")
            inferred = KernelType.MIX_AIC_1_2
            spelling = "mixed"
        elif domains == {"AIC"}:
            inferred = KernelType.AIC_ONLY
            spelling = "cube"
        else:
            inferred = KernelType.AIV_ONLY
            spelling = "vector"
        if configured is None:
            self.options.kernel_type = inferred
        builder = ir.Builder(mod.op)
        mod.set_attr(ir.attr.kernel_type, builder.get_str_attr(spelling))

    def schedule_passes(self, pm: passes.PassManager) -> None:
        """Run only the generic / legalization / detect passes TE needs.

        The upstream ``Compiler`` schedule is the Ascend C *Basic* pipeline: it
        allocates and materializes ``LocalTensorAuto`` storage, unifies
        ``TPipe`` objects, inserts ``TQueBind`` synchronization, injects
        ``kernel_operator.h`` through GenerateBoilerplate, and appends an
        ``ffts_addr`` kernel argument. TE codegen already emits fully
        materialized native Tensor API calls, so every one of those steps would
        either be a no-op or corrupt the native ABI. Keep the passes that
        legalize generic IR, kernel arguments (without the Basic ffts argument),
        and execution/debug classification.
        """
        passes.ascendc.add_privatize_func(pm)
        passes.common.add_inliner(pm)
        passes.common.add_symbol_dce(pm)
        passes.common.add_canonicalizer(pm)
        passes.common.add_reconcile_unrealized_casts(pm)
        passes.common.add_licm(pm)
        passes.common.add_sccp(pm)
        passes.common.add_canonicalizer(pm)
        # Run after SCF canonicalization has exposed straight-line waits. This
        # TE-aware cleanup understands native fence and token semantics that
        # generic canonicalizer/CSE intentionally cannot infer from opaque calls.
        pm.add_pipeline("te-remove-redundant-sync")
        passes.common.add_cse(pm)
        # Mark explicit kernel arguments for the launcher. ``set_ffts_addr`` is a
        # Basic cross-core ABI that the native Tensor API does not consume.
        passes.ascendc.add_legalize_kernel_args(pm, set_ffts_addr=False)
        passes.ascendc.add_detect_kernel_type(pm)
        passes.ascendc.add_detect_enable_debug(pm)
        if self.options.strip_loc:
            passes.common.add_strip_debug_info(pm)

    def postprocess_module(self, mod) -> None:
        # ``ascendc-detect-enable-debug`` only looks for the Asc dialect's own
        # Printf/DumpTensor ops; TE prints through ``emitasc.call_opaque``
        # (asc::te::print*), so classify them here to make the launcher
        # allocate the dump buffer and read it.
        op = getattr(mod, "op", None) or getattr(mod, "operation", None) or mod
        if not op.has_unit_attr(ir.attr.enable_debug) and _operation_uses_native_debug(mod):
            op.set_attr(ir.attr.enable_debug, ir.Builder(mod.op).get_unit_attr())
        super().postprocess_module(mod)

    def _gen_init_dump_code(self, source: str, func_name: str) -> str:
        """Append the launcher dump buffer argument without the Basic prologue.

        ``enable_debug`` makes the launcher pass one extra ``dump_addr`` buffer
        after the explicit arguments, so the kernel signature must accept it.
        The buffer itself is not what wires the native print FIFO: the model
        runtime patches the ``g_sysPrintFifoSpace`` global by parsing the ELF
        (``libruntime_cmodel.so``: "Set global variable address in binary,
        g_sysPrintFifoSpace = %p"), and prints still work when the argument is
        omitted entirely. The argument is kept only to preserve that ABI, so no
        Basic API dump prologue is generated.
        """
        kernel_def = re.compile(rf"\b{re.escape(func_name)}\s*\(")
        match = None
        for candidate in kernel_def.finditer(source):
            line_start = source.rfind("\n", 0, candidate.start()) + 1
            line_end = source.find("\n", candidate.start())
            line = source[line_start:len(source) if line_end == -1 else line_end]
            if "__aicore__" in line:
                match = candidate
                break
        if match is None:
            raise RuntimeError(
                f"Tensor API debug ABI: no __aicore__ definition of kernel {func_name!r} in generated source")

        open_paren = source.find("(", match.start())
        depth = 0
        close_paren = -1
        for index in range(open_paren, len(source)):
            char = source[index]
            if char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
                if depth == 0:
                    close_paren = index
                    break
        if close_paren < 0:
            raise RuntimeError(f"Tensor API debug ABI: unbalanced parameter list for kernel {func_name!r}")

        # A kernel with no explicit arguments (including an all-constexpr kernel)
        # prints an empty parameter list; a leading comma would be a syntax error.
        existing_params = source[open_paren + 1:close_paren]
        if existing_params.strip():
            injected = ", __gm__ uint8_t* dump_addr"
        elif "\n" in existing_params:
            injected = "\n    __gm__ uint8_t* dump_addr"
        else:
            injected = "__gm__ uint8_t* dump_addr"
        source = source[:close_paren] + injected + source[close_paren:]
        body_start = source.find("{", close_paren + len(injected))
        if body_start < 0:
            raise RuntimeError(f"Tensor API debug ABI: no function body for kernel {func_name!r}")
        return source[:body_start + 1] + "\n    (void)dump_addr;" + source[body_start + 1:]

    def lower_translate(self, mod, func_name: str) -> str:
        """In-process lowering + translation: libpyasc ``ModuleOp`` → AscendC."""
        from asc.runtime import utils
        utils.FileUtils.dump_file(self.dump_dir, "codegen.mlir", str(mod))
        self.preprocess_module(mod)
        if self.options.run_passes:
            self.run_passes(mod)
        # Postprocessing classifies kernel type / debug independently of the pass
        # pipeline, exactly as ``Compiler.run`` does.
        self.postprocess_module(mod)
        utils.FileUtils.dump_file(self.dump_dir, "ascir.mlir", str(mod))
        source = self.run_translation(mod)
        if self.enable_debug:
            source = self._gen_init_dump_code(source, func_name)
        utils.FileUtils.dump_file(self.dump_dir, "ascendc.cpp", source)
        return source

    def lower_translate_inprocess(self, mod, func_name: str) -> str:
        return self.lower_translate(mod, func_name)

    def run_inprocess(self, mod, func_name: str) -> CompiledKernel:
        return self.run(mod, func_name)

    def _compilation_target(self) -> CompilationTarget:
        target = CompilationTarget.get(self.options.kernel_type, self.arch)
        if not self.options.npu_arch:
            return target
        if self.options.kernel_type in (
                KernelType.AIV_ONLY,
                KernelType.MIX_AIV_1_0,
                KernelType.MIX_AIV_HARD_SYNC,
        ):
            # Host SoC may be C220. dav-3510 vector copies still need the
            # C310 vec ISA; dav-c220-vec rejects destkit QuantMode enums,
            # and a bare --npu-arch=dav-3510 cube ELF writes nothing on sim.
            if self.options.npu_arch == "dav-3510":
                vec = CompilationTarget.get(self.options.kernel_type, CompilationArch.C310)
                return CompilationTarget(
                    common_arch=vec.common_arch or "dav-c310-vec",
                    vec_arch=vec.vec_arch,
                    cube_arch=vec.cube_arch,
                    common_options=target.common_options,
                    vec_options=target.vec_options,
                    cube_options=target.cube_options,
                )
            return target
        return CompilationTarget(
            common_arch=self.options.npu_arch,
            vec_arch=self.options.npu_arch,
            cube_arch=self.options.npu_arch,
            common_options=target.common_options,
            vec_options=target.vec_options,
            cube_options=target.cube_options,
        )

    def _extra_include_dirs(self, ascend_path: str) -> List[str]:
        dirs: List[str] = []
        # Prefer a checkout of current asc-devkit (native Tensor API) when
        # present; CANN-packaged headers may still be the PascalCase legacy.
        for root in self._devkit_roots():
            for path in (os.path.join(root, "include"), root):
                if os.path.isdir(path):
                    dirs.extend(["-I", path])
        # The toolkit keeps the asc tree under a per-platform directory
        # (<aarch64|x86_64>-linux/asc), not directly under the toolkit root, so
        # try the host's own spelling before the flat fallback.
        asc_api_root = os.path.join(ascend_path, "asc")
        for platform_dir in ("aarch64-linux", "x86_64-linux", "%s-linux" % platform.machine()):
            candidate = os.path.join(ascend_path, platform_dir, "asc")
            if os.path.isdir(candidate):
                asc_api_root = candidate
                break
        include_dirs = [
            os.path.join(asc_api_root, "include"),
            asc_api_root,
        ]
        # The toolkit headers under that asc tree include "version/asc_devkit_version.h",
        # which ships in the sibling platform include directory rather than inside the
        # asc tree. Without it the toolkit's own headers fail to preprocess.
        platform_include = os.path.join(os.path.dirname(asc_api_root), "include")
        if os.path.isdir(os.path.join(platform_include, "version")):
            include_dirs.append(platform_include)
        for path in include_dirs:
            dirs.extend(["-I", path])
        return dirs

    @staticmethod
    def _devkit_roots() -> List[str]:
        roots: List[str] = []
        for env_name in ("ASC_DEVKIT_PATH", "ASCEND_DEVKIT_PATH"):
            value = os.environ.get(env_name)
            if value:
                roots.append(value)
        for candidate in ("/root/asc-devkit", os.path.join(os.path.expanduser("~"), "asc-devkit")):
            if os.path.isdir(os.path.join(candidate, "include", "tensor_api")):
                roots.append(candidate)
        seen: set[str] = set()
        unique: List[str] = []
        for root in roots:
            if root not in seen:
                seen.add(root)
                unique.append(root)
        return unique

    @staticmethod
    def _validate_native_devkit(include_flags: List[str], source: str) -> None:
        """Require the current asc-devkit native Tensor API header tree.

        TE emits only native ``asc::te`` calls, so a CANN-packaged legacy Ascend C
        header tree is not a valid fallback: ``tensor_api/tensor.h`` may exist,
        but ``tensor_api/arch/sync/sync_pipe.h`` (native ``sync_pipe``) and the
        debug print surface are what the generated source actually needs.
        """
        roots = [include_flags[i + 1] for i in range(len(include_flags) - 1) if include_flags[i] == "-I"]

        def find(relpath: str) -> Optional[str]:
            for root in roots:
                candidate = os.path.join(root, relpath)
                if os.path.isfile(candidate):
                    return candidate
            return None

        def fail(relpath: str, detail: str) -> NoReturn:
            raise RuntimeError(f"Tensor API codegen requires a current asc-devkit providing {relpath!r}: {detail} "
                               f"Searched include roots: {', '.join(roots) or '<none>'}. "
                               "The TE backend uses native Tensor API actions with only two scoped event helpers "
                               "and does not fall back to CANN-packaged legacy headers; set ASC_DEVKIT_PATH (or "
                               "ASCEND_DEVKIT_PATH) to an asc-devkit checkout.")

        tensor_h = find("tensor_api/tensor.h")
        if tensor_h is None:
            fail("tensor_api/tensor.h", "the native Tensor API entry header is missing.")
        sync_h = find("tensor_api/arch/sync/sync_pipe.h")
        if sync_h is None:
            fail("tensor_api/arch/sync/sync_pipe.h", "same-pipeline and token waits use asc::te::sync_pipe.")
        sync_text = Path(sync_h).read_text(encoding="utf-8")
        if "sync_pipe(pipe_t" not in sync_text:
            fail("tensor_api/arch/sync/sync_pipe.h", "the header does not declare asc::te::sync_pipe(pipe_t).")
        if _NATIVE_PRINT_INCLUDE in source:
            print_h = find("tensor_api/utils/print.h")
            if print_h is None:
                fail("tensor_api/utils/print.h", "native te.printf / print_layout / print_tensor need it.")
            print_text = Path(print_h).read_text(encoding="utf-8")
            missing = [name for name in ("void print(", "print_layout(", "print_tensor(") if name not in print_text]
            if missing:
                fail("tensor_api/utils/print.h", f"the header lacks {', '.join(missing)}.")

        if _NATIVE_VECTOR_INCLUDE in source and find("tensor_api/experimental/vector_ops.h") is None:
            fail("tensor_api/experimental/vector_ops.h", "vector arithmetic helpers include it.")
        if '#include "tensor_api/arch/sync/mutex.h"' in source and find("tensor_api/arch/sync/mutex.h") is None:
            fail("tensor_api/arch/sync/mutex.h", "pipeline mutex scopes require the native mutex API.")

    def _arch_flag(self, arch: str) -> str:
        if arch in {"dav-2002", "dav-2201", "dav-3510"}:
            return "--npu-arch=%s" % arch
        return "--cce-aicore-arch=%s" % arch

    def _gen_dst_kernel(self, tmp_dir: str, src: Path, dst: Path) -> None:
        from asc.lib.utils import get_ascend_path
        target = self._compilation_target()
        common_options = []
        ascend_path = get_ascend_path()
        tikcpp_path = os.path.realpath(os.path.join(ascend_path, "compiler", "tikcpp"))
        cann_version_file_path = os.path.join(tikcpp_path, "..", "..", "include", "version", "cann_version.h")
        if os.path.exists(cann_version_file_path):
            common_options += ["-include", cann_version_file_path]
        # Current asc-devkit (native Tensor API) must win over tikcfw
        # `utils/sys_macros.h`, otherwise BiSheng sees a g_coreType redefinition.
        native_includes = self._extra_include_dirs(str(ascend_path))
        self._validate_native_devkit(native_includes, src.read_text(encoding="utf-8"))
        common_options.extend(native_includes)
        common_options += [
            "-I",
            os.path.join(tikcpp_path, "tikcfw"), "-I",
            os.path.join(tikcpp_path, "tikcfw/impl"), "-I",
            os.path.join(tikcpp_path, "tikcfw/interface")
        ]
        if self.options.bisheng_options:
            common_options.extend(self.options.bisheng_options)
        common_options.extend(target.common_options)
        if (self.options.kernel_type in [KernelType.MIX_AIC_1_1, KernelType.MIX_AIC_1_2]
                and self.options.npu_arch == "dav-3510"):
            # The NPU-target driver emits both AIC and AIV entries in one object
            # with -cce-enable-mix. Compiling it twice duplicates both symbols.
            dst_mix_file = Path(tmp_dir) / "output_mix.o"
            cmds = self._get_compiler_cmd(target.common_arch, src, dst_mix_file, common_options)
            self._run_cmd(cmds, "compile")
            self._run_cmd([self.linker, "-m", "aicorelinux", "-Ttext=0",
                           str(dst_mix_file), "-static", "-o",
                           str(dst)], "link")
        elif self.options.kernel_type in [KernelType.MIX_AIC_1_1, KernelType.MIX_AIC_1_2]:
            dst_cube_file = Path(tmp_dir) / "output_cube.o"
            cmds = self._get_compiler_cmd(target.cube_arch, src, dst_cube_file, common_options)
            self._run_cmd(cmds, "compile")
            dst_vec_file = Path(tmp_dir) / "output_vec.o"
            cmds = self._get_compiler_cmd(target.vec_arch, src, dst_vec_file, common_options)
            self._run_cmd(cmds, "compile")
            link_cmd = [
                self.linker, "-m", "aicorelinux", "-Ttext=0",
                "%s" % str(dst_cube_file),
                "%s" % str(dst_vec_file), "-static", "-o",
                "%s" % str(dst)
            ]
            self._run_cmd(link_cmd, "link")
        elif self.options.kernel_type in [
                KernelType.MIX_AIC_1_0, KernelType.MIX_AIC_HARD_SYNC, KernelType.MIX_AIV_1_0,
                KernelType.MIX_AIV_HARD_SYNC
        ]:
            dst_mix_file = Path(tmp_dir) / "output_mix_aic.o"
            if self.options.kernel_type in [KernelType.MIX_AIV_1_0, KernelType.MIX_AIV_HARD_SYNC]:
                dst_mix_file = Path(tmp_dir) / "output_mix_aiv.o"
            cmds = self._get_compiler_cmd(target.common_arch, src, dst_mix_file, common_options)
            self._run_cmd(cmds, "compile")
            link_cmd = [
                self.linker, "-m", "aicorelinux", "-Ttext=0",
                "%s" % str(dst_mix_file), "-static", "-o",
                "%s" % str(dst)
            ]
            self._run_cmd(link_cmd, "link")
        else:
            cmds = self._get_compiler_cmd(target.common_arch, src, dst, common_options)
            self._run_cmd(cmds, "compile")
            link_cmd = [self.linker, "-m", "aicorelinux", "-Ttext=0", "%s" % str(dst), "-static", "-o", "%s" % str(dst)]
            self._run_cmd(link_cmd, "link")

    def _get_compiler_cmd(self, arch: str, src_path: Path, dst_path: Path, common_options: List[str]) -> List[str]:
        opt_level = "-O" + str(self.options.opt_level)
        compile_cmds = [self.compiler, "-c", "-x", "cce", opt_level]
        compile_cmds += [str(src_path), self._arch_flag(arch), "--cce-aicore-only", "-o", str(dst_path)]
        npu = self.options.npu_arch
        if npu in {"dav-2002", "dav-2201", "dav-3510"} and arch not in {"dav-2002", "dav-2201", "dav-3510"}:
            compile_cmds.append("--npu-arch=%s" % npu)
        compile_cmds += common_options
        if not self.enable_debug:
            compile_cmds += ["-DASCENDC_DUMP=0"]
        else:
            compile_cmds += ["-DASCENDC_DUMP=1"]
        if self.options.debug:
            compile_cmds += ["-g", "-mllvm", "--cce-aicore-jump-expand=true"]
        vf_len = self.options.vf_vec_len
        c310_vector = (arch == "dav-c310-vec"
                       or (npu == "dav-3510"
                           and self.options.kernel_type in [KernelType.MIX_AIC_1_1, KernelType.MIX_AIC_1_2]))
        if vf_len is None and c310_vector:
            vf_len = 256
        if vf_len is not None and (self.arch == CompilationArch.C310 or c310_vector):
            compile_cmds += ["-Xclang", f"-fcce-vf-vl={vf_len}"]
        if self.options.auto_sync:
            compile_cmds += ["--cce-auto-sync", "-mllvm", "-api-deps-filter"]
            if self.options.auto_sync_log != "":
                compile_cmds += ["-cce-auto-sync-log=%s" % self.options.auto_sync_log]
        if self.options.kernel_type in [KernelType.MIX_AIC_1_1, KernelType.MIX_AIC_1_2]:
            compile_cmds += ["-cce-enable-mix"]
            compile_cmds += ["-D__MIX_CORE_MACRO__=1"]
        if self.options.kernel_type == KernelType.MIX_AIC_1_1:
            compile_cmds += ["-D__MIX_CORE_AIC_RATION__=1"]
        compile_cmds += ["-D__NPU_TILING__", "-DTILING_KEY_VAR=0"]
        return compile_cmds


class TeJITFunction(JITFunction):
    """Tensor API ``@asc.jit``: ``TeTrace`` codegen + ``TeCompiler``."""

    compiler: Type[TeCompiler] = TeCompiler
    _te_inprocess = True

    def _run_with_options(self, launch_options, args, kwargs):
        if not kwargs.get("te_ring_pages", self.default_options.get("te_ring_pages", 0)):
            return super()._run_with_options(launch_options, args, kwargs)
        import json
        from ..pipeline import validate_launch
        prereqs, actual = self.create_compile_prereqs(*args, **kwargs)
        key = self._gen_cache_factors(prereqs)
        if not hasattr(self, "_pipeline_contracts"):
            self._pipeline_contracts = {}
        if key not in self._pipeline_contracts:
            mod = self._run_codegen_te(prereqs)
            try:
                self._pipeline_contracts[key] = json.loads(mod.op.get_str_attr("asc.te_pipeline_plan"))
            finally:
                self._te_trace.close()
                self._te_trace = None
        validate_launch(self._pipeline_contracts[key], actual, launch_options.core_num)
        kernel, cache_key = self._compile_and_cache(prereqs)
        self._run_launcher(kernel, launch_options, actual, cache_key)

    def _gen_cache_factors(self, prereqs):
        from asc.lib.utils import get_ascend_path
        from .cache import environment_key

        if not hasattr(self, "_te_environment_key"):
            self._te_environment_key = environment_key(tuple(TeCompiler._devkit_roots()), str(get_ascend_path()),
                                                       os.environ.get("PYASC_COMPILER", "bisheng"),
                                                       os.environ.get("PYASC_LINKER", "ld.lld"),
                                                       str(Path(__file__).resolve().parents[1]))
        return super()._gen_cache_factors(prereqs) + ";te_environment=" + self._te_environment_key

    @staticmethod
    def get_arg_dtype(arg_type):
        if isinstance(arg_type, TensorArgType):
            return arg_type.cache_key
        return JITFunction.get_arg_dtype(arg_type)

    def _run_codegen(self, spec: Specialization, options):
        try:
            return self._run_codegen_te_native(spec, options, npu_arch=getattr(options, "npu_arch", None))
        except Exception as exc:
            _reraise_te_compile_failure(exc)

    def _run_codegen_te(self, prereqs: CompilePrereqs):
        npu_arch = resolve_npu_arch(prereqs.compile_options)
        return self._run_codegen_te_native(
            Specialization(prereqs.arg_types, prereqs.constexprs),
            prereqs.compile_options,
            npu_arch=npu_arch,
        )

    def infer_runtime_arg_types(self, runtime_args, annotations):
        types = {}
        for name, value in runtime_args.items():
            if _is_implicit_te_tensor(value, annotations.get(name, object)):
                types[name] = _tensor_arg_type(value)
            else:
                types[name] = self.get_arg_type(_launch_te_buffer(value))
        return types

    def expand_launch_args(self, runtime_args, arg_types):
        from asc.experimental.te.tensor import host_tensor_buffer
        from .memory import tensor_launch_buffer
        out = []
        for name, value in runtime_args.items():
            arg = arg_types[name]
            if isinstance(arg, TensorArgType):
                buf = host_tensor_buffer(value)
                out.append(tensor_launch_buffer(buf))
                if arg.dynamic:
                    out.extend(arg.runtime_values)
            else:
                out.append(_launch_te_buffer(value))
        return tuple(out)

    def _run_codegen_te_native(self, spec: Specialization, options, npu_arch: Optional[str] = None):
        """Trace a Tensor API kernel into structured ``te.*`` IR and lower in place."""
        from asc.experimental.te._arch import npu_arch_id
        from asc.experimental.te._te_trace import lower_te_to_emitasc, trace_te_module
        from asc.language.core.dtype import KnownTypes as KT
        arg_specs = []
        for name, arg in spec.args.items():
            if isinstance(arg, TensorArgType):
                arg_specs.append({
                    "kind": "tensor",
                    "name": name,
                    "dtype": arg.dtype,
                    "shape": arg.shape,
                    "stride": arg.stride,
                    "dynamic": arg.dynamic,
                    "pattern": None if arg.pattern is None else getattr(arg.pattern, "name", arg.pattern),
                    "frame_args": arg.frame_args,
                    "trait": getattr(arg, "trait", None),
                })
            elif isinstance(arg, PointerArgType):
                arg_specs.append(arg.dtype)
            elif isinstance(arg, PlainArgType) and arg.dtype in (KT.int_, KT.int32):
                arg_specs.append("i32")
            else:
                detail = f" ({arg.dtype})" if hasattr(arg, "dtype") else ""
                raise NotImplementedError(f"Tensor API in-process backend supports GM-pointer, runtime i32, "
                                          f"Constexpr, and implicit tensor kernel arguments; "
                                          f"argument {name!r} is {arg.__class__.__name__}{detail}.")
        if npu_arch is None:
            npu_arch = getattr(options, "npu_arch", None)
        trace = trace_te_module(self.fn, arg_specs, func_name=self.fn.__name__, constexprs=spec.constexprs)
        self._te_trace = trace
        try:
            trace.finalize()
            lower_te_to_emitasc(trace.module, materialize_layout=False, target=npu_arch_id(npu_arch), options=options)
            if not trace.module.verify():
                raise RuntimeError("te_native: te-to-emitasc lowering failed verify()")
        except Exception:
            trace.close()
            self._te_trace = None
            raise
        return trace.module

    def _compile_kernel(self, prereqs: CompilePrereqs) -> CompiledKernel:
        try:
            mod = self._run_codegen_te(prereqs)
            return self._run_compiler(mod, prereqs.compile_options)
        except Exception as exc:
            _reraise_te_compile_failure(exc)
        finally:
            trace = getattr(self, "_te_trace", None)
            if trace is not None:
                trace.close()
                self._te_trace = None

    def _run_compiler(self, mod, options: CompileOptions) -> CompiledKernel:
        try:
            compiler = self.compiler(options)
            return compiler.run(mod, self.fn.__name__)
        except Exception as exc:
            _reraise_te_compile_failure(exc)


def _launch_te_buffer(value):
    from asc.experimental.te.tensor import host_tensor_buffer
    return host_tensor_buffer(value)


def _is_te_tensor_annotation(ann) -> bool:
    from typing import get_origin
    if isinstance(ann, str):
        return ann == "GlobalTensor" or ann.endswith(".GlobalTensor")
    origin = get_origin(ann) or ann
    if origin is object or origin is None:
        return False
    return getattr(origin, "__name__", "") == "GlobalTensor" and getattr(origin, "_te_kind", None) == "tensor"


def _is_array_like(value) -> bool:
    if getattr(value, "_host_buffer", None) is not None:
        return True
    try:
        import torch
        if isinstance(value, torch.Tensor) and value.dim() != 0:
            return True
    except ModuleNotFoundError:
        pass
    import numpy as np
    return isinstance(value, np.ndarray) and value.ndim != 0


def _is_mock_tensor(value) -> bool:
    return type(value).__name__ == "MockTensor"


def _is_implicit_te_tensor(value, ann) -> bool:
    """True when a launch value should bind as a Te tensor (CuTe implicit Tensor).

    Requires a ``te.GlobalTensor`` annotation so unannotated / ``GlobalAddress``
    arrays stay raw GM pointers (tutorials 06–13). A ``from_dlpack`` wrapper
    passed to a pointer-annotated argument is unwrapped to its host buffer.
    """
    if not _is_te_tensor_annotation(ann):
        return False
    return _is_array_like(value) or _is_mock_tensor(value) or getattr(value, "_host_buffer", None) is not None


def _tensor_arg_type(value) -> TensorArgType:
    from .tensor_args import TensorArgType as TeTensorArgType, tensor_arg_type
    if _is_mock_tensor(value):
        from ..layout import make_nd_ext_layout
        layout = make_nd_ext_layout(16, 16)
        return TeTensorArgType(value.dtype, layout, layout)
    return tensor_arg_type(value)


__all__ = [
    "prepare_torch_launch",
    "TeCompileOptions",
    "TeCompiler",
    "TeJITFunction",
    "annotate_te_execution_domains",
    "infer_compilation_arch",
    "kernel_uses_tensor_api",
    "resolve_npu_arch",
    "select_te_jit",
    "uses_inprocess_te_path",
    "_reraise_te_compile_failure",
]
