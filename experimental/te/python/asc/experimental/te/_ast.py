# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Minimal AST pre-processing for the structured ``te`` frontend (Phase E / E-1, Task 7).

Rewrites ``for <v> in range(<args>):`` in a ``@asc.jit`` te-kernel body so the ``range`` call
in the *for-iterable position* becomes ``te_range`` (the ``scf.for`` builder). Nothing else is
touched, so a plain ``range(...)`` used elsewhere is left alone. The kernel source itself is not
modified (red line); the rewrite happens on a recompiled copy at trace time.
"""
from __future__ import annotations

import ast
import inspect
import textwrap


def _is_range_for(node: ast.AST) -> bool:
    """True for a ``for ... in range(...):`` loop (the form rewritten to ``te_range``)."""
    return (isinstance(node, ast.For) and isinstance(node.iter, ast.Call) and isinstance(node.iter.func, ast.Name)
            and node.iter.func.id == "range")


class _RangeToTeRange(ast.NodeTransformer):
    """Replace the ``range`` callee of a ``for`` loop iterable with ``te_range``."""

    def visit_For(self, node: ast.For) -> ast.For:
        self.generic_visit(node)
        if _is_range_for(node):
            call = node.iter
            assert isinstance(call, ast.Call)  # guaranteed by _is_range_for
            call.func = ast.copy_location(ast.Name(id="te_range", ctx=ast.Load()), call.func)
        return node


def rewrite_te_for(fn, te_range):
    """Return a recompiled copy of ``fn`` with for-loop ``range`` -> ``te_range`` and ``te_range``
    bound into globals. Only safe for module-level kernels (no cell closure), which covers the
    Tensor API tutorials; functions with free closure variables cannot be cleanly recompiled.
    """
    try:
        src = textwrap.dedent(inspect.getsource(fn))
    except (OSError, TypeError):
        return fn
    tree = ast.parse(src)
    funcdef = tree.body[0]
    if not isinstance(funcdef, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return fn
    if getattr(fn, "__closure__", None):
        # A closure cannot be cleanly recompiled to rebind ``te_range``. Rather than silently
        # Python-unrolling a loop that was meant to lower to ``scf.for``, fail clearly when the
        # body actually contains such a loop; closure kernels without one are returned unchanged.
        if any(_is_range_for(node) for node in ast.walk(funcdef)):
            raise NotImplementedError(
                "te kernels that capture closure variables cannot lower a `for ... in range(...)` "
                "loop to scf.for; define the kernel at module level (no captured free variables)")
        return fn
    funcdef.decorator_list = []  # do not re-apply @asc.jit on the recompiled copy
    _RangeToTeRange().visit(tree)
    ast.fix_missing_locations(tree)
    new_globals = dict(fn.__globals__)
    new_globals["te_range"] = te_range
    code = compile(tree, filename=f"<te-rewrite:{fn.__name__}>", mode="exec")
    local_ns: dict = {}
    exec(code, new_globals, local_ns)  # noqa: S102 - controlled recompile of the kernel body
    return local_ns[funcdef.name]
