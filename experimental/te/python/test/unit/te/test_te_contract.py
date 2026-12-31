# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Living Tensor API contract: inventories in docs/python-api/te/contract_tables.md
must stay in lock-step with asc.experimental.te.__all__ and Te Ops.td.

New public symbols are added by updating the guide in the same change, not by
feel. Frontend-only Deferred names must not be imported onto master.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[6]
_GUIDE = Path(__file__).resolve().parent / "data" / "contract_tables.md"
_OPS_TD = _REPO_ROOT / "experimental" / "te" / "include" / "te" / "Dialect" / "Te" / "IR" / "Ops.td"
_TE_INIT = _REPO_ROOT / "experimental" / "te" / "python" / "asc" / "experimental" / "te" / "__init__.py"

_STATUSES = frozenset({"Normative", "Legacy", "Harvest", "Deferred"})

# Frontend-only names that must not appear in master asc.experimental.te.__all__.
_FRONTEND_EXTRAS_NOT_ON_MASTER = frozenset({
    "LayoutTraitDefault",
    "LayoutTraitScale",
    "LayoutTraitFP4",
    "make_l0c_compat_layout",
    "Tensor",
    "GlobalTensorSlice",
    "CopyMode",
    "Img2ColParams",
})


def _parse_contract_table(name: str) -> list[tuple[str, str]]:
    text = _GUIDE.read_text(encoding="utf-8")
    start = f"<!-- te-contract:{name} -->"
    end = f"<!-- /te-contract:{name} -->"
    begin = text.find(start)
    stop = text.find(end)
    if begin < 0 or stop < 0 or stop <= begin:
        raise AssertionError(f"missing te-contract markers for {name!r} in {_GUIDE}")
    block = text[begin + len(start):stop]
    rows: list[tuple[str, str]] = []
    for line in block.splitlines():
        match = re.match(r"^\|\s*`([^`]+)`\s*\|\s*(Normative|Legacy|Harvest|Deferred)\s*\|", line)
        if match:
            rows.append((match.group(1), match.group(2)))
    if not rows:
        raise AssertionError(f"no contract rows parsed from table {name!r}")
    return rows


def _flattened_dtype_names(tree: ast.Module) -> list[str]:
    """Statically expand ``_DTYPE_NAMES`` (the flattened dtype aliases).

    The runtime list comes from ``vars(T)`` in registry key order; its static
    mirror is the ``if TYPE_CHECKING:`` block of ``te/__init__.py`` (``name:
    DType`` annotations in the same order — locked, order included, by
    test_dtype.py::test_static_dtype_declarations_match_registry).
    """
    for node in tree.body:
        if not (isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING"):
            continue
        names = [
            stmt.target.id
            for stmt in node.body
            if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name)
            and isinstance(stmt.annotation, ast.Name) and stmt.annotation.id == "DType"
        ]
        if names:
            return names
    raise AssertionError(f"could not find the TYPE_CHECKING dtype mirror block in {_TE_INIT}")


def _source_te_all() -> list[str]:
    """Read ``asc.experimental.te.__all__`` from source so the contract does not depend on
    whichever ``asc`` package happens to be installed in the environment.

    Handles both the ``__all__ = [...]`` literal and the
    ``__all__ += _DTYPE_NAMES`` augmentation (flattened dtype aliases).
    """
    tree = ast.parse(_TE_INIT.read_text(encoding="utf-8"))
    names: list[str] | None = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            if not any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets):
                continue
            if not isinstance(node.value, (ast.List, ast.Tuple)):
                raise AssertionError("asc.experimental.te.__all__ must be a list or tuple literal")
            names = []
            for elt in node.value.elts:
                if not isinstance(elt, ast.Constant) or not isinstance(elt.value, str):
                    raise AssertionError("asc.experimental.te.__all__ entries must be string literals")
                names.append(elt.value)
        elif isinstance(node, ast.AugAssign):
            if not (isinstance(node.target, ast.Name) and node.target.id == "__all__"):
                continue
            if names is None:
                raise AssertionError("__all__ += ... appears before the __all__ literal")
            if isinstance(node.value, ast.Name) and node.value.id == "_DTYPE_NAMES":
                names.extend(_flattened_dtype_names(tree))
            elif isinstance(node.value, (ast.List, ast.Tuple)):
                for elt in node.value.elts:
                    if not isinstance(elt, ast.Constant) or not isinstance(elt.value, str):
                        raise AssertionError("__all__ augmentation entries must be string literals")
                    names.append(elt.value)
            else:
                raise AssertionError("unsupported __all__ augmentation; use a string list or _DTYPE_NAMES")
    if names is None:
        raise AssertionError(f"could not find __all__ in {_TE_INIT}")
    return names


def _ops_td_mnemonics() -> list[str]:
    text = _OPS_TD.read_text(encoding="utf-8")
    return [f"te.{m}" for m in re.findall(r': Te_(?:InferAction|Infer)?Op<"([A-Za-z0-9_]+)"', text)]


def test_guide_exists():
    assert _GUIDE.is_file(), f"living contract missing: {_GUIDE}"


def test_te_all_matches_contract():
    rows = _parse_contract_table("te")
    documented = [name for name, _ in rows]
    documented_set = set(documented)
    public = _source_te_all()
    public_set = set(public)

    assert len(documented) == len(documented_set), (
        "duplicate te contract rows: "
        f"{sorted(name for name in documented_set if documented.count(name) > 1)}")
    missing = sorted(public_set - documented_set)
    extra = sorted(documented_set - public_set)
    assert not missing, f"public symbols missing from the living contract: {missing}"
    assert not extra, f"contract rows that are not in asc.experimental.te.__all__: {extra}"
    assert documented == public, (
        "te contract order must follow asc.experimental.te.__all__ "
        f"(first mismatch at index {next(i for i, (a, b) in enumerate(zip(documented, public)) if a != b)})")


def test_te_contract_statuses_and_imports():
    rows = _parse_contract_table("te")
    unknown = sorted({status for _, status in rows if status not in _STATUSES})
    assert not unknown, f"unknown statuses in te contract: {unknown}"
    try:
        import asc
        te = asc.experimental.te
    except Exception as exc:
        pytest.skip(f"workspace asc.experimental.te is not importable: {exc}")
    te_file = getattr(te, "__file__", "") or ""
    if "/te/" not in te_file.replace("\\", "/") and not te_file.replace("\\", "/").endswith("/te/__init__.py"):
        pytest.skip("installed asc.experimental.te is not python/asc/experimental/te; source __all__ is the contract")
    for name, _status in rows:
        assert hasattr(te, name), f"asc.experimental.te.{name} is documented but not importable"


# CANN 9.3.0 retires the 9.2.0 PascalCase member spellings: the installed
# Tensor API headers mark Capacity/Data/Engine/Get/Layout/Rank/SetL2CacheHint/
# Shape/Size/Slice/Stride/Tensor with ASC_DEPRECATED, each naming its snake_case
# replacement. te must not add a wrapper for a deprecated spelling, and the
# aliases it already had must say so when they are reached.
#
# Only Engine is such an alias. The one other collision on the package surface
# is te's own Layout class, which is not the deprecated Layout() member that
# returns a tensor's layout. Both are listed so the distinction is a decision on
# record rather than an oversight. te.typing.Shape and te.typing.Stride also
# share a name with a retired member, but they are aliases for TupleLike inside
# a submodule and never reach __all__, so they are not part of this surface.
_DEPRECATED_ALIASES = {"Engine"}
_NAME_COLLISIONS_NOT_ALIASES = {"Layout"}


def test_deprecated_tensor_api_names_are_not_wrapped_and_aliases_warn():
    from asc.experimental.te._tensor_api_deprecated import AscTensorApiDeprecationWarning
    from asc.experimental.te._tensor_api_deprecated import get_deprecated_tensor_apis

    deprecated = get_deprecated_tensor_apis()
    assert deprecated, "the Tensor API deprecation snapshot is empty"

    import asc.experimental.te as te
    exposed = set(te.__all__) & set(deprecated)
    assert exposed == _DEPRECATED_ALIASES | _NAME_COLLISIONS_NOT_ALIASES, (
        "the set of deprecated Tensor API names te exposes changed: "
        f"{sorted(exposed)}; classify the new/removed ones here before landing")

    for name in sorted(_DEPRECATED_ALIASES):
        row = dict(_parse_contract_table("te")).get(name)
        assert row == "Legacy", f"{name} warns as deprecated but its contract row is {row!r}"
        with pytest.warns(AscTensorApiDeprecationWarning) as caught:
            value = getattr(te, name)
        message = str(caught[0].message)
        info = deprecated[name]
        assert info.version in message, f"{name} warning omits the deprecating version: {message}"
        assert info.replacement in message, f"{name} warning omits the replacement: {message}"
        # The alias must still resolve, so existing callers keep working.
        assert value is not None


# Public Tensor API free functions te has no counterpart for, each with the
# reason it is absent. The scan covers _FREE_FUNCTION_HEADERS below, so only
# coshape and print are reached by it; the other four are recorded here because
# they are the rest of the measured gap (get_cache_mode / make_sub_tensor /
# squeeze are members of tensor_interface.h, keep_mark is in utils.h), and they
# are what an audit against a newer devkit should re-check first.
#
#   get_cache_mode  reads back the mode GlobalTensor.set_l2_cache_hint stores,
#                   but reads it off the *engine type* in a constexpr, so it is
#                   a compile-time query. te carries the mode as an attribute of
#                   the set_l2_cache_hint op instead, so a getter would need the
#                   mode modelled as tensor state before it could be wrapped.
#   make_sub_tensor the static factory that both base_tensor::operator() and
#                   slice() route through to build a sub-tensor, rather than a
#                   separate user-facing capability; te reaches the same result
#                   through te.slice_ and the tensor [] path.
#   coshape         same value as cosize - see the layout-algebra section of
#                   developer/cube_vector_programming_model.md.
#   print           the device print family; sized by next_work.md item 18.
#   squeeze         frontend-only, deliberately not on master.
#   keep_mark       declared but never used by the toolkit; dead surface.
_UNIMPLEMENTED_PUBLIC_FUNCTIONS = {
    "get_cache_mode",
    "make_sub_tensor",
    "keep_mark",
}
# `print` is not listed: te exports a `print` now, so by name the public free
# function has a counterpart. It is the *host* form - the device
# `asc::te::print` from utils/print.h is still unbound, and that half stays
# charter item 18. Listing it here would make the stale check below fire, which
# is the check doing its job: a name cannot be both exported and classified as
# unimplemented.

# Headers that declare consumer-facing free functions. tensor_interface.h and
# the *_trait.h / *_op.h / *_atom.h files are excluded: they declare members and
# types, whose te counterparts are the PascalCase classes next_work.md item 21
# covers, so a free-function scan over them only yields their constructors.
_FREE_FUNCTION_HEADERS = ("layout_interface.h", "print.h", "copy.h", "mmad.h", "pointer.h")


def _scanned_public_free_functions():
    """Free-function names the installed Tensor API declares publicly, or None."""
    from asc.experimental.te._tensor_api_deprecated import find_tensor_api_include_root

    root = find_tensor_api_include_root()
    if root is None:
        return None
    root = Path(root)
    if not root.is_dir():
        return None
    decl = re.compile(r'^\s*(?:template\s*<[^>]*>\s*)?__aicore__[^;(]*?\b([a-z_][a-z0-9_]*)\s*\(', re.M)
    names = set()
    for header in _FREE_FUNCTION_HEADERS:
        path = next(root.rglob(header), None)
        if path is None or "experimental" in path.parts:
            continue
        names.update(m.group(1) for m in decl.finditer(path.read_text(errors="replace")))
    names -= {"decltype"}  # a return-type keyword the declaration regex catches
    return names or None


def test_public_tensor_api_free_functions_are_accounted_for():
    scanned = _scanned_public_free_functions()
    if scanned is None:
        pytest.skip("asc-devkit Tensor API headers not found")

    import asc.experimental.te as te
    unaccounted = sorted(scanned - set(te.__all__) - _UNIMPLEMENTED_PUBLIC_FUNCTIONS)
    assert not unaccounted, ("the installed Tensor API declares free functions te neither exports nor "
                             f"classifies: {unaccounted}. Either implement them or add each to "
                             "_UNIMPLEMENTED_PUBLIC_FUNCTIONS with its reason.")

    # The classified set must not go stale in the other direction either: a name
    # cannot be listed as unimplemented once te exports it.
    stale = sorted(_UNIMPLEMENTED_PUBLIC_FUNCTIONS & set(scanned) & set(te.__all__))
    assert not stale, f"listed as unimplemented but te exports them: {stale}"


def test_te_ops_match_contract():
    rows = _parse_contract_table("te_ops")
    documented = [name for name, _ in rows]
    documented_set = set(documented)
    ops = _ops_td_mnemonics()
    ops_set = set(ops)

    assert ops, f"failed to parse Te ops from {_OPS_TD}"
    assert len(documented) == len(documented_set), (
        "duplicate Te-op contract rows: "
        f"{sorted(name for name in documented_set if documented.count(name) > 1)}")
    missing = sorted(ops_set - documented_set)
    extra = sorted(documented_set - ops_set)
    assert not missing, f"Ops.td ops missing from the living contract: {missing}"
    assert not extra, f"contract Te ops that are not in Ops.td: {extra}"
    assert documented == ops, ("Te-op contract order must follow Ops.td definition order "
                               f"(documented={documented}, ops={ops})")


def test_te_ops_statuses():
    rows = _parse_contract_table("te_ops")
    unknown = sorted({status for _, status in rows if status not in _STATUSES})
    assert not unknown, f"unknown statuses in Te-op contract: {unknown}"


def test_frontend_extras_are_not_on_master():
    rows = _parse_contract_table("frontend")
    documented_roots = []
    for name, status in rows:
        assert status in _STATUSES, f"{name} has unknown status {status}"
        root = name.split(".", 1)[0]
        if root != "_dispatch":
            documented_roots.append(root)
    leaked = sorted(set(documented_roots) & set(_source_te_all()))
    assert not leaked, f"frontend-only contract names leaked into master __all__: {leaked}"
    missing = sorted(_FRONTEND_EXTRAS_NOT_ON_MASTER - set(documented_roots))
    extra = set(documented_roots) - _FRONTEND_EXTRAS_NOT_ON_MASTER - {"_dispatch"}
    assert not missing, f"frontend extras missing from the living contract: {missing}"
    assert extra <= {"advanced", "capability", "deferred",
                     "errors"}, (f"unexpected frontend-root rows: {sorted(extra)}")


def test_legacy_paths_table_present():
    rows = dict(_parse_contract_table("legacy_paths"))
    required = (
        "@asc.jit(te_upstream=True)",
        "CodegenOptions.te_inprocess",
        "experimental/te/python/asc/experimental/te/matmul_tensor_api.py",
        "python/asc/tensor_dsl/",
    )
    missing = [name for name in required if name not in rows]
    assert not missing, f"legacy-path rows missing: {missing}"
    assert all(rows[name] == "Legacy" for name in required)
    removed = (
        "python/asc/tensor_dsl/_upstream.py",
        "experimental/te/python/asc/experimental/te/_upstream.py",
        "python/asc/tensor_dsl/jit.py call_opaque / TeValue",
    )
    leaked = [name for name in removed if name in rows]
    assert not leaked, f"removed leftover paths still in the contract: {leaked}"
    te_root = _REPO_ROOT / "experimental" / "te" / "python" / "asc" / "experimental" / "te"
    assert not (te_root / "_upstream.py").is_file()
    jit_src = (te_root / "jit.py").read_text(encoding="utf-8")
    assert "class TeValue" not in jit_src
    assert "create_emitasc_CallOpaqueOp" not in jit_src


def test_single_trunk_table_present():
    rows = dict(_parse_contract_table("single_trunk"))
    normative = (
        "experimental/te/python/asc/experimental/te/",
        "@asc.jit",
        "copy(atom, dst, src)",
        "experimental/te/include/te/Dialect/Te/",
        "Compiler.run_inprocess",
    )
    deferred = (
        "@asc.kernel",
        "CompilerSession",
        "parse_module TE seam",
        "copy(dst, src)",
    )
    missing = [name for name in (*normative, *deferred) if name not in rows]
    assert not missing, f"single-trunk rows missing: {missing}"
    assert all(rows[name] == "Normative" for name in normative)
    assert all(rows[name] == "Deferred" for name in deferred)


def test_freeze_refs_table_present():
    rows = dict(_parse_contract_table("freeze_refs"))
    expected = {
        "ref/te-mlir-minimal-2026-08-23": "c4bea9c3f4add4ff55dfc6b932fef2d0001c1a69",
        "ref/te-python-frontend-2026-08-23": "423491128afe8ec4d774b545edea473f8f61e513",
    }
    missing = [name for name in expected if name not in rows]
    assert not missing, f"freeze-ref rows missing: {missing}"
    assert all(rows[name] == "Harvest" for name in expected)
    guide = _GUIDE.read_text(encoding="utf-8")
    for tag, sha in expected.items():
        assert sha in guide, f"{tag} is documented without its object {sha}"
