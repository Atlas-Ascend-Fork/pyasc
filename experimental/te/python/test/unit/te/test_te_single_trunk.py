# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Master is the only Tensor API product.

A second package, dialect, compile seam, or entry decorator is a contract
failure. The inventories live in docs/python-api/te/contract_tables.md under
``te-contract:single_trunk`` and ``te-contract:freeze_refs``.
"""
from __future__ import annotations

import ast
import re
import subprocess
from pathlib import Path

import pytest

_TE_MODULE_ROOT = Path(__file__).resolve().parents[4]
_REPO_ROOT = _TE_MODULE_ROOT.parent.parent
_GUIDE = Path(__file__).resolve().parent / "data" / "contract_tables.md"
_ASC = _REPO_ROOT / "python" / "asc"
_TE = _TE_MODULE_ROOT / "python" / "asc" / "experimental" / "te"
_TE_DIALECTS = _TE_MODULE_ROOT / "include" / "te" / "Dialect"
_ASCIR_DIALECTS = _REPO_ROOT / "include" / "ascir" / "Dialect"

_FORBIDDEN_DIALECT_DIRS = frozenset({
    "TeMinimal",
    "TeLite",
    "Te2",
    "TensorAPI",
    "Cute",
    "Fly",
    "TeFrontend",
})

_FREEZE_TAGS = {
    "ref/te-mlir-minimal-2026-08-23": "c4bea9c3f4add4ff55dfc6b932fef2d0001c1a69",
    "ref/te-python-frontend-2026-08-23": "423491128afe8ec4d774b545edea473f8f61e513",
}

_TE_PATH_EXTRA = (_ASC / "runtime" / "jit.py", )


def _parse_contract_table(name: str) -> list[tuple[str, str]]:
    text = _GUIDE.read_text(encoding="utf-8")
    start = f"<!-- te-contract:{name} -->"
    end = f"<!-- /te-contract:{name} -->"
    begin = text.find(start)
    stop = text.find(end)
    if begin < 0 or stop < 0 or stop <= begin:
        raise AssertionError(f"missing te-contract markers for {name!r} in {_GUIDE}")
    rows: list[tuple[str, str]] = []
    for line in text[begin + len(start):stop].splitlines():
        match = re.match(r"^\|\s*`([^`]+)`\s*\|\s*(Normative|Legacy|Harvest|Deferred)\s*\|", line)
        if match:
            rows.append((match.group(1), match.group(2)))
    if not rows:
        raise AssertionError(f"no contract rows parsed from table {name!r}")
    return rows


def _function_arg_names(path: Path, name: str) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return [arg.arg for arg in node.args.args]
    raise AssertionError(f"could not find function {name} in {path}")


def _source_all(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if not any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets):
            continue
        if isinstance(node.value, ast.List):
            return [
                elt.value for elt in node.value.elts if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
            ]
    raise AssertionError(f"could not find __all__ list literal in {path}")


def _call_names(tree: ast.AST) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name):
            names.add(func.id)
        elif isinstance(func, ast.Attribute):
            names.add(func.attr)
    return names


def _te_path_python_files() -> list[Path]:
    files = sorted(_TE.rglob("*.py"))
    files.extend(path for path in _TE_PATH_EXTRA if path.is_file())
    return files


def test_single_trunk_table_is_the_gate():
    rows = dict(_parse_contract_table("single_trunk"))
    assert rows["experimental/te/python/asc/experimental/te/"] == "Normative"
    assert rows["@asc.kernel"] == "Deferred"
    assert rows["copy(atom, dst, src)"] == "Normative"
    assert rows["copy(dst, src)"] == "Deferred"


def test_only_public_te_package():
    assert (_TE / "__init__.py").is_file()
    assert not (_ASC / "te.py").is_file()
    assert not (_ASC / "te").exists()
    assert not (_ASC / "kernel.py").is_file()
    assert not (_ASC / "kernel").is_dir()
    assert not (_TE / "kernel.py").is_file()
    public = _source_all(_ASC / "__init__.py")
    assert "jit" in public
    assert "experimental" in public
    assert "te" not in public
    assert "kernel" not in public


def test_tensor_dsl_shim_is_removed():
    assert not (_ASC / "tensor_dsl").exists(), "asc.experimental.te shim must stay deleted"
    assert not (_ASC / "tensor_dsl.py").is_file()


def test_ordinary_copy_is_atom_dst_src():
    args = _function_arg_names(_TE / "algorithm.py", "copy")
    assert args[:3] == ["atom", "dst", "src"], args
    advanced = _function_arg_names(_TE / "advanced.py", "copy")
    assert advanced[:3] == ["atom", "dst", "src"], advanced


def test_only_one_te_dialect_tree():
    assert (_TE_DIALECTS / "Te" / "IR" / "Ops.td").is_file()
    present = {path.name for path in _TE_DIALECTS.iterdir() if path.is_dir()}
    leaked = sorted(present & _FORBIDDEN_DIALECT_DIRS)
    assert not leaked, f"second Te dialect tree on master: {leaked}"
    assert not (_ASCIR_DIALECTS / "Te").exists(), "te dialect must not live under include/ascir/Dialect on master"
    cmake = (_ASCIR_DIALECTS / "CMakeLists.txt").read_text(encoding="utf-8")
    assert "add_subdirectory(Te)" not in cmake
    for name in _FORBIDDEN_DIALECT_DIRS:
        assert f"add_subdirectory({name})" not in cmake


def test_te_path_does_not_call_parse_module():
    callers: list[str] = []
    for path in _te_path_python_files():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        if "parse_module" in _call_names(tree):
            callers.append(str(path.relative_to(_REPO_ROOT)))
    assert not callers, f"TE path calls parse_module: {callers}"


def test_no_experiment_entry_points_on_master():
    hits: list[str] = []
    for path in _ASC.rglob("*.py"):
        if "__pycache__" in path.parts:
            continue
        text = path.read_text(encoding="utf-8")
        if "class CompilerSession" in text or re.search(r"^def kernel\s*\(", text, flags=re.MULTILINE):
            rel = path.relative_to(_REPO_ROOT)
            # Language / tutorial examples name user functions `kernel`.
            # The experiment decorator lived at python/asc/kernel.py or as
            # a public `def kernel` next to `jit`.
            if path == _ASC / "kernel.py" or path.parent == _ASC / "kernel":
                hits.append(str(rel))
            elif path.parent in {_ASC, _ASC / "runtime", _TE} and re.search(r"^def kernel\s*\(", text,
                                                                            flags=re.MULTILINE):
                hits.append(str(rel))
            if "class CompilerSession" in text:
                hits.append(f"{rel}:CompilerSession")
    assert not hits, f"experiment entry points leaked onto master: {hits}"


def test_freeze_tags_match_documented_objects():
    rows = dict(_parse_contract_table("freeze_refs"))
    for tag, sha in _FREEZE_TAGS.items():
        assert rows.get(tag) == "Harvest", f"{tag} missing from freeze_refs"
        assert sha in _GUIDE.read_text(encoding="utf-8")
    git_dir = _REPO_ROOT / ".git"
    if not git_dir.exists():
        pytest.skip("not a git checkout")
    for tag, sha in _FREEZE_TAGS.items():
        peeled = subprocess.run(
            ["git", "rev-parse", f"{tag}^{{}}"],
            cwd=_REPO_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        if peeled.returncode != 0:
            pytest.skip(f"freeze tag {tag} is not in this clone; "
                        "push the tags before deleting origin/feature/tensor-api-*")
        assert peeled.stdout.strip() == sha, (f"{tag} should point at {sha}, got {peeled.stdout.strip()}")
