# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Packaging tests for the opt-in ``asc.experimental.te`` extension.

Upstream selects extensions through ``PYASC_SETUP_EXPERIMENTAL=te``. The core
wheel must exclude TE unless explicitly enabled, while the standalone pyasc-te
wheel must contain the complete pure-Python extension surface.
"""
from __future__ import annotations

import ast
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import zipfile

import pytest

_REPO = Path(__file__).resolve().parents[6]
_SETUP = _REPO / "setup.py"
_TE_ROOT = _REPO / "experimental" / "te"
_TE_DIR = _TE_ROOT / "python" / "asc" / "experimental" / "te"


def _setup_list(name: str) -> list:
    tree = ast.parse(_SETUP.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == name for target in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError(f"{name!r} assignment not found in setup.py")


def _require_setuptools_scm():
    if importlib.util.find_spec("setuptools_scm") is None:
        pytest.skip("setuptools-scm is required to execute setup.py")


def _load_setup_module():
    _require_setuptools_scm()
    spec = importlib.util.spec_from_file_location("pyasc_setup_te_test", _SETUP)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_core_packages_exclude_te_and_exist():
    core_packages = _setup_list("core_packages")
    assert "asc.experimental" in core_packages
    assert "asc.experimental.te" not in core_packages
    assert not any(name.startswith(("asc.te", "asc.tensor_dsl")) for name in core_packages)
    for package in core_packages:
        directory = _REPO / "python" / package.replace(".", "/")
        assert directory.is_dir(), f"setup.py lists {package!r} but {directory} is missing"
        assert (directory / "__init__.py").is_file()
    assert (_TE_DIR / "__init__.py").is_file()
    assert (_TE_DIR / "README.md").is_file()
    assert (_TE_DIR / "py.typed").is_file()


def test_extension_selection_is_opt_in(monkeypatch):
    monkeypatch.delenv("PYASC_SETUP_EXPERIMENTAL", raising=False)
    setup = _load_setup_module()
    assert "asc.experimental.te" not in setup.get_setup_options().packages

    monkeypatch.setenv("PYASC_SETUP_EXPERIMENTAL", "te")
    options = setup.get_setup_options()
    assert "asc.experimental.te" in options.packages
    assert "asc.experimental.te.runtime" in options.packages
    assert options.package_data["asc.experimental.te"] == ["README.md", "py.typed"]
    assert options.package_dirs["asc.experimental.te"] == "experimental/te/python/asc/experimental/te"


def test_extension_selection_rejects_unknown_names(monkeypatch):
    monkeypatch.setenv("PYASC_SETUP_EXPERIMENTAL", "not-an-extension")
    setup = _load_setup_module()
    with pytest.raises(ValueError, match="Unknown experimental extensions"):
        setup.get_setup_options()


def test_experimental_te_lazy_import_explains_opt_in(monkeypatch):
    import importlib
    import asc.experimental as experimental

    experimental.__dict__.pop("te", None)
    real_import = importlib.import_module

    def fake_import(name, package=None):
        if name == ".te" and package == experimental.__name__:
            raise ModuleNotFoundError("asc.experimental.te", name="asc.experimental.te")
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", fake_import)
    with pytest.raises(AttributeError, match=r"PYASC_SETUP_EXPERIMENTAL=te"):
        experimental.te  # noqa: B018


def _run_egg_info(tmp_path, extra_env=None, *, extension=False):
    _require_setuptools_scm()
    env = os.environ.copy()
    for key in ("PYASC_SETUP_WITH_TE", "PYASC_SETUP_PACKAGE", "PYASC_SETUP_EXPERIMENTAL", "PYASC_SETUP_NAME",
                "PYASC_SETUP_TE_NAME"):
        env.pop(key, None)
    env["PYASC_SETUP_BUILD_DIR"] = str(tmp_path / "build")
    env["SETUPTOOLS_SCM_PRETEND_VERSION"] = "1.1.1"
    env.update(extra_env or {})
    cwd = _TE_ROOT if extension else _REPO
    command = [sys.executable, "setup.py", "egg_info", "--egg-base", str(tmp_path)]
    proc = subprocess.run(command, cwd=cwd, env=env, capture_output=True, text=True, check=False)
    output = proc.stdout + proc.stderr
    assert proc.returncode == 0, output
    eggs = list(tmp_path.rglob("*.egg-info"))
    assert len(eggs) == 1, output
    files = {"output": output}
    for name in ("PKG-INFO", "SOURCES.txt", "requires.txt", "top_level.txt"):
        path = eggs[0] / name
        files[name] = path.read_text(encoding="utf-8") if path.is_file() else ""
    return files


def test_egg_info_core_excludes_te_package(tmp_path):
    files = _run_egg_info(tmp_path)
    assert "Name: pyasc" in files["PKG-INFO"]
    assert "package directory 'experimental/te/python/asc/experimental/te' does not exist" not in files["output"]
    assert "pyasc-te" not in files["requires.txt"]


def test_egg_info_opt_in_bundle_includes_te(tmp_path):
    files = _run_egg_info(tmp_path, {"PYASC_SETUP_EXPERIMENTAL": "te"})
    assert "Name: pyasc" in files["PKG-INFO"]
    sources = files["SOURCES.txt"]
    assert "asc/experimental/te/__init__.py" in sources
    assert "asc/experimental/te/runtime/__init__.py" in sources


def test_standalone_te_egg_info_contains_extension(tmp_path):
    files = _run_egg_info(tmp_path, extension=True)
    assert "Name: pyasc-te" in files["PKG-INFO"]
    sources = files["SOURCES.txt"]
    assert "python/asc/experimental/te/__init__.py" in sources
    assert "python/asc/experimental/te/_dispatch.py" in sources
    assert "python/asc/experimental/te/runtime/__init__.py" in sources
    assert "pyasc" in files["requires.txt"]


def test_simulated_wheel_contains_te_and_imports(tmp_path):
    """Pack the pure-Python extension and import it without the source checkout."""
    wheel_path = tmp_path / "te_contract_probe-0.0.0-py3-none-any.whl"
    with zipfile.ZipFile(wheel_path, "w") as archive:
        archive.write(_REPO / "python" / "asc" / "experimental" / "__init__.py", arcname="asc/experimental/__init__.py")
        for path in _TE_DIR.rglob("*"):
            if path.is_dir() or "__pycache__" in path.parts:
                continue
            archive.write(path, arcname=str(Path("asc/experimental/te") / path.relative_to(_TE_DIR)))
        for relative in ("language/core/dtype.py", "language/core/constexpr.py", "common/__init__.py",
                         "common/compat.py"):
            archive.write(_REPO / "python" / "asc" / relative, arcname=f"asc/{relative}")
        archive.writestr("te_contract_probe-0.0.0.dist-info/METADATA", "Name: te-contract-probe\nVersion: 0.0.0\n")
        archive.writestr("te_contract_probe-0.0.0.dist-info/WHEEL", "Wheel-Version: 1.0\nRoot-Is-Purelib: true\n")
        archive.writestr("te_contract_probe-0.0.0.dist-info/RECORD", "")

    extract = tmp_path / "extract"
    with zipfile.ZipFile(wheel_path) as archive:
        archive.extractall(extract)
    (extract / "asc" / "__init__.py").write_text("", encoding="utf-8")
    (extract / "asc" / "language" / "__init__.py").write_text("", encoding="utf-8")
    (extract / "asc" / "language" / "core" / "__init__.py").write_text("", encoding="utf-8")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(extract)
    proc = subprocess.run(
        [
            sys.executable, "-c", "import asc.experimental.te as te; "
            "from pathlib import Path; "
            "assert Path(te.__file__).parts[-4:] == ('asc', 'experimental', 'te', '__init__.py'); "
            "assert te.make_shape(2, 3) == (2, 3); "
            "assert 'asc.experimental.te.jit' not in __import__('sys').modules"
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_every_te_module_lives_under_experimental_tree():
    for path in _TE_DIR.rglob("*.py"):
        assert path.is_relative_to(_TE_DIR)
    assert not (_REPO / "python" / "asc" / "tensor_dsl").exists()


def test_default_pyasc_wheel_excludes_te_if_present():
    wheels = sorted(path for path in (_REPO / "dist").glob("pyasc-*.whl") if not path.name.startswith("pyasc_te-"))
    if not wheels:
        pytest.skip("no dist/pyasc-*.whl; build one with python setup.py bdist_wheel")
    with zipfile.ZipFile(wheels[-1]) as archive:
        names = set(archive.namelist())
    assert "asc/experimental/__init__.py" in names
    assert not any(name.startswith(("asc/experimental/te/", "asc/te/", "asc/tensor_dsl/")) for name in names)


def test_pyasc_te_wheel_contains_te_if_present():
    wheels = sorted((_REPO / "dist").glob("pyasc_te-*.whl"))
    if not wheels:
        pytest.skip("no dist/pyasc_te-*.whl; build the standalone experimental/te wheel")
    with zipfile.ZipFile(wheels[-1]) as archive:
        names = set(archive.namelist())
    required = {
        "asc/experimental/te/__init__.py",
        "asc/experimental/te/_dispatch.py",
        "asc/experimental/te/errors.py",
        "asc/experimental/te/capability.py",
        "asc/experimental/te/deferred.py",
        "asc/experimental/te/py.typed",
        "asc/experimental/te/README.md",
        "asc/experimental/te/runtime/__init__.py",
    }
    assert not required - names
    assert not any("_upstream" in name for name in names)
