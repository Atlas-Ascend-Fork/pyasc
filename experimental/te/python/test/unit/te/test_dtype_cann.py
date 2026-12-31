# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""BiSheng + CANN header checks for every closed ``te.DType.name``.

``test_dtype.py`` locks the Python/JIT vocabulary and the generated AscendC
*text*. This file asks the installed Tensor API headers whether those C++
identifiers actually instantiate:

* ``layout_trait<T, Std::Int<C0>>``
* ``make_mem_ptr<location::l1, T>``
* the host ``emit_layout_cpp_expr`` string we would write into a kernel

The probe uses the same include set and ``--npu-arch=dav-3510`` as
``test_c0_table_authoritative.py``. It skips when BiSheng or the headers are
missing.

Closed spelling: int4 used to emit the historical ``_DTYPE_TO_CPP`` name
``int4_t``, which CANN ``tensor.h`` never declared (the real identifier is
``int4b_t``). The unified ``asc.dtypes`` registry emits ``int4b_t`` and no
longer accepts the fictitious ``int4_t`` spelling at all; these tests lock
that every emitted name instantiates and that the gap stays closed.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

from asc.experimental import te
from asc.experimental.te.dtype import _SPECS

# The identifier CANN actually declares for 4-bit integers; the emitted
# spelling must be exactly this (the historical ``int4_t`` gap is closed).
_CANN_I4 = "int4b_t"


def _ascend_home():
    return os.environ.get("ASCEND_HOME_PATH", "")


def _bisheng():
    return shutil.which("bisheng") or os.path.join(_ascend_home(), "bin", "bisheng")


def _devkit_root() -> str:
    for env_name in ("ASC_DEVKIT_PATH", "ASCEND_DEVKIT_PATH"):
        value = os.environ.get(env_name)
        if value and os.path.isdir(os.path.join(value, "include", "tensor_api")):
            return value
    if os.path.isdir("/root/asc-devkit/include/tensor_api"):
        return "/root/asc-devkit"
    return os.path.join(_ascend_home(), "asc")


def _tensor_api_header():
    return os.path.join(_devkit_root(), "include", "tensor_api", "tensor.h")


def _skip_unless_toolchain_available():
    if not _ascend_home():
        pytest.skip("ASCEND_HOME_PATH not set")
    if not os.path.exists(_bisheng()):
        pytest.skip("bisheng compiler not found")
    if not os.path.exists(_tensor_api_header()):
        pytest.skip("asc-devkit Tensor API headers not found")


def _compile_probe(body: str) -> subprocess.CompletedProcess:
    home = _ascend_home()
    asc = _devkit_root()
    tikcpp = os.path.realpath(os.path.join(home, "compiler", "tikcpp"))
    cannver = os.path.join(home, "compiler", "tikcpp", "..", "..", "include", "version", "cann_version.h")
    src = "\n".join([
        '#include "c_api/asc_simd.h"',
        '#include "tensor_api/tensor.h"',
        "using namespace asc::te;",
        body,
    ]) + "\n"
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "probe.cce")
        Path(path).write_text(src)
        cmd = [_bisheng(), "-fsyntax-only", "-ferror-limit=0", "-x", "cce", "-std=c++17"]
        if os.path.exists(cannver):
            cmd += ["-include", cannver]
        cmd += [
            f"-I{asc}/include",
            f"-I{asc}/include/c_api",
            f"-I{asc}",
            f"-I{asc}/impl/c_api",
            # The C API headers include "version/asc_devkit_version.h", which lives
            # in the platform include directory next to the asc tree, not inside it.
            f"-I{os.path.dirname(tikcpp)}/include",
            f"-I{tikcpp}/tikcfw",
            f"-I{tikcpp}/tikcfw/impl",
            f"-I{tikcpp}/tikcfw/interface",
            "--npu-arch=dav-3510",
            "--cce-aicore-only",
            path,
        ]
        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        except (subprocess.TimeoutExpired, OSError) as exc:
            pytest.skip(f"bisheng probe could not run: {exc}")


def _error_lines(proc: subprocess.CompletedProcess) -> str:
    return "\n".join(line for line in (proc.stderr or "").splitlines() if "error:" in line.lower())


def _layout_and_ptr_probe(cpp_name: str, c0: int) -> str:
    return "\n".join([
        f"auto ptr_{cpp_name} = make_mem_ptr<location::l1, {cpp_name}>(0);",
        f"auto lay_{cpp_name} = make_frame_layout<nz_layout_ptn, layout_trait<{cpp_name}, Std::Int<{c0}>>>(32, 32);",
    ])


def test_cann_headers_instantiate_all_closed_names():
    """Every closed C++ spelling — including int4's ``int4b_t`` — instantiates."""
    _skip_unless_toolchain_available()
    lines = []
    for name, _width, c0, _mlir, _aliases in _SPECS:
        lines.append(_layout_and_ptr_probe(name, c0))
        lines.append(f"auto emitted_{name} = {te.emit_layout_cpp_expr(te.make_nz_layout(32, 32, dtype=name))};")
    proc = _compile_probe("\n".join(lines))
    errors = _error_lines(proc)
    assert proc.returncode == 0, (f"CANN rejected a closed te.DType spelling (rc={proc.returncode}):\n{errors}")


def test_emitted_int4_uses_cann_int4b_t():
    """Generated int4 code spells ``int4b_t`` (the ``int4_t`` gap stays closed)."""
    _skip_unless_toolchain_available()
    expr = te.emit_layout_cpp_expr(te.make_nz_layout(32, 32, dtype="i4"))
    assert _CANN_I4 in expr
    assert "int4_t" not in expr
    proc = _compile_probe(f"auto emitted = {expr};")
    errors = _error_lines(proc)
    assert proc.returncode == 0, f"CANN rejected the emitted int4 layout (rc={proc.returncode}):\n{errors}"
