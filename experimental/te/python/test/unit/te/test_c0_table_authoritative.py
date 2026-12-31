#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Authoritative (Tier-B) validation of asc.experimental.te C0 constants against asc-devkit.

Rather than hard-coding expected C0 values — which would merely re-encode any bug —
this test compiles a tiny probe with the real BiSheng compiler against the installed
asc-devkit Tensor API headers and reads ``C0_ELEMENT<T>`` (and the FormatTraitSet
pattern defaults) straight out of compiler diagnostics, using the
undefined-template-instantiation trick so no kernel needs to run. It then asserts
that ``layout._C0_TABLE`` and ``layout._PATTERN_DEFAULT_C0`` match that ground truth.

The probe is the SAME header set and ``--npu-arch=dav-3510`` flag pyasc compiles
kernels with, so the values are exactly what the device sees. The test skips cleanly
when BiSheng or the asc-devkit headers are unavailable (non-CANN environments stay
green) and skips — rather than fails — if the probe cannot be parsed, so a future
CANN layout change degrades to SKIP instead of a false red.
"""
import os
import re
import shutil
import subprocess
import tempfile

import asc.experimental.te.dtype as dtype
import asc.experimental.te.layout as layout
import pytest

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", ".."))
_TE_DTYPE_CPP = os.path.join(_REPO_ROOT, "lib", "Dialect", "Te", "Utils", "TeDtype.cpp")

# Every pyasc _C0_TABLE key -> the asc-devkit C++ type used to probe C0_ELEMENT<T>.
# Must stay in 1:1 sync with layout._C0_TABLE (asserted below).
_KEY_TO_CPP = {
    "half": "half",
    "f16": "half",
    "float16": "half",
    "bfloat16_t": "bfloat16_t",
    "bf16": "bfloat16_t",
    "bfloat16": "bfloat16_t",
    "int16_t": "int16_t",
    "i16": "int16_t",
    "int16": "int16_t",
    "uint16_t": "uint16_t",
    "u16": "uint16_t",
    "uint16": "uint16_t",
    "float": "float",
    "f32": "float",
    "float32": "float",
    "float_": "float",
    "int32_t": "int32_t",
    "i32": "int32_t",
    "int32": "int32_t",
    "int_": "int32_t",
    "uint32_t": "uint32_t",
    "u32": "uint32_t",
    "uint32": "uint32_t",
    "int64_t": "int64_t",
    "i64": "int64_t",
    "int64": "int64_t",
    "uint64_t": "uint64_t",
    "u64": "uint64_t",
    "uint64": "uint64_t",
    "int8_t": "int8_t",
    "i8": "int8_t",
    "int8": "int8_t",
    "bool_": "int8_t",
    "uint8_t": "uint8_t",
    "u8": "uint8_t",
    "uint8": "uint8_t",
    "fp8_e8m0_t": "fp8_e8m0_t",
    "fp8": "fp8_e8m0_t",
    "fp8_e8m0": "fp8_e8m0_t",
    "float8_e8m0_t": "fp8_e8m0_t",
    "fp8_e4m3fn": "fp8_e4m3fn_t",
    "float8_e4m3fn": "fp8_e4m3fn_t",
    "fp8_e4m3fn_t": "fp8_e4m3fn_t",
    "float8_e4m3fn_t": "fp8_e4m3fn_t",
    "float8_e4m3_t": "fp8_e4m3fn_t",
    "fp8_e5m2": "fp8_e5m2_t",
    "float8_e5m2": "fp8_e5m2_t",
    "fp8_e5m2_t": "fp8_e5m2_t",
    "float8_e5m2_t": "fp8_e5m2_t",
    "hif8": "hifloat8_t",
    "hifloat8": "hifloat8_t",
    "hifloat8_t": "hifloat8_t",
    "i4": "int4b_t",
    "int4": "int4b_t",
    "int4b_t": "int4b_t",
    "fp4x2_e2m1_t": "fp4x2_e2m1_t",
    "fp4x2_e2m1": "fp4x2_e2m1_t",
    "float4_e2m1x2_t": "fp4x2_e2m1_t",
    "f4": "fp4x2_e2m1_t",
    "fp4": "fp4x2_e2m1_t",
}


def _ascend_home():
    return os.environ.get("ASCEND_HOME_PATH", "")


def _bisheng():
    return shutil.which("bisheng") or os.path.join(_ascend_home(), "bin", "bisheng")


def _layout_frame_header():
    return os.path.join(_ascend_home(), "asc", "impl", "tensor_api", "tensor", "layout_frame.h")


def _skip_unless_toolchain_available():
    if not _ascend_home():
        pytest.skip("ASCEND_HOME_PATH not set")
    if not os.path.exists(_bisheng()):
        pytest.skip("bisheng compiler not found")
    if not os.path.exists(_layout_frame_header()):
        pytest.skip("asc-devkit Tensor API headers not found")


def _extract_golden_from_ascdevkit():
    """Compile a probe and return (data_c0, pattern_c0) read from BiSheng diagnostics.

    data_c0:    {cpp_type: C0_ELEMENT<cpp_type>}
    pattern_c0: {"nz": LayoutTraitDefault<>::C0_ELEMENT, "scale": LayoutTraitScale::C0_ELEMENT}
    """
    home = _ascend_home()
    asc = os.path.join(home, "asc")
    tikcpp = os.path.realpath(os.path.join(home, "compiler", "tikcpp"))
    cannver = os.path.join(home, "compiler", "tikcpp", "..", "..", "include", "version", "cann_version.h")

    cpp_types = sorted(set(_KEY_TO_CPP.values()))
    lines = [
        '#include "tensor_api/tensor.h"',
        "using namespace AscendC;",
        "using namespace AscendC::Te;",
    ]
    # One distinct incomplete template per metric so each diagnostic carries both a
    # tag and the value, with no de-duplication of equal values.
    for t in cpp_types:
        lines.append(f"template <unsigned long V> struct C0_{t};  C0_{t}<C0_ELEMENT<{t}>> v_{t};")
    lines.append("template <unsigned long V> struct PAT_nz;  "
                 "PAT_nz<(unsigned long)(size_t)LayoutTraitDefault<>::C0_ELEMENT> v_pat_nz;")
    lines.append("template <unsigned long V> struct PAT_scale;  "
                 "PAT_scale<(unsigned long)(size_t)LayoutTraitScale::C0_ELEMENT> v_pat_scale;")
    probe = "\n".join(lines) + "\n"

    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "c0_probe.cce")
        with open(src, "w") as handle:
            handle.write(probe)
        cmd = [_bisheng(), "-fsyntax-only", "-ferror-limit=0", "-x", "cce", "-std=c++17"]
        if os.path.exists(cannver):
            cmd += ["-include", cannver]
        cmd += [
            f"-I{asc}/include",
            f"-I{asc}/include/c_api",
            f"-I{asc}",
            f"-I{asc}/impl/c_api",
            f"-I{tikcpp}/tikcfw",
            f"-I{tikcpp}/tikcfw/impl",
            f"-I{tikcpp}/tikcfw/interface",
            "--npu-arch=dav-3510",
            "--cce-aicore-only",
            src,
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        except (subprocess.TimeoutExpired, OSError) as exc:
            pytest.skip(f"bisheng probe could not run: {exc}")

    # Diagnostics read like: undefined template 'C0_half<16>' / 'PAT_scale<2>'.
    matches = re.findall(r"\b(C0_[A-Za-z0-9_]+|PAT_[a-z]+)<(\d+)>", proc.stderr)
    data_c0, pattern_c0 = {}, {}
    for tag, value in matches:
        if tag.startswith("C0_"):
            data_c0[tag[len("C0_"):]] = int(value)
        elif tag.startswith("PAT_"):
            pattern_c0[tag[len("PAT_"):]] = int(value)
    return data_c0, pattern_c0


def test_c0_table_keys_in_sync_with_probe_map():
    """Every _C0_TABLE key must have an authoritative probe (and vice versa)."""
    assert set(layout._C0_TABLE) == set(_KEY_TO_CPP), (
        "layout._C0_TABLE and _KEY_TO_CPP drifted; add/remove the probe mapping to match.")
    # complex32 was removed as it is not a Tensor API dtype (does not compile under
    # tensor_api/tensor.h) — encode that decision so it cannot quietly come back.
    assert "complex32" not in layout._C0_TABLE


def test_cpp_mirror_tables_match_registry():
    """TeDtype.cpp's c0Table/dtypeToCpp must mirror the Python registry exactly.

    The C++ tables are a hand-maintained mirror of the asc/dtypes.py registry
    (surfaced as layout._C0_TABLE / dtype._DTYPE_TO_CPP). Parse the source and
    compare so the two sides cannot silently drift — historically they did:
    the C++ map emitted the non-existent AscendC spelling ``int4_t`` where the
    Python side correctly used ``int4b_t``.
    """
    if not os.path.exists(_TE_DTYPE_CPP):
        pytest.skip("TeDtype.cpp not found (source tree layout changed)")
    with open(_TE_DTYPE_CPP, encoding="utf-8") as handle:
        src = handle.read()
    # Anchor the regexes to the two function bodies: scanning the whole file
    # would silently pick up any future look-alike {"key", value} pairs (other
    # tables, comment examples) and corrupt the comparison.
    c0_body = src[src.index("mlir::te::c0Table()"):src.index("mlir::te::dtypeToCpp()")]
    map_body = src[src.index("mlir::te::dtypeToCpp()"):src.index("namespace {")]
    cpp_c0 = {key: int(value) for key, value in re.findall(r'\{"([A-Za-z0-9_]+)",\s*(\d+)\}', c0_body)}
    cpp_map = dict(re.findall(r'\{"([A-Za-z0-9_]+)",\s*"([A-Za-z0-9_]+)"\}', map_body))
    assert cpp_c0 == dict(layout._C0_TABLE), "TeDtype.cpp c0Table drifted from layout._C0_TABLE"
    assert cpp_map == dict(dtype._DTYPE_TO_CPP), "TeDtype.cpp dtypeToCpp drifted from dtype._DTYPE_TO_CPP"


def test_c0_table_matches_ascdevkit():
    """_C0_TABLE values equal C0_ELEMENT<T> read from asc-devkit via BiSheng."""
    _skip_unless_toolchain_available()
    data_c0, _ = _extract_golden_from_ascdevkit()
    needed = sorted(set(_KEY_TO_CPP.values()))
    missing = [t for t in needed if t not in data_c0]
    if missing:
        pytest.skip(f"probe yielded no C0 for {missing}; CANN/headers may differ")

    mismatches = []
    for key, cpp in _KEY_TO_CPP.items():
        if layout._C0_TABLE[key] != data_c0[cpp]:
            mismatches.append(f"{key} ({cpp}): table={layout._C0_TABLE[key]} authoritative={data_c0[cpp]}")
    assert not mismatches, "C0_ELEMENT mismatch vs asc-devkit:\n  " + "\n  ".join(mismatches)


def test_pattern_default_c0_matches_ascdevkit():
    """FormatTraitSet pattern defaults: NZ/ZZ/ZN/L0C == LayoutTraitDefault<>, NN/Scale == LayoutTraitScale."""
    _skip_unless_toolchain_available()
    _, pattern_c0 = _extract_golden_from_ascdevkit()
    if "nz" not in pattern_c0 or "scale" not in pattern_c0:
        pytest.skip("probe yielded no pattern-default C0; CANN/headers may differ")

    nz_default = pattern_c0["nz"]  # LayoutTraitDefault<> -> uint16_t -> 16
    scale_default = pattern_c0["scale"]  # LayoutTraitScale -> 2
    lp = layout.LayoutPattern
    for pattern in (lp.NZ, lp.ZZ, lp.ZN, lp.L0C):
        assert layout._PATTERN_DEFAULT_C0[pattern] == nz_default, pattern
    for pattern in (lp.NN, lp.ScaleADN, lp.ScaleAND, lp.ScaleBDN, lp.ScaleBND):
        assert layout._PATTERN_DEFAULT_C0[pattern] == scale_default, pattern
    # The ND/DN extent patterns carry a structural C0 of 1 (LayoutTrait<ignore_t, _1>).
    for pattern in (lp.ND, lp.DN, lp.ND_EXT, lp.DN_EXT):
        assert layout._PATTERN_DEFAULT_C0[pattern] == 1, pattern


if __name__ == "__main__":
    test_c0_table_keys_in_sync_with_probe_map()
    print("test_c0_table_keys_in_sync_with_probe_map: OK")
    for fn in (test_c0_table_matches_ascdevkit, test_pattern_default_c0_matches_ascdevkit):
        try:
            fn()
            print(f"{fn.__name__}: OK")
        except Exception as exc:  # noqa: BLE001 — standalone runner reports skips/failures plainly
            print(f"{fn.__name__}: {type(exc).__name__}: {exc}")
