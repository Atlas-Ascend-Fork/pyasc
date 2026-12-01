#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Generate the TE route table from ``experimental/te/include/te/Dialect/Te/IR/TeRoutes.td``.

Two consumers, one source:

* ``--cpp OUT.inc`` emits X-macro rows for the extension's C++ route table.
* ``--python OUT.py`` emits the checked-in host-side route data.

Reads the TableGen records through ``llvm-tblgen --dump-json`` so the ``.td``
stays the only place a route is written down.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys

_HEADER_YEAR = 2026

_C_LICENSE = f"""/*
 * Copyright (c) {_HEADER_YEAR} Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
"""

_PY_LICENSE = f"""# Copyright (c) {_HEADER_YEAR} Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""

_SOURCE_TD = "experimental/te/include/te/Dialect/Te/IR/TeRoutes.td"

# Snake-case Tensor API atom types from current asc-devkit (`namespace asc::te`).
# Python still names the public tag `cpp_class` (`CopyGM2L1`); emitted C++ uses
# `cpp_type` (`copy_gm_to_l1`).
_ARCH_CPP_TYPE = {
    "GM2L1": "copy_gm_to_l1",
    "GM2UB": "copy_gm_to_ub",
    "L0C2GM": "copy_l0c_to_gm",
    "L0C2L1": "copy_l0c_to_l1",
    "L0C2UB": "copy_l0c_to_ub",
    "L12BT": "copy_l1_to_biastable",
    "L12FB": "copy_l1_to_fixbuf",
    "L12L0A": "copy_l1_to_l0a",
    "L12L0B": "copy_l1_to_l0b",
    "L12L0ScaleA": "copy_l1_to_l0scalea",
    "L12L0ScaleB": "copy_l1_to_l0scaleb",
    "L12UB": "copy_l1_to_ub",
    "UB2GM": "copy_ub_to_gm",
    "UB2L1": "copy_ub_to_l1",
    "UB2UB": "copy_ub_to_ub",
}


def _repo_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def find_tblgen(explicit: str | None = None) -> str:
    """Locate llvm-tblgen, preferring an explicit path then LLVM_INSTALL_PREFIX."""
    if explicit:
        return explicit
    prefix = os.environ.get("LLVM_INSTALL_PREFIX", "")
    if prefix:
        candidate = os.path.join(prefix, "bin", "llvm-tblgen")
        if os.path.exists(candidate):
            return candidate
    found = shutil.which("llvm-tblgen")
    if found:
        return found
    raise FileNotFoundError("llvm-tblgen not found; set LLVM_INSTALL_PREFIX or pass --tblgen")


def load_records(td_path: str, tblgen: str) -> dict:
    """Run llvm-tblgen --dump-json on the route table and return the record set."""
    proc = subprocess.run(
        [tblgen, "--dump-json", td_path, "-I", os.path.dirname(td_path)], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"llvm-tblgen failed on {td_path}:\n{proc.stderr}")
    return json.loads(proc.stdout)


def _deref(records: dict, entry) -> dict:
    """Resolve a TableGen list entry that points at an anonymous record."""
    return records[entry["def"]]


def _pairs(records: dict, route: dict, field: str, dst_key: str, src_key: str):
    return [(_deref(records, e)[dst_key], _deref(records, e)[src_key]) for e in route[field]]


def collect(records: dict) -> tuple[list[dict], list[dict]]:
    """Flatten the TableGen records into plain copy / mmad route dicts."""
    copy_routes = []
    for name in records["!instanceof"]["TeCopyRoute"]:
        route = records[name]
        copy_routes.append({
            "arch": route["Arch"],
            "trait_kind": route["TraitKind"],
            "dst_engine": route["DstEngine"],
            "src_engine": route["SrcEngine"],
            "layouts": _pairs(records, route, "Layouts", "DstPattern", "SrcPattern"),
            "dtypes": _pairs(records, route, "DtypePairs", "DstDtype", "SrcDtype"),
            "quant_dtypes": _pairs(records, route, "QuantDtypePairs", "DstDtype", "SrcDtype"),
            "targets": list(route["Targets"]),
            "dtype_targets": list(route["DtypeTargets"]),
            "resource": route["Resource"],
            "issue_domain": route["IssueDomain"],
            "domain_targets": list(route["IssueDomainTargets"]),
            "make_callee": route["MakeCallee"],
            "trait_callee": route["TraitCallee"],
            "trait_args": list(route["TraitArgs"]),
            "cpp_class": route["CppClass"],
            "cpp_type": _ARCH_CPP_TYPE[route["Arch"]],
        })
    copy_routes.sort(key=lambda r: r["arch"])

    mmad_routes = []
    for name in records["!instanceof"]["TeMmadRoute"]:
        route = records[name]
        dtypes = []
        for entry in route["Dtypes"]:
            rec = _deref(records, entry)
            dtypes.append((rec["CDtype"], rec["ADtype"], rec["BDtype"], rec["BiasDtype"]))
        mmad_routes.append({
            "mmad_type": route["MmadType"],
            "c_engine": route["CEngine"],
            "a_engine": route["AEngine"],
            "b_engine": route["BEngine"],
            "bias_engines": list(route["BiasEngines"]),
            "c_patterns": list(route["CPatterns"]),
            "a_patterns": list(route["APatterns"]),
            "b_patterns": list(route["BPatterns"]),
            "dtypes": dtypes,
            "targets": list(route["Targets"]),
            "dtype_targets": list(route["DtypeTargets"]),
            "resource": route["Resource"],
            "issue_domain": route["IssueDomain"],
            "domain_targets": list(route["IssueDomainTargets"]),
            "make_callee": route["MakeCallee"],
            "trait_callee": route["TraitCallee"],
            "trait_args": list(route["TraitArgs"]),
            "cpp_class": route["CppClass"],
            "cpp_type": "mmad_operation",
        })
    mmad_routes.sort(key=lambda r: r["mmad_type"])
    for route in copy_routes + mmad_routes:
        if route["resource"] not in {"MTE1", "MTE2", "MTE3", "FIX", "CUBE", "V"}:
            raise ValueError(f"invalid route resource: {route['resource']}")
        if route["issue_domain"] not in {"AIC", "AIV"}:
            raise ValueError(f"invalid route issuing domain: {route['issue_domain']}")
    return copy_routes, mmad_routes


def _c_str_list(values) -> str:
    return ", ".join(f'"{v}"' for v in values)


def render_cpp(copy_routes: list[dict], mmad_routes: list[dict]) -> str:
    """Emit X-macro rows. Enum mnemonics become real C++ enum symbols, so a
    misspelling in the .td turns into a compile error rather than a silent miss."""
    out = [
        _C_LICENSE, "", "// Generated by experimental/te/scripts/gen_te_routes.py from", f"// {_SOURCE_TD}",
        "// Do not edit; edit the .td and regenerate.", "", "// clang-format off", ""
    ]

    out.append("#ifdef TE_COPY_ROUTE")
    for route in copy_routes:
        out.append(f'TE_COPY_ROUTE({route["arch"]}, {route["trait_kind"]}, '
                   f'{route["dst_engine"]}, {route["src_engine"]}, '
                   f'{route["resource"]}, "{route["issue_domain"]}", '
                   f'"{route["make_callee"]}", "{route["trait_callee"]}", "{route["cpp_class"]}")')
    out += ["#undef TE_COPY_ROUTE", "#endif", ""]

    out.append("#ifdef TE_COPY_LAYOUT")
    for route in copy_routes:
        for dst, src in route["layouts"]:
            out.append(f'TE_COPY_LAYOUT({route["arch"]}, {route["trait_kind"]}, {dst}, {src})')
    out += ["#undef TE_COPY_LAYOUT", "#endif", ""]

    out.append("#ifdef TE_COPY_DTYPE")
    for route in copy_routes:
        for dst, src in route["dtypes"]:
            out.append(f'TE_COPY_DTYPE({route["arch"]}, {route["trait_kind"]}, "{dst}", "{src}")')
    out += ["#undef TE_COPY_DTYPE", "#endif", ""]

    out.append("#ifdef TE_COPY_QUANT_DTYPE")
    for route in copy_routes:
        for dst, src in route["quant_dtypes"]:
            out.append(f'TE_COPY_QUANT_DTYPE({route["arch"]}, {route["trait_kind"]}, "{dst}", "{src}")')
    out += ["#undef TE_COPY_QUANT_DTYPE", "#endif", ""]

    out.append("#ifdef TE_COPY_TRAIT_ARG")
    for route in copy_routes:
        for field in route["trait_args"]:
            out.append(f'TE_COPY_TRAIT_ARG({route["arch"]}, {route["trait_kind"]}, {field})')
    out += ["#undef TE_COPY_TRAIT_ARG", "#endif", ""]

    out.append("#ifdef TE_COPY_TARGET")
    for route in copy_routes:
        for target in route["targets"]:
            out.append(f'TE_COPY_TARGET({route["arch"]}, {route["trait_kind"]}, "{target}")')
    out += ["#undef TE_COPY_TARGET", "#endif", ""]

    out.append("#ifdef TE_COPY_DTYPE_TARGET")
    for route in copy_routes:
        for target in route["dtype_targets"]:
            out.append(f'TE_COPY_DTYPE_TARGET({route["arch"]}, {route["trait_kind"]}, "{target}")')
    out += ["#undef TE_COPY_DTYPE_TARGET", "#endif", ""]

    out.append("#ifdef TE_COPY_DOMAIN_TARGET")
    for route in copy_routes:
        for target in route["domain_targets"]:
            out.append(f'TE_COPY_DOMAIN_TARGET({route["arch"]}, {route["trait_kind"]}, "{target}")')
    out += ["#undef TE_COPY_DOMAIN_TARGET", "#endif", ""]

    out.append("#ifdef TE_MMAD_ROUTE")
    for route in mmad_routes:
        out.append(f'TE_MMAD_ROUTE({route["mmad_type"]}, {route["c_engine"]}, '
                   f'{route["a_engine"]}, {route["b_engine"]}, '
                   f'{route["resource"]}, "{route["issue_domain"]}", '
                   f'"{route["make_callee"]}", "{route["trait_callee"]}", "{route["cpp_class"]}")')
    out += ["#undef TE_MMAD_ROUTE", "#endif", ""]

    for macro, field in (("TE_MMAD_BIAS_ENGINE", "bias_engines"), ("TE_MMAD_C_PATTERN", "c_patterns"),
                         ("TE_MMAD_A_PATTERN", "a_patterns"), ("TE_MMAD_B_PATTERN", "b_patterns")):
        out.append(f"#ifdef {macro}")
        for route in mmad_routes:
            for value in route[field]:
                out.append(f'{macro}({route["mmad_type"]}, {value})')
        out += [f"#undef {macro}", "#endif", ""]

    out.append("#ifdef TE_MMAD_DTYPE")
    for route in mmad_routes:
        for c, a, b, bias in route["dtypes"]:
            out.append(f'TE_MMAD_DTYPE({route["mmad_type"]}, "{c}", "{a}", "{b}", "{bias}")')
    out += ["#undef TE_MMAD_DTYPE", "#endif", ""]

    out.append("#ifdef TE_MMAD_TRAIT_ARG")
    for route in mmad_routes:
        for field in route["trait_args"]:
            out.append(f'TE_MMAD_TRAIT_ARG({route["mmad_type"]}, {field})')
    out += ["#undef TE_MMAD_TRAIT_ARG", "#endif", ""]

    for macro, field in (("TE_MMAD_TARGET", "targets"), ("TE_MMAD_DTYPE_TARGET", "dtype_targets"),
                         ("TE_MMAD_DOMAIN_TARGET", "domain_targets")):
        out.append(f"#ifdef {macro}")
        for route in mmad_routes:
            for target in route[field]:
                out.append(f'{macro}({route["mmad_type"]}, "{target}")')
        out += [f"#undef {macro}", "#endif", ""]

    out.append("// clang-format on")
    return "\n".join(out) + "\n"


def _py_pairs(pairs) -> str:
    if not pairs:
        return "()"
    return "(" + ", ".join(f'("{d}", "{s}")' for d, s in pairs) + ",)"


def _py_strs(values) -> str:
    if not values:
        return "()"
    return "(" + ", ".join(f'"{v}"' for v in values) + ",)"


def render_python(copy_routes: list[dict], mmad_routes: list[dict]) -> str:
    out = [
        _PY_LICENSE.rstrip("\n"), '"""Generated te copy / mmad route table. Do not edit.', "",
        "Regenerate with ``python experimental/te/scripts/gen_te_routes.py`` after editing",
        f"``{_SOURCE_TD}``, which is the only place a route is written down.",
        "python/test/unit/te/test_route_table_generated.py fails if this file", "and the .td disagree.", "",
        "``dtypes`` is empty when the destination element type must simply equal",
        "the source element type. ``dtype_targets`` lists the __NPU_ARCH__ ids",
        "whose dtype table the asc-devkit actually verifies.", '"""', "", "from __future__ import annotations", "",
        "from typing import Any", "", "# yapf: disable", "COPY_ROUTES: tuple[dict[str, Any], ...] = ("
    ]
    for route in copy_routes:
        out += [
            "    {",
            f'        "arch": "{route["arch"]}",',
            f'        "trait_kind": "{route["trait_kind"]}",',
            f'        "dst_engine": "{route["dst_engine"]}",',
            f'        "src_engine": "{route["src_engine"]}",',
            f'        "layouts": {_py_pairs(route["layouts"])},',
            f'        "dtypes": {_py_pairs(route["dtypes"])},',
            f'        "quant_dtypes": {_py_pairs(route["quant_dtypes"])},',
            f'        "targets": {_py_strs(route["targets"])},',
            f'        "dtype_targets": {_py_strs(route["dtype_targets"])},',
            f'        "resource": "{route["resource"]}",',
            f'        "issue_domain": "{route["issue_domain"]}",',
            f'        "domain_targets": {_py_strs(route["domain_targets"])},',
            f'        "make_callee": "{route["make_callee"]}",',
            f'        "trait_callee": "{route["trait_callee"]}",',
            f'        "trait_args": {_py_strs(route["trait_args"])},',
            f'        "cpp_class": "{route["cpp_class"]}",',
            f'        "cpp_type": "{route["cpp_type"]}",',
            "    },",
        ]
    out += [")", "", "MMAD_ROUTES: tuple[dict[str, Any], ...] = ("]
    for route in mmad_routes:
        dtypes = "(" + ", ".join(f'("{c}", "{a}", "{b}", "{bias}")' for c, a, b, bias in route["dtypes"]) + ",)"
        out += [
            "    {",
            f'        "mmad_type": "{route["mmad_type"]}",',
            f'        "c_engine": "{route["c_engine"]}",',
            f'        "a_engine": "{route["a_engine"]}",',
            f'        "b_engine": "{route["b_engine"]}",',
            f'        "bias_engines": {_py_strs(route["bias_engines"])},',
            f'        "c_patterns": {_py_strs(route["c_patterns"])},',
            f'        "a_patterns": {_py_strs(route["a_patterns"])},',
            f'        "b_patterns": {_py_strs(route["b_patterns"])},',
            f'        "dtypes": {dtypes},',
            f'        "targets": {_py_strs(route["targets"])},',
            f'        "dtype_targets": {_py_strs(route["dtype_targets"])},',
            f'        "resource": "{route["resource"]}",',
            f'        "issue_domain": "{route["issue_domain"]}",',
            f'        "domain_targets": {_py_strs(route["domain_targets"])},',
            f'        "make_callee": "{route["make_callee"]}",',
            f'        "trait_callee": "{route["trait_callee"]}",',
            f'        "trait_args": {_py_strs(route["trait_args"])},',
            f'        "cpp_class": "{route["cpp_class"]}",',
            f'        "cpp_type": "{route["cpp_type"]}",',
            "    },",
        ]
    out += [")", "# yapf: enable", "", '__all__ = ["COPY_ROUTES", "MMAD_ROUTES"]', ""]
    return "\n".join(out)


def _write_if_changed(path: str, text: str) -> bool:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as handle:
            if handle.read() == text:
                return False
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
    return True


def main(argv=None) -> int:
    root = _repo_root()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--td", default=os.path.join(root, _SOURCE_TD), help="route table TableGen source")
    parser.add_argument("--tblgen", default=None, help="path to llvm-tblgen")
    parser.add_argument("--cpp", default=None, help="write the C++ X-macro .inc here")
    parser.add_argument("--python", dest="python_out",
                        default=os.path.join(root, "experimental/te/python/asc/experimental/te/_route_data.py"),
                        help="write the Python route data here")
    parser.add_argument("--check", action="store_true", help="fail instead of writing when an output is stale")
    args = parser.parse_args(argv)

    records = load_records(args.td, find_tblgen(args.tblgen))
    copy_routes, mmad_routes = collect(records)

    outputs = []
    if args.cpp:
        outputs.append((args.cpp, render_cpp(copy_routes, mmad_routes)))
    if args.python_out:
        outputs.append((args.python_out, render_python(copy_routes, mmad_routes)))

    stale = []
    for path, text in outputs:
        if args.check:
            existing = None
            if os.path.exists(path):
                with open(path, "r", encoding="utf-8") as handle:
                    existing = handle.read()
            if existing != text:
                stale.append(path)
        elif _write_if_changed(path, text):
            print(f"wrote {path}")

    if stale:
        print("stale generated route files (rerun experimental/te/scripts/gen_te_routes.py):", file=sys.stderr)
        for path in stale:
            print(f"  {path}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
