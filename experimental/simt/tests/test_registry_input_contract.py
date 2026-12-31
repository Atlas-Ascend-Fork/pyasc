# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import json
import re
from pathlib import Path
from runpy import run_path
import pytest
import openpyxl

ROOT = Path(__file__).resolve().parents[3]


def generator():
    return run_path(str(ROOT / "experimental/simt/scripts/gen_simt_registry.py"))


_TEMPLATE_SOURCE = ("  template<typename T = int, int N = 4>\n"
                    "  __SIMT_DEVICE_FUNCTIONS_DECL__ inline T sample(T value)  ")


@pytest.fixture
def template_xlsx(tmp_path):
    path = tmp_path / "templates.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["id", "header", "declaration", "note"])
    ws.append([1, "example.h", _TEMPLATE_SOURCE, "fixture"])
    ws.append([2, "example.h", "inline int ordinary(int value)", ""])
    ws.append([3, "example.h", "static_type preserve(static_type value)", ""])
    wb.save(path)
    wb.close()
    return path


def _expected_sample_entry():
    return {
        "header":
        "example.h",
        "impl_header":
        "",
        "name":
        "sample",
        "call":
        "sample",
        "return_type":
        "T",
        "params": ["T value"],
        "signature":
        "template<typename T = int, int N = 4> __SIMT_DEVICE_FUNCTIONS_DECL__ inline T sample(T value)",
        "raw_signature":
        _TEMPLATE_SOURCE,
        "template_params": [
            {"kind": "type", "name": "T", "raw": "typename T = int", "default": "int"},
            {"kind": "non_type", "type": "int", "name": "N", "raw": "int N = 4", "default": "4"},
        ],
        "arch":
        "fixture",
    }


def test_xlsx_template_return_type_and_original_signature(template_xlsx):
    entries = generator()["parse_xlsx_registry"](template_xlsx)
    by_name = {entry["name"]: entry for entry in entries}
    assert set(by_name) == {"sample", "ordinary", "preserve"}
    assert by_name["sample"] == _expected_sample_entry()
    for name, declaration, dtype in [
        ("ordinary", "inline int ordinary(int value)", "int"),
        ("preserve", "static_type preserve(static_type value)", "static_type"),
    ]:
        assert by_name[name]["return_type"] == dtype
        assert by_name[name]["signature"] == declaration
        assert by_name[name]["raw_signature"] == declaration
        assert by_name[name]["header"] == "example.h"
        assert by_name[name]["impl_header"] == ""
        assert by_name[name]["arch"] == ""


def test_xlsx_registry_provenance_keeps_complete_input_identity(tmp_path, template_xlsx):
    headers = tmp_path / "headers"
    headers.mkdir()
    output = tmp_path / "registry.json"
    generator()["write_registry"](headers, template_xlsx, output, allow_empty_headers=True)
    payload = json.loads(output.read_text())
    assert payload["source"] == "header-snapshot:simt_api"
    assert payload["xlsx"] == "excel-import:templates.xlsx"
    assert payload["provenance"] == {
        "role": "generated declaration discovery input; not runtime resolver data",
        "sdk_identity": "not recorded by generator; determined by supplied headers",
        "paths": "header and impl_header are relative to the supplied SIMT headers",
    }
    assert {entry["name"] for entry in payload["entries"]} == {"sample", "ordinary", "preserve"}
    assert next(entry for entry in payload["entries"] if entry["name"] == "sample") == _expected_sample_entry()


def test_type_and_non_type_defaults_preserve_raw(tmp_path):
    ns = generator()
    params = ns["_parse_template_params"]("template<typename T=int, int N=4> T f(T x)")
    assert params == [{"kind": "type", "name": "T", "raw": "typename T=int", "default": "int"},
                      {"kind": "non_type", "type": "int", "name": "N", "raw": "int N=4", "default": "4"}]
    headers = tmp_path / "headers"
    headers.mkdir()
    (headers /
     "example.h").write_text("template<typename T=int, int N=4>\n__SIMT_DEVICE_FUNCTIONS_DECL__ inline T f(T x);")
    output = tmp_path / "registry.json"
    ns["write_registry"](headers, None, output)
    entry, = json.loads(output.read_text())["entries"]
    assert entry["template_params"] == params
    assert entry["return_type"] == "T"
    assert entry["params"] == ["T x"]


def _header_input(tmp_path, kind):
    path = tmp_path / "headers"
    if kind == "file":
        path.write_text("not a directory")
    elif kind in {"empty", "no-declarations"}:
        path.mkdir()
        if kind == "no-declarations":
            (path / "empty.h").write_text("// no declarations\n")
    elif kind != "missing":
        raise AssertionError(f"Unknown test input: {kind}")
    return path


@pytest.mark.parametrize(
    "kind, expected_type, message",
    [
        pytest.param("missing", FileNotFoundError, "Missing SIMT header directory: {path}", id="missing"),
        pytest.param("file", NotADirectoryError, "SIMT header path is not a directory: {path}", id="file"),
        pytest.param("empty", ValueError, "No eligible SIMT headers found: {path}", id="empty"),
        pytest.param("no-declarations", ValueError,
                     "No SIMT declarations found; empty audit input requires allow_empty_headers=True",
                     id="no-declarations"),
    ],
)
def test_invalid_header_input_preserves_existing_output(tmp_path, kind, expected_type, message):
    headers = _header_input(tmp_path, kind)
    output = tmp_path / "registry.json"
    output.write_bytes(b"ORIGINAL")
    expected_message = message.format(path=headers)
    with pytest.raises(expected_type, match="^" + re.escape(expected_message) + "$") as caught:
        generator()["write_registry"](headers, None, output)
    assert type(caught.value) is expected_type
    assert str(caught.value) == expected_message
    assert output.read_bytes() == b"ORIGINAL"


def test_explicit_empty_header_input_contract(tmp_path):
    output = tmp_path / "registry.json"
    generator()["write_registry"](tmp_path, None, output, allow_empty_headers=True)
    assert json.loads(output.read_text())["entries"] == []


def test_registry_bytes_independent_of_walk_and_filename_order(tmp_path, monkeypatch):
    ns = generator()
    src = tmp_path / "headers"
    src.mkdir()
    for sub, name in [("b", "two"), ("a", "one")]:
        d = src / sub
        d.mkdir()
        for suffix in ['z', 'a']:
            (d / (suffix + '.h')).write_text('__SIMT_DEVICE_FUNCTIONS_DECL__ inline int ' + name + suffix +
                                             '(int value);')
    original = ns["os"].walk
    walks = list(original(src))
    monkeypatch.setattr(ns["os"], "walk", lambda path: iter(walks))
    ns["write_registry"](src, None, tmp_path / 'first.json')
    reversed_walks = [(p, list(reversed(ds)), list(reversed(fs))) for p, ds, fs in reversed(walks)]
    monkeypatch.setattr(ns["os"], "walk", lambda path: iter(reversed_walks))
    ns["write_registry"](src, None, tmp_path / 'second.json')
    assert (tmp_path / 'first.json').read_bytes() == (tmp_path / 'second.json').read_bytes()


def test_xlsx_constexpr_modifier_keeps_const_pointer_return(tmp_path):
    path = tmp_path / 'pointer.xlsx'
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(['id', 'header', 'declaration'])
    ws.append([1, 'example.h', 'template<class T> static inline constexpr const T* pointer(T* value)'])
    wb.save(path)
    wb.close()
    entry, = generator()['parse_xlsx_registry'](path)
    assert entry['return_type'] == 'const T*'
    assert entry['params'] == ['T* value']


@pytest.mark.parametrize("entrypoint", ["parse_simt_headers", "write_registry"], ids=["parser", "writer"])
@pytest.mark.parametrize(
    "invalid_value",
    [
        pytest.param("false", id="string-false"),
        pytest.param(0, id="zero"),
        pytest.param(1, id="one"),
        pytest.param(-1, id="negative"),
        pytest.param(None, id="none"),
        pytest.param([], id="list"),
        pytest.param({}, id="dict"),
        pytest.param((), id="tuple"),
        pytest.param(set(), id="set"),
    ],
)
def test_empty_header_opt_in_requires_actual_bool(tmp_path, entrypoint, invalid_value):
    headers = _header_input(tmp_path, "empty")
    output = tmp_path / "registry.json"
    output.write_bytes(b"ORIGINAL")
    args = (headers, ) if entrypoint == "parse_simt_headers" else (headers, None, output)
    with pytest.raises(TypeError, match="^allow_empty_headers must be bool$") as caught:
        generator()[entrypoint](*args, allow_empty_headers=invalid_value)
    assert type(caught.value) is TypeError
    assert output.read_bytes() == b"ORIGINAL"


@pytest.mark.parametrize("entrypoint", ["parse_simt_headers", "write_registry"], ids=["parser", "writer"])
@pytest.mark.parametrize(
    "kind, expected_type, prefix",
    [
        pytest.param("missing", FileNotFoundError, "Missing SIMT header directory: ", id="missing"),
        pytest.param("file", NotADirectoryError, "SIMT header path is not a directory: ", id="file"),
    ],
)
def test_empty_header_opt_in_does_not_bypass_path_validation(tmp_path, entrypoint, kind, expected_type, prefix):
    headers = _header_input(tmp_path, kind)
    output = tmp_path / "registry.json"
    output.write_bytes(b"ORIGINAL")
    message = prefix + str(headers)
    args = (headers, ) if entrypoint == "parse_simt_headers" else (headers, None, output)
    with pytest.raises(expected_type, match="^" + re.escape(message) + "$") as caught:
        generator()[entrypoint](*args, allow_empty_headers=True)
    assert type(caught.value) is expected_type
    assert str(caught.value) == message
    assert output.read_bytes() == b"ORIGINAL"


def test_explicit_false_rejects_empty_input(tmp_path):
    headers = _header_input(tmp_path, "empty")
    output = tmp_path / "registry.json"
    output.write_bytes(b"ORIGINAL")
    message = f"No eligible SIMT headers found: {headers}"
    with pytest.raises(ValueError, match="^" + re.escape(message) + "$") as caught:
        generator()["write_registry"](headers, None, output, allow_empty_headers=False)
    assert type(caught.value) is ValueError
    assert output.read_bytes() == b"ORIGINAL"


@pytest.mark.parametrize(
    "declaration",
    [
        pytest.param("template<typename T\n__SIMT_DEVICE_FUNCTIONS_DECL__ inline T bad(T x)",
                     id="missing-closing-angle"),
        pytest.param("template<typename T = Box<int>\n__SIMT_DEVICE_FUNCTIONS_DECL__ inline T bad(T x)",
                     id="outer-angle-missing"),
    ],
)
def test_xlsx_unclosed_template_preserves_existing_output(tmp_path, declaration):
    headers = tmp_path / "headers"
    headers.mkdir()
    (headers / "valid.h").write_text("__SIMT_DEVICE_FUNCTIONS_DECL__ inline int valid(int x);")
    spreadsheet = tmp_path / "broken.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["id", "header", "declaration", "note"])
    ws.append([1, "example.h", declaration, "malformed fixture"])
    wb.save(spreadsheet)
    wb.close()
    output = tmp_path / "registry.json"
    output.write_bytes(b"ORIGINAL")
    ns = generator()
    for parse_only in [True, False]:
        with pytest.raises(ValueError, match="^Unterminated XLSX template declaration$") as caught:
            if parse_only:
                ns["parse_xlsx_registry"](spreadsheet)
            else:
                ns["write_registry"](headers, spreadsheet, output)
        assert type(caught.value) is ValueError
        assert output.read_bytes() == b"ORIGINAL"
