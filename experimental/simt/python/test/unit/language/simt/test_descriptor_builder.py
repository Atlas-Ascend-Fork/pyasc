# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

from copy import deepcopy
import json
from pathlib import Path
from runpy import run_path

import pytest

ROOT = Path(__file__).resolve().parents[7]
GENERATED = ROOT / "experimental/simt/python/asc/language/simt/generated"

NS = run_path(str(ROOT / "experimental/simt/scripts/build_simt_descriptors.py"))

strip_default = NS["_strip_default_argument"]
merge_entries = NS["_merge_declaration_definition_entries"]


def test_strip_default_argument():
    assert (strip_default("int32_t width = warpSize") == "int32_t width")

    assert (strip_default("uint32_t delta") == "uint32_t delta")


def test_merge_public_declaration_with_impl_definition():
    impl = {
        "header": "device_warp_functions.h",
        "impl_header": "device_warp_functions_impl.h",
        "name": "asc_shfl_up",
        "call": "asc_shfl_up",
        "return_type": "int32_t",
        "params": [
            "int32_t var",
            "uint32_t delta",
            "int32_t width",
        ],
        "signature": "__SIMT_DEVICE_FUNCTIONS_DECL__ inline int32_t "
        "asc_shfl_up(int32_t var, uint32_t delta, int32_t width)",
        "template_params": [],
    }

    declaration = {
        "header": "device_warp_functions.h",
        "impl_header": "",
        "name": "asc_shfl_up",
        "call": "asc_shfl_up",
        "return_type": "int32_t",
        "params": [
            "int32_t var",
            "uint32_t delta",
            "int32_t width = warpSize",
        ],
        "signature": "__SIMT_DEVICE_FUNCTIONS_DECL__ inline int32_t "
        "asc_shfl_up(int32_t var, uint32_t delta, "
        "int32_t width = warpSize);",
        "arch": "架构条件：__NPU_ARCH__ == 3510 || 5102",
        "template_params": [],
    }

    result = merge_entries([
        impl,
        declaration,
    ])

    assert len(result) == 1

    merged = result[0]

    assert merged["params"] == declaration["params"]
    assert merged["signature"] == declaration["signature"]
    assert merged["arch"] == declaration["arch"]
    assert merged["impl_header"] == "device_warp_functions_impl.h"


def test_merge_is_fail_closed_for_more_than_two_records():
    impl = {
        "header": "device_warp_functions.h",
        "impl_header": "device_warp_functions_impl.h",
        "name": "asc_shfl_up",
        "call": "asc_shfl_up",
        "return_type": "int32_t",
        "params": [
            "int32_t var",
            "uint32_t delta",
            "int32_t width",
        ],
        "signature": "impl",
        "template_params": [],
    }

    declaration = {
        "header": "device_warp_functions.h",
        "impl_header": "",
        "name": "asc_shfl_up",
        "call": "asc_shfl_up",
        "return_type": "int32_t",
        "params": [
            "int32_t var",
            "uint32_t delta",
            "int32_t width = warpSize",
        ],
        "signature": "decl",
        "arch": "架构条件：__NPU_ARCH__ == 3510 || 5102",
        "template_params": [],
    }

    result = merge_entries([
        impl,
        declaration,
        dict(declaration),
    ])

    assert len(result) == 3


def test_reviewed_supplement_extends_historical_registry():
    historical = json.loads((NS["REGISTRY_PATH"]).read_text(encoding="utf-8"))["entries"]

    supplemental = NS["_load_supplemental_entries"]()
    combined = NS["_load_entries"]()

    assert len(historical) == 1518
    assert len(supplemental) == 14
    assert len(combined) == 1504

    assert not any(entry.get("name") in {
        "meta_group_rank",
        "meta_group_size",
    } for entry in historical)

    assert any(entry.get("name") == "meta_group_rank" for entry in combined)

    assert any(entry.get("name") == "asc_nop" for entry in combined)


def test_bounded_correction_rejects_source_drift(tmp_path):
    entries = deepcopy(NS["_load_entries"]())

    changed = False

    for entry in entries:
        meta = NS["_entry_meta"](entry)

        if (meta["module"] == "math_functions" and meta["python_name"] == "ilogbf"):
            entry["params"] = ["double x"]
            changed = True
            break

    assert changed

    writer = NS["_write_descriptors"]
    writer.__globals__["GENERATED_DIR"] = tmp_path

    with pytest.raises(
            ValueError,
            match="input changed",
    ):
        writer(entries)


def test_builder_reproduces_checked_in_catalogs(tmp_path):
    entries = NS["_load_entries"]()

    writer = NS["_write_descriptors"]
    writer.__globals__["GENERATED_DIR"] = tmp_path

    by_module = writer(entries)

    assert len(entries) == 1504
    assert len(by_module) == 21

    assert sum(len(values) for values in by_module.values()) == 1495

    expected = {
        path.relative_to(GENERATED)
        for path in GENERATED.rglob("*.json")
        if path.name != "simt_api_registry.json"
    }

    actual = {path.relative_to(tmp_path) for path in tmp_path.rglob("*.json")}

    assert actual == expected

    for relative in sorted(expected):
        assert (tmp_path / relative).read_bytes() == (GENERATED / relative).read_bytes()
