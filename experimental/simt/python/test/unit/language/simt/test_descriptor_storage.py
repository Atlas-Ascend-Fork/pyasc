# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import json
from pathlib import Path
from runpy import run_path

import pytest

ROOT = Path(__file__).resolve().parents[7]
NS = run_path(str(ROOT / "experimental/simt/python/asc/language/simt/_descriptor_storage.py"))

pack_descriptors = NS["pack_descriptors"]
hydrate_descriptors = NS["hydrate_descriptors"]


def canonical(value):
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def test_interleaved_groups_restore_global_order():
    entries = [{
        "module": "m",
        "python_name": name,
        "header": "m.h",
        "value": value,
    } for name, value in [
        ("foo", 1),
        ("bar", 2),
        ("foo", 3),
    ]]

    packed = pack_descriptors("m", entries)

    assert packed["entry_order"] == [
        "foo",
        "bar",
        "foo",
    ]

    packed["apis"] = dict(reversed(list(packed["apis"].items())))

    assert canonical(hydrate_descriptors(packed)) == canonical(entries)


def test_common_fields_preserve_json_types_and_missing_values():
    common = {
        "module": "m",
        "python_name": "f",
        "header": "m.h",
        "owner": "",
        "template_params": [],
        "rounding": "",
        "saturate": False,
        "params": [{
            "name": "x",
            "type": "T",
        }],
    }

    entries = [
        dict(
            common,
            flag=False,
            number=1,
            optional=None,
        ),
        dict(
            common,
            flag=0,
            number=1.0,
        ),
    ]

    before = canonical(entries)
    packed = pack_descriptors("m", entries)

    assert canonical(hydrate_descriptors(packed)) == before

    hydrated = hydrate_descriptors(packed)
    hydrated[0]["params"][0]["type"] = "changed"

    assert hydrated[1]["params"][0]["type"] == "T"
    assert packed["apis"]["f"]["common"]["params"][0]["type"] == "T"


@pytest.mark.parametrize(
    "second",
    [
        {},
        {
            "header": "other.h",
        },
        {
            "header": None,
        },
    ],
)
def test_nonuniform_header_is_not_promoted(second):
    entries = [
        {
            "module": "m",
            "python_name": "f",
            "header": "m.h",
        },
        {
            "module": "m",
            "python_name": "f",
            **second,
        },
    ]

    packed = pack_descriptors("m", entries)

    assert "header" not in packed
    assert canonical(hydrate_descriptors(packed)) == canonical(entries)


@pytest.mark.parametrize(
    "version",
    [
        True,
        1.0,
        "1",
        0,
        2,
        None,
    ],
)
def test_unknown_schema_version_is_rejected(version):
    with pytest.raises(ValueError, match="schema_version"):
        hydrate_descriptors({
            "schema_version": version,
        })


@pytest.mark.parametrize(
    "order",
    [
        [],
        ["missing"],
        ["f", "f"],
        [None],
        [["f"]],
    ],
)
def test_invalid_entry_order_is_rejected(order):
    packed = pack_descriptors(
        "m",
        [{
            "module": "m",
            "python_name": "f",
        }],
    )

    packed["entry_order"] = order

    with pytest.raises(ValueError, match="entry_order"):
        hydrate_descriptors(packed)


def test_writer_rejects_wrong_module():
    with pytest.raises(ValueError, match="module"):
        pack_descriptors(
            "m",
            [{
                "module": "other",
                "python_name": "f",
            }],
        )


def test_empty_module_round_trip():
    assert hydrate_descriptors(pack_descriptors("m", [])) == []


def test_invalid_compact_module_is_rejected():
    with pytest.raises(
            ValueError,
            match="Compact descriptors require a module",
    ):
        hydrate_descriptors({
            "schema_version": 1,
            "module": 123,
        })


def test_empty_candidate_group_is_rejected():
    with pytest.raises(
            ValueError,
            match="nonempty candidates",
    ):
        hydrate_descriptors({
            "schema_version": 1,
            "module": "m",
            "apis": {
                "foo": {
                    "common": {},
                    "candidates": [],
                },
            },
            "entry_order": [],
        })
