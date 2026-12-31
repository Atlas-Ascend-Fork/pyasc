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

ROOT = Path(__file__).resolve().parents[3]
REGISTRY = ROOT / "experimental/simt/metadata/simt_api_registry.json"


def _generator_namespace():
    return run_path(str(ROOT / "experimental/simt/scripts/gen_simt_registry.py"))


def test_header_parser_tracks_public_const_member_owner(tmp_path):
    parse_simt_headers = _generator_namespace()["parse_simt_headers"]

    header = tmp_path / "cooperative_groups.h"
    header.write_text(
        """
namespace cooperative_groups {

class sample_group {
public:
    __SIMT_DEVICE_FUNCTIONS_DECL__ inline unsigned int meta_group_rank() const;

protected:
    __SIMT_DEVICE_FUNCTIONS_DECL__ inline unsigned int protected_helper() const;

private:
    __SIMT_DEVICE_FUNCTIONS_DECL__ inline unsigned int private_helper() const;
};

} // namespace cooperative_groups
""",
        encoding="utf-8",
    )

    entries = parse_simt_headers(tmp_path)
    by_name = {entry["name"]: entry for entry in entries}

    assert by_name["meta_group_rank"]["owner"] == "sample_group"
    assert by_name["meta_group_rank"]["member_kind"] == "member"
    assert "protected_helper" not in by_name
    assert "private_helper" not in by_name


def test_header_parser_tracks_static_member_and_excludes_friend(tmp_path):
    parse_simt_headers = _generator_namespace()["parse_simt_headers"]

    header = tmp_path / "cooperative_groups.h"
    header.write_text(
        """
namespace cooperative_groups {

class thread_block {
    friend __SIMT_DEVICE_FUNCTIONS_DECL__ inline void friend_func();

public:
    __SIMT_DEVICE_FUNCTIONS_DECL__ inline static unsigned int thread_rank();
};

__SIMT_DEVICE_FUNCTIONS_DECL__ inline thread_block this_thread_block();

} // namespace cooperative_groups
""",
        encoding="utf-8",
    )

    entries = parse_simt_headers(tmp_path)
    by_name = {entry["name"]: entry for entry in entries}

    assert by_name["thread_rank"]["owner"] == "thread_block"
    assert by_name["thread_rank"]["member_kind"] == "static_member"
    assert "friend_func" not in by_name
    assert by_name["this_thread_block"].get("owner", "") == ""


def test_historical_registry_is_explicitly_provenance_only():
    payload = json.loads(REGISTRY.read_text(encoding="utf-8"))

    assert payload["source"] == "historical-header-snapshot:simt_api"
    assert payload["xlsx"] == "historical-excel:Ascend C SIMT API列表.xlsx"
    assert len(payload["entries"]) == 1518

    provenance = payload["provenance"]
    assert provenance["role"] == "historical discovery/audit input; not runtime resolver data"
    assert provenance["sdk_identity"] == "unrecorded in historical import; not asserted to be the pinned SDK"


def test_generated_registry_has_distinct_provenance(tmp_path):
    write_registry = _generator_namespace()["write_registry"]
    output = tmp_path / "generated_registry.json"

    write_registry(tmp_path, None, output, allow_empty_headers=True)

    payload = json.loads(output.read_text(encoding="utf-8"))

    assert payload["source"] == "header-snapshot:simt_api"
    assert payload["xlsx"] == ""
    assert isinstance(payload["entries"], list)
    assert payload["provenance"]["role"] == ("generated declaration discovery input; not runtime resolver data")
    assert payload["provenance"]["sdk_identity"] == ("not recorded by generator; determined by supplied headers")


def test_xlsx_registry_handles_three_column_rows(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    class Worksheet:

        def iter_rows(self, min_row, values_only):
            assert min_row == 2
            assert values_only is True
            return iter([(None, "kernel_simt_common_intf.h", "int example(int value)")])

    fake_openpyxl = SimpleNamespace(load_workbook=lambda path, data_only: SimpleNamespace(active=Worksheet()))
    monkeypatch.setitem(sys.modules, "openpyxl", fake_openpyxl)

    parse_xlsx_registry = _generator_namespace()["parse_xlsx_registry"]
    entries = parse_xlsx_registry(tmp_path / "three_columns.xlsx")

    assert len(entries) == 1
    assert entries[0]["name"] == "example"
    assert entries[0]["header"] == "kernel_simt_common_intf.h"
    assert entries[0]["arch"] == ""


def test_header_parser_captures_adjacent_template_params(tmp_path):
    parse_simt_headers = _generator_namespace()["parse_simt_headers"]
    header = tmp_path / "cooperative_groups.h"
    header.write_text(
        """
namespace cooperative_groups {
template <unsigned int Size, typename ParentT>
__SIMT_DEVICE_FUNCTIONS_DECL__ inline thread_block_tile<Size, ParentT>
tiled_partition(const ParentT& g);
}
""",
        encoding="utf-8",
    )

    entries = parse_simt_headers(tmp_path)
    matches = [e for e in entries if e["name"] == "tiled_partition"]

    assert len(matches) == 1
    params = matches[0]["template_params"]
    assert len(params) == 2
    assert [p["kind"] for p in params] == ["non_type", "type"]
