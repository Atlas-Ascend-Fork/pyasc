# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import hashlib
import json
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[7]

LOCK = json.loads((ROOT / "experimental/simt/metadata/sdk-lock.json").read_text())

EVIDENCE = json.loads((ROOT / "experimental/simt/metadata/simt-declarations.json").read_text())

SUPPLEMENT = json.loads((ROOT / "experimental/simt/metadata/simt-supplemental-declarations.json").read_text())


def canonical(value):
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def assert_portable_path(value):
    path = Path(value)

    assert not path.is_absolute()
    assert ".." not in path.parts


def test_reviewed_metadata_matches_sdk_lock():
    assert LOCK["schema_version"] == 1
    assert LOCK["sdk_name"] == "CANN"
    assert LOCK["sdk_version"] == "9.2.0"
    assert LOCK["toolkit_version"] == "9.3.0"

    assert LOCK["target"]["predefined_macros"] == {
        "__NPU_ARCH__": 3510,
    }

    assert EVIDENCE["schema_version"] == 1
    assert EVIDENCE["sdk_lock"] == "sdk-lock.json"
    assert len(EVIDENCE["corrections"]) == 9

    snapshot = {
        "headers_sha256": EVIDENCE["headers_sha256"],
        "declarations": [correction["evidence"] for correction in EVIDENCE["corrections"]],
    }

    assert (hashlib.sha256(canonical(snapshot).encode()).hexdigest() == LOCK["declaration_snapshot_sha256"])

    for relative, digest in EVIDENCE["headers_sha256"].items():
        assert_portable_path(relative)

        assert len(digest) == 64
        assert all(char in "0123456789abcdef" for char in digest)


def test_supplemental_metadata_has_portable_provenance():
    assert SUPPLEMENT["schema_version"] == 1
    assert len(SUPPLEMENT["entries"]) == 14

    source = SUPPLEMENT["source"]

    assert source["sdk_name"] == "CANN"
    assert source["sdk_version"] == "9.2.0"
    assert source["toolkit_version"] == "9.3.0"

    for item in source["headers"]:
        assert_portable_path(item["header"])

        digest = item["header_sha256"]

        assert len(digest) == 64
        assert all(char in "0123456789abcdef" for char in digest)


@pytest.fixture(scope="module")
def pinned_sdk():
    root = os.environ.get("ASCEND_HOME_PATH")

    if not root:
        pytest.skip("ASCEND_HOME_PATH is not configured")

    sdk = Path(root).resolve()

    version_file = (sdk / "share/info/asc-devkit/version.info")

    if not version_file.is_file():
        pytest.skip("asc-devkit version metadata unavailable")

    version = version_file.read_text()

    if ("Version=" + LOCK["sdk_version"] not in version or "timestamp=" + LOCK["sdk_build"] not in version):
        pytest.skip("header witness requires the exact reviewed CANN build")

    return sdk


def test_pinned_sdk_headers_match_reviewed_evidence(pinned_sdk):
    for relative, digest in EVIDENCE["headers_sha256"].items():
        path = pinned_sdk / relative

        assert path.is_file(), relative

        assert (hashlib.sha256(path.read_bytes()).hexdigest() == digest)

    for correction in EVIDENCE["corrections"]:
        for declaration in correction["evidence"]:
            path = pinned_sdk / declaration["header"]

            actual = " ".join(path.read_text().split())

            assert (declaration["declaration_spelling"] in actual)

        if "domain_evidence" in correction:
            domain = correction["domain_evidence"]

            actual = " ".join((pinned_sdk / domain["header"]).read_text().split())

            assert domain["assertion"] in actual
