# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Execution metadata and host token behavior from the shared route table."""

import pytest

from asc.experimental import te
from asc.experimental.te._dispatch import use_backend
from asc.experimental.te._route_data import COPY_ROUTES, MMAD_ROUTES


@pytest.mark.parametrize("row", COPY_ROUTES, ids=lambda row: row["arch"])
def test_copy_resource_lookup_uses_the_generated_route(row):
    assert te.advanced._copy_resource(row["arch"]) == row["resource"]
    assert te.advanced._copy_resource(row["cpp_class"]) == row["resource"]
    assert row["issue_domain"] in {"AIC", "AIV"}
    assert row["domain_targets"] == ("3510", )


def test_distinct_ub_routes_use_their_instruction_resources():
    assert te.advanced._copy_resource("CopyUB2UB") == "V"
    assert te.advanced._copy_resource("CopyUB2GM") == "MTE3"
    assert te.advanced._copy_resource("CopyUB2L1") == "MTE3"
    with pytest.raises(te.UnsupportedFeatureError, match="no Tensor API copy resource"):
        te.advanced._copy_resource("CopyUBUnknown")


def test_mmad_execution_metadata_is_explicit():
    for row in MMAD_ROUTES:
        assert row["resource"] == "CUBE"
        assert row["issue_domain"] == "AIC"
        assert row["domain_targets"] == ("3510", )


@pytest.mark.parametrize("arch", ("L12UB", "L0C2UB"))
@pytest.mark.parametrize("soc,supported", (("generic", True), ("dav-3510", True), ("dav-2201", False)))
def test_cross_engine_routes_gate_known_targets_but_defer_unknown_targets(arch, soc, supported):
    row = next(row for row in COPY_ROUTES if row["arch"] == arch)
    assert row["targets"] == ("3510", )
    assert row["issue_domain"] == "AIC"
    with te.capability.use_target_profile(te.capability.TargetProfile(soc)):
        assert te.capability.is_supported(getattr(te, row["cpp_class"])) is supported


def test_ub2ub_tokens_join_and_wait_on_v_and_reject_mte3_join():

    class Recorder:

        def __init__(self):
            self.calls = []

        def emit(self, operation, *args, **kwargs):
            self.calls.append((operation, args, kwargs))
            return object()

    layout = te.make_nd_ext_layout(16, 16)
    src = te.make_tensor(te.make_ub_mem_ptr("src", "half"), layout)
    dst = te.make_tensor(te.make_ub_mem_ptr("dst", "half"), layout)
    gm = te.make_tensor(te.make_gm_mem_ptr("out", "half"), layout)
    recorder = Recorder()
    with use_backend(recorder):
        first = te.advanced.copy(te.CopyUB2UB(), dst, src)
        second = te.advanced.copy(te.CopyUB2UB(), dst, src)
        assert first.resource == second.resource == "V"
        joined = te.advanced.join(first, second)
        assert joined.resource == "V"
        te.advanced.wait(joined)
        outgoing = te.advanced.copy(te.CopyUB2GM(), gm, dst)
        assert outgoing.resource == "MTE3"
        with pytest.raises(ValueError, match="same resource"):
            te.advanced.join(first, outgoing)
    actions = [call[0] for call in recorder.calls if call[0] in {"copy", "join", "wait"}]
    assert actions == ["copy", "copy", "join", "wait", "copy"]
