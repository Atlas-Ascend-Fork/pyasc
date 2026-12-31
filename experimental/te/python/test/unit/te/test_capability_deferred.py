# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import inspect
from dataclasses import FrozenInstanceError

import pytest

from asc.experimental import te
from asc.experimental.te._arch import npu_arch_id


def test_package_docstring_names_algebra_and_absent_tiledcopy():
    doc = inspect.getdoc(te)
    assert doc is not None
    assert "blocked_product" in doc
    assert "TiledCopy" in doc
    assert "Deliberately NOT implemented" not in doc


def test_npu_arch_id_matches_te_to_emitasc():
    assert npu_arch_id("dav-3510") == "3510"
    assert npu_arch_id("generic") == ""
    assert npu_arch_id("does-not-exist") == ""
    assert npu_arch_id(None) == ""


def test_target_profiles_are_immutable_and_context_local():
    profile = te.capability.TargetProfile("dav-3510", cann_version="9.0", test_level="simulator")
    equivalent = te.capability.TargetProfile("dav-3510", cann_version="9.0", test_level="simulator")
    assert {profile: "supported"}[equivalent] == "supported"
    before = te.capability.get_target_profile()
    with te.capability.use_target_profile(profile):
        assert te.capability.get_target_profile() is profile
        assert te.capability.is_supported(te.make_layout)
        assert te.capability.is_supported("asc.experimental.te.copy")
        assert te.capability.is_supported("asc.experimental.te.capability.is_supported")
        assert te.capability.is_supported(te.CopyAtom)
        assert te.capability.is_supported(te.CopyGM2L1)
        assert te.capability.is_supported(te.CopyL0C2L1)
        assert te.capability.is_supported(te.CopyUB2UB)
        assert te.capability.is_supported(te.mmad)
        assert not te.capability.is_supported("te.Img2ColParams")
        assert not te.capability.is_supported("asc.experimental.te.deferred.make_nchw_layout")
        assert not te.capability.is_supported("asc.experimental.te.does_not_exist")
        assert not te.capability.is_supported("foo.copy")
    assert te.capability.get_target_profile() is before
    with pytest.raises(FrozenInstanceError):
        profile.soc = "other"


def test_unknown_soc_is_name_set_only():
    with te.capability.use_target_profile(te.capability.TargetProfile("generic")):
        assert te.capability.is_supported(te.copy)
        assert te.capability.is_supported(te.CopyGM2L1)
        assert te.capability.is_supported(te.CopyL0C2L1)
        assert te.capability.is_supported(te.CopyUB2UB)
        assert te.capability.is_supported(te.mmad)
    with te.capability.use_target_profile(te.capability.TargetProfile("does-not-exist")):
        assert te.capability.is_supported(te.copy)


def test_row_available_matches_route_available_on_target():
    from asc.experimental.te.capability import _row_available

    # Empty targets => available on every known SOC (C++ routeAvailableOnTarget).
    # dtype_targets must not reject the row.
    open_row = {"targets": (), "dtype_targets": ("3510", )}
    assert _row_available(open_row, "3510")
    assert _row_available(open_row, "2201")
    gated = {"targets": ("3510", ), "dtype_targets": ()}
    assert _row_available(gated, "3510")
    assert not _row_available(gated, "2201")


def test_known_soc_consults_route_data():
    with te.capability.use_target_profile(te.capability.TargetProfile("dav-3510")):
        assert te.capability.is_supported(te.copy)
        assert te.capability.is_supported(te.CopyGM2L1)
        assert te.capability.is_supported(te.data_copy_gm2l1)
        assert te.capability.is_supported(te.load_data)
        assert te.capability.is_supported(te.fixpipe)
        assert te.capability.is_supported(te.MmadOperation)
    # Current generated rows have empty targets, so dav-2201 matches the
    # compiler: the route exists; dtype_targets only skip dtype checks.
    with te.capability.use_target_profile(te.capability.TargetProfile("dav-2201")):
        assert te.capability.is_supported(te.CopyGM2L1)
        assert te.capability.is_supported(te.data_copy_gm2l1)
        assert te.capability.is_supported(te.copy)
        assert te.capability.is_supported(te.mmad)
        assert te.capability.is_supported(te.load_data)
        assert te.capability.is_supported(te.fixpipe)


def test_nonempty_targets_gate_copy_and_sugar(monkeypatch):
    from asc.experimental.te import capability as cap

    original = cap._COPY_BY_CLASS["CopyGM2L1"]
    gated = dict(original)
    gated["targets"] = ("3510", )
    monkeypatch.setitem(cap._COPY_BY_CLASS, "CopyGM2L1", gated)
    with te.capability.use_target_profile(te.capability.TargetProfile("dav-3510")):
        assert te.capability.is_supported(te.CopyGM2L1)
        assert te.capability.is_supported(te.data_copy_gm2l1)
    with te.capability.use_target_profile(te.capability.TargetProfile("dav-2201")):
        assert not te.capability.is_supported(te.CopyGM2L1)
        assert not te.capability.is_supported(te.data_copy_gm2l1)
        te.capability.require_supported(te.copy)


def test_capability_rejects_non_tensor_profiles():
    with pytest.raises(ValueError):
        te.capability.TargetProfile("dav-3510", execution_domain="simt")
    with pytest.raises(TypeError):
        te.capability.TargetProfile("dav-3510", "9.0")


@pytest.mark.parametrize("field_name", ("cann_version", "devkit_revision", "test_level"))
@pytest.mark.parametrize("invalid_value", (False, 1, [], {}))
def test_target_profile_optional_strings_are_strict(field_name, invalid_value):
    with pytest.raises(TypeError):
        te.capability.TargetProfile("dav-3510", **{field_name: invalid_value})


def test_require_supported_raises_for_deferred_names():
    with pytest.raises(te.UnsupportedFeatureError):
        te.capability.require_supported("asc.experimental.te.Img2ColParams")


def test_deferred_factories_raise():
    with pytest.raises(te.UnsupportedFeatureError, match="no AddressSpace case for SSBUF"):
        te.deferred.make_ssbuf_mem_ptr()
    for name, pattern in (
        ("make_nchw_layout", "NCHW"),
        ("make_nhwc_layout", "NHWC"),
        ("make_nc1hwc0_layout", "NC1HWC0"),
        ("make_ncdhw_layout", "NCDHW"),
        ("make_ndc1hwc0_layout", "NDC1HWC0"),
    ):
        with pytest.raises(te.UnsupportedFeatureError, match=f"no Te_LayoutPattern case for {pattern}"):
            getattr(te.deferred, name)()
    assert "make_nchw_layout" not in te.__all__
