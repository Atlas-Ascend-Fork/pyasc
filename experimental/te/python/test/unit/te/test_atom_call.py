# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Tests for problem 6: short atom call forms and CopyAtom.with_params."""

from __future__ import annotations

import pytest

from asc.experimental import te
from asc.experimental.te._dispatch import use_backend


class Recorder:

    def __init__(self):
        self.calls = []

    def emit(self, operation, *args, **kwargs):
        event = (operation, args, kwargs)
        self.calls.append(event)
        return event


def _gm_l1():
    src = te.make_tensor(te.make_gm_mem_ptr("gm", "half"), te.make_nd_ext_layout(16, 16))
    dst = te.make_tensor(te.make_l1_mem_ptr("l1", "half"), te.make_nz_layout(16, 16, dtype="half"))
    return dst, src


def test_copy_accepts_arch_instance_without_make_copy():
    dst, src = _gm_l1()
    recorder = Recorder()
    with use_backend(recorder):
        assert te.copy(te.CopyGM2L1(), dst, src) is None
    make_event = [c for c in recorder.calls if c[0] == "make_copy"][-1]
    assert make_event[1][0].arch == "GM2L1"
    assert recorder.calls[-1][0] == "copy"


def test_copy_accepts_arch_class():
    dst, src = _gm_l1()
    recorder = Recorder()
    with use_backend(recorder):
        te.copy(te.CopyGM2L1, dst, src)
    make_event = [c for c in recorder.calls if c[0] == "make_copy"][-1]
    assert make_event[1][0].arch == "GM2L1"


def test_copy_atom_with_params_binds_fixpipe():
    dst = te.make_tensor(te.make_gm_mem_ptr("gm", "f32"), te.make_nd_ext_layout(16, 16))
    src = te.make_tensor(te.make_l0c_mem_ptr("l0c", "f32"), te.make_l0c_layout(16, 16))
    atom = te.make_copy(te.CopyL0C2GM(), te.FixpipeTrait())
    atom = atom.with_params(te.FixpipeParams(te.UnitFlagMode.enable_update, 0))
    recorder = Recorder()
    with use_backend(recorder):
        te.copy(atom, dst, src)
    copy_event = recorder.calls[-1]
    assert copy_event[0] == "copy"
    assert isinstance(copy_event[1][3], te.FixpipeParams)


def test_mmad_rejects_invalid_host_route():
    l1 = te.make_tensor(te.make_l1_mem_ptr("l1", "half"), te.make_nz_layout(16, 16, dtype="half"))
    recorder = Recorder()
    with use_backend(recorder):
        with pytest.raises(te.UnsupportedFeatureError, match="no mmad route"):
            te.mmad(te.MmadOperation(), l1, l1, l1)
    assert recorder.calls == []


def test_mmad_accepts_arch_instance_without_make_mmad():
    l0a = te.make_tensor(te.make_l0a_mem_ptr("l0a", "half"), te.make_nz_layout(16, 16, dtype="half"))
    l0b = te.make_tensor(te.make_l0b_mem_ptr("l0b", "half"), te.make_zn_layout(16, 16, dtype="half"))
    l0c = te.make_tensor(te.make_l0c_mem_ptr("l0c", "f32"), te.make_l0c_layout(16, 16, dtype="f32"))
    recorder = Recorder()
    with use_backend(recorder):
        te.mmad(te.MmadOperation(), l0c, l0a, l0b, params=te.MmadParams(16, 16, 16, 0, True))
    make_event = [c for c in recorder.calls if c[0] == "make_mmad"][-1]
    assert make_event[1][0].arch == "MmadOperation"
    assert recorder.calls[-1][0] == "mmad"


def test_unit_flag_mode_matches_the_upstream_enum():
    # asc::te::unit_flag_mode is not contiguous: 1 is not a mode.
    assert te.UnitFlagMode.disable.value == 0
    assert te.UnitFlagMode.enable_keep.value == 2
    assert te.UnitFlagMode.enable_update.value == 3


def test_fixpipe_params_rejects_a_unit_flag_that_is_not_a_mode():
    # Upstream asserts {0, 2, 3} in debug_check_unit_flag for mmad and every
    # l0c_to_* copy; 1 was the 9.2 uint8 "enabled" and is no longer a mode.
    with pytest.raises(ValueError, match="unit_flag must be one of"):
        te.FixpipeParams(1, 0)
    with pytest.raises(ValueError, match="unit_flag must be one of"):
        te.MmadParams(16, 16, 16, 1, True)
    # The three modes are accepted by name and by value.
    for mode in te.UnitFlagMode:
        assert te.FixpipeParams(mode, 0).unit_flag == mode.value
        assert te.MmadParams(16, 16, 16, mode.value, True).unit_flag == mode.value


def test_sub_block_id_is_a_uint8_and_keeps_its_value():
    """It was modelled as a bool, which folded every non-zero value to 1."""
    assert te.FixpipeParams(0, 7).sub_block_id == 7
    assert te.FixpipeParams(0, 255).sub_block_id == 255
    # bool is the same 0/1 this field always meant.
    assert te.FixpipeParams(0, False).sub_block_id == 0
    assert te.FixpipeParams(0, True).sub_block_id == 1
    with pytest.raises(ValueError, match="0..255"):
        te.FixpipeParams(0, 256)
    with pytest.raises(TypeError, match="uint8"):
        te.FixpipeParams(0, "1")


def test_gm_to_ub_params_validates_its_fields():
    assert te.GmToUbParams().left_padding_count == 0
    assert te.GmToUbParams().enable_constant_pad is True
    assert te.GmToUbParams(2, 3, False).right_padding_count == 3
    assert te.GmToUbParams(255, 255).left_padding_count == 255
    with pytest.raises(ValueError, match="0..255"):
        te.GmToUbParams(256, 0)
    with pytest.raises(TypeError, match="uint8"):
        te.GmToUbParams(True, 0)
    with pytest.raises(TypeError, match="enable_constant_pad"):
        te.GmToUbParams(0, 0, 1)


def test_gm_to_ub_params_binds_onto_a_gm2ub_atom():
    atom = te.make_copy(te.CopyGM2UB(), te.DataCopyTrait())
    bound = atom.with_params(te.GmToUbParams(2, 3))
    assert bound is not atom
    assert isinstance(bound.params, te.GmToUbParams)
