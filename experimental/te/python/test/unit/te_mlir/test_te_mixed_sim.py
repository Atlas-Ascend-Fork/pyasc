# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Opt-in numerical regressions for final-release acknowledgement and handoff visibility.

Set PYASC_SIM_E2E=1 with the dav-3510 simulator libraries available. The fault
injection changes only the generated helper string in this Python process.
"""
import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest

import asc
import asc.experimental.te
from asc.experimental import te
from asc.experimental.te import _mixed
from asc.runtime import config

pytestmark = pytest.mark.skipif(not os.environ.get("PYASC_SIM_E2E"), reason="set PYASC_SIM_E2E=1 for dav-3510 Model")


def _example(directory, filename):
    path = Path(__file__).resolve().parents[4] / "examples" / "tensor_api" / directory / filename
    spec = importlib.util.spec_from_file_location("mixed_sim_" + directory, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _model():
    config.set_platform(config.Backend.Model, config.Platform.Ascend950PR_9599)


def test_model_final_release_and_three_tile_gemm():
    sample = _example("27_cube_vector_mixed", "cube_vector_mixed.py")
    sample.run_model()


def test_model_l1_missing_transfer_leaves_poison(monkeypatch):
    directory = Path(__file__).resolve().parents[4] / "examples" / "tensor_api" / "19_l1_ub_roundtrip_tensor_api"
    filename = next(directory.glob("*.py")).name
    sample = _example("19_l1_ub_roundtrip_tensor_api", filename)
    _model()
    rng = np.random.default_rng(19)
    src = rng.integers(-8, 8, size=(32, 32)).astype(np.float32)
    output = np.full((32, 32), -91, np.float32)
    sample.l1_ub_roundtrip[1, None](src, output)
    np.testing.assert_array_equal(output, src)

    helper = _mixed._HELPERS
    copy_lines = [line for line in helper.splitlines() if "asc_copy_l12ub(" in line]
    assert len(copy_lines) == 2
    broken = "\n".join(line for line in helper.splitlines() if "asc_copy_l12ub(" not in line)
    monkeypatch.setattr(_mixed, "_HELPERS", broken)
    output.fill(-91)
    # always_compile=True retraces the helper. The initialize stage explicitly
    # writes poison into each receiving UB, independent of publish's data copy.
    sample.l1_ub_roundtrip[1, None](src, output)
    np.testing.assert_array_equal(output, np.full_like(output, -91))
    assert not np.array_equal(output, src)


def test_model_fast_l1_thirty_three_drained_stages():
    sample = _example("27_cube_vector_mixed", "cube_vector_mixed.py")
    sample.TILES = 33
    _model()
    source = (np.arange(33 * 32 * 32) / 8 - 19).astype(np.float32)
    output = np.full_like(source, -91)
    sample.mixed_l1_roundtrip[1, None](source, output)
    np.testing.assert_array_equal(output, source)


@asc.jit(always_compile=True, auto_sync=False, npu_arch="dav-3510")
def _empty_consumers(source: asc.GlobalAddress):
    gm = te.make_tensor(te.make_mem_ptr(source), te.make_nd_ext_layout(32, 32))
    l1 = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l1, dtype=te.f32, offset=0),
                        te.make_nd_ext_layout(32, 32))
    ub = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.ub, dtype=te.f32, offset=0),
                        te.make_nd_ext_layout(16, 32))
    for _ in range(33):
        with te.advanced.cube_vector_tile() as stage:
            with stage.cube():
                te.copy(te.CopyGM2L1(), l1, gm)
                stage.publish(ub, l1)
            with stage.vector():
                pass


def test_model_empty_consumers_acknowledge_final_release():
    _model()
    source = np.arange(32 * 32, dtype=np.float32)
    _empty_consumers[1, None](source)
