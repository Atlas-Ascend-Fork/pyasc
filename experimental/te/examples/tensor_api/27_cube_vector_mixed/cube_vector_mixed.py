#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""dav-3510 single-slot 1-AIC/2-AIV handoff with a drained stage per tile.

GEMM and L1 examples are numeric tests. The stage supplies cross-core sync;
ordinary intra-core events remain explicit. Three tiles reuse the same local
addresses only after both consumers release the previous tile.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "python"))

import asc
import asc.experimental.te
import asc.lib.runtime as rt
from asc.experimental import te
from asc.runtime import config

TILE = 32
TILES = 3


@asc.jit(always_compile=True, auto_sync=False, npu_arch="dav-3510")
def mixed_gemm(a: asc.GlobalAddress, b: asc.GlobalAddress, bias: asc.GlobalAddress, scale: asc.GlobalAddress,
               output: asc.GlobalAddress):
    whole = te.make_nd_ext_layout(TILES * TILE, TILE)
    half = te.make_nd_ext_layout(TILE // 2, TILE)
    gm_a = te.make_tensor(te.make_mem_ptr(a), whole)
    gm_b = te.make_tensor(te.make_mem_ptr(b), whole)
    gm_bias = te.make_tensor(te.make_mem_ptr(bias), whole)
    gm_scale = te.make_tensor(te.make_mem_ptr(scale), whole)
    gm_output = te.make_tensor(te.make_mem_ptr(output), whole)
    l1_a = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l1, dtype=te.f16, offset=0),
                          te.make_nz_layout(TILE, TILE, dtype=te.f16))
    l1_b = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l1, dtype=te.f16, offset=2048),
                          te.make_nz_layout(TILE, TILE, dtype=te.f16))
    l0_a = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l0a, dtype=te.f16, offset=0),
                          te.make_nz_layout(TILE, TILE, dtype=te.f16))
    l0_b = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l0b, dtype=te.f16, offset=0),
                          te.make_zn_layout(TILE, TILE, dtype=te.f16))
    l0_c = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l0c, dtype=te.f32, offset=0),
                          te.make_l0c_layout(TILE, TILE, dtype=te.f32))
    value = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.ub, dtype=te.f32, offset=0), half)
    local_bias = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.ub, dtype=te.f32, offset=2048), half)
    local_scale = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.ub, dtype=te.f32, offset=4096), half)
    for tile in range(TILES):
        with te.advanced.cube_vector_tile() as stage:
            with stage.cube():
                te.copy(te.CopyGM2L1(), l1_a, gm_a.slice((tile * TILE, 0), (TILE, TILE)))
                te.copy(te.CopyGM2L1(), l1_b, gm_b.slice((tile * TILE, 0), (TILE, TILE)))
                asc.experimental.te.set_flag(asc.HardEvent.MTE2_MTE1, 0)
                asc.experimental.te.wait_flag(asc.HardEvent.MTE2_MTE1, 0)
                te.load_data(l0_a, l1_a)
                te.copy(te.CopyL12L0B(), l0_b, l1_b)
                asc.experimental.te.set_flag(asc.HardEvent.MTE1_M, 0)
                asc.experimental.te.wait_flag(asc.HardEvent.MTE1_M, 0)
                te.mmad(te.MmadOperation(), l0_c, l0_a, l0_b, params=te.MmadParams(TILE, TILE, TILE, 0, True))
                stage.publish(value, l0_c)
            with stage.vector():
                row = tile * TILE + stage.sub_block_id() * (TILE // 2)
                te.copy(te.CopyGM2UB(), local_bias, gm_bias.slice((row, 0), (TILE // 2, TILE)))
                te.copy(te.CopyGM2UB(), local_scale, gm_scale.slice((row, 0), (TILE // 2, TILE)))
                asc.experimental.te.set_flag(asc.HardEvent.MTE2_V, 0)
                asc.experimental.te.wait_flag(asc.HardEvent.MTE2_V, 0)
                te.add(value, value, local_bias)
                te.mul(value, value, local_scale)
                asc.experimental.te.set_flag(asc.HardEvent.V_MTE3, 0)
                asc.experimental.te.wait_flag(asc.HardEvent.V_MTE3, 0)
                te.copy(te.CopyUB2GM(), gm_output.slice((row, 0), (TILE // 2, TILE)), value)


@asc.jit(always_compile=True, auto_sync=False, npu_arch="dav-3510")
def mixed_l1_roundtrip(source: asc.GlobalAddress, output: asc.GlobalAddress):
    whole = te.make_nd_ext_layout(TILES * TILE, TILE)
    gm_source = te.make_tensor(te.make_mem_ptr(source), whole)
    gm_output = te.make_tensor(te.make_mem_ptr(output), whole)
    l1 = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l1, dtype=te.f32, offset=0),
                        te.make_nd_ext_layout(TILE, TILE))
    ub = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.ub, dtype=te.f32, offset=0),
                        te.make_nd_ext_layout(TILE // 2, TILE))
    for tile in range(TILES):
        with te.advanced.cube_vector_tile(ready_flag=5, release_flag=6) as stage:
            with stage.cube():
                te.copy(te.CopyGM2L1(), l1, gm_source.slice((tile * TILE, 0), (TILE, TILE)))
                stage.publish(ub, l1)
            with stage.vector():
                row = tile * TILE + stage.sub_block_id() * (TILE // 2)
                # A direct MTE3 consumer also works: stage acquisition gates
                # scalar issue, not just the V pipeline.
                te.copy(te.CopyUB2GM(), gm_output.slice((row, 0), (TILE // 2, TILE)), ub)


def make_inputs():
    """The first tile is identical to example 26's deterministic baseline."""
    rng = np.random.default_rng(22)
    a = rng.integers(-2, 3, size=(TILE, TILE)).astype(np.float16)
    b = rng.integers(-2, 3, size=(TILE, TILE)).astype(np.float16)
    bias = (rng.integers(-4, 5, size=(TILE, TILE)) / 4).astype(np.float32)
    scale = (rng.integers(1, 4, size=(TILE, TILE)) / 2).astype(np.float32)
    return (np.stack([a + i for i in range(TILES)]).astype(np.float16),
            np.stack([b - i for i in range(TILES)]).astype(np.float16), np.stack([bias + i / 4 for i in range(TILES)]),
            np.stack([scale for _ in range(TILES)]))


def run_model():
    config.set_platform(config.Backend.Model, config.Platform.Ascend950PR_9599)
    a, b, bias, scale = make_inputs()
    output = np.full((TILES, TILE, TILE), -93, np.float32)
    stream = rt.current_stream()
    mixed_gemm[1, stream](a, b, bias, scale, output)
    expected = (a.astype(np.float32) @ b.astype(np.float32) + bias) * scale
    np.testing.assert_array_equal(output, expected)
    source = (np.arange(TILES * TILE * TILE) / 8 - 19).astype(np.float32)
    roundtrip = np.full_like(source, -91)
    mixed_l1_roundtrip[1, stream](source, roundtrip)
    np.testing.assert_array_equal(roundtrip, source)
    return output


if __name__ == "__main__":
    run_model()
    print("PASS MIX 1 AIC + 2 AIV: three GEMM epilogues and three L1 handoffs with single-slot reuse")
