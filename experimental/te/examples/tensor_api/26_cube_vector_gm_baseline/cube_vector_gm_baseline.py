#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Sequential Cube and Vector kernels with a GM intermediate on dav-3510.

The AIC kernel computes a 32x32 f32 product from f16 inputs. The AIV kernel
then computes ``output = (product + bias) * scale`` using whole-tile actions.
Both launch on the same stream. This baseline makes the domain boundary and
GM handoff explicit; each kernel owns its own on-chip tensors and events.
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


@asc.jit(always_compile=True, matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, auto_sync=False,
         npu_arch="dav-3510")
def cube_product(x: asc.GlobalAddress, w1: asc.GlobalAddress, hidden: asc.GlobalAddress):
    """Write a f16-by-f16 Cube product into a f32 GM intermediate."""
    gm_a = te.make_tensor(te.make_mem_ptr(x), te.make_nd_ext_layout(TILE, TILE))
    gm_b = te.make_tensor(te.make_mem_ptr(w1), te.make_nd_ext_layout(TILE, TILE))
    gm_c = te.make_tensor(te.make_mem_ptr(hidden), te.make_nd_ext_layout(TILE, TILE))
    l1_a = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l1, dtype=te.f16, offset=0),
                          te.make_nz_layout(TILE, TILE, dtype=te.f16))
    l1_b = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l1, dtype=te.f16, offset=TILE * TILE * 2),
                          te.make_nz_layout(TILE, TILE, dtype=te.f16))
    l0_a = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l0a, dtype=te.f16, offset=0),
                          te.make_nz_layout(TILE, TILE, dtype=te.f16))
    l0_b = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l0b, dtype=te.f16, offset=0),
                          te.make_zn_layout(TILE, TILE, dtype=te.f16))
    l0_c = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l0c, dtype=te.f32, offset=0),
                          te.make_l0c_layout(TILE, TILE, dtype=te.f32))
    te.data_copy_gm2l1(l1_a, gm_a)
    te.data_copy_gm2l1(l1_b, gm_b)
    asc.experimental.te.set_flag(asc.HardEvent.MTE2_MTE1, 0)
    asc.experimental.te.wait_flag(asc.HardEvent.MTE2_MTE1, 0)
    te.load_data(l0_a, l1_a)
    te.copy(te.CopyL12L0B(), l0_b, l1_b)
    asc.experimental.te.set_flag(asc.HardEvent.MTE1_M, 0)
    asc.experimental.te.wait_flag(asc.HardEvent.MTE1_M, 0)
    te.mmad(te.MmadOperation(), l0_c, l0_a, l0_b, params=te.MmadParams(TILE, TILE, TILE, 0, True))
    asc.experimental.te.set_flag(asc.HardEvent.M_FIX, 0)
    asc.experimental.te.wait_flag(asc.HardEvent.M_FIX, 0)
    te.fixpipe(gm_c, l0_c)


@asc.jit(always_compile=True, kernel_type=config.KernelType.AIV_ONLY, auto_sync=False, npu_arch="dav-3510")
def vector_epilogue(product: asc.GlobalAddress, bias: asc.GlobalAddress, scale: asc.GlobalAddress,
                    output: asc.GlobalAddress):
    """Compute an in-place UB add followed by mul, and write the result to GM."""
    layout = te.make_nd_ext_layout(TILE, TILE)
    gm_product = te.make_tensor(te.make_mem_ptr(product), layout)
    gm_bias = te.make_tensor(te.make_mem_ptr(bias), layout)
    gm_scale = te.make_tensor(te.make_mem_ptr(scale), layout)
    gm_output = te.make_tensor(te.make_mem_ptr(output), layout)
    value = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.ub, dtype=te.f32, offset=0), layout)
    local_bias = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.ub, dtype=te.f32, offset=TILE * TILE * 4), layout)
    local_scale = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.ub, dtype=te.f32, offset=2 * TILE * TILE * 4),
                                 layout)
    te.copy(te.CopyGM2UB(), value, gm_product)
    te.copy(te.CopyGM2UB(), local_bias, gm_bias)
    te.copy(te.CopyGM2UB(), local_scale, gm_scale)
    asc.experimental.te.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.experimental.te.wait_flag(asc.HardEvent.MTE2_V, 0)
    # Identical dense DN views provide a different logical mapping over the DMA storage.
    arithmetic = te.make_dn_ext_layout(TILE, TILE)
    value_dn = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.ub, dtype=te.f32, offset=0), arithmetic)
    bias_dn = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.ub, dtype=te.f32, offset=TILE * TILE * 4),
                             arithmetic)
    scale_dn = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.ub, dtype=te.f32, offset=2 * TILE * TILE * 4),
                              arithmetic)
    te.add(value_dn, value_dn, bias_dn)
    te.mul(value_dn, value_dn, scale_dn)
    asc.experimental.te.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.experimental.te.wait_flag(asc.HardEvent.V_MTE3, 0)
    te.copy(te.CopyUB2GM(), gm_output, value)


def make_inputs():
    """Deterministic inputs shared with comparative simulator experiments."""
    rng = np.random.default_rng(22)
    a = rng.integers(-2, 3, size=(TILE, TILE)).astype(np.float16)
    b = rng.integers(-2, 3, size=(TILE, TILE)).astype(np.float16)
    bias = (rng.integers(-4, 5, size=(TILE, TILE)) / 4).astype(np.float32)
    scale = (rng.integers(1, 4, size=(TILE, TILE)) / 2).astype(np.float32)
    return a, b, bias, scale


def run_model():
    config.set_platform(config.Backend.Model, config.Platform.Ascend950PR_9599)
    a, b, bias, scale = make_inputs()
    product = np.full((TILE, TILE), -91, dtype=np.float32)
    output = np.full_like(product, -93)
    stream = rt.current_stream()
    cube_product[1, stream](a, b, product)
    vector_epilogue[1, stream](product, bias, scale, output)
    expected_product = a.astype(np.float32) @ b.astype(np.float32)
    np.testing.assert_array_equal(product, expected_product)
    np.testing.assert_array_equal(output, (expected_product + bias) * scale)
    return output


if __name__ == "__main__":
    run_model()
    print("PASS Cube -> GM -> Vector: 32x32 f32 result with add and mul")
