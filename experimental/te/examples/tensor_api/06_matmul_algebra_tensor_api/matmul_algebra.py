#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
#
# Phase F "matmul algebra variant": identical to examples/tensor_api/06_matmul_tensor_api but the five
# NZ/ZN/L0C fractal layouts are expressed with the *core layout algebra*
# (asc.experimental.te.blocked_product over a block/grid base layout, the oracle recipe in
# python/test/unit/te_mlir/_algebra_oracle.py) instead of the make_nz/zn/l0c builders. The
# trait (dtype / c0) is inherited through the algebra; everything else (make_tensor / slice /
# copy / mmad / K loop / flags) is unchanged. te-materialize-layout folds the algebra ops to
# materialized, re-tagged NZ/ZN/L0C layouts before te-to-emitasc, so the emitted AscendC is the
# same make_frame_layout<...> as the builder kernel.

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "python"))

import asc
import asc.experimental.te
import asc.runtime.config as config
import asc.lib.runtime as rt

logging.basicConfig(level=logging.INFO)

# 16x16x16 stays inside dav-3510 CPU-simulation budget (large tiles time out).
M = 16
K = 16
N = 16
SINGLE_CORE_M = 16
BASE_M = 16
BASE_K = 16
BASE_N = 16
NUM_BLOCKS = (M // SINGLE_CORE_M) * (N // BASE_N)
K_LOOP = K // BASE_K

# Fractal block dim (Int<16>) and per-dtype c0 (half's canonical c0 is 16; the L0C accumulator
# pins c0 to 16). All matmul dims are multiples of 16, so // is exact ceil_div below.
FRACTAL = 16
C0 = 16

# --- oracle recipe inputs as pure-Python Layout descriptors (built once at import) ----------
# NZ == blocked_product((16,c0):(c0,1) row-major block carrying the trait,
#                       (m1,n1):(1,m1) column-major grid), m1=ceil_div(m,16), n1=ceil_div(n,c0).
# ZN == blocked_product((c0,16):(1,c0) column-major block,
#                       (mc0,n1):(n1,1) row-major grid), mc0=ceil_div(m,c0), n1=ceil_div(n,16).
# The block carries the dtype/c0 trait; blocked_product inherits it, te-materialize-layout
# re-tags the fractal pattern (NZ/ZN/L0C), and te-to-emitasc emits make_frame_layout<...>.
_BLOCK_NZ_HALF = asc.experimental.te.make_pattern_layout("ND", asc.experimental.te.LayoutTrait("half", c0=C0),
                                                         (FRACTAL, C0), (C0, 1))
_BLOCK_NZ_F32 = asc.experimental.te.make_pattern_layout("ND", asc.experimental.te.LayoutTrait("f32", c0=C0),
                                                        (FRACTAL, C0), (C0, 1))
_BLOCK_ZN_HALF = asc.experimental.te.make_pattern_layout("ND", asc.experimental.te.LayoutTrait("half", c0=C0),
                                                         (C0, FRACTAL), (1, C0))
_GRID_NZ_BM_K = asc.experimental.te.make_layout((BASE_M // FRACTAL, K // C0),
                                                stride=(1, BASE_M // FRACTAL))  # l1_a/l0_a
_GRID_NZ_K_BN = asc.experimental.te.make_layout((K // FRACTAL, BASE_N // C0), stride=(1, K // FRACTAL))  # l1_b
_GRID_NZ_BM_BN = asc.experimental.te.make_layout((BASE_M // FRACTAL, BASE_N // C0),
                                                 stride=(1, BASE_M // FRACTAL))  # l0_c
_GRID_ZN_BK_BN = asc.experimental.te.make_layout((BASE_K // C0, BASE_N // FRACTAL),
                                                 stride=(BASE_N // FRACTAL, 1))  # l0_b


@asc.jit(always_compile=True, matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, auto_sync=False,
         npu_arch="dav-3510")
def matmul_algebra_kernel(a: asc.GlobalAddress, b: asc.GlobalAddress, c: asc.GlobalAddress):
    block_idx = asc.experimental.te.get_block_idx()
    m_iter_idx = block_idx % (M // SINGLE_CORE_M)
    n_iter_idx = block_idx // (M // SINGLE_CORE_M)

    gm_a = asc.experimental.te.make_tensor(asc.experimental.te.make_mem_ptr(a),
                                           asc.experimental.te.make_nd_ext_layout(M, K))
    gm_b = asc.experimental.te.make_tensor(asc.experimental.te.make_mem_ptr(b),
                                           asc.experimental.te.make_nd_ext_layout(K, N))
    gm_c = asc.experimental.te.make_tensor(asc.experimental.te.make_mem_ptr(c),
                                           asc.experimental.te.make_nd_ext_layout(M, N))

    global_a = asc.experimental.te.slice_(gm_a, asc.experimental.te.make_coord(m_iter_idx * SINGLE_CORE_M, 0),
                                          asc.experimental.te.make_shape(BASE_M, K))
    global_b = asc.experimental.te.slice_(gm_b, asc.experimental.te.make_coord(0, n_iter_idx * BASE_N),
                                          asc.experimental.te.make_shape(K, BASE_N))
    global_c = asc.experimental.te.slice_(
        gm_c, asc.experimental.te.make_coord(m_iter_idx * SINGLE_CORE_M, n_iter_idx * BASE_N),
        asc.experimental.te.make_shape(BASE_M, BASE_N))

    # NZ/ZN/L0C fractal layouts built with the core layout algebra (oracle recipe) instead of
    # make_nz/zn/l0c. L0C == NZ recipe with a float trait (c0=16); classifyFractalPattern
    # re-tags the materialized fractal so it emits make_frame_layout<nz_layout_ptn, layout_trait<float,...>>.
    l1_a = asc.experimental.te.make_tensor(
        asc.experimental.te.make_local_mem_ptr(asc.experimental.te.AddressSpace.l1, dtype="half", offset=0),
        asc.experimental.te.blocked_product(_BLOCK_NZ_HALF, _GRID_NZ_BM_K),
    )
    l1_b = asc.experimental.te.make_tensor(
        asc.experimental.te.make_local_mem_ptr(asc.experimental.te.AddressSpace.l1, dtype="half",
                                               offset=BASE_M * K * 2),
        asc.experimental.te.blocked_product(_BLOCK_NZ_HALF, _GRID_NZ_K_BN),
    )
    l0_a = asc.experimental.te.make_tensor(
        asc.experimental.te.make_local_mem_ptr(asc.experimental.te.AddressSpace.l0a, dtype="half", offset=0),
        asc.experimental.te.blocked_product(_BLOCK_NZ_HALF, _GRID_NZ_BM_K),
    )
    l0_b = asc.experimental.te.make_tensor(
        asc.experimental.te.make_local_mem_ptr(asc.experimental.te.AddressSpace.l0b, dtype="half", offset=0),
        asc.experimental.te.blocked_product(_BLOCK_ZN_HALF, _GRID_ZN_BK_BN),
    )
    l0_c = asc.experimental.te.make_tensor(
        asc.experimental.te.make_local_mem_ptr(asc.experimental.te.AddressSpace.l0c, dtype="float", offset=0),
        asc.experimental.te.blocked_product(_BLOCK_NZ_F32, _GRID_NZ_BM_BN),
    )

    copy_gm2l1 = asc.experimental.te.make_copy(asc.experimental.te.CopyGM2L1())
    copy_l12l0a = asc.experimental.te.make_copy(asc.experimental.te.CopyL12L0A())
    copy_l12l0b = asc.experimental.te.make_copy(asc.experimental.te.CopyL12L0B())
    copy_l0c2gm = asc.experimental.te.make_copy(asc.experimental.te.CopyL0C2GM())
    mma = asc.experimental.te.make_mmad(asc.experimental.te.MmadOperation())

    asc.experimental.te.copy(copy_gm2l1, l1_a, global_a)
    asc.experimental.te.copy(copy_gm2l1, l1_b, global_b)
    asc.experimental.te.set_flag(asc.HardEvent.MTE2_MTE1, 0)
    asc.experimental.te.wait_flag(asc.HardEvent.MTE2_MTE1, 0)
    asc.experimental.te.set_flag(asc.HardEvent.M_MTE1, 0)

    for k_iter in range(K_LOOP):
        asc.experimental.te.wait_flag(asc.HardEvent.M_MTE1, 0)
        l1_a_tile = asc.experimental.te.slice_(l1_a, asc.experimental.te.make_coord(0, k_iter * BASE_K),
                                               asc.experimental.te.make_shape(BASE_M, BASE_K))
        l1_b_tile = asc.experimental.te.slice_(l1_b, asc.experimental.te.make_coord(k_iter * BASE_K, 0),
                                               asc.experimental.te.make_shape(BASE_K, BASE_N))
        asc.experimental.te.copy(copy_l12l0a, l0_a, l1_a_tile)
        asc.experimental.te.copy(copy_l12l0b, l0_b, l1_b_tile)

        asc.experimental.te.set_flag(asc.HardEvent.MTE1_M, 0)
        asc.experimental.te.wait_flag(asc.HardEvent.MTE1_M, 0)
        asc.experimental.te.mmad(mma, l0_c, l0_a, l0_b,
                                 params=asc.experimental.te.MmadParams(BASE_M, BASE_N, BASE_K, 0, k_iter == 0))
        asc.experimental.te.set_flag(asc.HardEvent.M_MTE1, 0)

    asc.experimental.te.set_flag(asc.HardEvent.M_FIX, 0)
    asc.experimental.te.wait_flag(asc.HardEvent.M_FIX, 0)
    asc.experimental.te.copy(copy_l0c2gm, global_c, l0_c)
    asc.experimental.te.wait_flag(asc.HardEvent.M_MTE1, 0)


def matmul_algebra_launch(a, b, c):
    matmul_algebra_kernel[NUM_BLOCKS, rt.current_stream()](a, b, c)
    return c


def _run_model_backend():
    rng = np.random.default_rng(0)
    a = rng.integers(-10, 10, size=(M, K)).astype(np.float16)
    b = rng.integers(-10, 10, size=(K, N)).astype(np.float16)
    c = np.zeros((M, N), dtype=np.float16)
    golden = np.matmul(a.astype(np.float32), b.astype(np.float32)).astype(np.float16)
    matmul_algebra_launch(a, b, c)
    np.testing.assert_allclose(c, golden, rtol=1e-3, atol=1e-3)


def matmul_algebra_custom(backend: config.Backend, platform: Optional[config.Platform]):
    config.set_platform(backend, platform)
    if backend == config.Backend.Model:
        _run_model_backend()
    else:
        raise ValueError("matmul_algebra sample only wires the Model (dav-3510 sim) backend")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-r", type=str, default="Model", help="backend to run")
    parser.add_argument("-v", type=str, default=None, help="platform to run")
    args = parser.parse_args()
    backend = args.r
    platform = args.v
    if backend not in config.Backend.__members__:
        raise ValueError("Unsupported Backend! Supported: ['Model']")
    backend = config.Backend(backend)
    if platform is not None:
        platform_values = [platform.value for platform in config.Platform]
        if platform not in platform_values:
            raise ValueError(f"Unsupported Platform! Supported: {platform_values}")
        platform = config.Platform(platform)
    logging.info("[INFO] start process sample matmul_algebra.")
    matmul_algebra_custom(backend, platform)
    logging.info("[INFO] Sample matmul_algebra run success.")
