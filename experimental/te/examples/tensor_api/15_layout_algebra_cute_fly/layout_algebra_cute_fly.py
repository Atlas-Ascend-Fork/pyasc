#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Small-data migration of FlyDSL notebook 04 + CuTe layout algebra.

Host-only checks mirror ``fx.make_layout`` / ``fx.crd2idx`` / ``fx.idx2crd`` /
``fx.make_identity_layout`` / ``fx.make_ordered_layout`` / ``fx.logical_product``.
The numeric kernel is a 16x16x16 GEMM (small enough for dav-3510 simulation)
whose NZ tile is built with ``blocked_product`` from the unzipped
``logical_product``.
"""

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
from asc.experimental import te

logging.basicConfig(level=logging.INFO)

TILE = 16


def _demo_host_cute_fly_layout_algebra():
    """FlyDSL ``04_layout`` + vectorAdd layout construction, host-only."""
    row = te.make_layout((8, 8), stride=(8, 1))
    identity = te.make_identity_layout(4, 8)
    assert te.size(row) == 64
    assert te.crd2idx((2, 3), row) == 19
    assert te.crd2idx((2, 3), identity) == 14
    assert te.idx2crd(14, identity) == (2, 3)
    assert te.flatten(((4, 2), 16)) == (4, 2, 16)

    thr = te.make_ordered_layout((8, 16), (1, 0))
    val = te.make_ordered_layout((1, 4), (0, 1))
    assert thr.stride == (1, 8)
    assert val.stride == (0, 1)

    recast = te.recast_layout(te.make_layout((8, 16), stride=(16, 1)), te.f16, te.f32)
    assert recast.shape == (8, 8)

    filtered = te.filter(te.make_layout((8, 1, 4), stride=(1, 0, 8)))
    inverse = te.right_inverse(te.make_layout((8, 16, 4), stride=(64, 1, 16)))
    assert filtered.shape == (32, )
    assert inverse.shape == (64, 8) and inverse.stride == (8, 1)

    block = te.make_pattern_layout("ND", te.LayoutTrait("half", c0=16), (16, 16), (16, 1))
    grid = te.make_layout((1, 1), stride=(1, 1))
    product = te.logical_product(block, grid)
    nz = te.blocked_product(block, grid)
    assert te.size(product) == te.size(nz) == TILE * TILE
    return nz


@asc.jit(always_compile=True, matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, auto_sync=False,
         npu_arch="dav-3510")
def layout_algebra_gemm(a: asc.GlobalAddress, b: asc.GlobalAddress, c: asc.GlobalAddress):
    """16x16x16 GEMM whose L1/L0A NZ tile comes from host ``blocked_product``."""
    nz = te.blocked_product(
        te.make_pattern_layout("ND", te.LayoutTrait("half", c0=16), (16, 16), (16, 1)),
        te.make_layout((1, 1), stride=(1, 1)),
    )
    zn = te.make_zn_layout(TILE, TILE, dtype="half")
    gm_a = te.make_tensor(te.make_mem_ptr(a), te.make_nd_ext_layout(TILE, TILE))
    gm_b = te.make_tensor(te.make_mem_ptr(b), te.make_nd_ext_layout(TILE, TILE))
    gm_c = te.make_tensor(te.make_mem_ptr(c), te.make_nd_ext_layout(TILE, TILE))
    l1_a = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l1, dtype="half", offset=0), nz)
    l1_b = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l1, dtype="half", offset=TILE * TILE * 2),
                          te.make_nz_layout(TILE, TILE, dtype="half"))
    l0_a = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l0a, dtype="half", offset=0), nz)
    l0_b = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l0b, dtype="half", offset=0), zn)
    l0_c = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l0c, dtype="float", offset=0),
                          te.make_l0c_layout(TILE, TILE, dtype="f32"))
    te.copy(te.CopyGM2L1(), l1_a, gm_a)
    te.copy(te.CopyGM2L1(), l1_b, gm_b)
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


def _run_model_backend():
    rng = np.random.default_rng(3)
    a = rng.integers(-8, 8, size=(TILE, TILE)).astype(np.float16)
    b = rng.integers(-8, 8, size=(TILE, TILE)).astype(np.float16)
    c = np.zeros((TILE, TILE), dtype=np.float16)
    golden = np.matmul(a.astype(np.float32), b.astype(np.float32)).astype(np.float16)
    layout_algebra_gemm[1, rt.current_stream()](a, b, c)
    np.testing.assert_allclose(c, golden, atol=0, rtol=0)


def layout_algebra_cute_fly_custom(backend: config.Backend, platform: Optional[config.Platform]):
    _demo_host_cute_fly_layout_algebra()
    config.set_platform(backend, platform)
    if backend == config.Backend.Model:
        _run_model_backend()
    else:
        raise ValueError("this sample is the small dav-3510 / Model path only")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-r", type=str, default="Model", help="backend to run")
    parser.add_argument("-v", type=str, default=None, help="platform to run")
    args = parser.parse_args()
    if args.r not in config.Backend.__members__:
        raise ValueError("Unsupported Backend! Supported: ['Model', 'NPU']")
    backend = config.Backend(args.r)
    platform = None if args.v is None else config.Platform(args.v)
    logging.info("[INFO] start process sample layout_algebra_cute_fly.")
    layout_algebra_cute_fly_custom(backend, platform)
    logging.info("[INFO] Sample layout_algebra_cute_fly run success.")
