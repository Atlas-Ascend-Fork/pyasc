#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""16x16 GEMM+ReLU operator sample for dav-3510 CPU simulation.

``y = relu(x @ w)`` is one Cube kernel: GM→L1→L0 mmad, then fixpipe with
``enable_relu=True``. Tile 16 stays inside the simulator budget while still
exercising a fused epilogue that the plain GEMM samples do not.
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
from asc.experimental import te

logging.basicConfig(level=logging.INFO)

TILE = 16


def _demo_host_roundtrip_layouts():
    gm_like = te.make_nd_ext_layout(TILE, TILE)
    assert te.size(gm_like) == TILE * TILE
    assert te.pretty_str(gm_like) == te.pretty_str(te.make_nd_ext_layout(TILE, TILE))


@asc.jit(always_compile=True, matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, auto_sync=False,
         npu_arch="dav-3510")
def gemm_relu(x: asc.GlobalAddress, w: asc.GlobalAddress, y: asc.GlobalAddress):
    """16x16 ``y = relu(x @ w)``."""
    gm_a = te.make_tensor(te.make_mem_ptr(x), te.make_nd_ext_layout(TILE, TILE))
    gm_b = te.make_tensor(te.make_mem_ptr(w), te.make_nd_ext_layout(TILE, TILE))
    gm_c = te.make_tensor(te.make_mem_ptr(y), te.make_nd_ext_layout(TILE, TILE))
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
    te.fixpipe(gm_c, l0_c, trait=te.FixpipeTrait(enable_relu=True))


def _golden(x, w):
    return np.maximum(np.matmul(x.astype(np.float32), w.astype(np.float32)), 0.0).astype(np.float16)


_JIT = dict(always_compile=True, matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, auto_sync=False,
            npu_arch="dav-3510")


def _run_model_backend():
    rng = np.random.default_rng(17)
    x = rng.integers(-8, 8, size=(TILE, TILE)).astype(np.float16)
    w = rng.integers(-8, 8, size=(TILE, TILE)).astype(np.float16)
    y = np.zeros((TILE, TILE), dtype=np.float16)
    kernel = asc.jit(**_JIT)(gemm_relu.fn)
    kernel[1, None](x, w, y)
    np.testing.assert_allclose(y, _golden(x, w), atol=1e-3, rtol=1e-3)


def vector_roundtrip_tensor_api_custom(backend: config.Backend, platform: Optional[config.Platform]):
    _demo_host_roundtrip_layouts()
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
    logging.info("[INFO] start process sample vector_roundtrip_tensor_api.")
    vector_roundtrip_tensor_api_custom(backend, platform)
    logging.info("[INFO] Sample vector_roundtrip_tensor_api run success.")
