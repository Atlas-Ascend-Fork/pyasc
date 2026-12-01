#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Two-layer MLP whole-network sample on 16x16 tiles.

``y = relu(x @ w1) @ w2`` is two sequential Cube kernels: a fused GEMM+ReLU
hidden layer written back to GM, then a second GEMM. 16x16x16 stays inside
dav-3510 CPU-simulation budget while still exercising a multi-kernel network
rather than a single operator.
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


@asc.jit(always_compile=True, matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, auto_sync=False,
         npu_arch="dav-3510")
def mlp_fc1_relu(x: asc.GlobalAddress, w1: asc.GlobalAddress, hidden: asc.GlobalAddress):
    """Hidden layer: ``hidden = relu(x @ w1)``. Body is inlined so ``@asc.jit`` sees te ops."""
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
    te.fixpipe(gm_c, l0_c, trait=te.FixpipeTrait(enable_relu=True))


@asc.jit(always_compile=True, matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, auto_sync=False,
         npu_arch="dav-3510")
def mlp_fc2(hidden: asc.GlobalAddress, w2: asc.GlobalAddress, y: asc.GlobalAddress):
    """Output layer: ``y = hidden @ w2``."""
    gm_a = te.make_tensor(te.make_mem_ptr(hidden), te.make_nd_ext_layout(TILE, TILE))
    gm_b = te.make_tensor(te.make_mem_ptr(w2), te.make_nd_ext_layout(TILE, TILE))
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
    te.fixpipe(gm_c, l0_c)


def _golden(x, w1, w2):
    hidden = np.maximum(np.matmul(x.astype(np.float32), w1.astype(np.float32)), 0.0)
    return np.matmul(hidden, w2.astype(np.float32)).astype(np.float16)


_JIT = dict(always_compile=True, matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, auto_sync=False,
            npu_arch="dav-3510")


def _run_model_backend():
    rng = np.random.default_rng(18)
    x = rng.integers(-8, 8, size=(TILE, TILE)).astype(np.float16)
    w1 = rng.integers(-8, 8, size=(TILE, TILE)).astype(np.float16)
    w2 = rng.integers(-8, 8, size=(TILE, TILE)).astype(np.float16)
    hidden = np.zeros((TILE, TILE), dtype=np.float16)
    y = np.zeros((TILE, TILE), dtype=np.float16)
    kernel1 = asc.jit(**_JIT)(mlp_fc1_relu.fn)
    kernel2 = asc.jit(**_JIT)(mlp_fc2.fn)
    kernel1[1, None](x, w1, hidden)
    kernel2[1, None](hidden, w2, y)
    np.testing.assert_allclose(y, _golden(x, w1, w2), atol=1e-3, rtol=1e-3)


def mlp_two_layer_tensor_api_custom(backend: config.Backend, platform: Optional[config.Platform]):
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
    logging.info("[INFO] start process sample mlp_two_layer_tensor_api.")
    mlp_two_layer_tensor_api_custom(backend, platform)
    logging.info("[INFO] Sample mlp_two_layer_tensor_api run success.")
