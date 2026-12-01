#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""16×16 GEMM plus the remaining destkit L0C drain routes.

Numeric writeback is ``fixpipe`` L0C → GM. The historical sample name is
retained; this numerical result does not validate an L0C-to-UB handoff.
The bare ``CopyL0C2UB`` companion is a negative execution-domain example:
it lacks a paired-AIV protocol and is rejected. The L0C-to-L1 companion
provides compilation coverage only. See tutorial 27 for a numerical MIX
GEMM-to-Vector handoff, and do not drain one live accumulator twice.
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

_JIT = dict(always_compile=True, matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, auto_sync=False,
            npu_arch="dav-3510")


@asc.jit(**_JIT)
def gemm_l0c_to_ub(a: asc.GlobalAddress, b: asc.GlobalAddress, c: asc.GlobalAddress):
    """16×16 ``C = A @ B``; numeric drain is L0C → GM."""
    gm_a = te.make_tensor(te.make_mem_ptr(a), te.make_nd_ext_layout(TILE, TILE))
    gm_b = te.make_tensor(te.make_mem_ptr(b), te.make_nd_ext_layout(TILE, TILE))
    gm_c = te.make_tensor(te.make_mem_ptr(c), te.make_nd_ext_layout(TILE, TILE))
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


@asc.jit(**_JIT)
def l0c_to_ub_scratch(a: asc.GlobalAddress):
    """Negative example: bare L0C-to-UB has no paired-AIV handoff protocol."""
    te.make_tensor(te.make_mem_ptr(a), te.make_nd_ext_layout(TILE, TILE))
    ub_c = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.ub, dtype=te.f16, offset=0),
                          te.make_nd_ext_layout(TILE, TILE))
    l0_c = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l0c, dtype=te.f32, offset=0),
                          te.make_l0c_layout(TILE, TILE, dtype=te.f32))
    te.copy(te.CopyL0C2UB(), ub_c, l0_c, te.FixpipeParams(0, False))


@asc.jit(**_JIT)
def l0c_to_l1_scratch(a: asc.GlobalAddress):
    """Companion kernel: emit ``CopyL0C2L1``."""
    te.make_tensor(te.make_mem_ptr(a), te.make_nd_ext_layout(TILE, TILE))
    l1_nz = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l1, dtype=te.f16, offset=0),
                           te.make_nz_layout(TILE, TILE, dtype=te.f16))
    l0_c = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l0c, dtype=te.f32, offset=0),
                          te.make_l0c_layout(TILE, TILE, dtype=te.f32))
    te.copy(te.CopyL0C2L1(), l1_nz, l0_c, te.FixpipeParams(0, False))


def _golden(a, b):
    return np.matmul(a.astype(np.float32), b.astype(np.float32)).astype(np.float16)


def _run_model_backend():
    rng = np.random.default_rng(20)
    a = rng.integers(-8, 8, size=(TILE, TILE)).astype(np.float16)
    b = rng.integers(-8, 8, size=(TILE, TILE)).astype(np.float16)
    c = np.zeros((TILE, TILE), dtype=np.float16)
    kernel = asc.jit(**_JIT)(gemm_l0c_to_ub.fn)
    kernel[1, None](a, b, c)
    np.testing.assert_allclose(c, _golden(a, b), atol=1e-3, rtol=1e-3)


def l0c_to_ub_tensor_api_custom(backend: config.Backend, platform: Optional[config.Platform]):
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
    logging.info("[INFO] start process sample l0c_to_ub_tensor_api.")
    l0c_to_ub_tensor_api_custom(backend, platform)
    logging.info("[INFO] Sample l0c_to_ub_tensor_api run success.")
