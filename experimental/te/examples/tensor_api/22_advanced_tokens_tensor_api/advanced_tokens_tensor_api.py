#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""16×16 GEMM issued with ``te.advanced.copy`` / ``join`` / ``wait``.

Ordinary ``te.copy`` returns ``None``. The advanced wrappers return pipe-scoped
tokens that ``join`` (same resource) and ``wait`` (native ``asc::te::sync_pipe``).
This is the tutorial for the destkit-shaped async copy surface.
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
def advanced_token_gemm(a: asc.GlobalAddress, b: asc.GlobalAddress, c: asc.GlobalAddress):
    """16×16 GEMM whose GM→L1 copies complete through advanced tokens."""
    gm_a = te.make_tensor(te.make_mem_ptr(a), te.make_nd_ext_layout(TILE, TILE))
    gm_b = te.make_tensor(te.make_mem_ptr(b), te.make_nd_ext_layout(TILE, TILE))
    gm_c = te.make_tensor(te.make_mem_ptr(c), te.make_nd_ext_layout(TILE, TILE))
    tile_a = te.slice_(gm_a, te.make_coord(0, 0), te.make_shape(TILE, TILE))
    tile_b = te.slice_(gm_b, te.make_coord(0, 0), te.make_shape(TILE, TILE))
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
    t0 = te.advanced.copy(te.CopyGM2L1(), l1_a, tile_a)
    t1 = te.advanced.copy(te.CopyGM2L1(), l1_b, tile_b)
    te.advanced.wait(te.advanced.join(t0, t1))
    asc.experimental.te.set_flag(asc.HardEvent.MTE2_MTE1, 0)
    asc.experimental.te.wait_flag(asc.HardEvent.MTE2_MTE1, 0)
    te.load_data(l0_a, l1_a)
    te.copy(te.CopyL12L0B(), l0_b, l1_b)
    asc.experimental.te.set_flag(asc.HardEvent.MTE1_M, 0)
    asc.experimental.te.wait_flag(asc.HardEvent.MTE1_M, 0)
    t_mmad = te.advanced.mmad(te.MmadOperation(), l0_c, l0_a, l0_b, params=te.MmadParams(TILE, TILE, TILE, 0, True))
    te.advanced.wait(t_mmad)
    asc.experimental.te.set_flag(asc.HardEvent.M_FIX, 0)
    asc.experimental.te.wait_flag(asc.HardEvent.M_FIX, 0)
    te.fixpipe(gm_c, l0_c)


def _golden(a, b):
    return np.matmul(a.astype(np.float32), b.astype(np.float32)).astype(np.float16)


def _run_model_backend():
    rng = np.random.default_rng(22)
    a = rng.integers(-8, 8, size=(TILE, TILE)).astype(np.float16)
    b = rng.integers(-8, 8, size=(TILE, TILE)).astype(np.float16)
    c = np.zeros((TILE, TILE), dtype=np.float16)
    kernel = asc.jit(**_JIT)(advanced_token_gemm.fn)
    kernel[1, None](a, b, c)
    np.testing.assert_allclose(c, _golden(a, b), atol=1e-3, rtol=1e-3)


def advanced_tokens_tensor_api_custom(backend: config.Backend, platform: Optional[config.Platform]):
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
    logging.info("[INFO] start process sample advanced_tokens_tensor_api.")
    advanced_tokens_tensor_api_custom(backend, platform)
    logging.info("[INFO] Sample advanced_tokens_tensor_api run success.")
