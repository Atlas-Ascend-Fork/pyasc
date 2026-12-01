#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Whole-tile identity copy: FlyDSL ``02-tiledCopy`` / CuTe ``cute.copy`` without TV.

Copies a 16x16 f16 tile GM → UB → UB → GM. This is the Ascend equivalent of a
single tiled copy of a small block, not a thread-partitioned ``TiledCopy``.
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


def _demo_host_copy_layouts():
    gm_like = te.make_ordered_layout((TILE, TILE), (0, 1))
    identity = te.make_identity_layout(TILE, TILE)
    assert te.size(gm_like) == TILE * TILE
    assert te.idx2crd(te.crd2idx((2, 3), gm_like), gm_like) == (2, 3)
    assert identity.stride == (1, TILE)


@asc.jit(always_compile=True, kernel_type=config.KernelType.AIV_ONLY, auto_sync=False, npu_arch="dav-3510")
def identity_copy(src: asc.GlobalAddress, dst: asc.GlobalAddress):
    """16x16 GM→UB→UB→GM identity copy (vector routes only)."""
    gm_src = te.make_tensor(te.make_mem_ptr(src), te.make_nd_ext_layout(TILE, TILE))
    gm_dst = te.make_tensor(te.make_mem_ptr(dst), te.make_nd_ext_layout(TILE, TILE))
    ub_a = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.ub, dtype=te.f16, offset=0),
                          te.make_nd_ext_layout(TILE, TILE))
    ub_b = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.ub, dtype=te.f16, offset=TILE * TILE * 2),
                          te.make_nd_ext_layout(TILE, TILE))
    te.copy(te.CopyGM2UB(), ub_a, gm_src)
    # Same pipe handshakes as examples/01_add: MTE2 (GM→UB) then V (UB→UB) then MTE3 (UB→GM).
    asc.experimental.te.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.experimental.te.wait_flag(asc.HardEvent.MTE2_V, 0)
    te.copy(te.CopyUB2UB(), ub_b, ub_a)
    asc.experimental.te.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.experimental.te.wait_flag(asc.HardEvent.V_MTE3, 0)
    te.copy(te.CopyUB2GM(), gm_dst, ub_b)
    asc.experimental.te.set_flag(asc.HardEvent.MTE3_MTE2, 0)
    asc.experimental.te.wait_flag(asc.HardEvent.MTE3_MTE2, 0)


def _run_model_backend():
    rng = np.random.default_rng(4)
    src = rng.integers(-8, 8, size=(TILE, TILE)).astype(np.float16)
    dst = np.zeros((TILE, TILE), dtype=np.float16)
    identity_copy[1, rt.current_stream()](src, dst)
    np.testing.assert_array_equal(dst, src)


def copy_identity_tensor_api_custom(backend: config.Backend, platform: Optional[config.Platform]):
    _demo_host_copy_layouts()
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
    logging.info("[INFO] start process sample copy_identity_tensor_api.")
    copy_identity_tensor_api_custom(backend, platform)
    logging.info("[INFO] Sample copy_identity_tensor_api run success.")
