#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Observable GM -> AIC L1 -> paired AIV UB -> GM handoff on dav-3510.

The historical filename is retained. This is a supported MIX_AIC_1_2 transfer,
not an AIV-only UB/L1 round trip. A preliminary stage explicitly poisons both
receiving UB buffers; omitting the subsequent L1 transfer leaves that poison.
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

TILE = 32


def _demo_host_l1_ub_layouts():
    nd = te.make_nd_ext_layout(TILE, TILE)
    dn = te.make_dn_ext_layout(TILE, TILE)
    assert te.size(nd) == te.size(dn) == TILE * TILE
    assert te.cosize(nd) == te.capacity(nd)
    assert te.is_layout(nd) and te.is_layout(dn)


@asc.jit(always_compile=True, kernel_type=config.KernelType.MIX_AIC_1_2, auto_sync=False, npu_arch="dav-3510")
def l1_ub_roundtrip(src: asc.GlobalAddress, dst: asc.GlobalAddress):
    """Transfer a 32x32 f32 tile through L1 into two distinct AIV UB buffers."""
    gm_src = te.make_tensor(te.make_mem_ptr(src), te.make_nd_ext_layout(TILE, TILE))
    gm_dst = te.make_tensor(te.make_mem_ptr(dst), te.make_nd_ext_layout(TILE, TILE))
    l1 = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l1, dtype=te.f32, offset=0),
                        te.make_nd_ext_layout(TILE, TILE))
    ub = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.ub, dtype=te.f32, offset=0),
                        te.make_nd_ext_layout(TILE // 2, TILE))
    with te.advanced.cube_vector_tile() as initialize:
        with initialize.cube():
            te.copy(te.CopyGM2L1(), l1, gm_dst)
            initialize.publish(ub, l1)
        with initialize.vector():
            poison = te.slice_(gm_dst, te.make_coord(initialize.sub_block_id() * (TILE // 2), 0),
                               te.make_shape(TILE // 2, TILE))
            te.copy(te.CopyGM2UB(), ub, poison)
    with te.advanced.cube_vector_tile() as transfer:
        with transfer.cube():
            te.copy(te.CopyGM2L1(), l1, gm_src)
            transfer.publish(ub, l1)
        with transfer.vector():
            output = te.slice_(gm_dst, te.make_coord(transfer.sub_block_id() * (TILE // 2), 0),
                               te.make_shape(TILE // 2, TILE))
            te.copy(te.CopyUB2GM(), output, ub)


def _run_model_backend():
    rng = np.random.default_rng(19)
    src = rng.integers(-8, 8, size=(TILE, TILE)).astype(np.float32)
    dst = np.full((TILE, TILE), -91, dtype=np.float32)
    l1_ub_roundtrip[1, None](src, dst)
    np.testing.assert_array_equal(dst, src)


def l1_ub_roundtrip_tensor_api_custom(backend: config.Backend, platform: Optional[config.Platform]):
    _demo_host_l1_ub_layouts()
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
    logging.info("[INFO] start process sample l1_ub_roundtrip_tensor_api.")
    l1_ub_roundtrip_tensor_api_custom(backend, platform)
    logging.info("[INFO] Sample l1_ub_roundtrip_tensor_api run success.")
