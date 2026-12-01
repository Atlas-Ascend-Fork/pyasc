#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host destkit factories plus the CuTe-shaped ``make_ptr`` kernel entry.

ZZ / NN / Scale* layouts and named host pointers are supported by
asc-devkit but had no tutorial. ``make_single_batch_sub_tensor`` is JIT-only
and requires a depth-3/5 batched layout; the numeric kernel is a 16×16
AIV identity (GM → UB source → UB destination → GM) built with ``make_ptr``.
The destination starts with a sentinel, so a missing UB copy is observable.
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


def _demo_host_destkit_factories():
    zz = te.make_zz_layout(TILE, TILE, dtype="half")
    nn = te.make_nn_layout(TILE, TILE)
    adn = te.make_scale_adn_layout(TILE, TILE)
    and_ = te.make_scale_and_layout(TILE, TILE)
    bdn = te.make_scale_bdn_layout(TILE, TILE)
    bnd = te.make_scale_bnd_layout(TILE, TILE)
    nd = te.make_nd_layout(TILE, TILE, dtype="half")
    dn = te.make_dn_layout(TILE, TILE, dtype="half")
    assert all(te.is_layout(item) for item in (zz, nn, adn, and_, bdn, bnd, nd, dn))
    assert te.size(zz) == TILE * TILE
    gm_ptr = te.make_gm_mem_ptr("gm", dtype="half")
    l1_ptr = te.make_l1_mem_ptr("l1", dtype="half")
    ub_ptr = te.make_ub_mem_ptr("ub", dtype="half")
    bias_ptr = te.make_bias_mem_ptr("bias", dtype="float")
    fb_ptr = te.make_fixbuf_mem_ptr("fb", dtype="uint64")
    assert all(te.is_pointer(item) for item in (gm_ptr, l1_ptr, ub_ptr, bias_ptr, fb_ptr))
    host_t = te.make_tensor(gm_ptr, te.make_nd_ext_layout(TILE, TILE))
    assert te.is_tensor(host_t)
    coalesced = te.coalesce(te.make_layout((4, 1), stride=(1, 0)))
    assert te.size(coalesced) == 4
    try:
        te.make_single_batch_sub_tensor(host_t, 0)
        raise AssertionError("host make_single_batch_sub_tensor should be JIT-only")
    except te.UnsupportedFeatureError:
        pass


@asc.jit(always_compile=True, kernel_type=config.KernelType.AIV_ONLY, auto_sync=False, npu_arch="dav-3510")
def host_factory_identity(src: asc.GlobalAddress, dst: asc.GlobalAddress):
    """16×16 identity using ``make_ptr`` for GM and distinct UB buffers."""
    gm_src = te.make_tensor(te.make_ptr(te.f16, engine=te.AddressSpace.gm, addr=src), te.make_nd_ext_layout(TILE, TILE))
    gm_dst = te.make_tensor(te.make_ptr(te.f16, engine=te.AddressSpace.gm, addr=dst), te.make_nd_ext_layout(TILE, TILE))
    ub = te.make_tensor(te.make_ptr(te.f16, engine=te.AddressSpace.ub, offset=0), te.make_nd_ext_layout(TILE, TILE))
    ub_dst = te.make_tensor(te.make_ptr(te.f16, engine=te.AddressSpace.ub, offset=TILE * TILE * 2),
                            te.make_nd_ext_layout(TILE, TILE))
    te.copy(te.CopyGM2UB(), ub, gm_src)
    te.copy(te.CopyGM2UB(), ub_dst, gm_dst)
    asc.experimental.te.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.experimental.te.wait_flag(asc.HardEvent.MTE2_V, 0)
    te.copy(te.CopyUB2UB(), ub_dst, ub)
    asc.experimental.te.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.experimental.te.wait_flag(asc.HardEvent.V_MTE3, 0)
    te.copy(te.CopyUB2GM(), gm_dst, ub_dst)
    asc.experimental.te.set_flag(asc.HardEvent.MTE3_MTE2, 0)
    asc.experimental.te.wait_flag(asc.HardEvent.MTE3_MTE2, 0)


def _run_model_backend():
    rng = np.random.default_rng(24)
    src = rng.integers(-8, 8, size=(TILE, TILE)).astype(np.float16)
    dst = np.full((TILE, TILE), -91, dtype=np.float16)
    host_factory_identity[1, None](src, dst)
    np.testing.assert_array_equal(dst, src)


def host_factories_tensor_api_custom(backend: config.Backend, platform: Optional[config.Platform]):
    _demo_host_destkit_factories()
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
    logging.info("[INFO] start process sample host_factories_tensor_api.")
    host_factories_tensor_api_custom(backend, platform)
    logging.info("[INFO] Sample host_factories_tensor_api run success.")
