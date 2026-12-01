#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""``te.print_tensor`` / ``te.print_layout`` / ``te.printf`` on a 16×16 tile.

Host ``print_tensor`` renders metadata plus a small ``from_dlpack`` contents
view, and ``print_layout`` writes the coordinate table. Inside ``@asc.jit``
both names emit their native Tensor API counterparts from
``tensor_api/utils/print.h`` (``asc::te::print_tensor`` /
``asc::te::print_layout``), and ``te.printf`` emits ``asc::te::print``.
``layout(i, j)`` is ``crd2idx``.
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


def _demo_host_print_and_layout_call():
    layout = te.make_layout((5, 4), stride=(4, 1))
    assert layout(2, 3) == te.crd2idx((2, 3), layout) == 11
    print("[host] print_layout:")
    te.print_layout(layout)
    wrapped = te.from_dlpack(np.arange(16, dtype=np.float16).reshape(4, 4))
    assert isinstance(wrapped, te.GlobalTensor)
    print("[host] print_tensor:")
    te.print_tensor(wrapped, dump_size=8)
    assert "4" in te.pretty_str(wrapped.layout)


@asc.jit(always_compile=True, kernel_type=config.KernelType.AIV_ONLY, auto_sync=False, npu_arch="dav-3510")
def print_and_copy(src: asc.GlobalAddress, dst: asc.GlobalAddress):
    """Identity GM → UB → GM plus device ``print_tensor`` / ``print_layout`` / ``printf``.

    ``print_type`` selects the metadata line on both host and device. The
    ``dump_size`` / ``verbose`` options only shape the host demo's rendering;
    the native device calls print the full tensor view and the layout table,
    and ``desc`` has no effect on either path.

    The four device print calls run on AIV0 only: the debug FIFO is shared by
    AIC and both AIVs, so letting every participant print the same 16×16 tile
    interleaves three identical streams. ``te.if_`` keeps the payload and both
    full-tile ``print_tensor`` calls; only the printing participant narrows.
    """
    layout = te.make_layout((5, 4), stride=(4, 1))
    gm_src = te.make_tensor(te.make_mem_ptr(src), te.make_nd_ext_layout(TILE, TILE))
    gm_dst = te.make_tensor(te.make_mem_ptr(dst), te.make_nd_ext_layout(TILE, TILE))
    ub = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.ub, dtype=te.f16, offset=0),
                        te.make_nd_ext_layout(TILE, TILE))
    te.copy(te.CopyGM2UB(), ub, gm_src)
    asc.experimental.te.set_flag(asc.HardEvent.MTE2_MTE3, 0)
    asc.experimental.te.wait_flag(asc.HardEvent.MTE2_MTE3, 0)
    with te.if_((te.get_sub_block_num() > 1) & (te.get_sub_block_id() == 0)):
        te.printf("layout_call static {}", layout(2, 3))
        te.print_layout(te.make_nd_ext_layout(2, 3))
        te.print_tensor(gm_src)
        te.print_tensor(ub)
    te.copy(te.CopyUB2GM(), gm_dst, ub)
    asc.experimental.te.set_flag(asc.HardEvent.MTE3_MTE2, 0)
    asc.experimental.te.wait_flag(asc.HardEvent.MTE3_MTE2, 0)


def _run_model_backend():
    rng = np.random.default_rng(21)
    src = rng.integers(-8, 8, size=(TILE, TILE)).astype(np.float16)
    dst = np.zeros((TILE, TILE), dtype=np.float16)
    print_and_copy[1, None](src, dst)
    np.testing.assert_array_equal(dst, src)


def print_tensor_api_custom(backend: config.Backend, platform: Optional[config.Platform]):
    _demo_host_print_and_layout_call()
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
    logging.info("[INFO] start process sample print_tensor_api.")
    print_tensor_api_custom(backend, platform)
    logging.info("[INFO] Sample print_tensor_api run success.")
