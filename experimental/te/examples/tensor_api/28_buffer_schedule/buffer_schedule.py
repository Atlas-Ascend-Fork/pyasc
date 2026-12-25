# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Compile one row loop under different TE buffer schedules on an Ascend 950DT."""
import ctypes

import torch
import torch_npu  # noqa: F401

import asc
from asc.experimental import te
from asc.runtime import config


@asc.jit(npu_arch="dav-3510", kernel_type=config.KernelType.AIV_ONLY,
         auto_sync=False, te_schedule="auto", te_noalias=True)
def squared_difference(x: asc.GlobalAddress, y: asc.GlobalAddress, out: asc.GlobalAddress,
                       rows: te.Constexpr, width: te.Constexpr):
    full = te.make_nd_ext_layout(rows, width)
    a = te.make_tensor(te.make_mem_ptr(x), full)
    b = te.make_tensor(te.make_mem_ptr(y), full)
    dst = te.make_tensor(te.make_mem_ptr(out), full)
    local = te.make_nd_ext_layout(1, width)
    p, q, delta, result = [
        te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.ub, dtype=te.f32, offset=i * 4 * width), local)
        for i in range(4)
    ]
    core = te.get_block_idx()
    for j in range(rows // 64):
        row = j * 64 + core
        te.copy(te.CopyGM2UB(), p, a.slice((row, 0), (1, width)))
        te.copy(te.CopyGM2UB(), q, b.slice((row, 0), (1, width)))
        te.sub(delta, p, q)
        te.mul(result, delta, delta)
        te.copy(te.CopyUB2GM(), dst.slice((row, 0), (1, width)), result)


def main():
    torch.npu.set_device(0)
    config.set_platform(config.Backend.NPU, device_id=0)
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    shape = (512, 1024)
    x, y = [torch.rand(shape, device="npu", dtype=torch.float32) for _ in range(2)]
    expected = (x - y).square()
    for mode in ("events", "auto", "events+sink+prefetch+reuse+pair"):
        out = torch.full_like(x, float("nan"))
        # Launch 32 groups of two Vector cores. Arguments have disjoint storage.
        squared_difference[32, stream](x, y, out, *shape, te_schedule=mode)
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
        print("PASS", mode)


if __name__ == "__main__":
    main()
