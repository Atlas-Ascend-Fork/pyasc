# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Small-M BF16 Cube projection with the activation stripe resident in L1."""

import ctypes
import asc
import asc.runtime.config as config
import torch
from kernels.gemm.decode_gemv import reduce_parts


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY)
def resident_kernel(
    a: asc.GlobalAddress,
    w: asc.GlobalAddress,
    y: asc.GlobalAddress,
    m: int,
    n: int,
    k: asc.ConstExpr[int],
    tm: asc.ConstExpr[int],
    width: asc.ConstExpr[int],
    step: asc.ConstExpr[int],
    panel: asc.ConstExpr[int],
    splits: asc.ConstExpr[int],
    cores: asc.ConstExpr[int],
):
    job = asc.get_block_idx()
    lane = job % cores
    part = job // cores
    depth = k // splits
    src, weight, dst = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(a + part * depth)
    weight.set_global_buffer(w)
    dst.set_global_buffer(y + part * m * n)
    a1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A1, 0, tm * depth)
    b1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B1, 2 * tm * depth, 2 * width * step)
    a2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A2, 0, 2 * tm * step)
    b2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B2, 0, 2 * width * step)
    acc = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 0, tm * width)
    asc.data_copy(a1, src, asc.Nd2NzParams(1, m, depth, 0, k, tm, 1, 0))
    asc.set_flag(asc.HardEvent.MTE2_MTE1, 2)
    asc.wait_flag(asc.HardEvent.MTE2_MTE1, 2)
    for tile in asc.range(lane, n // width, cores):
        col = tile * width
        for i in asc.range(depth // step):
            slot = i % 2
            if i >= 2:
                asc.wait_flag(asc.HardEvent.MTE1_MTE2, slot)
            ao = slot * tm * step
            bo = slot * width * step
            ki = part * depth + i * step
            if panel == width:
                asc.data_copy(b1[bo:], weight[(tile * k + ki) * width:], count=width * step)
            elif panel:
                off = col // panel * panel * k + ki * panel + col % panel * 16
                asc.data_copy(b1[bo:], weight[off:], asc.DataCopyParams(step // 16, width, panel - width, 0))
            else:
                asc.data_copy(b1[bo:], weight[ki * n + col * 16:], asc.DataCopyParams(step // 16, width, n - width, 0))
            asc.set_flag(asc.HardEvent.MTE2_MTE1, slot)
            asc.wait_flag(asc.HardEvent.MTE2_MTE1, slot)
            if i >= 2:
                asc.wait_flag(asc.HardEvent.M_MTE1, 3 + slot)
            for group in asc.static_range(tm // 16):
                asc.load_data(
                    a2[ao + group * step * 16:],
                    a1[i * step * tm + group * 256:],
                    asc.LoadData2DParams(0, step // 16, tm // 16, 0, 0, False, 0),
                )
            asc.load_data(b2[bo:], b1[bo:], asc.LoadData2DParams(0, step * width // 256, 1, 0, 0, False, 0))
            if i + 2 < depth // step:
                asc.set_flag(asc.HardEvent.MTE1_MTE2, slot)
            asc.set_flag(asc.HardEvent.MTE1_M, slot)
            asc.wait_flag(asc.HardEvent.MTE1_M, slot)
            asc.mmad(
                acc,
                a2[ao:],
                b2[bo:],
                asc.MmadParams(m=tm, n=width, k=step, unit_flag=0, cmatrix_source=False, cmatrix_init_val=(i == 0)),
            )
            if i + 2 < depth // step:
                asc.set_flag(asc.HardEvent.M_MTE1, 3 + slot)
        asc.set_flag(asc.HardEvent.M_FIX, 0)
        asc.wait_flag(asc.HardEvent.M_FIX, 0)
        conversion = asc.QuantModes.NoQuant if splits > 1 else asc.QuantModes.F322BF16
        asc.fixpipe(
            dst[col:],
            acc,
            asc.FixpipeParamsV220(n_size=width, m_size=m, src_stride=tm, dst_stride=n, quant_pre=conversion),
            asc.FixpipeConfig.cfg_row_major(),
        )
        asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def resident(x, weight, width, step, panel, splits, cores):
    m, k = x.shape
    n = weight.size(0)
    tm = (m + 15) // 16 * 16
    cores = min(n // width, cores or n // width)
    if tm * k // splits * 2 + 4 * width * step > 512 * 1024:
        raise ValueError("insufficient L1 capacity")
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    out = x.new_empty((m, n))
    tmp = x.new_empty((splits, m, n), dtype=torch.float32) if splits > 1 else out
    resident_kernel[cores * splits, stream](x, weight, tmp, m, n, k, tm, width, step, panel, splits, cores)
    if splits > 1:
        reduce_parts[m * n // 128, stream](tmp, out, m * n, splits, 128)
    return out
