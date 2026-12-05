# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""BF16 small-M projection with double-buffered L1/L0 slots and FP32 accumulation."""
import ctypes

import asc
import asc.runtime.config as config
import torch


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY)
def direct_kernel(a: asc.GlobalAddress, weights: asc.GlobalAddress, y: asc.GlobalAddress, m: int, n: int, k: int,
                  tile_m: asc.ConstExpr[int], width: asc.ConstExpr[int], step: asc.ConstExpr[int],
                  panel: asc.ConstExpr[int]):
    tile = asc.get_block_idx()
    src, w, dst = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(a)
    w.set_global_buffer(weights)
    dst.set_global_buffer(y + tile * width)
    # Each ping/pong region is used by exactly one MTE2 -> MTE1 -> Cube chain.
    a1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A1, 0, 2 * tile_m * step)
    b1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B1, 4 * tile_m * step, 2 * width * step)
    a2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A2, 0, 2 * tile_m * step)
    b2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B2, 0, 2 * width * step)
    co = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 0, tile_m * width)
    chunks = k // step
    for i in asc.range(chunks):
        slot = i % 2
        if i >= 2:
            asc.wait_flag(asc.HardEvent.MTE1_MTE2, slot)
        ao, bo = slot * tile_m * step, slot * width * step
        asc.data_copy(a1[ao:], src[i * step:], asc.Nd2NzParams(1, m, step, 0, k, tile_m, 1, 0))
        if panel == width:
            asc.data_copy(b1[bo:], w[(tile * k + i * step) * width:], count=width * step)
        elif panel:
            col = tile * width
            offset = col // panel * panel * k + i * step * panel + col % panel * 16
            asc.data_copy(b1[bo:], w[offset:], asc.DataCopyParams(step // 16, width, panel - width, 0))
        else:
            asc.data_copy(b1[bo:], w[i * step * n + tile * width * 16:],
                          asc.DataCopyParams(step // 16, width, n - width, 0))
        asc.set_flag(asc.HardEvent.MTE2_MTE1, slot)
        asc.wait_flag(asc.HardEvent.MTE2_MTE1, slot)
        if i >= 2:
            asc.wait_flag(asc.HardEvent.M_MTE1, slot)
        for group in asc.static_range(tile_m // 16):
            asc.load_data(a2[ao + group * step * 16:], a1[ao + group * 256:],
                          asc.LoadData2DParams(0, step // 16, tile_m // 16, 0, 0, False, 0))
        asc.load_data(b2[bo:], b1[bo:], asc.LoadData2DParams(0, step * width // 256, 1, 0, 0, False, 0))
        if i + 2 < chunks:
            asc.set_flag(asc.HardEvent.MTE1_MTE2, slot)
        asc.set_flag(asc.HardEvent.MTE1_M, slot)
        asc.wait_flag(asc.HardEvent.MTE1_M, slot)
        asc.mmad(
            co, a2[ao:], b2[bo:],
            asc.MmadParams(m=tile_m, n=width, k=step, unit_flag=0, cmatrix_source=False, cmatrix_init_val=(i == 0)))
        if i + 2 < chunks:
            asc.set_flag(asc.HardEvent.M_MTE1, slot)
    asc.set_flag(asc.HardEvent.M_FIX, 0)
    asc.wait_flag(asc.HardEvent.M_FIX, 0)
    asc.fixpipe(
        dst, co,
        asc.FixpipeParamsV220(n_size=width, m_size=m, src_stride=tile_m, dst_stride=n,
                              quant_pre=asc.QuantModes.F322BF16), asc.FixpipeConfig.cfg_row_major())
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def direct(x, weights, n, width, step, grouped, group_span=None):
    m, k = x.shape
    if not (0 < m <= 32 and n % width == 0 and k % step == 0 and width * step <= 16384):
        raise ValueError("Unsupported tile geometry")
    if not grouped and n - width > 65535:
        raise ValueError("NZ GM source stride exceeds instruction range")
    panel = (group_span or width) if grouped else 0
    if panel and (n % panel or panel % width):
        raise ValueError("weight group must contain whole output tiles")
    y = x.new_empty((m, n))
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    tile_m = 16 if m <= 16 else 32
    direct_kernel[n // width, stream](x, weights, y, m, n, k, tile_m, width, step, panel)
    return y
