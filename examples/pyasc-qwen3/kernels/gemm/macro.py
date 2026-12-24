# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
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
def macro_kernel(
    a: asc.GlobalAddress,
    weights: asc.GlobalAddress,
    y: asc.GlobalAddress,
    m: int,
    n: asc.ConstExpr[int],
    k: asc.ConstExpr[int],
    tile_m: asc.ConstExpr[int],
    width: asc.ConstExpr[int],
    step: asc.ConstExpr[int],
    panel: asc.ConstExpr[int],
    in_nz: asc.ConstExpr[bool],
    out_nz: asc.ConstExpr[bool],
    group: asc.ConstExpr[int],
    zz: asc.ConstExpr[bool],
):
    src, w, dst = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(a)
    w.set_global_buffer(weights)
    dst.set_global_buffer(y)
    # Each ping/pong region is used by exactly one MTE2 -> MTE1 -> Cube chain.
    # A1: [0, 4*tile_m*step) B (2*tile_m*step bf16); B1: [4*tile_m*step, 4*(tile_m+width)*step) B.
    # A2/B2: 32768 bf16 (64 KiB) each; CO1: [0, 4*tile_m*width) B fp32.
    a1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A1, 0, 2 * tile_m * step)
    b1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B1, 4 * tile_m * step, 2 * width * step)
    a2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A2, 0, 32768)
    b2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B2, 0, 32768)
    co = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 0, tile_m * width)
    row_tiles = (m + tile_m - 1) // tile_m
    # Persistent loop over the 20 AIC cores on Ascend 910B4.
    for job in asc.range(asc.get_block_idx(), row_tiles * (n // width), 20):
        active = job % (group * row_tiles)
        row = active // group * tile_m
        tile = job // (group * row_tiles) * group + active % group
        live = m - row
        if live > tile_m:
            live = tile_m + 0 * job
        cube_rows = (live + 15) // 16 * 16
        chunks = k // step
        asc.set_flag(asc.HardEvent.MTE1_MTE2, 0)
        asc.set_flag(asc.HardEvent.MTE1_MTE2, 1)
        for outer in asc.range(chunks // 4):
            for j in asc.static_range(4):
                i = outer * 4 + j
                slot = j % 2
                asc.wait_flag(asc.HardEvent.MTE1_MTE2, slot)
                ao, bo = slot * tile_m * step, slot * width * step
                if zz:
                    # ZZ [M/16, K/16, 16, 16]: live/16 row bands, 16*step bf16 (step 32-B blocks), gap k-step.
                    asc.data_copy(a1[ao:], src[row * k + i * step * 16:],
                                  asc.DataCopyParams(live // 16, step, k - step, 0))
                elif in_nz:
                    # Full-NZ [K/16, M, 16]: step/16 K16 stripes of live 32-B blocks, L1 stride tile_m.
                    asc.data_copy(
                        a1[ao:],
                        src[i * step * m + row * 16:],
                        asc.DataCopyParams(step // 16, live, m - live, tile_m - live),
                    )
                else:
                    # Nd2NzParams: nd_num=1, live x step, src_d_value=k, dst_nz_c0_stride=tile_m.
                    asc.data_copy(a1[ao:], src[row * k + i * step:], asc.Nd2NzParams(1, live, step, 0, k, tile_m, 1, 0))
                if panel == width:
                    asc.data_copy(b1[bo:], w[(tile * k + i * step) * width:], count=width * step)
                elif panel and width > panel:
                    # Multiple narrow panels: step/16 K16 stripes, panel 32-B blocks each, dst_stride=width-panel.
                    for g in asc.static_range(width // panel):
                        start = (tile * width + g * panel) * k + i * step * panel
                        asc.data_copy(
                            b1[bo + g * panel * 16:],
                            w[start:],
                            asc.DataCopyParams(step // 16, panel, 0, width - panel),
                        )
                elif panel:
                    # Sub-panel slice: step/16 K16 stripes, width 32-B blocks each, src_stride=panel-width.
                    col = tile * width
                    offset = col // panel * panel * k + i * step * panel + col % panel * 16
                    asc.data_copy(b1[bo:], w[offset:], asc.DataCopyParams(step // 16, width, panel - width, 0))
                else:
                    # Full-NZ [K/16, N, 16]: step/16 K16 stripes, width 32-B blocks each, src_stride=n-width.
                    asc.data_copy(
                        b1[bo:],
                        w[i * step * n + tile * width * 16:],
                        asc.DataCopyParams(step // 16, width, n - width, 0),
                    )
                asc.set_flag(asc.HardEvent.MTE2_MTE1, slot)
                asc.wait_flag(asc.HardEvent.MTE2_MTE1, slot)
                if zz:
                    # ZZ is already L0A-contiguous: tile_m*step / 256 fractals (16x16 bf16), src_stride=1.
                    asc.load_data(a2, a1[ao:], asc.LoadData2DParams(0, tile_m * step // 256, 1, 0, 0, False, 0))
                else:
                    # NZ L1 -> L0A: step/16 fractals per 16-row lane, src_stride=tile_m/16.
                    for lane in asc.static_range(tile_m // 16):
                        asc.load_data(
                            a2[lane * step * 16:],
                            a1[ao + lane * 256:],
                            asc.LoadData2DParams(0, step // 16, tile_m // 16, 0, 0, False, 0),
                        )
                # Load step*width / 256 contiguous 16x16 fractals into L0B.
                asc.load_data(b2, b1[bo:], asc.LoadData2DParams(0, step * width // 256, 1, 0, 0, False, 0))
                asc.set_flag(asc.HardEvent.MTE1_MTE2, slot)
                asc.set_flag(asc.HardEvent.MTE1_M, slot)
                asc.wait_flag(asc.HardEvent.MTE1_M, slot)
                asc.mmad(
                    co,
                    a2,
                    b2,
                    asc.MmadParams(m=cube_rows, n=width, k=step, unit_flag=0, cmatrix_source=False,
                                   cmatrix_init_val=(i == 0)),
                )
                # Use M_MTE1 ID 3 (IDs 0..2 reserved by TPipe) to fence single-buffered L0 reuse.
                asc.set_flag(asc.HardEvent.M_MTE1, 3)
                asc.wait_flag(asc.HardEvent.M_MTE1, 3)
        asc.wait_flag(asc.HardEvent.MTE1_MTE2, 0)
        asc.wait_flag(asc.HardEvent.MTE1_MTE2, 1)
        asc.set_flag(asc.HardEvent.M_FIX, 0)
        asc.wait_flag(asc.HardEvent.M_FIX, 0)
        if out_nz:
            asc.fixpipe(
                dst[tile * width * m + row * 16:],
                co,
                asc.FixpipeParamsV220(n_size=width, m_size=live, src_stride=cube_rows, dst_stride=m,
                                      quant_pre=asc.QuantModes.F322BF16),
                asc.FixpipeConfig.cfg_nz(),
            )
        else:
            asc.fixpipe(
                dst[row * n + tile * width:],
                co,
                asc.FixpipeParamsV220(n_size=width, m_size=live, src_stride=cube_rows, dst_stride=n,
                                      quant_pre=asc.QuantModes.F322BF16),
                asc.FixpipeConfig.cfg_row_major(),
            )
        asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def macro(x, w, panel, tm, width, step, in_nz=False, out_nz=False, group=4, zz=False):
    m, k = x.shape
    n = w.size(0)
    y = x.new_empty((m, n))
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    # Launch across the 20 AIC cores on Ascend 910B4.
    macro_kernel[20, stream](x, w, y, m, n, k, tm, width, step, panel, in_nz, out_nz, group, zz)
    return y
