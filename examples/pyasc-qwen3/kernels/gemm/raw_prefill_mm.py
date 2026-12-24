# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Raw BF16 prefill projection with two L1 transfer slots and one L0 operand pair."""

import ctypes

import asc
import asc.runtime.config as config
import torch

from kernels import p6


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY)
def cube_wide_kernel(
    a: asc.GlobalAddress,
    weights: asc.GlobalAddress,
    y: asc.GlobalAddress,
    m: int,
    n: int,
    k: int,
    tile_m: asc.ConstExpr[int],
    width: asc.ConstExpr[int],
    step: asc.ConstExpr[int],
    panel: asc.ConstExpr[int],
    in_nz: asc.ConstExpr[bool],
    out_nz: asc.ConstExpr[bool],
    weight_nd: asc.ConstExpr[bool],
    wide_weight_stride: asc.ConstExpr[bool],
):
    job = asc.get_block_idx()
    row_tiles = (m + tile_m - 1) // tile_m
    row = (job % row_tiles) * tile_m
    tile = job // row_tiles
    _cube_tile(a, weights, y, row, tile, m, n, k, tile_m, width, step, panel, in_nz, out_nz, weight_nd,
               wide_weight_stride)


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY)
def _active_head_kernel(a: asc.GlobalAddress, weights: asc.GlobalAddress, y: asc.GlobalAddress, meta: asc.GlobalAddress,
                        row_tiles: int, tile_m: asc.ConstExpr[int]):
    header = asc.GlobalTensor()
    header.set_global_buffer(meta)
    # meta[1] holds active token count; 151936x4096 is Qwen3-8B lm_head (panel=128, tile 128x128).
    actual = header.get_value(1).cast(asc.int32)
    job = asc.get_block_idx()
    row = (job % row_tiles) * tile_m
    if row < actual:
        _cube_tile(a, weights, y, row, job // row_tiles, actual, 151936, 4096, tile_m, 128, 128, 128, False, False,
                   False, False)


@asc.jit
def _cube_tile(a, weights, y, row, tile, m, n, k, tile_m: asc.ConstExpr[int], width: asc.ConstExpr[int],
               step: asc.ConstExpr[int], panel: asc.ConstExpr[int], in_nz: asc.ConstExpr[bool],
               out_nz: asc.ConstExpr[bool], weight_nd: asc.ConstExpr[bool], wide_weight_stride: asc.ConstExpr[bool]):
    live = m - row
    if live > tile_m:
        live = tile_m + 0 * row
    src, w, dst = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(a)
    w.set_global_buffer(weights)
    dst.set_global_buffer(y)
    # Alternate GM-to-L1 transfers. Fence each multiply before reusing its L0 operands.
    # A1: [0, 4*tile_m*step) B (2*tile_m*step bf16); B1: [4*tile_m*step, 4*(tile_m+width)*step) B.
    # A2/B2: 32768 bf16 (64 KiB) each; CO1: [0, 4*tile_m*width) B fp32.
    a1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A1, 0, 2 * tile_m * step)
    b1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B1, 4 * tile_m * step, 2 * width * step)
    a2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A2, 0, 32768)
    b2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B2, 0, 32768)
    co = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 0, tile_m * width)
    cube_rows = (live + 15) // 16 * 16
    chunks = k // step
    for i in asc.range(chunks):
        slot = i % 2
        if i >= 2:
            asc.wait_flag(asc.HardEvent.MTE1_MTE2, slot)
        ao, bo = slot * tile_m * step, slot * width * step
        if in_nz:
            # Full-NZ [K/16, M, 16]: step/16 K16 stripes, live 32-B blocks, gaps m-live / tile_m-live.
            asc.data_copy(a1[ao:], src[i * step * m + row * 16:],
                          asc.DataCopyParams(step // 16, live, m - live, tile_m - live))
        else:
            # Nd2NzParams: nd_num=1, live x step, src_d_value=k, dst_nz_c0_stride=tile_m, dst_nz_n_stride=1.
            asc.data_copy(a1[ao:], src[row * k + i * step:], asc.Nd2NzParams(1, live, step, 0, k, tile_m, 1, 0))
        if weight_nd:
            # Nd2NzParams: nd_num=1, width x step, src_d_value=k, dst_nz_c0_stride=width, dst_nz_n_stride=1.
            asc.data_copy(b1[bo:], w[tile * width * k + i * step:], asc.Nd2NzParams(1, width, step, 0, k, width, 1, 0))
        elif wide_weight_stride:
            # Full-NZ vocabulary weights can exceed the DMA instruction's 16-bit stride.
            for stripe in asc.static_range(step // 16):
                asc.data_copy(b1[bo + stripe * width * 16:], w[(i * step + stripe * 16) * n + tile * width * 16:],
                              count=width * 16)
        elif panel == width:
            asc.data_copy(b1[bo:], w[(tile * k + i * step) * width:], count=width * step)
        elif panel and width > panel:
            # Multiple panels: step/16 K16 stripes, panel 32-B blocks, dst_stride=width-panel.
            for g in asc.static_range(width // panel):
                start = (tile * width + g * panel) * k + i * step * panel
                asc.data_copy(b1[bo + g * panel * 16:], w[start:],
                              asc.DataCopyParams(step // 16, panel, 0, width - panel))
        elif panel:
            # Sub-panel slice: step/16 K16 stripes, width 32-B blocks, src_stride=panel-width.
            col = tile * width
            offset = col // panel * panel * k + i * step * panel + col % panel * 16
            asc.data_copy(b1[bo:], w[offset:], asc.DataCopyParams(step // 16, width, panel - width, 0))
        else:
            # Full-NZ [K/16, N, 16]: step/16 K16 stripes, width 32-B blocks, src_stride=n-width.
            asc.data_copy(b1[bo:], w[i * step * n + tile * width * 16:],
                          asc.DataCopyParams(step // 16, width, n - width, 0))
        asc.set_flag(asc.HardEvent.MTE2_MTE1, slot)
        asc.wait_flag(asc.HardEvent.MTE2_MTE1, slot)
        # NZ L1 -> L0A: step/16 fractals (256 bf16 each) per 16-row group, src_stride=tile_m/16.
        for group in asc.static_range(tile_m // 16):
            asc.load_data(
                a2[group * step * 16:],
                a1[ao + group * 256:],
                asc.LoadData2DParams(0, step // 16, tile_m // 16, 0, 0, False, 0),
            )
        # Load step*width / 256 contiguous 16x16 fractals into L0B.
        asc.load_data(b2, b1[bo:], asc.LoadData2DParams(0, step * width // 256, 1, 0, 0, False, 0))
        if i + 2 < chunks:
            asc.set_flag(asc.HardEvent.MTE1_MTE2, slot)
        asc.set_flag(asc.HardEvent.MTE1_M, slot)
        asc.wait_flag(asc.HardEvent.MTE1_M, slot)
        asc.mmad(
            co,
            a2,
            b2,
            asc.MmadParams(m=cube_rows, n=width, k=step, unit_flag=0, cmatrix_source=False, cmatrix_init_val=(i == 0)),
        )
        # Use M_MTE1 ID 3 (IDs 0..2 reserved by TPipe) to fence single-buffered L0 reuse.
        asc.set_flag(asc.HardEvent.M_MTE1, 3)
        asc.wait_flag(asc.HardEvent.M_MTE1, 3)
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


def prefill_projection(x, w, panel, tm, width, step, in_nz=False, out_nz=False, *, weight_nd=False):
    m, k = x.shape
    n = w.size(0)
    y = x.new_empty((m, n))
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    # wide_weight_stride triggers per-stripe DMA when full-NZ gap n - width exceeds uint16 (65535).
    cube_wide_kernel[((m + tm - 1) // tm) * (n // width), stream](x, w, y, m, n, k, tm, width, step, panel, in_nz,
                                                                  out_nz, weight_nd, not panel and n - width > 65535)
    return y


def lm_head_active(x, w, meta):
    """Panel-128 vocabulary projection. Only output[:meta[1]] is defined."""
    if (x.ndim != 2 or x.shape[1] != 4096 or not 32 < len(x) <= 512 or w.shape != (151936, 4096)
            or x.dtype != torch.bfloat16 or w.dtype != x.dtype or meta.dtype != torch.int32 or meta.numel() < 2
            or any(t.device != x.device or not t.is_contiguous() for t in (x, w, meta))):
        raise ValueError("Expected a contiguous Qwen3-8B panel head, hidden bucket and int32 group header")
    if p6.HEAD and len(x) >= 64:
        from .lm_head_opt import lm_head_opt

        return lm_head_opt(x, w, meta=meta)
    tm = min(128, (len(x) + 15) // 16 * 16)
    row_tiles = (len(x) + tm - 1) // tm
    y = x.new_empty((len(x), w.size(0)))
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    _active_head_kernel[row_tiles * (w.size(0) // 128), stream](x, w, y, meta, row_tiles, tm)
    return y
