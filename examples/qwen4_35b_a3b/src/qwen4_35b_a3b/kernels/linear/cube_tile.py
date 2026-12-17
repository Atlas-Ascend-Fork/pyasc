# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""BF16 Cube projections for decoding and prefill on Ascend 950PR."""

import asc
from asc.runtime import config

from ..runtime.launch import launch


@asc.jit
def projection_tile(src, w, acc, rows, k_dim: asc.ConstExpr[int] = 2048):
    width, step, slab = 128, 128, 256
    # Each GM transfer fills two consecutive K tiles in L1. L0 consumes them one MMAD at a time.
    # Cube SRAM: A1 [0..4*a_slab B) = 2x(16*256) bf16; B1 [4*a_slab B..) = 2x(128*256) bf16;
    # A2/B2 double-buffer 128-K steps; b_size // 256 = number of 16x16 BF16 fractal blocks.
    a_size, b_size = 16 * step, width * step
    a_slab, b_slab = 16 * slab, width * slab
    a1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A1, 0, 2 * a_slab)
    b1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B1, 4 * a_slab, 2 * b_slab)
    a2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A2, 0, 2 * a_size)
    b2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B2, 0, 2 * b_size)
    groups = k_dim // slab
    for group in asc.range(groups):
        bank = group % 2
        ao, bo = bank * a_slab, bank * b_slab
        if group >= 2:
            asc.wait_flag(asc.HardEvent.MTE1_MTE2, bank)
        asc.data_copy(a1[ao:], src[group * slab:], asc.Nd2NzParams(1, rows, slab, 0, k_dim, 16, 1, 0))
        asc.data_copy(b1[bo:], w[group * slab:], asc.Nd2NzParams(1, width, slab, 0, k_dim, width, 1, 0))
        asc.set_flag(asc.HardEvent.MTE2_MTE1, bank)
        asc.wait_flag(asc.HardEvent.MTE2_MTE1, bank)
        for slot in asc.static_range(2):
            if group > 0:
                asc.wait_flag(asc.HardEvent.M_MTE1, slot + 4)
            asc.load_data(a2[slot * a_size:], a1[ao + slot * a_size:],
                          asc.LoadData2DParams(0, step // 16, 1, 0, 0, False, 0))
            asc.load_data(b2[slot * b_size:], b1[bo + slot * b_size:],
                          asc.LoadData2DParams(0, b_size // 256, 1, 0, 0, False, 0))
            if slot == 1 and group + 2 < groups:
                asc.set_flag(asc.HardEvent.MTE1_MTE2, bank)
            asc.set_flag(asc.HardEvent.MTE1_M, slot)
            asc.wait_flag(asc.HardEvent.MTE1_M, slot)
            asc.mmad(
                acc, a2[slot * a_size:], b2[slot * b_size:],
                asc.MmadParams(m=16, n=width, k=step, unit_flag=0, cmatrix_source=False,
                               cmatrix_init_val=(group * 2 + slot == 0)))
            if group + 1 < groups:
                asc.set_flag(asc.HardEvent.M_MTE1, slot + 4)
    asc.set_flag(asc.HardEvent.M_FIX, 0)
    asc.wait_flag(asc.HardEvent.M_FIX, 0)


@asc.jit
def projection_tile_32(src, w, acc, rows, k_dim: asc.ConstExpr[int] = 2048):
    # 32-row Cube tile (M=32, N=128, K-step=128): double-buffered A1/B1/A2/B2; // 256 = 16x16 fractal blocks.
    width, step = 128, 128
    a_panel, b_panel = 32 * step, width * step
    a1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A1, 0, 2 * a_panel)
    b1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B1, 4 * a_panel, 2 * b_panel)
    a2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A2, 0, 2 * a_panel)
    b2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B2, 0, 2 * b_panel)
    chunks = k_dim // step
    for i in asc.range(chunks):
        bank = i % 2
        ao, bo = bank * a_panel, bank * b_panel
        if i >= 2:
            asc.wait_flag(asc.HardEvent.MTE1_MTE2, bank)
        asc.data_copy(a1[ao:], src[i * step:], asc.Nd2NzParams(1, rows, step, 0, k_dim, 32, 1, 0))
        asc.data_copy(b1[bo:], w[i * step:], asc.Nd2NzParams(1, width, step, 0, k_dim, width, 1, 0))
        asc.set_flag(asc.HardEvent.MTE2_MTE1, bank)
        asc.wait_flag(asc.HardEvent.MTE2_MTE1, bank)
        if i >= 2:
            asc.wait_flag(asc.HardEvent.M_MTE1, bank + 4)
        asc.load_data(a2[ao:], a1[ao:], asc.LoadData2DParams(0, a_panel // 256, 1, 0, 0, False, 0))
        asc.load_data(b2[bo:], b1[bo:], asc.LoadData2DParams(0, b_panel // 256, 1, 0, 0, False, 0))
        if i + 2 < chunks:
            asc.set_flag(asc.HardEvent.MTE1_MTE2, bank)
        asc.set_flag(asc.HardEvent.MTE1_M, bank)
        asc.wait_flag(asc.HardEvent.MTE1_M, bank)
        asc.mmad(acc, a2[ao:], b2[bo:],
                 asc.MmadParams(m=32, n=width, k=step, unit_flag=0, cmatrix_source=False, cmatrix_init_val=(i == 0)))
        if i + 2 < chunks:
            asc.set_flag(asc.HardEvent.M_MTE1, bank + 4)
    asc.set_flag(asc.HardEvent.M_FIX, 0)
    asc.wait_flag(asc.HardEvent.M_FIX, 0)


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, omit_ffts_address=True)
def _dense(x: asc.GlobalAddress, weights: asc.GlobalAddress, out: asc.GlobalAddress, rows: int, columns: int,
           k_dim: asc.ConstExpr[int], tail: asc.ConstExpr[bool], m_pad: asc.ConstExpr[int]):
    width = 128
    src, weight, dst = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(x)
    for tile in asc.range(asc.get_block_idx(), columns.ceildiv(width), asc.get_block_num()):
        column = tile * width
        # Compute the final 64 columns with a full Cube tile. The first half overlaps the previous tile in weight reads.
        start = column.min(columns - width)
        weight.set_global_buffer(weights + start * k_dim)
        dst.set_global_buffer(out + column)
        acc = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 0, m_pad * width)
        if m_pad == 16:
            projection_tile(src, weight, acc, rows, k_dim)
        else:
            projection_tile_32(src, weight, acc, rows, k_dim)
        offset = column - start if tail else 0
        asc.fixpipe(
            dst, acc[offset * m_pad:],
            asc.FixpipeParamsV220(n_size=width - offset, m_size=rows, src_stride=m_pad, dst_stride=columns,
                                  quant_pre=asc.QuantModes.F322BF16), asc.FixpipeConfig.cfg_row_major())
        asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, omit_ffts_address=True)
def _dense_balanced(x: asc.GlobalAddress, weights: asc.GlobalAddress, out: asc.GlobalAddress, rows: int, columns: int,
                    k_dim: asc.ConstExpr[int], m_pad: asc.ConstExpr[int]):
    # Split output columns into 16-column Cube units balanced across cores; CO1 acc0/acc1 = m_pad x 128 fp32.
    core = asc.get_block_idx()
    bnum = asc.get_block_num()
    units = columns // 16
    per = units // bnum
    rem = units % bnum
    start_u = core * per + core.min(rem)
    count_u = per + (1 if core < rem else 0)
    col0 = start_u * 16
    col_end = (start_u + count_u) * 16
    n_tiles = count_u.ceildiv(8)
    src, weight, dst = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(x)
    acc0 = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 0, m_pad * 128)
    acc1 = asc.LocalTensor(asc.float32, asc.TPosition.CO1, m_pad * 128 * 4, m_pad * 128)

    step = 64 if m_pad == 64 else 128
    slab = 256
    n_slots = slab // step
    a_size, a_slab = m_pad * step, m_pad * slab
    b_size_max, b_slab_max = 128 * step, 128 * slab
    a1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A1, 0, 2 * a_slab)
    b1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B1, 4 * a_slab, 2 * b_slab_max)
    a2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A2, 0, 2 * a_size)
    b2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B2, 0, 2 * b_size_max)
    groups = k_dim // slab
    total_g = n_tiles * groups
    total_s = total_g * n_slots

    for step_idx in asc.range(n_tiles):
        acc_b = step_idx % 2
        col = col0 + step_idx * 128
        w = (col_end - col).min(128)
        weight.set_global_buffer(weights + col * k_dim)
        dst.set_global_buffer(out + col)
        for group in asc.range(groups):
            ig = step_idx * groups + group
            bank = ig % 2
            ao, bo = bank * a_slab, bank * b_slab_max
            if ig >= 2:
                asc.wait_flag(asc.HardEvent.MTE1_MTE2, bank)
            asc.data_copy(a1[ao:], src[group * slab:], asc.Nd2NzParams(1, rows, slab, 0, k_dim, m_pad, 1, 0))
            asc.data_copy(b1[bo:], weight[group * slab:], asc.Nd2NzParams(1, w, slab, 0, k_dim, w, 1, 0))
            asc.set_flag(asc.HardEvent.MTE2_MTE1, bank)
            asc.wait_flag(asc.HardEvent.MTE2_MTE1, bank)
            for slot in asc.static_range(n_slots):
                isub = ig * n_slots + slot
                sb = slot % 2
                if isub >= 2:
                    asc.wait_flag(asc.HardEvent.M_MTE1, sb + 4)
                asc.load_data(a2[sb * a_size:], a1[ao + slot * a_size:],
                              asc.LoadData2DParams(0, a_size // 256, 1, 0, 0, False, 0))
                asc.load_data(b2[sb * b_size_max:], b1[bo + slot * w * step:],
                              asc.LoadData2DParams(0, (w * step) // 256, 1, 0, 0, False, 0))
                if slot + 1 == n_slots and ig + 2 < total_g:
                    asc.set_flag(asc.HardEvent.MTE1_MTE2, bank)
                asc.set_flag(asc.HardEvent.MTE1_M, sb)
                asc.wait_flag(asc.HardEvent.MTE1_M, sb)
                if slot == 0:
                    if group == 0 and step_idx >= 2:
                        asc.wait_flag(asc.HardEvent.FIX_M, acc_b)
                if acc_b == 0:
                    asc.mmad(
                        acc0, a2[sb * a_size:], b2[sb * b_size_max:],
                        asc.MmadParams(m=m_pad, n=w, k=step, unit_flag=0, cmatrix_source=False,
                                       cmatrix_init_val=(group * n_slots + slot == 0)))
                else:
                    asc.mmad(
                        acc1, a2[sb * a_size:], b2[sb * b_size_max:],
                        asc.MmadParams(m=m_pad, n=w, k=step, unit_flag=0, cmatrix_source=False,
                                       cmatrix_init_val=(group * n_slots + slot == 0)))
                if isub + 2 < total_s:
                    asc.set_flag(asc.HardEvent.M_MTE1, sb + 4)
        asc.set_flag(asc.HardEvent.M_FIX, acc_b)
        asc.wait_flag(asc.HardEvent.M_FIX, acc_b)
        if acc_b == 0:
            asc.fixpipe(
                dst, acc0,
                asc.FixpipeParamsV220(n_size=w, m_size=rows, src_stride=m_pad, dst_stride=columns,
                                      quant_pre=asc.QuantModes.F322BF16), asc.FixpipeConfig.cfg_row_major())
        else:
            asc.fixpipe(
                dst, acc1,
                asc.FixpipeParamsV220(n_size=w, m_size=rows, src_stride=m_pad, dst_stride=columns,
                                      quant_pre=asc.QuantModes.F322BF16), asc.FixpipeConfig.cfg_row_major())
        if step_idx + 2 < n_tiles:
            asc.set_flag(asc.HardEvent.FIX_M, acc_b)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, omit_ffts_address=True)
def _prefill_gemm(x: asc.GlobalAddress, w: asc.GlobalAddress, out: asc.GlobalAddress, m_dim: int, n_dim: int,
                  k_dim: int, m_tile: asc.ConstExpr[int], n_tile: asc.ConstExpr[int], swizzle: asc.ConstExpr[int]):
    # Prefill Cube GEMM (K-slab=128 split into two 64-K L0 steps; optional N-panel swizzle for L2 reuse):
    # A1 [0..4*a_slab B) + B1 [4*a_slab B..) double-buffered; A2/B2 double-buffered; CO1 = m_tile x n_tile fp32.
    k_step = 64
    k_slab = 128
    a_slab = m_tile * k_slab
    b_slab = n_tile * k_slab
    a_step = m_tile * k_step
    b_step = n_tile * k_step
    a1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A1, 0, 2 * a_slab)
    b1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B1, 4 * a_slab, 2 * b_slab)
    a2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A2, 0, 2 * a_step)
    b2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B2, 0, 2 * b_step)
    acc = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 0, m_tile * n_tile)

    mt = m_dim.ceildiv(m_tile)
    nt = n_dim.ceildiv(n_tile)
    total = mt * nt
    groups = k_dim // k_slab
    bid, bnum = asc.get_block_idx(), asc.get_block_num()
    n_jobs = (total - bid).ceildiv(bnum) if total > bid else bid * 0
    total_g = n_jobs * groups
    a_g, b_g, c_g = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()

    for ji in asc.range(n_jobs):
        job = bid + ji * bnum
        if swizzle > 1:
            panel_jobs = mt * swizzle
            panel = job // panel_jobs
            in_panel = job % panel_jobs
            n_base = panel * swizzle
            n_width = (nt - n_base).min(swizzle)
            ti = in_panel // n_width
            tj = n_base + in_panel % n_width
        else:
            ti = job // nt
            tj = job % nt
        row = ti * m_tile
        col = tj * n_tile
        height = (m_dim - row).min(m_tile)
        width = (n_dim - col).min(n_tile)
        padded_m = height.ceildiv(16) * 16
        a_g.set_global_buffer(x + row * k_dim)
        b_g.set_global_buffer(w + col * k_dim)
        c_g.set_global_buffer(out + row * n_dim + col)

        for g in asc.range(groups):
            ig = ji * groups + g
            bank = ig % 2
            ao = bank * a_slab
            bo = bank * b_slab
            if ig >= 2:
                asc.wait_flag(asc.HardEvent.MTE1_MTE2, bank)
            asc.data_copy(a1[ao:], a_g[g * k_slab:], asc.Nd2NzParams(1, height, k_slab, 0, k_dim, padded_m, 1, 0))
            asc.data_copy(b1[bo:], b_g[g * k_slab:], asc.Nd2NzParams(1, width, k_slab, 0, k_dim, width, 1, 0))
            asc.set_flag(asc.HardEvent.MTE2_MTE1, bank)
            asc.wait_flag(asc.HardEvent.MTE2_MTE1, bank)
            for slot in asc.static_range(2):
                if ig > 0:
                    asc.wait_flag(asc.HardEvent.M_MTE1, slot + 4)
                asc.load_data(a2[slot * a_step:], a1[ao + slot * padded_m * k_step:],
                              asc.LoadData2DParams(0, (padded_m * k_step) // 256, 1, 0, 0, False, 0))
                asc.load_data(b2[slot * b_step:], b1[bo + slot * width * k_step:],
                              asc.LoadData2DParams(0, (width * k_step) // 256, 1, 0, 0, False, 0))
                if slot == 1 and ig + 2 < total_g:
                    asc.set_flag(asc.HardEvent.MTE1_MTE2, bank)
                asc.set_flag(asc.HardEvent.MTE1_M, slot)
                asc.wait_flag(asc.HardEvent.MTE1_M, slot)
                if slot == 0:
                    if g == 0 and ji > 0:
                        asc.wait_flag(asc.HardEvent.FIX_M, 0)
                asc.mmad(
                    acc, a2[slot * a_step:], b2[slot * b_step:],
                    asc.MmadParams(m=padded_m, n=width, k=k_step, unit_flag=0, cmatrix_source=False,
                                   cmatrix_init_val=(g * 2 + slot == 0)))
                if ig + 1 < total_g:
                    asc.set_flag(asc.HardEvent.M_MTE1, slot + 4)
        asc.set_flag(asc.HardEvent.M_FIX, 0)
        asc.wait_flag(asc.HardEvent.M_FIX, 0)
        asc.fixpipe(
            c_g, acc,
            asc.FixpipeParamsV220(n_size=width, m_size=height, src_stride=padded_m, dst_stride=n_dim,
                                  quant_pre=asc.QuantModes.F322BF16), asc.FixpipeConfig.cfg_row_major())
        if ji + 1 < n_jobs:
            asc.set_flag(asc.HardEvent.FIX_M, 0)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def prefill_projection(x, weight):
    rows, k_dim = x.shape
    columns = len(weight)
    out = x.new_empty((rows, columns))
    # columns == 272 corresponds to fused router/gate projections (256 + 16-aligned width); 28 AIC cores on 950PR.
    if columns == 272:
        if rows <= 256:
            m_tile, n_tile, swizzle = 64, 64, 1
        else:
            m_tile, n_tile, swizzle = 128, 144, 1
        nt = (columns + n_tile - 1) // n_tile
    else:
        n_tile = 256 if columns >= 256 else (128 if columns >= 128 else 64)
        nt = (columns + n_tile - 1) // n_tile
        mt256 = (rows + 255) // 256
        if rows <= 256 and n_tile == 256 and ((rows + 127) // 128) * nt < 14:
            m_tile, n_tile = 128, 128
            nt = (columns + n_tile - 1) // n_tile
        else:
            m_tile = 256 if (mt256 * nt >= 56 or n_tile < 256) else 128
        swizzle = 4 if nt >= 4 else 1
    tiles = ((rows + m_tile - 1) // m_tile) * nt
    launch(_prefill_gemm, min(28, tiles), (x, weight, out), (m_tile, n_tile, swizzle),
           dimensions=(rows, columns, k_dim))
    return out


def dense_projection(x, weight):
    rows, k_dim = x.shape
    columns = len(weight)
    out = x.new_empty((rows, columns))
    m_pad = 16 if rows <= 16 else (32 if rows <= 32 else 64)
    if columns <= 16384 and columns % 16 == 0:
        launch(_dense_balanced, min(28, columns // 16), (x, weight, out), (k_dim, m_pad), dimensions=(rows, columns))
        return out
    if columns % 16 == 0 and k_dim % 128 == 0:
        launch(_prefill_gemm, min(28, (columns + 255) // 256), (x, weight, out), (64, 256, 1),
               dimensions=(rows, columns, k_dim))
        return out
    launch(_dense, min(28, (columns + 127) // 128), (x, weight, out), (k_dim, columns % 128 != 0, m_pad),
           dimensions=(rows, columns))
    return out
