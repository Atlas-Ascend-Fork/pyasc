# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""K128 FFN projections with two independently accumulated 128x128 output subtiles."""
import ctypes

import asc
import asc.runtime.config as config
import torch


@asc.jit
def _load_activation(a2, a1, offset, slot):
    # The down input panel is K-major NZ in L1, and row-fractal-major in L0A.
    # 8 row groups (128/16): 8 K16 fractals (2048 bf16) each, src_stride=8; L0A slot = 16384 bf16 (32 KiB).
    for group in asc.static_range(8):
        asc.load_data(a2[slot * 16384 + group * 2048:], a1[offset + group * 256:],
                      asc.LoadData2DParams(0, 8, 8, 0, 0, False, 0))


@asc.jit
def _step(src, w, a1, b1, a2, b2, co, m, row, tile, live, i, gate: asc.ConstExpr[bool], nz: asc.ConstExpr[bool],
          serial: asc.ConstExpr[bool]):
    bank = i % 2
    if gate:
        # Gate+up (K=4096): 32 K128 chunks; A bank = 256x128 (32768 bf16), B bank = 128x128 (16384 bf16).
        chunks = 32
        ao, bo = bank * 32768, bank * 16384
    else:
        # Down (K=12288): 96 K128 chunks; A bank = 128x128 (16384 bf16), B bank = 256x128 (32768 bf16).
        chunks = 96
        ao, bo = bank * 16384, bank * 32768
    if i >= 2:
        asc.wait_flag(asc.HardEvent.MTE1_MTE2, bank)
    if gate:
        # ZZ input [M/16, K/16, 16, 16]: 16x128 = 2048 bf16 (128 32-B blocks), 16-row band = 4096 blocks.
        asc.data_copy(a1[ao:], src[row * 4096 + i * 2048:], asc.DataCopyParams(live // 16, 128, 4096 - 128, 0))
        col = tile * 128
        weight_offset = col // 512 * 512 * 4096 + i * 128 * 512 + col % 512 * 16
        # Panel-512 weight: 8 K16 stripes (K=128), 128 blocks (128 cols) each, gap 384 = 512 - 128 blocks.
        asc.data_copy(b1[bo:], w[weight_offset:], asc.DataCopyParams(8, 128, 384, 0))
    else:
        if nz:
            # Full-NZ [K/16, M, 16]: 8 K16 stripes of live 32-B blocks, padded to 128-row L1 stride.
            asc.data_copy(a1[ao:], src[i * 128 * m + row * 16:], asc.DataCopyParams(8, live, m - live, 128 - live))
        else:
            # Nd2NzParams: nd_num=1, live x 128, src_d_value=12288, dst_nz_c0_stride=128, dst_nz_n_stride=1.
            asc.data_copy(a1[ao:], src[row * 12288 + i * 128:], asc.Nd2NzParams(1, live, 128, 0, 12288, 128, 1, 0))
        # Full-NZ down weight [K/16, 4096, 16]: 8 K16 stripes of 256 32-B blocks, gap 4096 - 256.
        asc.data_copy(b1[bo:], w[i * 128 * 4096 + tile * 256 * 16:], asc.DataCopyParams(8, 256, 4096 - 256, 0))
    asc.set_flag(asc.HardEvent.MTE2_MTE1, bank)
    asc.wait_flag(asc.HardEvent.MTE2_MTE1, bank)

    # The shared operand lives through both halves. Load half 1 while half 0
    # multiplies, then retire the K panel before the next pair reuses it.
    # M_MTE1 uses IDs 3/4 (0..2 reserved by TPipe): half=1 waits on 4-1=3, then waits on 4 after loop.
    for half in asc.static_range(2):
        if serial:
            if half == 1:
                asc.wait_flag(asc.HardEvent.M_MTE1, 4 - half)
        if gate:
            if half == 0:
                # 128x128 B = 64 contiguous 16x16 fractals (16384 bf16 = 32 KiB per L0B slot).
                asc.load_data(b2[bank * 16384:], b1[bo:], asc.LoadData2DParams(0, 64, 1, 0, 0, False, 0))
            source = ao + half * 16384
            if half == 1 and live <= 128:
                # This half has no destination. Read the allocated first panel.
                source = ao
            asc.load_data(a2[half * 16384:], a1[source:], asc.LoadData2DParams(0, 64, 1, 0, 0, False, 0))
        else:
            if half == 0:
                _load_activation(a2, a1, ao, bank)
            for stripe in asc.static_range(8):
                # 8 K16 stripes (K=128): copy 8 fractals (2048 bf16) from each 16x256 (4096 bf16) stripe.
                asc.load_data(b2[half * 16384 + stripe * 2048:], b1[bo + stripe * 4096 + half * 2048:],
                              asc.LoadData2DParams(0, 8, 1, 0, 0, False, 0))
        if not serial:
            if half == 1:
                asc.wait_flag(asc.HardEvent.M_MTE1, 4 - half)
        asc.set_flag(asc.HardEvent.MTE1_M, half)
        asc.wait_flag(asc.HardEvent.MTE1_M, half)
        params = asc.MmadParams(m=128, n=128, k=128, unit_flag=0, cmatrix_source=False, cmatrix_init_val=(i == 0))
        if gate:
            asc.mmad(co[half * 16384:], a2[half * 16384:], b2[bank * 16384:], params)
        else:
            asc.mmad(co[half * 16384:], a2[bank * 16384:], b2[half * 16384:], params)
        asc.set_flag(asc.HardEvent.M_MTE1, 3 + half)
    asc.wait_flag(asc.HardEvent.M_MTE1, 4)
    if i + 2 < chunks:
        asc.set_flag(asc.HardEvent.MTE1_MTE2, bank)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY)
def ffn_subtile_kernel(a: asc.GlobalAddress, weights: asc.GlobalAddress, y: asc.GlobalAddress, m: int,
                       gate: asc.ConstExpr[bool], nz: asc.ConstExpr[bool], out_nz: asc.ConstExpr[bool],
                       serial: asc.ConstExpr[bool]):
    src, w, dst = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(a)
    w.set_global_buffer(weights)
    dst.set_global_buffer(y)
    if gate:
        tm, tn, n = 256, 128, 24576
    else:
        tm, tn, n = 128, 256, 4096
    # A1: [0, 4*tm*128) B (2*tm*128 bf16); B1: [4*tm*128, 4*(tm+tn)*128) B (2*tn*128 bf16); total 192 KiB.
    # A2/B2: 32768 bf16 (64 KiB) each = two 16384-elem halves; CO1: 32768 fp32 (128 KiB) = two 128x128 halves.
    a1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A1, 0, 2 * tm * 128)
    b1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B1, 4 * tm * 128, 2 * tn * 128)
    a2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A2, 0, 32768)
    b2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B2, 0, 32768)
    co = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 0, 32768)
    rows = (m + tm - 1) // tm
    jobs = rows * (n // tn)
    if gate:
        # Gate+up loops persistently over the 20 AIC cores (910B4) in 4-column-tile swizzle groups.
        stride = 20
    else:
        stride = jobs
    for job in asc.range(asc.get_block_idx(), jobs, stride):
        if gate:
            active = job % (4 * rows)
            row = active // 4 * tm
            tile = job // (4 * rows) * 4 + active % 4
        else:
            row = job % rows * tm
            tile = job // rows
        live = m - row
        if live > tm:
            live = tm + 0 * job
        if gate:
            # Unroll K=4096 (32 K128 chunks) as 8 x 4.
            for outer in asc.range(8):
                for j in asc.static_range(4):
                    _step(src, w, a1, b1, a2, b2, co, m, row, tile, live, outer * 4 + j, gate, nz, serial)
        else:
            for i in asc.range(96):
                _step(src, w, a1, b1, a2, b2, co, m, row, tile, live, i, gate, nz, serial)
        asc.set_flag(asc.HardEvent.M_FIX, 0)
        asc.wait_flag(asc.HardEvent.M_FIX, 0)
        for half in asc.static_range(2):
            if gate:
                dest_row, dest_col = row + 128 * half, tile * tn
                count = live - 128 * half
                if count > 128:
                    count = 128 + 0 * job
            else:
                dest_row, dest_col, count = row, tile * tn + 128 * half, live
            if count > 0:
                if out_nz:
                    asc.fixpipe(
                        dst[dest_col * m + dest_row * 16:], co[half * 16384:],
                        asc.FixpipeParamsV220(n_size=128, m_size=count, src_stride=128, dst_stride=m,
                                              quant_pre=asc.QuantModes.F322BF16), asc.FixpipeConfig.cfg_nz())
                else:
                    asc.fixpipe(
                        dst[dest_row * n + dest_col:], co[half * 16384:],
                        asc.FixpipeParamsV220(n_size=128, m_size=count, src_stride=128, dst_stride=n,
                                              quant_pre=asc.QuantModes.F322BF16), asc.FixpipeConfig.cfg_row_major())
        asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def subtile_projection(x, weight, *, gate, packed_input, packed_output, serial=False):
    m = x.size(0)
    y = x.new_empty((m, weight.size(0)))
    # 20 persistent AIC cores for gate+up; 16 = 4096 / 256 column tiles per 128-row band for down.
    grid = 20 if gate else ((m + 127) // 128) * 16
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    ffn_subtile_kernel[grid, stream](x, weight, y, m, gate, packed_input, packed_output, serial)
    return y
