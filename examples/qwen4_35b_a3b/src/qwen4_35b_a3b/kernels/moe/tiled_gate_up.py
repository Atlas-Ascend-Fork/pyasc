# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Distribute routed gate/up tiles across Cube cores during prefill."""

import asc
from asc.runtime import config

from ..runtime.launch import launch


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _expert_tiles(ends: asc.GlobalAddress, descriptors: asc.GlobalAddress, capacity: int, m_tile: asc.ConstExpr[int]):
    src, dst = asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(ends)
    dst.set_global_buffer(descriptors)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # At most 8192 tokens with eight routes each, across 256 experts (up to 768 4-i32 tile records + 4-i32 header).
    pipe.init_buffer(buf, 256 * 4 + 769 * 16)
    limits = buf.get(asc.int32)
    records = limits[256:]
    asc.duplicate(records, 0, count=(capacity + 1) * 4)
    asc.data_copy(limits, src, count=256)
    asc.set_flag(asc.HardEvent.MTE2_S, 0)
    asc.wait_flag(asc.HardEvent.MTE2_S, 0)
    asc.set_flag(asc.HardEvent.V_S, 0)
    asc.wait_flag(asc.HardEvent.V_S, 0)
    tiles = asc.get_block_idx()
    first = asc.get_block_idx()
    for expert in asc.range(256):
        end = limits.get_value(expert)
        for row in asc.range(first, end, m_tile):
            pos = (tiles + 1) * 4
            records.set_value(pos, expert)
            records.set_value(pos + 1, row)
            records.set_value(pos + 2, (end - row).min(m_tile))
            tiles = tiles + 1
        first = end
    records.set_value(0, tiles)
    asc.set_flag(asc.HardEvent.S_MTE3, 0)
    asc.wait_flag(asc.HardEvent.S_MTE3, 0)
    asc.data_copy_pad(dst, records, asc.DataCopyExtParams(1, (capacity + 1) * 16, 0, 0, 0))


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, omit_ffts_address=True)
def _gate_up(x: asc.GlobalAddress, weights: asc.GlobalAddress, descriptors: asc.GlobalAddress,
             output: asc.GlobalAddress, n: int, k: int, m_tile: asc.ConstExpr[int], n_tile: asc.ConstExpr[int],
             k_slab: asc.ConstExpr[int]):
    # Cube SRAM: A1 [0..4*a_slab B) + B1 [4*a_slab B..) double-buffered; A2/B2 double-buffered (k_step=64,
    # // 256 = 16x16 BF16 fractal blocks); CO1 ping-pong acc0/acc1 = m_tile x n_tile fp32 (m_tile*n_tile*4 B each).
    k_step = 64
    n_slots = k_slab // k_step
    a_slab = m_tile * k_slab
    b_slab = n_tile * k_slab
    a_step = m_tile * k_step
    b_step = n_tile * k_step
    a1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A1, 0, 2 * a_slab)
    b1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B1, 4 * a_slab, 2 * b_slab)
    a2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A2, 0, 2 * a_step)
    b2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B2, 0, 2 * b_step)
    acc0 = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 0, m_tile * n_tile)
    acc1 = asc.LocalTensor(asc.float32, asc.TPosition.CO1, m_tile * n_tile * 4, m_tile * n_tile)

    records = asc.GlobalTensor()
    records.set_global_buffer(descriptors)
    columns = n // n_tile
    groups = k // k_slab
    # Read the actual work count on device. Hot experts can occupy multiple cores.
    total = records.get_value(0) * columns
    bid, bnum = asc.get_block_idx(), asc.get_block_num()
    n_jobs = (total - bid).ceildiv(bnum) if total > bid else bid * 0
    total_g = n_jobs * groups
    total_s = total_g * n_slots
    a, b, out = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()

    for ji in asc.range(n_jobs):
        job = bid + ji * bnum
        acc_b = ji % 2
        index = (job // columns + 1) * 4
        expert = records.get_value(index)
        row = records.get_value(index + 1)
        height = records.get_value(index + 2)
        padded = height.ceildiv(16) * 16
        col = (job % columns) * n_tile
        a.set_global_buffer(x + row * k)
        b.set_global_buffer(weights + (expert * n + col) * k)
        out.set_global_buffer(output + row * n + col)
        for g in asc.range(groups):
            ig = ji * groups + g
            bank = ig % 2
            ao = bank * a_slab
            bo = bank * b_slab
            if ig >= 2:
                asc.wait_flag(asc.HardEvent.MTE1_MTE2, bank)
            asc.data_copy(a1[ao:], a[g * k_slab:], asc.Nd2NzParams(1, height, k_slab, 0, k, padded, 1, 0))
            asc.data_copy(b1[bo:], b[g * k_slab:], asc.Nd2NzParams(1, n_tile, k_slab, 0, k, n_tile, 1, 0))
            asc.set_flag(asc.HardEvent.MTE2_MTE1, bank)
            asc.wait_flag(asc.HardEvent.MTE2_MTE1, bank)
            for slot in asc.static_range(n_slots):
                isub = ig * n_slots + slot
                sb = slot % 2
                if isub >= 2:
                    asc.wait_flag(asc.HardEvent.M_MTE1, sb + 4)
                asc.load_data(a2[sb * a_step:], a1[ao + slot * padded * k_step:],
                              asc.LoadData2DParams(0, (padded * k_step) // 256, 1, 0, 0, False, 0))
                asc.load_data(b2[sb * b_step:], b1[bo + slot * n_tile * k_step:],
                              asc.LoadData2DParams(0, (n_tile * k_step) // 256, 1, 0, 0, False, 0))
                if slot + 1 == n_slots and ig + 2 < total_g:
                    asc.set_flag(asc.HardEvent.MTE1_MTE2, bank)
                asc.set_flag(asc.HardEvent.MTE1_M, sb)
                asc.wait_flag(asc.HardEvent.MTE1_M, sb)
                if slot == 0:
                    if g == 0 and ji >= 2:
                        asc.wait_flag(asc.HardEvent.FIX_M, acc_b)
                if acc_b == 0:
                    asc.mmad(
                        acc0, a2[sb * a_step:], b2[sb * b_step:],
                        asc.MmadParams(m=padded, n=n_tile, k=k_step, unit_flag=0, cmatrix_source=False,
                                       cmatrix_init_val=(g * n_slots + slot == 0)))
                else:
                    asc.mmad(
                        acc1, a2[sb * a_step:], b2[sb * b_step:],
                        asc.MmadParams(m=padded, n=n_tile, k=k_step, unit_flag=0, cmatrix_source=False,
                                       cmatrix_init_val=(g * n_slots + slot == 0)))
                if isub + 2 < total_s:
                    asc.set_flag(asc.HardEvent.M_MTE1, sb + 4)
        asc.set_flag(asc.HardEvent.M_FIX, acc_b)
        asc.wait_flag(asc.HardEvent.M_FIX, acc_b)
        if acc_b == 0:
            asc.fixpipe(
                out, acc0,
                asc.FixpipeParamsV220(n_size=n_tile, m_size=height, src_stride=padded, dst_stride=n,
                                      quant_pre=asc.QuantModes.F322BF16), asc.FixpipeConfig.cfg_row_major())
        else:
            asc.fixpipe(
                out, acc1,
                asc.FixpipeParamsV220(n_size=n_tile, m_size=height, src_stride=padded, dst_stride=n,
                                      quant_pre=asc.QuantModes.F322BF16), asc.FixpipeConfig.cfg_row_major())
        if ji + 2 < n_jobs:
            asc.set_flag(asc.HardEvent.FIX_M, acc_b)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def tiled_gate_up(x, weights, ends):
    _, n, k = weights.shape
    output = x.new_empty((len(x), n))
    if not len(x):
        return output
    m_tile, n_tile = 128, 256
    k_slab = 256 if k % 256 == 0 else 128
    capacity = min(len(x), (len(x) + m_tile - 1) // m_tile + 255)
    descriptors = ends.new_empty((capacity + 1, 4))
    launch(_expert_tiles, 1, (ends, descriptors), (m_tile, ), dimensions=(capacity, ))
    launch(_gate_up, 28, (x, weights, descriptors, output), (m_tile, n_tile, k_slab), dimensions=(n, k))
    return output
