# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""BF16 gate/up projection for the eight routed experts per decode token."""

import asc
from asc.runtime import config

from ..linear.cube_tile import projection_tile
from ..runtime.launch import launch


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, omit_ffts_address=True)
def _gate_up(x: asc.GlobalAddress, weights: asc.GlobalAddress, ids: asc.GlobalAddress, out: asc.GlobalAddress):
    # Expert gate+up: 8 routes/token, hidden=2048, N=1024 = 8 x 128-col tiles (64 x 16-col Cube units/route).
    width = 128
    block = asc.get_block_idx()
    route, column = block // 8, (block % 8) * width
    selected = asc.GlobalTensor()
    selected.set_global_buffer(ids)
    expert = selected.get_value(route)
    src, w, dst = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(x + (route // 8) * 2048)
    w.set_global_buffer(weights + (expert * 1024 + column) * 2048)
    dst.set_global_buffer(out + route * 1024 + column)
    acc = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 0, 16 * width)
    projection_tile(src, w, acc, 1)
    asc.fixpipe(
        dst, acc,
        asc.FixpipeParamsV220(n_size=width, m_size=1, src_stride=16, dst_stride=1024,
                              quant_pre=asc.QuantModes.F322BF16), asc.FixpipeConfig.cfg_row_major())
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, omit_ffts_address=True)
def _gate_up_balanced(x: asc.GlobalAddress, weights: asc.GlobalAddress, ids: asc.GlobalAddress, out: asc.GlobalAddress,
                      routes: int):
    """Cross-tile persistent double-buffered gate/up GEMV for decode bs=1..3."""
    # 64 16-column units per 1024-wide route; Cube SRAM A1/B1/A2/B2 double-buffered, CO1 ping-pong 16x128 fp32.
    core = asc.get_block_idx()
    bnum = asc.get_block_num()
    total_u = routes * 64
    per = total_u // bnum
    rem = total_u % bnum
    pos0 = core * per + core.min(rem)
    stop = pos0 + per + (1 if core < rem else 0)

    step, slab, k_dim = 128, 256, 2048
    groups = k_dim // slab
    a_size, a_slab = 16 * step, 16 * slab
    b_size_max, b_slab_max = 128 * step, 128 * slab
    a1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A1, 0, 2 * a_slab)
    b1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B1, 4 * a_slab, 2 * b_slab_max)
    a2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A2, 0, 2 * a_size)
    b2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B2, 0, 2 * b_size_max)
    acc0 = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 0, 16 * 128)
    acc1 = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 16 * 128 * 4, 16 * 128)

    n_tiles = core * 0
    p_cnt = pos0
    for _ in asc.range(0, (per + 1).ceildiv(8) + 2):
        if p_cnt < stop:
            col_u = p_cnt % 64
            w_u = (stop - p_cnt).min((64 - col_u).min(8))
            p_cnt = p_cnt + w_u
            n_tiles = n_tiles + 1

    total_g = n_tiles * groups
    total_s = total_g * 2

    selected = asc.GlobalTensor()
    selected.set_global_buffer(ids)
    src, w_g, dst = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()

    pos = pos0
    for ti in asc.range(n_tiles):
        acc_b = ti % 2
        route = pos // 64
        col_u = pos % 64
        w_u = (stop - pos).min((64 - col_u).min(8))
        width = w_u * 16
        col = col_u * 16
        expert = selected.get_value(route)
        src.set_global_buffer(x + (route // 8) * 2048)
        w_g.set_global_buffer(weights + (expert * 1024 + col) * 2048)
        dst.set_global_buffer(out + route * 1024 + col)

        for g in asc.range(groups):
            ig = ti * groups + g
            bank = ig % 2
            ao, bo = bank * a_slab, bank * b_slab_max
            if ig >= 2:
                asc.wait_flag(asc.HardEvent.MTE1_MTE2, bank)
            asc.data_copy(a1[ao:], src[g * slab:], asc.Nd2NzParams(1, 1, slab, 0, 2048, 16, 1, 0))
            asc.data_copy(b1[bo:], w_g[g * slab:], asc.Nd2NzParams(1, width, slab, 0, 2048, width, 1, 0))
            asc.set_flag(asc.HardEvent.MTE2_MTE1, bank)
            asc.wait_flag(asc.HardEvent.MTE2_MTE1, bank)
            for slot in asc.static_range(2):
                isub = ig * 2 + slot
                if isub >= 2:
                    asc.wait_flag(asc.HardEvent.M_MTE1, slot + 4)
                asc.load_data(a2[slot * a_size:], a1[ao + slot * a_size:],
                              asc.LoadData2DParams(0, step // 16, 1, 0, 0, False, 0))
                asc.load_data(b2[slot * b_size_max:], b1[bo + slot * width * step:],
                              asc.LoadData2DParams(0, (width * step) // 256, 1, 0, 0, False, 0))
                if slot == 1 and ig + 2 < total_g:
                    asc.set_flag(asc.HardEvent.MTE1_MTE2, bank)
                asc.set_flag(asc.HardEvent.MTE1_M, slot)
                asc.wait_flag(asc.HardEvent.MTE1_M, slot)
                if slot == 0:
                    if g == 0 and ti >= 2:
                        asc.wait_flag(asc.HardEvent.FIX_M, acc_b)
                if acc_b == 0:
                    asc.mmad(
                        acc0, a2[slot * a_size:], b2[slot * b_size_max:],
                        asc.MmadParams(m=16, n=width, k=step, unit_flag=0, cmatrix_source=False,
                                       cmatrix_init_val=(g * 2 + slot == 0)))
                else:
                    asc.mmad(
                        acc1, a2[slot * a_size:], b2[slot * b_size_max:],
                        asc.MmadParams(m=16, n=width, k=step, unit_flag=0, cmatrix_source=False,
                                       cmatrix_init_val=(g * 2 + slot == 0)))
                if isub + 2 < total_s:
                    asc.set_flag(asc.HardEvent.M_MTE1, slot + 4)
        asc.set_flag(asc.HardEvent.M_FIX, acc_b)
        asc.wait_flag(asc.HardEvent.M_FIX, acc_b)
        if acc_b == 0:
            asc.fixpipe(
                dst, acc0,
                asc.FixpipeParamsV220(n_size=width, m_size=1, src_stride=16, dst_stride=1024,
                                      quant_pre=asc.QuantModes.F322BF16), asc.FixpipeConfig.cfg_row_major())
        else:
            asc.fixpipe(
                dst, acc1,
                asc.FixpipeParamsV220(n_size=width, m_size=1, src_stride=16, dst_stride=1024,
                                      quant_pre=asc.QuantModes.F322BF16), asc.FixpipeConfig.cfg_row_major())
        if ti + 2 < n_tiles:
            asc.set_flag(asc.HardEvent.FIX_M, acc_b)
        pos = pos + w_u
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def gate_up(x, weights, ids):
    routes = ids.numel()
    out = x.new_empty((routes, 1024))
    # routes <= 24 covers decode bs=1..3 (8 routes/token) balanced across 28 AIC cores.
    if routes <= 24:
        launch(_gate_up_balanced, min(28, routes * 64), (x, weights, ids, out), (), dimensions=(routes, ))
        return out
    launch(_gate_up, routes * 8, (x, weights, ids, out), ())
    return out
