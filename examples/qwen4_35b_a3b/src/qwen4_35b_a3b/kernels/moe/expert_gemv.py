# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Routed expert projections for decode batches of one to eight tokens.

The BF16 gate/up kernel assigns one 128-column tile to each block. The shared
and routed down projections distribute contiguous column spans across 28 Cube
cores, including the shared rows in the same launch when present.
"""

import asc
import torch
from asc.runtime import config

from ..linear.routed_projection import project_routes
from ..runtime.launch import launch
from .expert_gate_up import gate_up

CORES = 28


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, omit_ffts_address=True)
def _down_balanced(x: asc.GlobalAddress, weights: asc.GlobalAddress, ids: asc.GlobalAddress, shared: asc.GlobalAddress,
                   out: asc.GlobalAddress, routed: int, total_rows: int):
    """Cross-tile persistent double-buffered down GEMV for up to eight tokens."""
    # Down GEMV: K=512 -> N=2048 (128 x 16-col Cube units per row, balanced across 28 AIC cores).
    # Cube SRAM: A1 [0..4*a_slab B) + B1 [4*a_slab B..) double-buffered; A2/B2 mirror L1;
    # CO1 ping-pong acc0/acc1 = 16x128 fp32 (16*128*4 B each).
    core = asc.get_block_idx()
    bnum = asc.get_block_num()
    total_u = total_rows * 128
    per = total_u // bnum
    rem = total_u % bnum
    pos0 = core * per + core.min(rem)
    stop = pos0 + per + (1 if core < rem else 0)

    step, slab, k_dim = 128, 256, 512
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
            col_u = p_cnt % 128
            w_u = (stop - p_cnt).min((128 - col_u).min(8))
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
        route = pos // 128
        col_u = pos % 128
        w_u = (stop - pos).min((128 - col_u).min(8))
        width = w_u * 16
        col = col_u * 16
        src.set_global_buffer(x + route * 512)
        base = shared + col * 512
        if route < routed:
            expert = selected.get_value(route)
            base = weights + (expert * 2048 + col) * 512
        w_g.set_global_buffer(base)
        dst.set_global_buffer(out + route * 2048 + col)

        for g in asc.range(groups):
            ig = ti * groups + g
            bank = ig % 2
            ao, bo = bank * a_slab, bank * b_slab_max
            if ig >= 2:
                asc.wait_flag(asc.HardEvent.MTE1_MTE2, bank)
            asc.data_copy(a1[ao:], src[g * slab:], asc.Nd2NzParams(1, 1, slab, 0, 512, 16, 1, 0))
            asc.data_copy(b1[bo:], w_g[g * slab:], asc.Nd2NzParams(1, width, slab, 0, 512, width, 1, 0))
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
                asc.FixpipeParamsV220(n_size=width, m_size=1, src_stride=16, dst_stride=2048,
                                      quant_pre=asc.QuantModes.F322BF16), asc.FixpipeConfig.cfg_row_major())
        else:
            asc.fixpipe(
                dst, acc1,
                asc.FixpipeParamsV220(n_size=width, m_size=1, src_stride=16, dst_stride=2048,
                                      quant_pre=asc.QuantModes.F322BF16), asc.FixpipeConfig.cfg_row_major())
        if ti + 2 < n_tiles:
            asc.set_flag(asc.HardEvent.FIX_M, acc_b)
        pos = pos + w_u
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def expert_routes(x, weights, ids, fan, *, shared=None):
    """Routed expert projection for decode batches, same rows and values as ``project_routes``."""
    tokens = ids.numel() // 8
    if tokens > 8:
        return project_routes(x, weights, ids, fan, shared=shared)
    if (0 < ids.numel() == x.size(0) * 8 and fan == 8 and shared is None and weights.shape[1:] == (1024, 2048)
            and x.dtype == weights.dtype == torch.bfloat16):
        return gate_up(x.contiguous(), weights, ids.contiguous())
    if (0 < ids.numel() and fan == 1 and weights.shape[1:] == (2048, 512) and x.dtype == weights.dtype == torch.bfloat16
            and (shared is None or (shared.shape == (2048, 512) and shared.dtype == torch.bfloat16))):
        routed = ids.numel()
        rows = routed + (tokens if shared is not None else 0)
        out = x.new_empty((rows, 2048))
        launch(_down_balanced, min(CORES, rows * 128),
               (x.contiguous(), weights, ids.contiguous(), weights if shared is None else shared, out), (),
               dimensions=(routed, rows))
        return out
    return project_routes(x, weights, ids, fan, shared=shared)
