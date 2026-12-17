# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Baseline Cube tiles use ID 3 on each pipe pair, clear of TPipe IDs 0..2."""

import asc


@asc.jit
def copy_a_l0(a2, a1, step: asc.ConstExpr[int]):
    for group in asc.static_range(8):
        asc.load_data(a2[group * step * 16:], a1[group * 256:], asc.LoadData2DParams(0, step // 16, 8, 0, 0, False, 0))


@asc.jit
def qk_columns(a2, right, dest, rows, cols, start, b1, b2, co, width: asc.ConstExpr[int]):
    asc.data_copy(b1, right[start * 128:], asc.Nd2NzParams(1, width, 128, 0, 128, width, 1, 0))
    asc.set_flag(asc.HardEvent.MTE2_MTE1, 3)
    asc.wait_flag(asc.HardEvent.MTE2_MTE1, 3)
    asc.load_data(b2, b1, asc.LoadData2DParams(0, width // 2, 1, 0, 0, False, 0))
    asc.set_flag(asc.HardEvent.MTE1_M, 3)
    asc.wait_flag(asc.HardEvent.MTE1_M, 3)
    asc.mmad(co, a2, b2, asc.MmadParams(m=rows, n=width, k=128, unit_flag=0, cmatrix_source=False,
                                        cmatrix_init_val=True))
    asc.set_flag(asc.HardEvent.M_FIX, 3)
    asc.wait_flag(asc.HardEvent.M_FIX, 3)
    asc.fixpipe(
        dest[start:],
        co,
        asc.FixpipeParamsV220(n_size=width, m_size=rows, src_stride=rows, dst_stride=cols,
                              quant_pre=asc.QuantModes.NoQuant),
        asc.FixpipeConfig.cfg_row_major(),
    )
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit
def pv_depth(left, right, a1, b1, a2, b2, co, rows, depth, start, step: asc.ConstExpr[int]):
    asc.data_copy(a1, left[start:], asc.Nd2NzParams(1, rows, step, 0, depth, 128, 1, 0))
    asc.data_copy(b1, right[start * 128:], asc.Nd2NzParams(1, step, 128, 0, 128, step, 1, 0))
    asc.set_flag(asc.HardEvent.MTE2_MTE1, 3)
    asc.wait_flag(asc.HardEvent.MTE2_MTE1, 3)
    copy_a_l0(a2, a1, step)
    for group in asc.static_range(step // 16):
        asc.load_data(b2[group * 2048:], b1[group * 256:], asc.LoadData2DParams(0, 8, step // 16, 0, 0, True, 0))
    asc.set_flag(asc.HardEvent.MTE1_M, 3)
    asc.wait_flag(asc.HardEvent.MTE1_M, 3)
    asc.mmad(
        co,
        a2,
        b2,
        asc.MmadParams(m=rows, n=128, k=step, unit_flag=0, cmatrix_source=False, cmatrix_init_val=(start == 0)),
    )
    asc.set_flag(asc.HardEvent.M_MTE1, 3)
    asc.wait_flag(asc.HardEvent.M_MTE1, 3)
    asc.set_flag(asc.HardEvent.MTE1_MTE2, 3)
    asc.wait_flag(asc.HardEvent.MTE1_MTE2, 3)


@asc.jit
def product(left, right, dest, rows, columns, depth, pv: asc.ConstExpr):
    a1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A1, 0, 16384)
    b1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B1, 65536, 32768)
    a2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A2, 0, 16384)
    b2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B2, 0, 32768)
    co = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 0, 32768)
    if pv:
        for start in asc.range(0, depth // 128 * 128, 128):
            pv_depth(left, right, a1, b1, a2, b2, co, rows, depth, start, 128)
        if depth % 128:
            pv_depth(left, right, a1, b1, a2, b2, co, rows, depth, depth // 128 * 128, 64)
        asc.set_flag(asc.HardEvent.M_FIX, 3)
        asc.wait_flag(asc.HardEvent.M_FIX, 3)
        asc.fixpipe(
            dest,
            co,
            asc.FixpipeParamsV220(n_size=128, m_size=rows, src_stride=rows, dst_stride=128,
                                  quant_pre=asc.QuantModes.NoQuant),
            asc.FixpipeConfig.cfg_row_major(),
        )
        asc.pipe_barrier(asc.PipeID.PIPE_ALL)
    else:
        # All score columns share the same complete 128-channel query tile.
        asc.data_copy(a1, left, asc.Nd2NzParams(1, rows, 128, 0, 128, 128, 1, 0))
        asc.set_flag(asc.HardEvent.MTE2_MTE1, 3)
        asc.wait_flag(asc.HardEvent.MTE2_MTE1, 3)
        copy_a_l0(a2, a1, 128)
        for start in asc.range(0, columns // 256 * 256, 256):
            qk_columns(a2, right, dest, rows, columns, start, b1, b2, co, 256)
        if columns % 256 >= 128:
            qk_columns(a2, right, dest, rows, columns, columns // 256 * 256, b1, b2, co, 128)
        if columns % 128:
            qk_columns(a2, right, dest, rows, columns, columns // 128 * 128, b1, b2, co, 64)


@asc.jit
def online(prob, score, sums, maxima, factor_out, workspace, rows, cols, inner):
    # Reduce eight rows in parallel. Keep the full probability tile in float
    # until the PV input is written. Each row gets eight FP32 broadcast lanes.
    reduced = workspace.reinterpret_cast(asc.float32)
    scalars = reduced[512:]
    next_max = scalars[8:]
    factor = next_max[64:]
    stride = cols // 8
    fold = asc.BinaryRepeatParams(1, 1, 1, 8, 8, stride)
    broadcast = asc.BinaryRepeatParams(1, 1, 0, stride, stride, 1)
    for first in asc.range(0, rows, 8):
        off = first * cols
        buf = score[off:]
        if cols == 512:
            asc.block_reduce_max(reduced, buf, 64, 64, 1, 1, 8)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.whole_reduce_max(scalars, reduced, mask=64, repeat_time=8, dst_rep_stride=1, src_blk_stride=1,
                                 src_rep_stride=8, order=asc.ReduceOrder.ORDER_ONLY_VALUE)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
        else:
            asc.adds(reduced, buf, 0.0, 64, 8, asc.UnaryRepeatParams(1, 1, 8, stride))
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            for stripe in asc.range(64, cols, 64):
                asc.max(reduced, reduced, buf[stripe:], 64, 8, fold)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.whole_reduce_max(
                scalars,
                reduced,
                mask=64,
                repeat_time=8,
                dst_rep_stride=1,
                src_blk_stride=1,
                src_rep_stride=8,
                order=asc.ReduceOrder.ORDER_ONLY_VALUE,
            )
            asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.brcb(next_max, scalars, 1, asc.BrcbRepeatParams(1, 8))
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        if inner > 0:
            asc.max(next_max, maxima[first * 8:], next_max, count=64)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.sub(factor, maxima[first * 8:], next_max, count=64)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.exp(factor, factor, count=64)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.mul(sums[first * 8:], sums[first * 8:], factor, count=64)
            asc.adds(factor_out[first * 8:], factor, 0.0, count=64)
        asc.adds(maxima[first * 8:], next_max, 0.0, count=64)
        for stripe in asc.range(0, cols, 64):
            asc.sub(buf[stripe:], buf[stripe:], next_max, 64, 8, broadcast)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.exp(buf, buf, count=8 * cols)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(prob[off:], buf, asc.RoundMode.CAST_RINT, count=8 * cols)
        if cols == 512:
            asc.block_reduce_sum(reduced, buf, 64, 64, 1, 1, 8)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.whole_reduce_sum(scalars, reduced, mask=64, repeat_time=8, dst_rep_stride=1, src_blk_stride=1,
                                 src_rep_stride=8)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
        else:
            asc.adds(reduced, buf, 0.0, 64, 8, asc.UnaryRepeatParams(1, 1, 8, stride))
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            for stripe in asc.range(64, cols, 64):
                asc.add(reduced, reduced, buf[stripe:], 64, 8, fold)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.whole_reduce_sum(scalars, reduced, mask=64, repeat_time=8, dst_rep_stride=1, src_blk_stride=1,
                                 src_rep_stride=8)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.brcb(factor, scalars, 1, asc.BrcbRepeatParams(1, 8))
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        if inner > 0:
            asc.add(sums[first * 8:], sums[first * 8:], factor, count=64)
        else:
            asc.adds(sums[first * 8:], factor, 0.0, count=64)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
