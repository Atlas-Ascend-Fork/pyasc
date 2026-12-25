# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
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
    # A1 holds [128, step] BF16 in NZ (8 row-groups of 16 rows x step//16 cols of 16, 16x16 = 256 elems/fractal).
    # LoadData2DParams: start=0, repeat=step//16, src_stride=8 fractals, sid=0, dst_gap=0, transpose=False, mode=0.
    for group in asc.static_range(8):
        asc.load_data(a2[group * step * 16:], a1[group * 256:], asc.LoadData2DParams(0, step // 16, 8, 0, 0, False, 0))


@asc.jit
def qk_columns(a2, right, dest, rows, cols, start, b1, b2, co, width: asc.ConstExpr[int]):
    # Load K [width, 128] BF16 -> NZ B1 (nd_num=1, n=width, d=128, src_nd_stride=0, src_d=128, c0_stride=width,
    # n_stride=1, dst_nd_stride=0); then copy width*128/256 = width//2 contiguous 16x16 fractals to L0B (no transpose).
    asc.data_copy(b1, right[start * 128:], asc.Nd2NzParams(1, width, 128, 0, 128, width, 1, 0))
    asc.set_flag(asc.HardEvent.MTE2_MTE1, 3)
    asc.wait_flag(asc.HardEvent.MTE2_MTE1, 3)
    # LoadData2DParams: start=0, repeat=width//2, src_stride=1, sid=0, dst_gap=0, transpose=False, addr_mode=0.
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
    # Load P [rows, step] (src_d=depth, c0_stride=128) and V [step, 128] (src_d=128, c0_stride=step) BF16 -> NZ L1.
    # Nd2NzParams: (nd_num=1, n_value, d_value, src_nd_matrix_stride=0, src_d_value, dst_nz_c0_stride, 1, 0).
    asc.data_copy(a1, left[start:], asc.Nd2NzParams(1, rows, step, 0, depth, 128, 1, 0))
    asc.data_copy(b1, right[start * 128:], asc.Nd2NzParams(1, step, 128, 0, 128, step, 1, 0))
    asc.set_flag(asc.HardEvent.MTE2_MTE1, 3)
    asc.wait_flag(asc.HardEvent.MTE2_MTE1, 3)
    copy_a_l0(a2, a1, step)
    # V is [step, 128] NZ (8 N-stripes of step//16 fractals of 256 BF16). Transpose each 16x16 fractal into L0B
    # (8 * 256 = 2048 BF16 per K-group); LoadData2DParams: start=0, repeat=8, src_stride=step//16, transpose=True.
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
    # Cube SRAM layout (BF16 = 2 B, FP32 = 4 B):
    #   L1: A1 [0, 32 KiB) = 16384 BF16 (128x128); B1 [64 KiB, 128 KiB) at byte 65536 = 32768 BF16 (256x128).
    #   L0: A2 = 16384 BF16 (32 KiB); B2 = 32768 BF16 (64 KiB); CO1 = 32768 FP32 (128 KiB, 128x256).
    a1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A1, 0, 16384)
    b1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B1, 65536, 32768)
    a2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A2, 0, 16384)
    b2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B2, 0, 32768)
    co = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 0, 32768)
    if pv:
        # Step PV along depth in 128-token chunks, plus a 64-token tail (depth is 64-aligned).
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
        # Nd2NzParams: nd_num=1, n=rows, d=128, src_nd_stride=0, src_d=128, dst_nz_c0_stride=128, n_stride=1, 0.
        asc.data_copy(a1, left, asc.Nd2NzParams(1, rows, 128, 0, 128, 128, 1, 0))
        asc.set_flag(asc.HardEvent.MTE2_MTE1, 3)
        asc.wait_flag(asc.HardEvent.MTE2_MTE1, 3)
        copy_a_l0(a2, a1, 128)
        # Sweep QK columns in 256-, 128-, and 64-column chunks to fit B1/B2/CO1 (columns is 64-aligned).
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
    # Workspace UB layout (2592 B used inside 4096 B SOFTMAX_TMP_BYTES; FP32 = 4 B):
    #   reduced [0:512] (2048 B), scalars [512:520] (32 B), next_max [520:584] (256 B), factor [584:648] (256 B).
    reduced = workspace.reinterpret_cast(asc.float32)
    scalars = reduced[512:]
    next_max = scalars[8:]
    factor = next_max[64:]
    # Row stride in 32 B UB blocks (8 FP32/block); 1 vector repeat = 64 FP32 = 8 blocks.
    stride = cols // 8
    # BinaryRepeatParams: (dst_blk, src0_blk, src1_blk, dst_rep, src0_rep, src1_rep).
    fold = asc.BinaryRepeatParams(1, 1, 1, 8, 8, stride)
    broadcast = asc.BinaryRepeatParams(1, 1, 0, stride, stride, 1)
    for first in asc.range(0, rows, 8):
        off = first * cols
        buf = score[off:]
        if cols == 512:
            # 8 rows * 512 cols / 64 = 64 repeats (mask=64, dst_rep=1, src_blk=1, src_rep=8) -> 8 rows x 64 partials.
            asc.block_reduce_max(reduced, buf, 64, 64, 1, 1, 8)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.whole_reduce_max(scalars, reduced, mask=64, repeat_time=8, dst_rep_stride=1, src_blk_stride=1,
                                 src_rep_stride=8, order=asc.ReduceOrder.ORDER_ONLY_VALUE)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
        else:
            # UnaryRepeatParams: dst_blk=1, src_blk=1, dst_rep=8, src_rep=stride (copy first 64 FP32/row).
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
        # Broadcast 8 row scalars to 8 x 8 FP32 blocks (repeat=1, BrcbRepeatParams: dst_blk=1, dst_rep=8).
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
            # 8 rows * 512 cols / 64 = 64 repeats (mask=64, dst_rep=1, src_blk=1, src_rep=8) -> 8 rows x 64 partials.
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
