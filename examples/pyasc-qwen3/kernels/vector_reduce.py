# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""One partial per 64 FP32 lanes; mask the last group within the hardware instruction."""
import asc


@asc.jit
def reduce_groups(dst, src, mask, repeats, maximum: asc.ConstExpr[bool]):
    # Strides (1, 1, 8): dst_rep_stride=1 fp32 (4 B), src_blk_stride=1 block (32 B), src_rep_stride=8 blocks (256 B).
    if maximum:
        asc.whole_reduce_max(dst, src, mask, repeats, 1, 1, 8, order=asc.ReduceOrder.ORDER_ONLY_VALUE)
    else:
        asc.whole_reduce_sum(dst, src, mask, repeats, 1, 1, 8)


@asc.jit
def merge_partials(dst, left, right, maximum: asc.ConstExpr[bool]):
    if maximum:
        asc.max(dst, left, right, count=1)
    else:
        asc.add(dst, left, right, count=1)


@asc.jit
def reduce_row(dst, src, scratch, count, maximum: asc.ConstExpr[bool]):
    # 64 fp32 lanes = 1 repeat (256 B). scratch requires >=152 fp32 (608 B):
    # [0..128) group partials (full <= 128, count <= 8255), plus 32 B-aligned slots [128..136) first 64,
    # [136..144) remaining 64..full, and [144..152) tail (<64).
    if count <= 64:
        reduce_groups(dst, src, count, 1, maximum)
    else:
        full = count // 64
        tail = count % 64
        reduce_groups(scratch, src, 64, full, maximum)
        if tail:
            reduce_groups(scratch[144:], src[full * 64:], tail, 1, maximum)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        if full <= 64:
            reduce_groups(dst, scratch, full, 1, maximum)
        else:
            reduce_groups(scratch[128:], scratch, 64, 1, maximum)
            reduce_groups(scratch[136:], scratch[64:], full - 64, 1, maximum)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            merge_partials(dst, scratch[128:], scratch[136:], maximum)
        if tail:
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            merge_partials(dst, dst, scratch[144:], maximum)
