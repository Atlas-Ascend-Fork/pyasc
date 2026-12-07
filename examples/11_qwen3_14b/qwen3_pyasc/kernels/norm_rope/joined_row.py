# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Normalize and rotate one complete Qwen3-14B Q/K row and commit its paged K/V."""
import asc
from asc.runtime.config import KernelType


@asc.jit(kernel_type=KernelType.AIV_ONLY, omit_ffts_address=True, insert_sync=False, auto_sync=False)
def joined_row_norm_rope_store(packed: asc.GlobalAddress, qnorm: asc.GlobalAddress, knorm: asc.GlobalAddress,
                               cos: asc.GlobalAddress, sin: asc.GlobalAddress, positions: asc.GlobalAddress,
                               query: asc.GlobalAddress, keys: asc.GlobalAddress, values: asc.GlobalAddress,
                               slots: asc.GlobalAddress, indices: asc.GlobalAddress, rows: int,
                               levels: asc.ConstExpr[int], eps: asc.ConstExpr[float], original_rows: int,
                               capacity: int):
    packed_gm, query_gm, key_cache_gm, value_cache_gm = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(
    ), asc.GlobalTensor()
    query_weight_gm, key_weight_gm, cosine_gm, sine_gm = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(
    ), asc.GlobalTensor()
    position_gm, slot_gm, owners = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    packed_gm.set_global_buffer(packed)
    query_gm.set_global_buffer(query)
    key_cache_gm.set_global_buffer(keys)
    value_cache_gm.set_global_buffer(values)
    query_weight_gm.set_global_buffer(qnorm)
    key_weight_gm.set_global_buffer(knorm)
    cosine_gm.set_global_buffer(cos)
    sine_gm.set_global_buffer(sin)
    position_gm.set_global_buffer(positions)
    slot_gm.set_global_buffer(slots)
    owners.set_global_buffer(indices)
    raw = asc.LocalTensor(asc.bfloat16, asc.TPosition.VECCALC, 0, 7168)
    source = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 14336, 6144)
    products = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 38912, 6144)
    rotated = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 63488, 6144)
    query_weight = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 88064, 128)
    key_weight = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 88576, 128)
    cosine = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 89088, 128)
    sine = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 89600, 128)
    sums = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 90112, 48)
    inverse = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 90304, 48)
    ones = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 90496, 48)
    broadcast = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 90688, 384)
    small = asc.LocalTensor(asc.bfloat16, asc.TPosition.VECCALC, 92224, 256)
    halves = asc.BinaryRepeatParams(1, 1, 1, 8, 16, 16)
    scales = asc.BinaryRepeatParams(1, 1, 0, 16, 16, 1)
    shared = asc.BinaryRepeatParams(1, 1, 1, 16, 16, 0)
    asc.data_copy(query_weight, query_weight_gm, count=128)
    asc.data_copy(key_weight, key_weight_gm, count=128)
    asc.set_flag(asc.HardEvent.MTE2_V)
    asc.wait_flag(asc.HardEvent.MTE2_V)
    asc.cast(small, query_weight, asc.RoundMode.CAST_RINT, count=128)
    asc.cast(small[128:], key_weight, asc.RoundMode.CAST_RINT, count=128)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(query_weight, small, asc.RoundMode.CAST_NONE, count=128)
    asc.cast(key_weight, small[128:], asc.RoundMode.CAST_NONE, count=128)
    asc.duplicate(ones, 1.0, count=48)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, position_gm)
    asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, slot_gm)
    asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, owners)
    for row in asc.range(asc.get_block_idx(), rows, asc.get_block_num()):
        pos = position_gm.get_value(row)
        asc.data_copy(raw, packed_gm[row * 7168:], count=7168)
        if pos >= 0 and pos < levels:
            asc.data_copy(cosine, cosine_gm[pos * 128:], count=128)
            asc.data_copy(sine, sine_gm[pos * 128:], count=128)
            asc.set_flag(asc.HardEvent.MTE2_V)
            asc.wait_flag(asc.HardEvent.MTE2_V)
            asc.cast(source, raw, asc.RoundMode.CAST_NONE, count=6144)
            asc.cast(small, cosine, asc.RoundMode.CAST_RINT, count=128)
            asc.cast(small[128:], sine, asc.RoundMode.CAST_RINT, count=128)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.cast(cosine, small, asc.RoundMode.CAST_NONE, count=128)
            asc.cast(sine, small[128:], asc.RoundMode.CAST_NONE, count=128)
            asc.mul(products, source, source, count=6144)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.add(rotated, products, products[64:], 64, 48, halves)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.whole_reduce_sum(sums, rotated, mask=64, repeat_time=48, dst_rep_stride=1, src_blk_stride=1,
                                 src_rep_stride=8)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.muls(sums, sums, 1.0 / 128, count=48)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.adds(sums, sums, eps, count=48)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.sqrt(sums, sums, count=48)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.div(inverse, ones, sums, count=48)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.brcb(broadcast, inverse, 6, asc.BrcbRepeatParams(1, 8))
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.mul(products, source, broadcast, 64, 48, scales)
            asc.mul(products[64:], source[64:], broadcast, 64, 48, scales)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.cast(raw, products, asc.RoundMode.CAST_RINT, count=6144)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.cast(source, raw, asc.RoundMode.CAST_NONE, count=6144)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            # BF16 rounds after normalization, multiplication by gamma, and each RoPE product.
            for half in asc.static_range(2):
                asc.mul(products[half * 64:], source[half * 64:], query_weight[half * 64:], 64, 40, shared)
                asc.mul(products[5120 + half * 64:], source[5120 + half * 64:], key_weight[half * 64:], 64, 8, shared)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.cast(raw, products, asc.RoundMode.CAST_RINT, count=6144)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.cast(source, raw, asc.RoundMode.CAST_NONE, count=6144)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.mul(products, source, cosine, 64, 48, shared)
            asc.mul(products[64:], source[64:], cosine[64:], 64, 48, shared)
            asc.mul(rotated, source[64:], sine, 64, 48, shared)
            asc.mul(rotated[64:], source, sine[64:], 64, 48, shared)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            unary = asc.UnaryRepeatParams(1, 1, 16, 16)
            asc.muls(rotated, rotated, -1.0, 64, 48, unary)
            asc.cast(raw, products, asc.RoundMode.CAST_RINT, count=6144)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.cast(source, raw, asc.RoundMode.CAST_NONE, count=6144)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.cast(raw, rotated, asc.RoundMode.CAST_RINT, count=6144)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.cast(rotated, raw, asc.RoundMode.CAST_NONE, count=6144)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.add(source, source, rotated, count=6144)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.cast(raw, source, asc.RoundMode.CAST_RINT, count=6144)
        else:
            asc.set_flag(asc.HardEvent.MTE2_V)
            asc.wait_flag(asc.HardEvent.MTE2_V)
            asc.duplicate(raw, 0.0, count=6144)
        asc.set_flag(asc.HardEvent.V_MTE3)
        asc.wait_flag(asc.HardEvent.V_MTE3)
        asc.data_copy(query_gm[row * 5120:], raw, count=5120)
        owner = owners.get_value(row)
        if owner >= 0 and owner < original_rows:
            physical = slot_gm.get_value(owner)
            if physical >= 0 and physical < capacity:
                asc.data_copy(key_cache_gm[physical * 1024:], raw[5120:], count=1024)
                asc.data_copy(value_cache_gm[physical * 1024:], raw[6144:], count=1024)
        asc.pipe_barrier(asc.PipeID.PIPE_ALL)
