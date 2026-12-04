# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""BF16 head normalization and rotary embedding for the Qwen3 128-wide heads."""
import asc
import asc.runtime.config as config


@asc.jit
def _head_norm_rope(x: asc.GlobalAddress, gamma: asc.GlobalAddress, cos: asc.GlobalAddress, sin: asc.GlobalAddress,
                    positions: asc.GlobalAddress, out: asc.GlobalAddress, tokens: int, heads: asc.ConstExpr[int],
                    levels: asc.ConstExpr[int], eps: asc.ConstExpr[float], store: asc.ConstExpr[bool],
                    values: asc.GlobalAddress, value_cache: asc.GlobalAddress, slots: asc.GlobalAddress,
                    indices: asc.GlobalAddress, original_rows: int, capacity: int):
    input_gm, gamma_gm, cos_gm = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    sin_gm, position_gm, output_gm = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    input_gm.set_global_buffer(x)
    gamma_gm.set_global_buffer(gamma)
    cos_gm.set_global_buffer(cos)
    sin_gm.set_global_buffer(sin)
    position_gm.set_global_buffer(positions)
    output_gm.set_global_buffer(out)
    # One task handles eight adjacent heads (1024 values) of a single token.
    raw = asc.LocalTensor(asc.bfloat16, asc.TPosition.VECCALC, 0, 1024)
    source = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 2048, 1024)
    products = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 6144, 1024)
    rotated = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 10240, 1024)
    weight = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 14336, 128)
    cosine = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 14848, 128)
    sine = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 15360, 128)
    sums = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 15872, 8)
    ones = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 15904, 8)
    inverse = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 15936, 8)
    broadcast = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 15968, 64)
    table_bf = asc.LocalTensor(asc.bfloat16, asc.TPosition.VECCALC, 16224, 256)
    # Fold the two 64-value halves before the same whole-vector reduction as RMSNorm.
    halves = asc.BinaryRepeatParams(1, 1, 1, 8, 16, 16)
    scales = asc.BinaryRepeatParams(1, 1, 0, 16, 16, 1)
    shared = asc.BinaryRepeatParams(1, 1, 1, 16, 16, 0)
    asc.data_copy(weight, gamma_gm, count=128)
    asc.set_flag(asc.HardEvent.MTE2_V)
    asc.wait_flag(asc.HardEvent.MTE2_V)
    asc.cast(table_bf, weight, asc.RoundMode.CAST_RINT, count=128)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(weight, table_bf, asc.RoundMode.CAST_NONE, count=128)
    asc.duplicate(ones, 1.0, count=8)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, position_gm)
    value_gm, cache_gm = asc.GlobalTensor(), asc.GlobalTensor()
    slot_gm, index_gm = asc.GlobalTensor(), asc.GlobalTensor()
    value_tile = asc.LocalTensor(asc.bfloat16, asc.TPosition.VECCALC, 16896, 1024)
    if store:
        value_gm.set_global_buffer(values)
        cache_gm.set_global_buffer(value_cache)
        slot_gm.set_global_buffer(slots)
        index_gm.set_global_buffer(indices)
        asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, slot_gm)
        asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, index_gm)
    for group in asc.range(asc.get_block_idx(), tokens * heads // 8, asc.get_block_num()):
        pos = position_gm.get_value(group // (heads // 8))
        if pos >= 0 and pos < levels:
            asc.data_copy(raw, input_gm[group * 1024:], count=1024)
            asc.data_copy(cosine, cos_gm[pos * 128:], count=128)
            asc.data_copy(sine, sin_gm[pos * 128:], count=128)
            asc.set_flag(asc.HardEvent.MTE2_V)
            asc.wait_flag(asc.HardEvent.MTE2_V)
            asc.cast(source, raw, asc.RoundMode.CAST_NONE, count=1024)
            asc.cast(table_bf, cosine, asc.RoundMode.CAST_RINT, count=128)
            asc.cast(table_bf[128:], sine, asc.RoundMode.CAST_RINT, count=128)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.cast(cosine, table_bf, asc.RoundMode.CAST_NONE, count=128)
            asc.cast(sine, table_bf[128:], asc.RoundMode.CAST_NONE, count=128)
            asc.mul(products, source, source, count=1024)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.add(rotated, products, products[64:], 64, 8, halves)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.whole_reduce_sum(sums, rotated, mask=64, repeat_time=8, dst_rep_stride=1, src_blk_stride=1,
                                 src_rep_stride=8)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.muls(sums, sums, 1.0 / 128, count=8)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.adds(sums, sums, eps, count=8)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.sqrt(sums, sums, count=8)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.div(inverse, ones, sums, count=8)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.brcb(broadcast, inverse, 1, asc.BrcbRepeatParams(1, 8))
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.mul(products, source, broadcast, 64, 8, scales)
            asc.mul(products[64:], source[64:], broadcast, 64, 8, scales)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.cast(raw, products, asc.RoundMode.CAST_RINT, count=1024)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.cast(source, raw, asc.RoundMode.CAST_NONE, count=1024)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            # BF16 rounds after normalization, multiplication by gamma, and each RoPE product.
            asc.mul(products, source, weight, 64, 8, shared)
            asc.mul(products[64:], source[64:], weight[64:], 64, 8, shared)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.cast(raw, products, asc.RoundMode.CAST_RINT, count=1024)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.cast(source, raw, asc.RoundMode.CAST_NONE, count=1024)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.mul(products, source, cosine, 64, 8, shared)
            asc.mul(products[64:], source[64:], cosine[64:], 64, 8, shared)
            asc.mul(rotated, source[64:], sine, 64, 8, shared)
            asc.mul(rotated[64:], source, sine[64:], 64, 8, shared)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            unary = asc.UnaryRepeatParams(1, 1, 16, 16)
            asc.muls(rotated, rotated, -1.0, 64, 8, unary)
            asc.cast(raw, products, asc.RoundMode.CAST_RINT, count=1024)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.cast(source, raw, asc.RoundMode.CAST_NONE, count=1024)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.cast(raw, rotated, asc.RoundMode.CAST_RINT, count=1024)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.cast(rotated, raw, asc.RoundMode.CAST_NONE, count=1024)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.add(source, source, rotated, count=1024)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.cast(raw, source, asc.RoundMode.CAST_RINT, count=1024)
        else:
            asc.duplicate(raw, 0.0, count=1024)
        asc.set_flag(asc.HardEvent.V_MTE3)
        asc.wait_flag(asc.HardEvent.V_MTE3)
        if store:
            # For K, the eight heads of each token exactly fill one BSND slot.
            original = index_gm.get_value(group)
            if original >= 0 and original < original_rows:
                slot = slot_gm.get_value(original)
                if slot >= 0 and slot < capacity:
                    asc.data_copy(value_tile, value_gm[group * 1024:], count=1024)
                    asc.set_flag(asc.HardEvent.MTE2_MTE3)
                    asc.wait_flag(asc.HardEvent.MTE2_MTE3)
                    asc.data_copy(output_gm[slot * 1024:], raw, count=1024)
                    asc.data_copy(cache_gm[slot * 1024:], value_tile, count=1024)
        else:
            asc.data_copy(output_gm[group * 1024:], raw, count=1024)
        asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, insert_sync=False, auto_sync=False)
def head_norm_rope_kernel(x: asc.GlobalAddress, gamma: asc.GlobalAddress, cos: asc.GlobalAddress,
                          sin: asc.GlobalAddress, positions: asc.GlobalAddress, out: asc.GlobalAddress, tokens: int,
                          heads: asc.ConstExpr[int], levels: asc.ConstExpr[int], eps: asc.ConstExpr[float]):
    _head_norm_rope(x, gamma, cos, sin, positions, out, tokens, heads, levels, eps, False, x, out, positions, positions,
                    0, 0)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, insert_sync=False, auto_sync=False)
def key_norm_rope_store_kernel(x: asc.GlobalAddress, gamma: asc.GlobalAddress, cos: asc.GlobalAddress,
                               sin: asc.GlobalAddress, positions: asc.GlobalAddress, key_cache: asc.GlobalAddress,
                               tokens: int, levels: asc.ConstExpr[int], eps: asc.ConstExpr[float],
                               values: asc.GlobalAddress, value_cache: asc.GlobalAddress, slots: asc.GlobalAddress,
                               indices: asc.GlobalAddress, original_rows: int, capacity: int):
    _head_norm_rope(x, gamma, cos, sin, positions, key_cache, tokens, 8, levels, eps, True, values, value_cache, slots,
                    indices, original_rows, capacity)
