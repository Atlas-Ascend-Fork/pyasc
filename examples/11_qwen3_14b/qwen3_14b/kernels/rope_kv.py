# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""HF rotary constants and joined Q/K normalization with paged KV writes."""
import asc
import asc.lib.runtime as rt
import asc.runtime.config as config
import torch

from qwen3_14b.config import HF_MAX_CONTEXT
from qwen3_14b.kernels.launch import launch

# Match the 910B BF16 table rounding with a ninth-degree odd polynomial.
_SIN = (2.604926501e-6, -0.0001980894471, 0.008333049340, -0.1666665792, 1.0)


@asc.jit
def _sine(out, angles, phase: asc.ConstExpr[float], half: asc.ConstExpr[int]):
    cycles = asc.LocalTensor(asc.int32, asc.TPosition.VECCALC, half * 16, half)
    multiple = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, half * 20, half)
    sign = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, half * 24, half)
    tmp = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, half * 28, half)
    residual = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, half * 32, half)
    square = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, half * 36, half)
    # cos(x) = sin(x + pi/2). Add the phase in units of pi before rounding
    # so that large x cannot lose the phase in a direct FP32 addition.
    asc.muls(tmp, angles, 0.3183098861837907, count=half)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    if phase != 0.0:
        asc.adds(tmp, tmp, phase, count=half)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(cycles, tmp, asc.RoundMode.CAST_RINT, count=half)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(multiple, cycles, asc.RoundMode.CAST_NONE, count=half)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.muls(tmp, multiple, 0.5, count=half)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(cycles, tmp, asc.RoundMode.CAST_RINT, count=half)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(tmp, cycles, asc.RoundMode.CAST_NONE, count=half)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.muls(tmp, tmp, 2.0, count=half)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.sub(sign, multiple, tmp, count=half)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(sign, sign, sign, count=half)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.muls(sign, sign, -2.0, count=half)
    asc.muls(tmp, multiple, 3.140625, count=half)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.adds(sign, sign, 1.0, count=half)
    asc.sub(residual, angles, tmp, count=half)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    # Reduce x - k*pi before adding the split cosine phase. Preserve the
    # FP32 rounding after each operation, including at BF16 midpoints.
    for part in asc.static_range(3):
        asc.muls(tmp, multiple, (0.0009670257568359375, 6.277114152908325e-7, 1.2164491636212915e-10)[part], count=half)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.sub(residual, residual, tmp, count=half)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        if phase != 0.0 and part == 0:
            asc.adds(residual, residual, 1.5707963705062866, count=half)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
    if phase != 0.0:
        asc.muls(tmp, multiple, -1.029062320052998e-13, count=half)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.sub(residual, residual, tmp, count=half)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.adds(residual, residual, -4.371139000189375e-8, count=half)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(square, residual, residual, count=half)
    asc.duplicate(out, _SIN[0], count=half)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    for index in asc.static_range(1, 5):
        asc.mul(out, out, square, count=half)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.adds(out, out, _SIN[index], count=half)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(out, out, residual, count=half)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(out, out, sign, count=half)
    asc.pipe_barrier(asc.PipeID.PIPE_V)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, insert_sync=False, auto_sync=False)
def _hf_rope_tables_kernel(inverse: asc.GlobalAddress, cosine: asc.GlobalAddress, sine: asc.GlobalAddress, rows: int,
                           half: asc.ConstExpr[int]):
    freq_gm, cos_gm, sin_gm = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    freq_gm.set_global_buffer(inverse)
    cos_gm.set_global_buffer(cosine)
    sin_gm.set_global_buffer(sine)
    freq = asc.LocalTensor(asc.float32, asc.TPosition.VECIN, 0, half)
    angles = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, half * 4, half)
    co = asc.LocalTensor(asc.float32, asc.TPosition.VECOUT, half * 8, half)
    si = asc.LocalTensor(asc.float32, asc.TPosition.VECOUT, half * 12, half)
    asc.data_copy(freq, freq_gm, count=half)
    asc.set_flag(asc.HardEvent.MTE2_V)
    asc.wait_flag(asc.HardEvent.MTE2_V)
    for row in asc.range(asc.get_block_idx(), rows, asc.get_block_num()):
        asc.muls(angles, freq, row.cast(asc.float32), count=half)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        _sine(co, angles, 0.5, half)
        _sine(si, angles, 0.0, half)
        asc.set_flag(asc.HardEvent.V_MTE3)
        asc.wait_flag(asc.HardEvent.V_MTE3)
        asc.data_copy(cos_gm[row * half * 2:], co, count=half)
        asc.data_copy(cos_gm[row * half * 2 + half:], co, count=half)
        asc.data_copy(sin_gm[row * half * 2:], si, count=half)
        asc.data_copy(sin_gm[row * half * 2 + half:], si, count=half)
        asc.set_flag(asc.HardEvent.MTE3_V)
        asc.wait_flag(asc.HardEvent.MTE3_V)


def prepare_hf_tables_npu(inverse, rows, device):
    device = torch.device(device)
    if inverse.device.type != 'cpu' or inverse.dtype != torch.float32 or inverse.ndim != 1:
        raise ValueError('HF RoPE frequencies must be a CPU FP32 vector')
    half = inverse.numel()
    if device.type != 'npu' or not 1 <= rows <= HF_MAX_CONTEXT or half != 64:
        raise ValueError(f'NPU HF RoPE requires D128 and context length in [1,{HF_MAX_CONTEXT}]')
    device_index = torch.npu.current_device() if device.index is None else device.index
    if rt.current_device() != device_index:
        raise ValueError('RoPE device must match the active PyAsc runtime device')
    frequencies = inverse.to(device)
    cosine = torch.empty((rows, 2 * half), dtype=torch.float32, device=device)
    sine = torch.empty_like(cosine)
    launch(_hf_rope_tables_kernel, min(32, rows), device, frequencies, cosine, sine, rows, half)
    return cosine, sine


@asc.jit
def _store_heads(cache, heads, slot: int, head_major: asc.ConstExpr[bool]):
    if head_major:
        # Eight 128-element BF16 heads; DMA strides count 32-byte blocks.
        offset = (slot // 128 * 1024 + slot % 128) * 128
        asc.data_copy(cache[offset:], heads, asc.DataCopyParams(8, 8, 0, 1016))
    else:
        asc.data_copy(cache[slot * 1024:], heads, count=1024)


@asc.jit
def _head_norm_rope(x: asc.GlobalAddress, gamma: asc.GlobalAddress, cos: asc.GlobalAddress, sin: asc.GlobalAddress,
                    positions: asc.GlobalAddress, out: asc.GlobalAddress, tokens: int, heads: asc.ConstExpr[int],
                    levels: asc.ConstExpr[int], eps: asc.ConstExpr[float], store: asc.ConstExpr[bool],
                    values: asc.GlobalAddress, value_cache: asc.GlobalAddress, slots: asc.GlobalAddress,
                    indices: asc.GlobalAddress, original_rows: int, capacity: int, first_group: int, groups: int,
                    row_stride: asc.ConstExpr[int], head_major: asc.ConstExpr[bool]):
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
    for group in asc.range(first_group, tokens * heads // 8, groups):
        row = group // (heads // 8)
        group_start = group * 1024
        if row_stride != heads * 128:
            group_start = row * row_stride + group % (heads // 8) * 1024
        pos = position_gm.get_value(row)
        if pos >= 0 and pos < levels:
            asc.data_copy(raw, input_gm[group_start:], count=1024)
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
            original = index_gm.get_value(group)
            if original >= 0 and original < original_rows:
                slot = slot_gm.get_value(original)
                if slot >= 0 and slot < capacity:
                    asc.data_copy(value_tile, value_gm[row * row_stride:], count=1024)
                    asc.set_flag(asc.HardEvent.MTE2_MTE3)
                    asc.wait_flag(asc.HardEvent.MTE2_MTE3)
                    _store_heads(output_gm, raw, slot, head_major)
                    _store_heads(cache_gm, value_tile, slot, head_major)
        else:
            asc.data_copy(output_gm[group * 1024:], raw, count=1024)
        asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, insert_sync=False, auto_sync=False)
def joined_norm_rope_store(packed: asc.GlobalAddress, qnorm: asc.GlobalAddress, knorm: asc.GlobalAddress,
                           cos: asc.GlobalAddress, sin: asc.GlobalAddress, pos: asc.GlobalAddress,
                           query: asc.GlobalAddress, keys: asc.GlobalAddress, values: asc.GlobalAddress,
                           slots: asc.GlobalAddress, indices: asc.GlobalAddress, tokens: int,
                           levels: asc.ConstExpr[int], eps: asc.ConstExpr[float], original_rows: int, capacity: int,
                           key_blocks: int, head_major: asc.ConstExpr[bool] = False):
    block = asc.get_block_idx()
    if block < key_blocks:
        _head_norm_rope(packed + 5120, knorm, cos, sin, pos, keys, tokens, 8, levels, eps, True, packed + 6144, values,
                        slots, indices, original_rows, capacity, block, key_blocks, 7168, head_major)
    else:
        _head_norm_rope(packed, qnorm, cos, sin, pos, query, tokens, 40, levels, eps, False, packed, query, slots,
                        indices, original_rows, capacity, block - key_blocks,
                        asc.get_block_num() - key_blocks, 7168, False)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True, insert_sync=False, auto_sync=False)
def joined_row_norm_rope_store(packed: asc.GlobalAddress, qnorm: asc.GlobalAddress, knorm: asc.GlobalAddress,
                               cos: asc.GlobalAddress, sin: asc.GlobalAddress, positions: asc.GlobalAddress,
                               query: asc.GlobalAddress, keys: asc.GlobalAddress, values: asc.GlobalAddress,
                               slots: asc.GlobalAddress, indices: asc.GlobalAddress, rows: int,
                               levels: asc.ConstExpr[int], eps: asc.ConstExpr[float], original_rows: int, capacity: int,
                               head_major: asc.ConstExpr[bool] = False):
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
                _store_heads(key_cache_gm, raw[5120:], physical, head_major)
                _store_heads(value_cache_gm, raw[6144:], physical, head_major)
        asc.pipe_barrier(asc.PipeID.PIPE_ALL)
