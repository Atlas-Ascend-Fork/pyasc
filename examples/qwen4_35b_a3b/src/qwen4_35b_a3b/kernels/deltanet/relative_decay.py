# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Apply the chunk-relative FP32 decay to DeltaNet's two Gram matrices."""
from functools import lru_cache

import asc
import torch
from asc.runtime import config

from .chunk_layout import transpose_indices
from ..runtime.launch import launch


@lru_cache(maxsize=4)
def _causal_bits(device):
    # One bit per key. Row r keeps keys 0 through r, inclusive.
    packed = b"".join(((1 << (row + 1)) - 1).to_bytes(8, "little") for row in range(64))
    return torch.tensor(list(packed), dtype=torch.uint8).to(device)


_NEGATIVE_INFINITY = float("-inf")


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _scale_pair(system: asc.GlobalAddress, attention: asc.GlobalAddress, decay: asc.GlobalAddress,
                mask: asc.GlobalAddress, permutation: asc.GlobalAddress, transpose_system: asc.ConstExpr[bool]):
    matrix = asc.get_block_idx()
    s, a, g, bits = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    s.set_global_buffer(system + matrix * 4096)
    a.set_global_buffer(attention + matrix * 4096)
    g.set_global_buffer(decay + matrix * 64)
    bits.set_global_buffer(mask)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (84736 B with transpose, 68352 B otherwise; 64x64 chunk = 4096 fp32):
    #   fp32 lhs/rhs/factor/negative (4x4096), columns(64), rows(512); u8 visible[67840:] (512 B);
    #   optional u32 offsets[17088:] (4096 transpose indices).
    pipe.init_buffer(buf, 84736 if transpose_system else 68352)
    lhs = buf.get(asc.float32)
    rhs, factor, negative = lhs[4096:], lhs[8192:], lhs[12288:]
    columns, rows = lhs[16384:], lhs[16448:]
    visible = buf.get(asc.uint8)[67840:]
    if transpose_system:
        order = asc.GlobalTensor()
        order.set_global_buffer(permutation)
        offsets = buf.get(asc.uint32)[17088:]
        asc.data_copy(offsets, order, count=4096)
    asc.data_copy(lhs, s, count=4096)
    asc.data_copy(rhs, a, count=4096)
    asc.data_copy(columns, g, count=64)
    asc.data_copy(visible, bits, count=512)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    # Expand the 64 query values to one 32-byte block each. The subtraction
    # repeats each block across a row while rereading the same 64 key values.
    asc.brcb(rows, columns, repeat_times=8, repeat_params=asc.BrcbRepeatParams(1, 8))
    asc.duplicate(negative, _NEGATIVE_INFINITY, count=4096)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.sub(factor, rows, columns, mask=64, repeat_times=64, repeat_params=asc.BinaryRepeatParams(1, 0, 1, 8, 1, 0))
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.select(factor, visible, factor, negative, asc.SelMode.VSEL_TENSOR_TENSOR_MODE, count=4096)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.exp(factor, factor, count=4096)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.mul(lhs, lhs, factor, count=4096)
    asc.mul(rhs, rhs, factor, count=4096)
    if transpose_system:
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.gather(factor, lhs, offsets, 0, count=4096)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    if transpose_system:
        asc.data_copy(s, factor, count=4096)
    else:
        asc.data_copy(s, lhs, count=4096)
    asc.data_copy(a, rhs, count=4096)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _scale_pair_persistent(system: asc.GlobalAddress, attention: asc.GlobalAddress, decay: asc.GlobalAddress,
                           mask: asc.GlobalAddress, permutation: asc.GlobalAddress, count: int,
                           transpose_system: asc.ConstExpr[bool]):
    s, a, g, bits = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    bits.set_global_buffer(mask)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (155648 B with transpose, 106496 B otherwise; 64x64 chunk matrices = 4096 fp32):
    #   [0..100864 B) fp32 (25216 elems): negative(4096), factor(4096), rows(512), ping-pong lhs/rhs(2x8192),
    #                                     ping-pong cols(128)
    #   [100864..101376 B) u8 visible (512 B = 4096 causal mask bits)
    #   optional transpose: out_s at fp32[25344..] (2x4096 fp32), offsets at u32[33536..] (4096 u32).
    pipe.init_buffer(buf, 155648 if transpose_system else 106496)
    negative = buf.get(asc.float32)
    factor = negative[4096:]
    rows = factor[4096:]
    lhs = rows[512:]
    rhs = lhs[8192:]
    cols = rhs[8192:]
    visible = buf.get(asc.uint8)[25216 * 4:]
    if transpose_system:
        out_s = buf.get(asc.float32)[25344:]
        offsets = buf.get(asc.uint32)[33536:]
        order = asc.GlobalTensor()
        order.set_global_buffer(permutation)
        asc.data_copy(offsets, order, count=4096)
    asc.data_copy(visible, bits, count=512)
    asc.duplicate(negative, _NEGATIVE_INFINITY, count=4096)
    asc.set_flag(asc.HardEvent.MTE2_V, 2)
    asc.wait_flag(asc.HardEvent.MTE2_V, 2)
    asc.pipe_barrier(asc.PipeID.PIPE_V)

    bid, bnum = asc.get_block_idx(), asc.get_block_num()
    n_it = (count - bid).ceildiv(bnum) if count > bid else bid * 0
    for it in asc.range(n_it):
        matrix = bid + it * bnum
        bank = it % 2
        mo = bank * 4096
        co = bank * 64
        s.set_global_buffer(system + matrix * 4096)
        a.set_global_buffer(attention + matrix * 4096)
        g.set_global_buffer(decay + matrix * 64)
        if it >= 2:
            asc.wait_flag(asc.HardEvent.MTE3_MTE2, bank)
        asc.data_copy(lhs[mo:], s, count=4096)
        asc.data_copy(rhs[mo:], a, count=4096)
        asc.data_copy(cols[co:], g, count=64)
        asc.set_flag(asc.HardEvent.MTE2_V, bank)
        asc.wait_flag(asc.HardEvent.MTE2_V, bank)
        asc.brcb(rows, cols[co:], repeat_times=8, repeat_params=asc.BrcbRepeatParams(1, 8))
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.sub(factor, rows, cols[co:], mask=64, repeat_times=64,
                repeat_params=asc.BinaryRepeatParams(1, 0, 1, 8, 1, 0))
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.select(factor, visible, factor, negative, asc.SelMode.VSEL_TENSOR_TENSOR_MODE, count=4096)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.exp(factor, factor, count=4096)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        if it >= 2:
            asc.wait_flag(asc.HardEvent.MTE3_V, bank)
        asc.mul(lhs[mo:], lhs[mo:], factor, count=4096)
        asc.mul(rhs[mo:], rhs[mo:], factor, count=4096)
        if transpose_system:
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.gather(out_s[mo:], lhs[mo:], offsets, 0, count=4096)
        asc.set_flag(asc.HardEvent.V_MTE3, bank)
        asc.wait_flag(asc.HardEvent.V_MTE3, bank)
        if transpose_system:
            asc.data_copy(s, out_s[mo:], count=4096)
        else:
            asc.data_copy(s, lhs[mo:], count=4096)
        asc.data_copy(a, rhs[mo:], count=4096)
        if it + 2 < n_it:
            asc.set_flag(asc.HardEvent.MTE3_MTE2, bank)
            asc.set_flag(asc.HardEvent.MTE3_V, bank)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def scale_pair(system, attention, cumulative, *, transpose_system=False):
    """Scale two newly allocated, contiguous 64×64 matrix products in place."""
    matrices = system.view(-1, 64, 64)
    scores = attention.view_as(matrices)
    decay = cumulative.view(-1, 64)
    mask = _causal_bits(system.device)
    order = transpose_indices(system.device, 64, 64) if transpose_system else mask
    if len(matrices) >= 112 and system.numel() < (1 << 31):
        launch(_scale_pair_persistent, min(56, len(matrices)), (matrices, scores, decay, mask, order),
               (transpose_system, ), dimensions=(len(matrices), ))
    else:
        for start in range(0, len(matrices), 65535):
            blocks = min(65535, len(matrices) - start)
            launch(_scale_pair, blocks, (matrices[start:], scores[start:], decay[start:], mask, order),
                   (transpose_system, ))
    return (system.transpose(-1, -2) if transpose_system else system), attention
