# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Multi-row BF16 score scaling and FP32 softmax for visual attention."""

import asc
import torch
from asc.runtime import config

from ..runtime.launch import launch
from ..attention.qsa_softmax import masked_softmax, normalize_row, scale_scores, softmax_row

_BF16_NEG_INF_PAIR = -8323200  # Two 0xff80 BF16 values in one int32.


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _vision_softmax(src: asc.GlobalAddress, dst: asc.GlobalAddress, mask: asc.GlobalAddress, keys: int, pitch: int,
                    queries: int, first: int, tile: asc.ConstExpr[int], padded: asc.ConstExpr[bool],
                    right_pad: asc.ConstExpr[int], scale: asc.ConstExpr[float], mask_heads: asc.ConstExpr[int]):
    # Each core works on 16 complete rows. Reductions keep the same 64-lane
    # register order as the single-row kernel, with one FP32 maximum/sum per row.
    elements = 16 * tile
    begin = asc.get_block_idx() * (16 * pitch)
    scores, output = asc.GlobalTensor(), asc.GlobalTensor()
    scores.set_global_buffer(src + begin)
    output.set_global_buffer(dst + begin)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (elements*10 + 2048 B): fp32 values/work(8*elems B) + bf16 raw[4*elems:] (2*elems B) + 2048 B partials.
    pipe.init_buffer(buf, elements * 10 + 2048)
    values = buf.get(asc.float32)
    work = values[elements:]
    raw = buf.get(asc.bfloat16)[4 * elements:]
    partials = values[5 * elements // 2:]
    broadcast = partials[256:]
    if mask_heads:
        row = (first + asc.get_block_idx()) * 16
        offsets = asc.GlobalTensor()
        offsets.set_global_buffer(mask + (row // (mask_heads * queries) * queries + row % queries) * keys)
        bias = work.reinterpret_cast(asc.bfloat16)
    if padded:
        skip = tile // 16 - keys.ceildiv(16)
        asc.duplicate(raw.reinterpret_cast(asc.int32), _BF16_NEG_INF_PAIR, count=elements // 2)
        asc.set_flag(asc.HardEvent.V_MTE2, 0)
        asc.wait_flag(asc.HardEvent.V_MTE2, 0)
        asc.data_copy_pad(
            raw.reinterpret_cast(asc.int16), scores, asc.DataCopyExtParams(16, keys * 2, (pitch - keys) * 2, skip, 0),
            asc.DataCopyPadExtParams(dtype=asc.int16, is_pad=True, left_padding=0, right_padding=right_pad,
                                     padding_value=-128))
    else:
        asc.data_copy(raw.reinterpret_cast(asc.int16), scores, count=elements)
    if mask_heads:
        if padded:
            asc.duplicate(bias.reinterpret_cast(asc.int32), 0, count=elements // 2)
            asc.set_flag(asc.HardEvent.V_MTE2, 0)
            asc.wait_flag(asc.HardEvent.V_MTE2, 0)
            asc.data_copy_pad(
                bias.reinterpret_cast(asc.int16), offsets,
                asc.DataCopyExtParams(16, keys * 2, 0, tile // 16 - keys.ceildiv(16), 0),
                asc.DataCopyPadExtParams(dtype=asc.int16, is_pad=True, left_padding=0, right_padding=right_pad,
                                         padding_value=0))
        else:
            asc.data_copy(bias.reinterpret_cast(asc.int16), offsets, count=elements)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.cast(values, raw, asc.RoundMode.CAST_NONE, count=elements)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.muls(values, values, scale, count=elements)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(raw, values, asc.RoundMode.CAST_RINT, count=elements)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    if mask_heads:
        asc.add(raw, raw, bias, count=elements)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(values, raw, asc.RoundMode.CAST_NONE, count=elements)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    stride = tile // 8
    groups = tile // 64
    for g in asc.static_range(groups):
        asc.whole_reduce_max(partials[g * 16:], values[g * 64:], mask=64, repeat_time=16, dst_rep_stride=1,
                             src_blk_stride=1, src_rep_stride=stride, order=asc.ReduceOrder.ORDER_ONLY_VALUE)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    for g in asc.static_range(1, groups):
        asc.max(partials, partials, partials[g * 16:], count=16)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.brcb(broadcast, partials, repeat_times=2, repeat_params=asc.BrcbRepeatParams(1, 8))
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    for g in asc.static_range(groups):
        asc.sub(values[g * 64:], values[g * 64:], broadcast, mask=64, repeat_times=16,
                repeat_params=asc.BinaryRepeatParams(1, 1, 0, stride, stride, 1))
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.exp(values, values, count=elements)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    if groups >= 2:
        span = groups // 2
        for g in asc.static_range(groups - span):
            asc.add(work[g * 64:], values[g * 64:], values[(g + span) * 64:], mask=64, repeat_times=16,
                    repeat_params=asc.BinaryRepeatParams(1, 1, 1, stride, stride, stride))
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        if groups <= 4:
            asc.whole_reduce_sum(partials, work, mask=64, repeat_time=16, dst_rep_stride=1, src_blk_stride=1,
                                 src_rep_stride=stride)
            if groups == 4:
                asc.whole_reduce_sum(partials[16:], work[64:], mask=64, repeat_time=16, dst_rep_stride=1,
                                     src_blk_stride=1, src_rep_stride=stride)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.add(partials, partials, partials[16:], count=16)
        else:
            for row in asc.static_range(16):
                asc.whole_reduce_sum(partials[16 + row * 8:], work[row * tile:], mask=64, repeat_time=span,
                                     dst_rep_stride=1, src_blk_stride=1, src_rep_stride=8)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.whole_reduce_sum(partials, partials[16:], mask=span, repeat_time=16, dst_rep_stride=1, src_blk_stride=1,
                                 src_rep_stride=1)
    else:
        asc.whole_reduce_sum(partials, values, mask=64, repeat_time=16, dst_rep_stride=1, src_blk_stride=1,
                             src_rep_stride=stride)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.brcb(broadcast, partials, repeat_times=2, repeat_params=asc.BrcbRepeatParams(1, 8))
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    for g in asc.static_range(groups):
        asc.div(values[g * 64:], values[g * 64:], broadcast, mask=64, repeat_times=16,
                repeat_params=asc.BinaryRepeatParams(1, 1, 0, stride, stride, 1))
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(raw, values, asc.RoundMode.CAST_RINT, count=elements)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    if padded:
        asc.data_copy_pad(output, raw.reinterpret_cast(asc.int16),
                          asc.DataCopyExtParams(16, pitch * 2, tile // 16 - pitch.ceildiv(16), 0, 0))
    else:
        asc.data_copy(output, raw.reinterpret_cast(asc.int16), count=elements)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _vision_softmax_rows(src: asc.GlobalAddress, dst: asc.GlobalAddress, keys: int, pitch: int, rows: int,
                         tile: asc.ConstExpr[int], scale: asc.ConstExpr[float], padded: asc.ConstExpr[bool]):
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (tile*10 + 2048 B): fp32 val/tmp (8*tile B), bf16 raw at [4*tile..] (2*tile B), 2048 B stat scratch.
    pipe.init_buffer(buf, tile * 10 + 2048)
    values = buf.get(asc.float32)
    raw = buf.get(asc.bfloat16)[4 * tile:]
    x, out = asc.GlobalTensor(), asc.GlobalTensor()
    for row in asc.range(asc.get_block_idx(), rows, asc.get_block_num()):
        x.set_global_buffer(src + row * pitch)
        out.set_global_buffer(dst + row * pitch)
        softmax_row(x, x, out, values, raw, keys, pitch, tile, False, scale, padded, False)
        asc.set_flag(asc.HardEvent.MTE3_MTE2, 1)
        asc.wait_flag(asc.HardEvent.MTE3_MTE2, 1)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _pipelined_rows(src: asc.GlobalAddress, dst: asc.GlobalAddress, keys: int, pitch: int, rows: int,
                    tile: asc.ConstExpr[int], capacity: asc.ConstExpr[int], scale: asc.ConstExpr[float],
                    padded: asc.ConstExpr[bool]):
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (8*tile + 4*capacity + 2048 B): fp32 values/work(8*tile B) + sums(2048 B) + ping-pong raw(2*cap bf16).
    pipe.init_buffer(buf, 8 * tile + 4 * capacity + 2048)
    values = buf.get(asc.float32)
    work, sums = values[tile:], values[2 * tile:]
    raw = buf.get(asc.bfloat16)[4 * tile + 1024:]
    x, out = asc.GlobalTensor(), asc.GlobalTensor()
    x.set_global_buffer(src)
    out.set_global_buffer(dst)
    first, stride = asc.get_block_idx(), asc.get_block_num()
    count = (rows - first).ceildiv(stride)
    asc.data_copy(raw.reinterpret_cast(asc.int16), x[first * pitch:], count=pitch)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    for i in asc.range(count):
        bank = i % 2
        row = first + i * stride
        # MTE2 may refill a BF16 bank only after MTE3 has drained its previous output.
        if i + 1 < count:
            other = (i + 1) % 2
            if i:
                asc.wait_flag(asc.HardEvent.MTE3_MTE2, other)
            asc.data_copy(raw[other * capacity:].reinterpret_cast(asc.int16), x[(row + stride) * pitch:], count=pitch)
            asc.set_flag(asc.HardEvent.MTE2_V, other)
        asc.wait_flag(asc.HardEvent.MTE2_V, bank)
        data = raw[bank * capacity:]
        scale_scores(values, data, keys, scale)
        asc.cast(values, data, asc.RoundMode.CAST_NONE, count=keys)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        normalize_row(values, data, work, sums, keys, pitch, tile, padded)
        asc.set_flag(asc.HardEvent.V_MTE3, bank)
        asc.wait_flag(asc.HardEvent.V_MTE3, bank)
        asc.data_copy(out[row * pitch:], data.reinterpret_cast(asc.int16), count=pitch)
        if i + 2 < count:
            asc.set_flag(asc.HardEvent.MTE3_MTE2, bank)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def vision_softmax(scores, scale, mask=None, valid_keys=None, *, inplace=False):
    """Reuse private score storage when the caller only needs probabilities."""
    _, heads, queries, pitch = scores.shape
    rows = scores.numel() // pitch
    keys = pitch if valid_keys is None else valid_keys
    if mask is None and 1024 < keys <= 16384:
        tile = 1 << (keys - 1).bit_length()
        flat = scores.view(-1, pitch)
        output = flat if inplace else torch.empty_like(flat)
        capacity = (pitch + 2047) // 2048 * 2048
        pipeline = pitch % 16 == 0 and 8 * tile + 4 * capacity + 2048 <= 192 * 1024
        for first in range(0, rows, 65535):
            part = flat[first:first + 65535]
            if pipeline:
                launch(_pipelined_rows, min(56, len(part)), (part.view(torch.int16), output[first:].view(torch.int16)),
                       (tile, capacity, scale, pitch != keys), dimensions=(keys, pitch, len(part)))
            else:
                launch(_vision_softmax_rows, min(56, len(part)), (part, output[first:]), (tile, scale, pitch != keys),
                       dimensions=(keys, pitch, len(part)))
        return output.view_as(scores)
    if keys > 1024 or rows % 16 or (mask is not None and queries % 16):
        return masked_softmax(scores, mask, scale, valid_keys, inplace=inplace)
    tile = max(64, 1 << (keys - 1).bit_length())
    x = scores.reshape(-1, 16, pitch)
    output = x if inplace else x.new_empty(x.shape)
    bias = x.view(torch.int16) if mask is None else mask.contiguous().view(torch.int16)
    for start in range(0, len(x), 65535):
        part = x[start:start + 65535]
        launch(_vision_softmax, len(part), (part.view(torch.int16), output[start:].view(torch.int16), bias),
               (tile, keys != tile, (-keys) % 16, scale, heads if mask is not None else 0),
               dimensions=(keys, pitch, queries, start))
    return output.view_as(scores)
