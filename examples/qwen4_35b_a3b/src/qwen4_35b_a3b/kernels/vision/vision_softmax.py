# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Multi-row BF16 score scaling and FP32 softmax for short visual segments."""

import asc
import torch
from asc.runtime import config

from ..runtime.launch import launch
from ..attention.qsa_softmax import masked_softmax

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


def vision_softmax(scores, scale, mask=None, valid_keys=None):
    _, heads, queries, pitch = scores.shape
    rows = scores.numel() // pitch
    keys = pitch if valid_keys is None else valid_keys
    if keys > 1024 or rows % 16 or (mask is not None and queries % 16):
        return masked_softmax(scores, mask, scale, valid_keys)
    tile = max(64, 1 << (keys - 1).bit_length())
    x = scores.reshape(-1, 16, pitch)
    output = x.new_empty(x.shape)
    bias = x.view(torch.int16) if mask is None else mask.contiguous().view(torch.int16)
    for start in range(0, len(x), 65535):
        part = x[start:start + 65535]
        launch(_vision_softmax, len(part), (part.view(torch.int16), output[start:].view(torch.int16), bias),
               (tile, keys != tile, (-keys) % 16, scale, heads if mask is not None else 0),
               dimensions=(keys, pitch, queries, start))
    return output.view_as(scores)
