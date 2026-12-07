# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Rotate 72-wide visual heads and pack Q/K/V into 128-wide Cube operands."""

from functools import lru_cache

import asc
import torch
from asc.runtime import config

from ..runtime.launch import launch


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _vision_rope(src: asc.GlobalAddress, cos: asc.GlobalAddress, sin: asc.GlobalAddress, offsets: asc.GlobalAddress,
                 query: asc.GlobalAddress, key: asc.GlobalAddress, value: asc.GlobalAddress, length: int, padded: int,
                 first: int):
    job = first + asc.get_block_idx()
    seq = job // padded
    row = job % padded
    token = seq * length + row
    q, k, v = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    start = (seq * 16 * padded + row) * 128
    q.set_global_buffer(query + start)
    k.set_global_buffer(key + start)
    v.set_global_buffer(value + start)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 65536)
    x = buf.get(asc.float32)
    cross = x[4096:]
    index = buf.get(asc.uint32)[8192:]
    c, s = x[12288:], x[12416:]
    raw = buf.get(asc.bfloat16)[25088:]
    asc.duplicate(raw.reinterpret_cast(asc.int32), 0, count=3072)
    if row < length:
        data, cosine, sine, indices = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
        data.set_global_buffer(src + token * 3456)
        cosine.set_global_buffer(cos + token * 72)
        sine.set_global_buffer(sin + token * 72)
        indices.set_global_buffer(offsets)
        asc.set_flag(asc.HardEvent.V_MTE2, 0)
        asc.wait_flag(asc.HardEvent.V_MTE2, 0)
        # Each 144-byte head is rounded to 160 bytes by DMA, then skips three
        # more 32-byte blocks. The remaining head lanes stay zero.
        asc.data_copy_pad(
            raw, data, asc.DataCopyExtParams(48, 144, 0, 3, 0),
            asc.DataCopyPadExtParams(dtype=asc.bfloat16, is_pad=True, left_padding=0, right_padding=8, padding_value=0))
        asc.data_copy(c, cosine, count=72)
        asc.data_copy(s, sine, count=72)
        asc.data_copy(index.reinterpret_cast(asc.int32), indices, count=4096)
        asc.set_flag(asc.HardEvent.MTE2_V, 0)
        asc.wait_flag(asc.HardEvent.MTE2_V, 0)
        asc.cast(x, raw, asc.RoundMode.CAST_NONE, count=4096)
        asc.muls(s, s, -1.0, count=36)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.gather(cross, x, index, 0, count=4096)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        for half in asc.static_range(2):
            # The last eight real lanes in the second half have rotary values.
            width = 64 if half == 0 else 8
            asc.mul(x[half * 64:], x[half * 64:], c[half * 64:], mask=width, repeat_times=32,
                    repeat_params=asc.BinaryRepeatParams(1, 1, 1, 16, 16, 0))
            asc.mul(cross[half * 64:], cross[half * 64:], s[half * 64:], mask=width, repeat_times=32,
                    repeat_params=asc.BinaryRepeatParams(1, 1, 1, 16, 16, 0))
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.add(x, x, cross, count=4096)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(raw, x, asc.RoundMode.CAST_RINT, count=4096)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    if padded <= 8192:
        write = asc.DataCopyParams(16, 8, 0, ((padded - 1) * 8).cast(asc.uint16))
        asc.data_copy(q, raw, write)
        asc.data_copy(k, raw[2048:], write)
        asc.data_copy(v, raw[4096:], write)
    else:
        wide = asc.DataCopyExtParams(16, 256, 0, (padded - 1) * 256, 0)
        asc.data_copy_pad(q, raw, wide)
        asc.data_copy_pad(k, raw[2048:], wide)
        asc.data_copy_pad(v, raw[4096:], wide)


@lru_cache(maxsize=4)
def _half_rotation(device):
    col = torch.arange(4096, dtype=torch.int32)
    lane = col % 128
    # Padded lanes map to themselves. Both operands there are zero.
    return (4 * (col - lane + torch.where(lane < 72, (lane + 36) % 72, lane))).to(device)


def pack_visual_heads(packed, cos, sin, segments, length):
    padded = (length + 15) // 16 * 16
    outputs = tuple(packed.new_empty((segments, 16, padded, 128)) for _ in range(3))
    rows = segments * padded
    for first in range(0, rows, 65535):
        launch(_vision_rope, min(rows - first, 65535), (packed, cos, sin, _half_rotation(packed.device), *outputs), (),
               dimensions=(length, padded, first))
    return outputs


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _merge_visual_heads(context: asc.GlobalAddress, result: asc.GlobalAddress, tile_rows: int, length: int, offset: int,
                        first: int):
    job = asc.get_block_idx() + first
    segment, row = job // tile_rows, job % tile_rows
    src, dst = asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(context + (segment * 16 * tile_rows + row) * 128)
    dst.set_global_buffer(result + (segment * length + offset + row) * 1152)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 16 * 160)
    heads = buf.get(asc.bfloat16)
    asc.data_copy_pad(heads, src, asc.DataCopyExtParams(16, 144, (tile_rows * 128 - 72) * 2, 0, 0),
                      asc.DataCopyPadExtParams(dtype=asc.bfloat16))
    asc.set_flag(asc.HardEvent.MTE2_MTE3, 0)
    asc.wait_flag(asc.HardEvent.MTE2_MTE3, 0)
    asc.data_copy_pad(dst, heads, asc.DataCopyExtParams(16, 144, 0, 0, 0))


def merge_visual_heads(context, result, length, offset):
    tile_rows = context.size(1)
    jobs = context.size(0) // 16 * tile_rows
    for first in range(0, jobs, 65535):
        launch(_merge_visual_heads, min(jobs - first, 65535), (context, result), (),
               dimensions=(tile_rows, length, offset, first))
