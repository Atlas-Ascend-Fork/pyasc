# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Physical and logical indices for binary attention masks with gaps."""

from bisect import bisect_left

import asc
import torch
from asc.runtime import config

from ..runtime.launch import launch


class MaskLayout:

    def __init__(self, mask, steps, device):
        # The input mask is host metadata, as for left-padding lengths. Reserve an
        # aligned sixteen-element prefix when gathering BF16 logical mask entries.
        valid = torch.nn.functional.pad(mask.bool(), (0, steps + 1), value=True)
        self.positions = [row.nonzero().flatten().tolist() for row in valid]
        self.indices = [torch.tensor(row, dtype=torch.int32, device=device) for row in self.positions]
        ranks = valid.int().cumsum(-1, dtype=torch.int32) + 15
        self.lookup = (2 * ranks).masked_fill_(~valid, 0).to(device)
        self.tile_counts = torch.tensor([[bisect_left(row, first)
                                          for first in range(0, valid.size(1), 128)]
                                         for row in self.positions], dtype=torch.int32, device=device)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _positions(ranks: asc.GlobalAddress, tile_counts: asc.GlobalAddress, shift: asc.GlobalAddress,
               counts: asc.GlobalAddress, positions: asc.GlobalAddress, width: int, tiles: int, first: int,
               media: asc.ConstExpr[bool]):
    job = first + asc.get_block_idx()
    row, start = job // tiles, job % tiles * 128
    n = (width - start).min(128)
    ix, bases, c, p = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    ix.set_global_buffer(ranks + row * width + start)
    bases.set_global_buffer(tile_counts)
    c.set_global_buffer(counts + row * width + start)
    p.set_global_buffer(positions + row * width + start)
    delta = row * 0
    if media:
        offsets = asc.GlobalTensor()
        offsets.set_global_buffer(shift)
        delta = offsets.get_value(row).cast(asc.int32)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (2560 B): 128 i64 prefix [0..1024 B), 128 i64 pos [1024..2048 B), 128 i32 lookup [2048..2560 B).
    pipe.init_buffer(buf, 2560)
    prefix = buf.get(asc.int64)
    pos = prefix[128:]
    lookup = buf.get(asc.int32)[512:]
    asc.data_copy_pad(lookup, ix, asc.DataCopyExtParams(1, n * 4, 0, 0, 0), asc.DataCopyPadExtParams(dtype=asc.int32))
    asc.set_flag(asc.HardEvent.MTE2_S, 0)
    asc.wait_flag(asc.HardEvent.MTE2_S, 0)
    seen = bases.get_value(job)
    for i in asc.range(n):
        prefix.set_value(i, seen.cast(asc.int64))
        if lookup.get_value(i):
            pos.set_value(i, (seen + delta).cast(asc.int64))
            seen = seen + 1
        else:
            pos.set_value(i, delta.cast(asc.int64))
    asc.set_flag(asc.HardEvent.S_MTE3, 0)
    asc.wait_flag(asc.HardEvent.S_MTE3, 0)
    asc.data_copy_pad(c, prefix, asc.DataCopyExtParams(1, n * 8, 0, 0, 0))
    asc.data_copy_pad(p, pos, asc.DataCopyExtParams(1, n * 8, 0, 0, 0))


def mask_positions(layout, delta):
    batch, width = layout.lookup.shape
    counts = layout.lookup.new_empty((batch, width), dtype=torch.int64)
    pos = torch.empty_like(counts)
    tiles = layout.tile_counts.size(1)
    for start in range(0, batch * tiles, 65535):
        launch(_positions, min(65535, batch * tiles - start),
               (layout.lookup, layout.tile_counts, counts if delta is None else delta, counts, pos),
               (delta is not None, ), dimensions=(width, tiles, start))
    layout.counts = counts
    return counts, pos[:, :-1]


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _map_window(logical: asc.GlobalAddress, ranks: asc.GlobalAddress, counts: asc.GlobalAddress,
                output: asc.GlobalAddress, total: int, queries: int, pitch: int, windows: int, first: int):
    job = first + asc.get_block_idx()
    row, begin = job // windows, job % windows * 1024
    b = row // queries
    n = (total - begin).min(1024)
    src, index, prefix, out = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    prefix.set_global_buffer(counts)
    base = prefix.get_value(b * pitch + begin).cast(asc.int32)
    src.set_global_buffer(logical + row * total + base)
    index.set_global_buffer(ranks + b * pitch + begin)
    out.set_global_buffer(output + row * total + begin)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (8320 B; 1024-key window): bits (16 masked sentinel -129=0xFF7F + 1024 i16), part (1024 i16),
    # offsets at i32[1040:] (1024 i32 byte-gather indices).
    pipe.init_buffer(buf, 8320)
    bits = buf.get(asc.int16)
    part = bits[1040:]
    offsets = buf.get(asc.int32)[1040:]
    asc.duplicate(bits, -129, count=16)
    asc.data_copy_pad(bits[16:], src, asc.DataCopyExtParams(1, n * 2, 0, 0, 0),
                      asc.DataCopyPadExtParams(dtype=asc.int16))
    asc.data_copy_pad(offsets, index, asc.DataCopyExtParams(1, n * 4, 0, 0, 0),
                      asc.DataCopyPadExtParams(dtype=asc.int32))
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.adds(offsets, offsets, 0 - base * 2, count=n)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.maxs(offsets, offsets, 0, count=n)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.gather(part, bits, offsets.reinterpret_cast(asc.uint32), 0, count=n)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy_pad(out, part, asc.DataCopyExtParams(1, n * 2, 0, 0, 0))


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _physical_mask(logical: asc.GlobalAddress, ranks: asc.GlobalAddress, output: asc.GlobalAddress, total: int,
                   queries: int, query_start: int, pitch: int, first: int, width: asc.ConstExpr[int],
                   sparse: asc.ConstExpr[bool]):
    job = first + asc.get_block_idx()
    row = job // queries
    index, out = asc.GlobalTensor(), asc.GlobalTensor()
    index.set_global_buffer(ranks + row * pitch)
    out.set_global_buffer(output + job * total)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout ((width+16)*2 + 6144 B): bits (16 sentinel -129=0xFF7F + width i16), offsets (1024 u32 = 4096 B),
    # part (1024 i16 = 2048 B gathered physical mask window).
    pipe.init_buffer(buf, (width + 16) * 2 + 6144)
    bits = buf.get(asc.int16)
    offsets = buf.get(asc.uint32)[(width + 16) // 2:]
    part = bits[width + 16 + 2048:]
    if sparse:
        src = asc.GlobalTensor()
        src.set_global_buffer(logical + job * total)
        asc.duplicate(bits, -129, count=16)
        asc.data_copy_pad(bits[16:], src, asc.DataCopyExtParams(1, total * 2, 0, 0, 0),
                          asc.DataCopyPadExtParams(dtype=asc.int16))
    else:
        asc.duplicate(bits, -129, count=16 + total)
        stop = index.get_value(query_start + job % queries).cast(asc.int32)
        if stop:
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.duplicate(bits[16:], 0, count=stop // 2 - 15)
    for start in asc.range(0, total, 1024):
        n = (total - start).min(1024)
        asc.data_copy_pad(offsets, index[start:], asc.DataCopyExtParams(1, 4 * n, 0, 0, 0),
                          asc.DataCopyPadExtParams(dtype=asc.uint32))
        asc.set_flag(asc.HardEvent.MTE2_V, 0)
        asc.wait_flag(asc.HardEvent.MTE2_V, 0)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.gather(part, bits, offsets, 0, count=n)
        asc.set_flag(asc.HardEvent.V_MTE3, 0)
        asc.wait_flag(asc.HardEvent.V_MTE3, 0)
        asc.data_copy_pad(out[start:], part, asc.DataCopyExtParams(1, 2 * n, 0, 0, 0))
        asc.set_flag(asc.HardEvent.MTE3_V, 0)
        asc.wait_flag(asc.HardEvent.MTE3_V, 0)
        asc.set_flag(asc.HardEvent.V_MTE2, 0)
        asc.wait_flag(asc.HardEvent.V_MTE2, 0)


def physical_mask(layout, queries, total, query_start, logical=None):
    ranks = layout.lookup
    batch, pitch = ranks.shape
    output = ranks.new_empty((batch, queries, total), dtype=torch.bfloat16)
    source = output if logical is None else logical
    if total > 16384 and logical is not None:
        windows = (total + 1023) // 1024
        jobs = batch * queries * windows
        for first in range(0, jobs, 65535):
            launch(_map_window, min(65535, jobs - first),
                   (source.view(torch.int16), ranks, layout.counts, output.view(torch.int16)), (),
                   dimensions=(total, queries, pitch, windows, first))
        return output
    for first in range(0, batch * queries, 65535):
        launch(_physical_mask, min(65535, batch * queries - first),
               (source.view(torch.int16), ranks.view(torch.uint32), output.view(torch.int16)),
               (1 << (total - 1).bit_length() if total >= 16 else 16, logical is not None),
               dimensions=(total, queries, query_start, pitch, first))
    return output
