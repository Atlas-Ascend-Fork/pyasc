# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Read and write logical token rows in strided single-device cache pages."""

import asc
import torch
from asc.runtime import config

from ..runtime.launch import launch


@asc.jit
def cache_address(cache, table, token, head, head_pitch, row_pitch, page_stride, page_size: asc.ConstExpr[int]):
    offset = token.cast(asc.int64) * row_pitch.cast(asc.int64) + head.cast(asc.int64) * head_pitch.cast(asc.int64)
    if page_size:
        page = table.get_value(token // page_size).cast(asc.int64)
        offset = (page * page_stride.cast(asc.int64) + (token % page_size).cast(asc.int64) * row_pitch.cast(asc.int64) +
                  head.cast(asc.int64) * head_pitch.cast(asc.int64))
    return cache + offset


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _transfer(cache: asc.GlobalAddress, table: asc.GlobalAddress, rows: asc.GlobalAddress, start: int, first: int,
              length: int, table_pitch: int, batch_pitch: int, row_pitch: int, field_pitch: int,
              page_size: asc.ConstExpr[int], page_stride: asc.ConstExpr[int], token_stride: asc.ConstExpr[int],
              width: asc.ConstExpr[int], positions: asc.ConstExpr[bool], write: asc.ConstExpr[bool],
              circular: asc.ConstExpr[bool], widen: asc.ConstExpr[bool]):
    row = first + asc.get_block_idx()
    request, token = row // length, row % length
    index = start + token
    pages = asc.GlobalTensor()
    pages.set_global_buffer(table + request * table_pitch)
    page = pages.get_value(0 if circular else index // page_size).cast(asc.int32)
    # The NPU ABI uses signed 32-bit element increments. Descriptor cache pages can be many MiB apart.
    addr = cache
    for _ in asc.static_range(16):
        addr = addr + page * (page_stride // 16)
    ptr = addr + page * (page_stride % 16) + (index % page_size) * token_stride
    src, dst = asc.GlobalTensor(), asc.GlobalTensor()
    if write:
        src.set_global_buffer(rows + request * batch_pitch + token * row_pitch)
        dst.set_global_buffer(ptr)
    else:
        src.set_global_buffer(ptr)
        dst.set_global_buffer(rows + row * width)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # 32B-aligned UB buffer: 8 B/elem for int64 positions, 6 B/elem (bf16+fp32) if widen, else 2 B/elem bf16.
    pipe.init_buffer(buf, (width * (8 if positions else 6 if widen else 2) + 31) // 32 * 32)
    tile = buf.get(asc.int64 if positions else asc.bfloat16)
    size = width * (8 if positions else 2)
    if (write and positions) and width == 3:
        for axis in asc.static_range(3):
            tile.set_value(axis, src.get_value(axis * field_pitch))
        asc.set_flag(asc.HardEvent.S_MTE3, 0)
        asc.wait_flag(asc.HardEvent.S_MTE3, 0)
    else:
        if write and width == 512:
            for head in asc.static_range(2):
                asc.data_copy(tile[head * 256:], src[head * field_pitch:], count=256)
        else:
            asc.data_copy_pad(tile, src, asc.DataCopyExtParams(1, size, 0, 0, 0),
                              asc.DataCopyPadExtParams(dtype=asc.int64 if positions else asc.bfloat16))
        asc.set_flag(asc.HardEvent.MTE2_MTE3, 0)
        asc.wait_flag(asc.HardEvent.MTE2_MTE3, 0)
    if widen:
        wide = buf.get(asc.float32)[width // 2:]
        asc.set_flag(asc.HardEvent.MTE2_V, 0)
        asc.wait_flag(asc.HardEvent.MTE2_V, 0)
        asc.cast(wide, tile, asc.RoundMode.CAST_NONE, count=width)
        asc.set_flag(asc.HardEvent.V_MTE3, 0)
        asc.wait_flag(asc.HardEvent.V_MTE3, 0)
        asc.data_copy(dst, wide, count=width)
    else:
        asc.data_copy_pad(dst, tile, asc.DataCopyExtParams(1, size, 0, 0, 0))


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _read_tiles(cache: asc.GlobalAddress, pages: asc.GlobalAddress, output: asc.GlobalAddress,
                lengths: asc.GlobalAddress, start: int, length: int, tiles: int, table_pitch: int, jobs: int,
                page_size: asc.ConstExpr[int], page_stride: asc.ConstExpr[int], time_stride: asc.ConstExpr[int],
                width: asc.ConstExpr[int], widen: asc.ConstExpr[bool], tile: asc.ConstExpr[int],
                varlen: asc.ConstExpr[bool]):
    table, src, out, lens = (asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor())
    if varlen:
        lens.set_global_buffer(lengths)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout: tile*width bf16 (2 B/elem) plus optional fp32 widen output (4 B/elem -> 6 B/elem total).
    pipe.init_buffer(buf, tile * width * (6 if widen else 2))
    raw = buf.get(asc.bfloat16)
    for job in asc.range(asc.get_block_idx(), jobs, asc.get_block_num()):
        row = job // tiles
        first = (start // tile + job % tiles) * tile
        lo = first.max(start)
        req_len = lens.get_value(row) if varlen else length
        hi = (first + tile).min(start + req_len)
        if lo < hi:
            n = hi - lo
            table.set_global_buffer(pages + row * table_pitch)
            page = table.get_value(lo // page_size).cast(asc.int32)
            ptr = cache
            # Hybrid cache page strides may exceed a signed 32-bit element offset.
            for _ in asc.static_range(16):
                ptr = ptr + page * (page_stride // 16)
            src.set_global_buffer(ptr + page * (page_stride % 16) + lo % page_size * time_stride)
            out.set_global_buffer(output + (row * length + lo - start) * width)
            asc.data_copy(raw, src, asc.DataCopyParams(n.cast(asc.uint16), width // 16, (time_stride - width) // 16, 0))
            if widen:
                val = buf.get(asc.float32)[tile * width // 2:]
                asc.set_flag(asc.HardEvent.MTE2_V, 0)
                asc.wait_flag(asc.HardEvent.MTE2_V, 0)
                asc.cast(val, raw, asc.RoundMode.CAST_NONE, count=n * width)
                asc.set_flag(asc.HardEvent.V_MTE3, 0)
                asc.wait_flag(asc.HardEvent.V_MTE3, 0)
                asc.data_copy(out, val, count=n * width)
            else:
                asc.set_flag(asc.HardEvent.MTE2_MTE3, 0)
                asc.wait_flag(asc.HardEvent.MTE2_MTE3, 0)
                asc.data_copy(out, raw, count=n * width)
            asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def page_rows(cache, pages, start, count, values=None, *, circular=False, widen=False):
    rows = None if values is None else values.unsqueeze(0)
    return batch_page_rows(cache, pages.unsqueeze(0), start, count, rows, circular=circular, widen=widen)[0]


def batch_page_rows(cache, pages, start, count, values=None, *, circular=False, widen=False, lengths=None):
    shape = cache.shape[2:]
    width = shape.numel()
    batch = len(pages)
    if (cache.dtype not in (torch.bfloat16, torch.int64) or pages.ndim != 2 or pages.stride(1) != 1
            or not cache[0, 0].is_contiguous() or (values is not None and values.shape != (batch, count, *shape))):
        raise ValueError("Invalid Qwen4 cache row layout")
    if widen and (values is not None or cache.dtype != torch.bfloat16 or width != 128):
        raise ValueError("Only compressed BF16 index keys can be read as FP32")
    dtype = torch.float32 if widen else cache.dtype
    data = cache.new_empty((batch, count, *shape), dtype=dtype) if values is None else values
    row_stride = cache.stride(1)
    varlen = lengths is not None
    if (values is None and not circular and cache.dtype == torch.bfloat16 and width in (128, 512)
            and (count >= 128 or varlen) and cache.size(1) % 16 == 0 and row_stride % 16 == 0
            and width <= row_stride <= 65535 * 16 + width and 0 < batch * count * width < 1 << 31):
        # Each DMA stays within one physical page, including unaligned first and last tiles.
        tile = next(t for t in (64, 32, 16) if cache.size(1) % t == 0)
        tiles = (start % tile + count + tile - 1) // tile
        jobs = batch * tiles
        lens = lengths if varlen else pages
        launch(_read_tiles, min(56, jobs), (cache, pages, data, lens),
               (cache.size(1), cache.stride(0), row_stride, width, widen, tile, varlen),
               dimensions=(start, count, tiles, pages.stride(0), jobs))
        return data
    field_pitch = 1
    if width == 3 and cache.dtype == torch.int64:
        field_pitch = data.reshape(batch, count, 3).stride(-1) if count else 1
    elif width == 512:
        if shape != (2, 256) or data.stride(-1) != 1:
            data = data.contiguous()
        field_pitch = data.stride(-2) if shape == (2, 256) else 256
    elif values is not None and count and not data[0, 0].is_contiguous():
        data = data.contiguous()
    flags = (cache.size(1), cache.stride(0), cache.stride(1), width, cache.dtype == torch.int64, values
             is not None, circular, widen)
    jobs = batch * count
    for first in range(0, jobs, 65535):
        launch(_transfer, min(65535, jobs - first), (cache, pages, data), flags,
               dimensions=(start, first, count, pages.stride(0), data.stride(0), data.stride(1), field_pitch))
    return data
