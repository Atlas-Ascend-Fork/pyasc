# Copyright (c) 2026 The PyAsc Contributors.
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


def page_rows(cache, pages, start, count, values=None, *, circular=False, widen=False):
    rows = None if values is None else values.unsqueeze(0)
    return batch_page_rows(cache, pages.unsqueeze(0), start, count, rows, circular=circular, widen=widen)[0]


def batch_page_rows(cache, pages, start, count, values=None, *, circular=False, widen=False):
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


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _decode_kv(kc: asc.GlobalAddress, vc: asc.GlobalAddress, pages: asc.GlobalAddress, k: asc.GlobalAddress,
               v: asc.GlobalAddress, keys: asc.GlobalAddress, values: asc.GlobalAddress, length: int, first: int,
               page_rows: asc.ConstExpr[int], page_pitch: asc.ConstExpr[int], time_pitch: asc.ConstExpr[int],
               table_pitch: asc.ConstExpr[int], k_pitch: asc.ConstExpr[int], v_pitch: asc.ConstExpr[int]):
    # Copy runs of at most 16 tokens directly into the Cube's [B,H,T,D] layout.
    # The last token reads from the projection and also populates its cache page.
    job = first + asc.get_block_idx()
    tiles = length.ceildiv(16)
    row, head, t = job // (2 * tiles), job // tiles % 2, job % tiles * 16
    mapping = asc.GlobalTensor()
    mapping.set_global_buffer(pages + row * table_pitch)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 16384)
    key = buf.get(asc.bfloat16)
    value = key[4096:]
    ks, vs, cur_k, cur_v = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    ko, vo = asc.GlobalTensor(), asc.GlobalTensor()
    page = mapping.get_value(t // page_rows).cast(asc.int32)
    kp, vp = kc, vc
    for _ in asc.static_range(16):
        kp = kp + page * (page_pitch // 16)
        vp = vp + page * (page_pitch // 16)
    off = page * (page_pitch % 16) + (t % page_rows) * time_pitch + head * 256
    ks.set_global_buffer(kp + off)
    vs.set_global_buffer(vp + off)
    cur_k.set_global_buffer(k + row * k_pitch + head * 256)
    cur_v.set_global_buffer(v + row * v_pitch + head * 256)
    ko.set_global_buffer(keys + ((row * 2 + head) * length + t) * 256)
    vo.set_global_buffer(values + ((row * 2 + head) * length + t) * 256)
    count = (length - t).min(16)
    cached = (length - 1 - t).min(16)
    if cached:
        spec = asc.DataCopyParams(cached.cast(asc.uint16), 16, (time_pitch - 256) // 16, 0)
        asc.data_copy(key, ks, spec)
        asc.data_copy(value, vs, spec)
    if cached < count:
        asc.data_copy(key[cached * 256:], cur_k, count=256)
        asc.data_copy(value[cached * 256:], cur_v, count=256)
    asc.set_flag(asc.HardEvent.MTE2_MTE3, 0)
    asc.wait_flag(asc.HardEvent.MTE2_MTE3, 0)
    asc.data_copy(ko, key, count=count * 256)
    asc.data_copy(vo, value, count=count * 256)
    if cached < count:
        asc.data_copy(ks[cached * time_pitch:], key[cached * 256:], count=256)
        asc.data_copy(vs[cached * time_pitch:], value[cached * 256:], count=256)


def decode_kv(kcache, vcache, pages, k, v, length):
    batch = len(k)
    if (kcache.shape != vcache.shape or kcache.stride() != vcache.stride() or kcache.shape[2:] != (2, 256)
            or kcache.stride()[2:] != (256, 1) or kcache.size(1) % 16 or kcache.stride(1) % 16
            or (kcache.stride(1) - 256) // 16 > 65535 or min(kcache.stride(1), length) <= 0 or pages.stride(-1) != 1
            or k.shape != (batch, 2, 256) or v.shape != k.shape or k.stride()[1:] != (256, 1)
            or v.stride()[1:] != (256, 1)):
        raise ValueError("Unsupported Qwen4 decode KV page geometry")
    keys = k.new_empty((batch, 2, length, 256))
    values = torch.empty_like(keys)
    jobs = batch * 2 * ((length + 15) // 16)
    spec = (kcache.size(1), kcache.stride(0), kcache.stride(1), pages.stride(0), k.stride(0), v.stride(0))
    for first in range(0, jobs, 65535):
        launch(_decode_kv, min(jobs - first, 65535), (kcache, vcache, pages, k, v, keys, values), spec,
               dimensions=(length, first))
    return keys, values
