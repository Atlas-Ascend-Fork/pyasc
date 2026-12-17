# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Select causal compressed groups and construct their BF16 attention mask."""

from functools import lru_cache
import asc
from asc.runtime import config
import torch

from ..runtime.launch import launch


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _indices_mask(indices: asc.GlobalAddress, output: asc.GlobalAddress, keys: int, selections: int, tiles: int,
                  first: int):
    job = first + asc.get_block_idx()
    row, col = job // tiles, job % tiles * 4096
    size = (keys - col).min(4096)
    src, dst = asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(indices + row.cast(asc.int64) * selections)
    dst.set_global_buffer(output + row.cast(asc.int64) * keys + col)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (10240 B): bits (4096 i16 = 8192 B; -129 = 0xFF7F = bf16 min) + ids (256 i64/i32 indices = 2048 B).
    pipe.init_buffer(buf, 10240)
    bits = buf.get(asc.int16)
    ids = bits[4096:].reinterpret_cast(src.dtype)
    asc.duplicate(bits, -129, count=size)
    asc.set_flag(asc.HardEvent.V_S, 0)
    asc.wait_flag(asc.HardEvent.V_S, 0)
    for offset in asc.range(0, selections, 256):
        count = (selections - offset).min(256)
        asc.data_copy_pad(ids, src[offset:], asc.DataCopyExtParams(1, count * src.dtype.sizeof(), 0, 0, 0),
                          asc.DataCopyPadExtParams(dtype=src.dtype))
        asc.set_flag(asc.HardEvent.MTE2_S, 0)
        asc.wait_flag(asc.HardEvent.MTE2_S, 0)
        for i in range(count):
            key = ids.get_value(i) - col
            if key >= 0 and key < size:
                bits.set_value(key.cast(asc.int32), 0)
        asc.set_flag(asc.HardEvent.S_MTE2, 0)
        asc.wait_flag(asc.HardEvent.S_MTE2, 0)
    asc.set_flag(asc.HardEvent.S_MTE3, 0)
    asc.wait_flag(asc.HardEvent.S_MTE3, 0)
    asc.data_copy_pad(dst, bits.reinterpret_cast(asc.bfloat16), asc.DataCopyExtParams(1, size * 2, 0, 0, 0))


def indices_mask(indices, keys):
    batch, queries, selections = indices.shape
    indices = indices.contiguous()
    out = indices.new_empty((batch, queries, keys), dtype=torch.bfloat16)
    tiles = (keys + 4095) // 4096
    jobs = batch * queries * tiles
    for first in range(0, jobs, 65535):
        launch(_indices_mask, min(65535, jobs - first), (indices, out), (), dimensions=(keys, selections, tiles, first))
    return out


@lru_cache(maxsize=8)
def _sort_indices(device, tile):
    labels = torch.arange(tile, dtype=torch.int32)
    offsets = (torch.arange(512, dtype=torch.int32) * 2 + 1) * 4
    return torch.cat((labels, offsets)).view(torch.uint32).to(device)


_MASKED = float("-inf")


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _select_mask(scores: asc.GlobalAddress, labels: asc.GlobalAddress, left: asc.GlobalAddress,
                 result: asc.GlobalAddress, queries: int, keys: int, total: int, first: int, query_start: int,
                 rank_pitch: int, tile: asc.ConstExpr[int], padded: asc.ConstExpr[bool], mask_width: asc.ConstExpr[int],
                 mapped: asc.ConstExpr[bool], varlen_start: asc.ConstExpr[bool]):
    row = asc.get_block_idx() + first
    stop = query_start + row % queries + 1
    pad = row * 0
    if varlen_start:
        starts_g = asc.GlobalTensor()
        starts_g.set_global_buffer(left)
        stop = starts_g.get_value(row // queries) + row % queries + 1
    if mapped:
        ranks = asc.GlobalTensor()
        ranks.set_global_buffer(left)
        stop = (ranks.get_value(row // queries * rank_pitch + query_start + row % queries) // 2 - 15).max(0)
    if padded:
        padding = asc.GlobalTensor()
        padding.set_global_buffer(left)
        pad = padding.get_value(row // queries).cast(asc.int32)
        stop = (stop - pad).max(0)
    complete = stop // 4
    inp, indices, out = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    inp.set_global_buffer(scores + row * keys)
    indices.set_global_buffer(labels)
    out.set_global_buffer(result + row * total)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # Eight FP32 tiles up to the sort indices, one index tile, then
    # 3 x 512 words plus the predicate. Peak at 16K is 184 KiB.
    pipe.init_buffer(buf, mask_width * 2 + 36 * tile + 8192)
    bits = buf.get(asc.int16)
    data = buf.get(asc.float32)[mask_width // 2:]
    pairs, scratch = data[tile:], data[3 * tile:]
    order = data[8 * tile:].reinterpret_cast(asc.uint32)
    offsets = order[tile:]
    addresses = offsets[512:].reinterpret_cast(asc.int32)
    zeros = addresses[512:].reinterpret_cast(asc.float32)
    predicate = zeros[512:].reinterpret_cast(asc.uint8)
    asc.duplicate(bits, -129, count=total)
    if complete <= 512:
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        if stop:
            asc.duplicate(bits, 0, count=stop)
    else:
        asc.data_copy_pad(data, inp, asc.DataCopyExtParams(1, complete * 4, 0, 0, 0),
                          asc.DataCopyPadExtParams(dtype=asc.float32))
        asc.data_copy(order, indices, count=tile + 512)
        asc.set_flag(asc.HardEvent.MTE2_V, 0)
        asc.wait_flag(asc.HardEvent.MTE2_V, 0)
        asc.cast(scratch, order.reinterpret_cast(asc.int32), asc.RoundMode.CAST_NONE, count=tile)
        asc.duplicate(scratch[tile:], complete.cast(asc.float32), count=tile)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.compare(predicate, scratch, scratch[tile:], asc.CMPMODE.LT, count=tile)
        asc.duplicate(scratch, _MASKED, count=tile)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.select(data, predicate, data, scratch, asc.SelMode.VSEL_TENSOR_TENSOR_MODE, count=tile)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.sort(pairs, data, order, scratch, repeat_time=tile // 32, is_full_sort=True)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.gather(addresses, pairs.reinterpret_cast(asc.int32), offsets, 0, count=512)
        asc.duplicate(zeros, 0.0, count=512)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.muls(addresses, addresses, 8, count=512)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.scatter(bits.reinterpret_cast(asc.float32), zeros, addresses.reinterpret_cast(asc.uint32), 0, count=512)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.adds(addresses, addresses, 4, count=512)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.scatter(bits.reinterpret_cast(asc.float32), zeros, addresses.reinterpret_cast(asc.uint32), 0, count=512)
        asc.set_flag(asc.HardEvent.V_S, 0)
        asc.wait_flag(asc.HardEvent.V_S, 0)
        for pos in asc.range(complete * 4, stop):
            bits.set_value(pos, 0)
        asc.set_flag(asc.HardEvent.S_MTE3, 0)
        asc.wait_flag(asc.HardEvent.S_MTE3, 0)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    if total > pad:
        asc.data_copy_pad(out[pad:], bits.reinterpret_cast(asc.bfloat16),
                          asc.DataCopyExtParams(1, (total - pad) * 2, 0, 0, 0))
    if padded:
        if pad:
            asc.set_flag(asc.HardEvent.MTE3_V, 0)
            asc.wait_flag(asc.HardEvent.MTE3_V, 0)
            asc.duplicate(bits, -129, count=pad)
            asc.set_flag(asc.HardEvent.V_MTE3, 0)
            asc.wait_flag(asc.HardEvent.V_MTE3, 0)
            asc.data_copy_pad(out, bits.reinterpret_cast(asc.bfloat16), asc.DataCopyExtParams(1, pad * 2, 0, 0, 0))


def select_mask(scores, total, left_padding=None, query_start=None, layout=None):
    batch, queries, keys = scores.shape
    varlen_start = isinstance(query_start, torch.Tensor)
    if varlen_start and (left_padding is not None or layout is not None):
        raise ValueError("Per-request query_start requires unpadded, unmapped select_mask")
    q_start_scalar = 0 if varlen_start else (total - queries if query_start is None else query_start)
    if total > 16384:
        from .long_selection import long_selection
        logical = long_selection(scores, total, q_start_scalar, left_padding, layout)
        if layout is None:
            return logical
        from .mask_layout import physical_mask
        return physical_mask(layout, queries, total, q_start_scalar, logical)
    tile = max(512, 1 << (keys - 1).bit_length())
    output = scores.new_empty((batch, queries, total), dtype=torch.bfloat16)
    indices = _sort_indices(scores.device, tile)
    mask_width = max(8192, 1 << (total - 1).bit_length())
    aux = query_start if varlen_start else ((
        indices if left_padding is None else left_padding) if layout is None else layout.lookup)
    for first in range(0, batch * queries, 65535):
        launch(_select_mask, min(batch * queries - first, 65535), (scores, indices, aux, output),
               (tile, left_padding is not None, mask_width, layout is not None, varlen_start),
               dimensions=(queries, keys, total, first, q_start_scalar, 0 if layout is None else aux.stride(0)))
    if layout is not None:
        from .mask_layout import physical_mask
        return physical_mask(layout, queries, total, q_start_scalar, output)
    return output


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _causal(left: asc.GlobalAddress, result: asc.GlobalAddress, queries: int, keys: int, first: int,
            padded: asc.ConstExpr[bool]):
    row = first + asc.get_block_idx()
    stop = keys - queries + row % queries + 1
    pad = row * 0
    if padded:
        offsets = asc.GlobalTensor()
        offsets.set_global_buffer(left)
        pad = offsets.get_value(row // queries).cast(asc.int32)
    out = asc.GlobalTensor()
    out.set_global_buffer(result + row * keys)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (8192 B = 4096 i16): visible[0..2048) causal mask + prefix[2048..4096) left-pad mask (-129 = bf16 min).
    pipe.init_buffer(buf, 8192)
    visible = buf.get(asc.int16)
    prefix = visible[2048:]
    asc.duplicate(visible, -129, count=keys)
    if padded:
        asc.duplicate(prefix, -129, count=keys)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    if stop > pad:
        asc.duplicate(visible, 0, count=stop - pad)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    if keys > pad:
        asc.data_copy_pad(out[pad:], visible.reinterpret_cast(asc.bfloat16),
                          asc.DataCopyExtParams(1, (keys - pad) * 2, 0, 0, 0))
    if padded:
        if pad:
            asc.data_copy_pad(out, prefix.reinterpret_cast(asc.bfloat16), asc.DataCopyExtParams(1, pad * 2, 0, 0, 0))


def causal_mask(tokens, keys, left_padding=None):
    batch, queries = tokens.shape
    out = tokens.new_empty((batch, 1, queries, keys), dtype=torch.bfloat16)
    for first in range(0, batch * queries, 65535):
        launch(_causal, min(batch * queries - first, 65535), (tokens if left_padding is None else left_padding, out),
               (left_padding is not None, ), dimensions=(queries, keys, first))
    return out
