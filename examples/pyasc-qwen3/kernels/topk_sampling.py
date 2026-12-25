# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Select and sample at most 32 candidates per row without sorting the full vocabulary."""

import ctypes
from functools import lru_cache

import asc
import asc.runtime.config as config
import torch


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def sort_tiles(values: asc.GlobalAddress, ids: asc.GlobalAddress, best: asc.GlobalAddress, best_ids: asc.GlobalAddress,
               tiles: int, shared_ids: asc.ConstExpr[bool], first_tile: int):
    tile = first_tile + asc.get_block_idx()
    src, indices, dst, out_ids = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    # Reduce each 1024-element input tile to its top 32 (score, id) candidates.
    src.set_global_buffer(values + tile * 1024)
    if shared_ids:
        indices.set_global_buffer(ids + (tile % tiles) * 1024)
    else:
        indices.set_global_buffer(ids + tile * 1024)
    dst.set_global_buffer(best + tile * 32)
    out_ids.set_global_buffer(best_ids + tile * 32)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (32768 B = 8192 fp32 words): fp32 x[0..1024) (4096 B), u32 idx[1024..2048) (4096 B),
    # fp32 ordered[2048..4096) (8192 B; 32x32 (score, id) pairs = 2048 words),
    # fp32 scratch[4096..8192) (16384 B; stage-1 uses 2048 words, aliases raw bf16[0..1024) = 2048 B on load).
    pipe.init_buffer(buf, 32768)
    x = buf.get(asc.float32)
    idx = buf.get(asc.uint32)[1024:]
    ordered = x[2048:]
    scratch = x[4096:]
    raw = scratch.reinterpret_cast(asc.bfloat16)
    if src.dtype == asc.bfloat16:
        asc.data_copy(raw, src, count=1024)
    else:
        asc.data_copy(x, src, count=1024)
    asc.data_copy(idx.reinterpret_cast(asc.int32), indices, count=1024)
    # Sync MTE2 -> V on HardEvent ID 0.
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    if src.dtype == asc.bfloat16:
        asc.cast(x, raw, asc.RoundMode.CAST_NONE, count=1024)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    # 32 repeats x 32 (fp32, u32) pairs = 1024 elems -> 32 sorted lists of 64 words (256 B) each.
    asc.sort32(ordered, x, idx, 32)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    # Merge four sorted lists at a time. Only their first 32 candidates can survive.
    # Stage 1: 8 groups x 4 lists (64 words = 32 pairs each; 256 words/group); valid_bit=15 (0b1111), repeat=1.
    for group in asc.static_range(8):
        lists = ordered[group * 256:]
        sources = asc.MrgSortSrcList(asc.float32, lists, lists[64:], lists[128:], lists[192:])
        asc.mrg_sort(scratch[group * 256:], sources, asc.MrgSort4Info([32, 32, 32, 32], False, 15, 1))
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    # Stage 2: 2 groups x 4 merged lists (spaced by 256 words = 1024 words/group), keeping top 32 pairs each.
    for group in asc.static_range(2):
        lists = scratch[group * 1024:]
        sources = asc.MrgSortSrcList(asc.float32, lists, lists[256:], lists[512:], lists[768:])
        asc.mrg_sort(ordered[group * 256:], sources, asc.MrgSort4Info([32, 32, 32, 32], False, 15, 1))
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    # Stage 3: merge final 2 lists (ordered[0:], ordered[256:]); valid_bit=3 (0b0011, first 2 inputs active).
    sources = asc.MrgSortSrcList(asc.float32, ordered, ordered[256:], ordered, ordered)
    asc.mrg_sort(scratch, sources, asc.MrgSort4Info([32, 32, 0, 0], False, 3, 1))
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    # The hardware merge interleaves each FP32 score with its uint32 token ID.
    # GatherMaskParams(src0_blk_stride=1, repeat=1 = 256 B = 32 pairs, src0_rep_stride=8 blocks, src1_rep_stride=0).
    # Normal mode (reduce_mode=False, mask=0): pattern 1 = even lanes (scores), pattern 2 = odd lanes (uint32 IDs).
    params = asc.GatherMaskParams(1, 1, 8, 0)
    asc.gather_mask(x, scratch, 1, False, 0, params)
    asc.gather_mask(idx, scratch.reinterpret_cast(asc.uint32), 2, False, 0, params)
    # Sync V -> MTE3 on HardEvent ID 0, then write 32 scores and 32 int32 IDs.
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(dst, x, count=32)
    asc.data_copy(out_ids, idx.reinterpret_cast(asc.int32), count=32)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def draw(values: asc.GlobalAddress, ids: asc.GlobalAddress, kval: asc.GlobalAddress, pval: asc.GlobalAddress,
         uniform: asc.GlobalAddress, out: asc.GlobalAddress, inv_temp: float, scale: asc.ConstExpr[bool],
         first_row: int):
    row = first_row + asc.get_block_idx()
    x, order, k, p, u, dst = (asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(),
                              asc.GlobalTensor(), asc.GlobalTensor())
    # 32 candidates/row; 16-elem output stride (64 B int32 / 128 B int64) isolates scalar GM cache lines.
    x.set_global_buffer(values + row * 32)
    order.set_global_buffer(ids + row * 32)
    k.set_global_buffer(kval)
    p.set_global_buffer(pval)
    u.set_global_buffer(uniform)
    dst.set_global_buffer(out + row * 16)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (128 B): fp32 local[0..32) (32 * 4 B); sync MTE2 -> V and V -> S on HardEvent ID 0.
    pipe.init_buffer(buf, 128)
    local = buf.get(asc.float32)
    asc.data_copy(local, x, count=32)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.adds(local, local, 0.0 - x.get_value(0), count=32)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    if scale:
        asc.muls(local, local, inv_temp, count=32)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.exp(local, local, count=32)
    asc.set_flag(asc.HardEvent.V_S, 0)
    asc.wait_flag(asc.HardEvent.V_S, 0)
    limit = k.get_value(row)
    total = local.get_value(0)
    for i in asc.range(1, limit):
        total += local.get_value(i)
        local.set_value(i, total)
    threshold = p.get_value(row) * total
    cutoff = row - row
    for i in asc.range(limit - 1):
        if local.get_value(i) < threshold:
            cutoff = i + 1
    choice = row - row
    target = u.get_value(row) * local.get_value(cutoff)
    for i in asc.range(cutoff):
        if local.get_value(i) <= target:
            choice = i + 1
    dst.set_value(0, order.get_value(choice).cast(dst.dtype))


@lru_cache(maxsize=8)
def token_ids(vocab, device):
    return torch.arange(vocab, device=device, dtype=torch.int32)


def sample_top32(logits, k, p, uniforms, *, inv_temp=1.0, output_dtype=torch.int32):
    """Rank BF16 or FP32 logits and temperature-scale only the surviving candidates."""
    batch, width = logits.shape
    if batch == 0:
        return logits.new_empty((0, ), dtype=output_dtype)
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    shared = True
    # Iterative 1024 -> 32 tile reduction; chunk launches to Ascend's 16-bit max grid blockDim (65535).
    ids = token_ids((width + 1023) // 1024 * 1024, logits.device)
    while True:
        tiles = (width + 1023) // 1024
        pad = tiles * 1024 - width
        if pad:
            logits = torch.nn.functional.pad(logits, (0, pad), value=-torch.inf)
            if not shared:
                ids = torch.nn.functional.pad(ids, (0, pad))
        values = logits.new_empty((batch, tiles * 32), dtype=torch.float32)
        index = ids.new_empty(values.shape)
        for first in range(0, batch * tiles, 65535):
            count = min(65535, batch * tiles - first)
            sort_tiles[count, stream](logits, ids, values, index, tiles, shared, first)
        if tiles == 1:
            break
        logits, ids = values, index
        width, shared = values.size(1), False
    # 16-elem output row stride avoids scalar GM cache-line sharing across cores.
    out = ids.new_empty((batch, 16), dtype=output_dtype)
    for first in range(0, batch, 65535):
        count = min(65535, batch - first)
        draw[count, stream](values, index, k, p, uniforms, out, inv_temp, inv_temp != 1.0, first)
    return out[:, 0].contiguous()
