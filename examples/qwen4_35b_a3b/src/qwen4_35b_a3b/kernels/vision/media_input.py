# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Gather Qwen4 text/image/video embeddings and their interleaved T/H/W rotary values."""

from functools import lru_cache

import asc
import torch
from asc.runtime import config

from ..runtime.launch import launch


@lru_cache(maxsize=4)
def _angle_offsets(device, section):
    lane = torch.arange(128, dtype=torch.int32)
    half = lane % 32
    axis = torch.zeros_like(lane)
    for dim in (1, 2):
        axis[(half % 3 == dim) & (half < section[dim] * 3)] = dim
    return ((axis * 128 + lane) * 2).to(device)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _media_rows(ids: asc.GlobalAddress, embeddings: asc.GlobalAddress, table: asc.GlobalAddress,
                offsets: asc.GlobalAddress, hidden: asc.GlobalAddress, cosine: asc.GlobalAddress,
                sine: asc.GlobalAddress, ple: asc.GlobalAddress, first: int, start: int, height: int, width: int,
                source: int, visual: asc.ConstExpr[bool], padding: asc.ConstExpr[bool], vocab: asc.ConstExpr[int],
                save_ids: asc.ConstExpr[bool], eos: asc.ConstExpr[int]):
    row = first + asc.get_block_idx()
    words, src, angles, indices = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    out, co, si = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    words.set_global_buffer(ids)
    out.set_global_buffer(hidden + row * 8192)
    co.set_global_buffer(cosine + row * 64)
    si.set_global_buffer(sine + row * 64)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (6144 B, +32 B if save_ids): bf16 data(2048 emb)/axes(3x128 MRoPE)/phase(128) + i32 index[1280:] (128).
    pipe.init_buffer(buf, 6176 if save_ids else 6144)
    data = buf.get(asc.bfloat16)
    axes = data[2048:]
    phase = data[2432:]
    index = buf.get(asc.int32)[1280:]
    if visual:
        src.set_global_buffer(embeddings + (source + row) * 2048)
        angles.set_global_buffer(table + (start + row // (height * width)) * 128)
        asc.data_copy(axes, angles, count=128)
        angles.set_global_buffer(table + (start + row // width % height) * 128)
        asc.data_copy(axes[128:], angles, count=128)
        angles.set_global_buffer(table + (start + row % width) * 128)
        asc.data_copy(axes[256:], angles, count=128)
        indices.set_global_buffer(offsets)
        asc.data_copy(index, indices, count=128)
    else:
        word = words.get_value(row)
        if word < 0 or word >= vocab:
            asc.trap()
        src.set_global_buffer(embeddings + word.cast(asc.int32) * 2048)
        position = 0 if padding else start + row
        angles.set_global_buffer(table + position * 128)
        asc.data_copy(phase, angles, count=128)
    asc.data_copy(data, src, count=2048)
    if visual:
        asc.set_flag(asc.HardEvent.MTE2_V, 0)
        asc.wait_flag(asc.HardEvent.MTE2_V, 0)
        asc.gather(phase.reinterpret_cast(asc.int16), axes.reinterpret_cast(asc.int16),
                   index.reinterpret_cast(asc.uint32), 0, count=128)
        asc.set_flag(asc.HardEvent.V_MTE3, 0)
        asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    else:
        asc.set_flag(asc.HardEvent.MTE2_MTE3, 0)
        asc.wait_flag(asc.HardEvent.MTE2_MTE3, 0)
    for stream in asc.static_range(4):
        asc.data_copy(out[stream * 2048:], data, count=2048)
    asc.data_copy(co, phase, count=64)
    asc.data_copy(si, phase[64:], count=64)
    if save_ids:
        ids_out = asc.GlobalTensor()
        ids_out.set_global_buffer(ple + row)
        selected = buf.get(asc.int64)[768:]
        selected.set_value(0, eos if padding else words.get_value(row))
        asc.set_flag(asc.HardEvent.S_MTE3, 0)
        asc.wait_flag(asc.HardEvent.S_MTE3, 0)
        asc.data_copy_pad(ids_out, selected, asc.DataCopyExtParams(1, 8, 0, 0, 0))


def gather_media(text, tokens, features, spans, ple_ids=None, eos=0):
    weight = text.embed_tokens.weight
    table = text.pyasc_text_rope
    tokens = tokens.contiguous()
    hidden = weight.new_empty((*tokens.shape, 8192))
    cos = weight.new_empty((*tokens.shape, 64))
    sin = torch.empty_like(cos)
    offsets = _angle_offsets(weight.device, tuple(text.rotary_emb.mrope_section))
    for span in spans:
        pos = (span.batch, slice(span.first, span.first + span.count))
        source = features[span.kind] if span.kind > 0 else weight
        parts = source if isinstance(source, tuple) else (source, )
        base = 0
        for part in parts:
            begin = max(0, base - span.source)
            end = min(span.count, base + len(part) - span.source) if span.kind > 0 else span.count
            for first in range(begin, end, 65535):
                launch(_media_rows, min(end - first,
                                        65535), (tokens[pos], part, table, offsets, hidden[pos], cos[pos], sin[pos],
                                                 tokens[pos] if ple_ids is None else ple_ids[pos]),
                       (span.kind > 0, span.kind < 0, len(weight), ple_ids is not None, eos),
                       dimensions=(first, span.position, span.height, span.width, span.source - base))
            base += len(part)
            if end == span.count:
                break
    return hidden, (cos, sin)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _media_ranks(mask: asc.GlobalAddress, indices: asc.GlobalAddress, sums: asc.GlobalAddress, rows: int):
    tile = asc.get_block_idx()
    size = (rows - tile * 128).min(128)
    src, dst, counts = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(mask + tile * 128)
    dst.set_global_buffer(indices + tile * 128)
    counts.set_global_buffer(sums + tile * 8)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (672 B; 128-token mask tile): u8 flags(128 B) + i32 ranks[32:] (128 ranks + 1 total = 544 B).
    pipe.init_buffer(buf, 672)
    flags = buf.get(asc.uint8)
    ranks = buf.get(asc.int32)[32:]
    asc.data_copy_pad(flags, src, asc.DataCopyExtParams(1, size, 0, 0, 0), asc.DataCopyPadExtParams(dtype=asc.uint8))
    asc.set_flag(asc.HardEvent.MTE2_S, 0)
    asc.wait_flag(asc.HardEvent.MTE2_S, 0)
    total = tile * 0
    for i in asc.range(size):
        if flags.get_value(i):
            ranks.set_value(i, total)
            total += 1
        else:
            ranks.set_value(i, -1)
    ranks.set_value(128, total)
    asc.set_flag(asc.HardEvent.S_MTE3, 0)
    asc.wait_flag(asc.HardEvent.S_MTE3, 0)
    asc.data_copy_pad(dst, ranks, asc.DataCopyExtParams(1, size * 4, 0, 0, 0))
    asc.data_copy_pad(counts, ranks[128:], asc.DataCopyExtParams(1, 4, 0, 0, 0))


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _media_offsets(sums: asc.GlobalAddress, tiles: int, features: int):
    counts = asc.GlobalTensor()
    counts.set_global_buffer(sums)
    prefix = asc.get_block_idx()
    for i in asc.range(tiles):
        count = counts.get_value(i * 8)
        counts.set_value(i * 8, prefix)
        prefix += count
    if prefix != features:
        asc.trap()


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _merge_rows(ids: asc.GlobalAddress, weight: asc.GlobalAddress, features: asc.GlobalAddress,
                indices: asc.GlobalAddress, sums: asc.GlobalAddress, output: asc.GlobalAddress, first: int, base: int,
                length: int, vocab: asc.ConstExpr[int], write_text: asc.ConstExpr[bool]):
    row = first + asc.get_block_idx()
    ranks, counts, tokens = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    ranks.set_global_buffer(indices)
    counts.set_global_buffer(sums)
    tokens.set_global_buffer(ids)
    rank = ranks.get_value(row)
    feature = counts.get_value(row // 128 * 8) + rank - base
    take_text = rank < 0 and write_text
    take_feature = rank >= 0 and (feature >= 0 and feature < length)
    if take_text or take_feature:
        src, dst = asc.GlobalTensor(), asc.GlobalTensor()
        dst.set_global_buffer(output + row * 2048)
        pipe = asc.TPipe()
        buf = asc.TBuf(asc.TPosition.VECCALC)
        # UB layout (4096 B): single 2048-bf16 text embedding or visual feature row.
        pipe.init_buffer(buf, 4096)
        vec = buf.get(asc.bfloat16)
        if take_text:
            token = tokens.get_value(row)
            if token < 0 or token >= vocab:
                asc.trap()
            src.set_global_buffer(weight + token.cast(asc.int32) * 2048)
            asc.data_copy(vec, src, count=2048)
        else:
            src.set_global_buffer(features + feature * 2048)
            asc.data_copy(vec, src, count=2048)
        asc.set_flag(asc.HardEvent.MTE2_MTE3, 0)
        asc.wait_flag(asc.HardEvent.MTE2_MTE3, 0)
        asc.data_copy(dst, vec, count=2048)


def merge_packed_media(weight, ids, mask, features):
    """Resolve the engine's packed multimodal mask into text and visual embedding rows."""
    rows = ids.numel()
    if isinstance(features, torch.Tensor):
        features = (features, ) if features.ndim == 2 else features.unbind(0)
    if mask is None or mask.numel() != rows or mask.dtype != torch.bool:
        raise ValueError("A packed multimodal mask must cover every input token")
    if (rows > (1 << 31) // 2048 or len(features) == 0
            or any(f.ndim != 2 or f.size(1) != 2048 or f.dtype != weight.dtype for f in features)):
        raise ValueError("Invalid Qwen4 packed media embedding layout")
    out = weight.new_empty((rows, 2048))
    if not rows:
        return out
    ranks = ids.new_empty(rows, dtype=torch.int32)
    tiles = (rows + 127) // 128
    sums = ranks.new_empty((tiles, 8))
    ids = ids.contiguous()
    mask = mask.to(ids.device, non_blocking=True)
    launch(_media_ranks, tiles, (mask.contiguous().view(torch.uint8), ranks, sums), (), dimensions=(rows, ))
    launch(_media_offsets, 1, (sums, ), (), dimensions=(tiles, sum(len(f) for f in features)))
    base = 0
    for i, f in enumerate(features):
        source = f.contiguous()
        for first in range(0, rows, 65535):
            launch(_merge_rows, min(rows - first, 65535), (ids, weight, source, ranks, sums, out),
                   (len(weight), i == 0), dimensions=(first, base, len(f)))
        base += len(f)
    return out
