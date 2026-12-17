# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Apply request-specific token constraints to Qwen4 sampling logits on the NPU."""

import asc
import torch
from asc.runtime import config

from ..runtime.launch import launch

_MASKED = -float("inf")
SORT_THRESHOLD = 64


@asc.jit
def _tile_range(ids, n, col, size, capacity: asc.ConstExpr[int], ordered: asc.ConstExpr[bool]):
    begin, end = col * 0, n
    if ordered and n >= SORT_THRESHOLD:
        left, right = col * 0 - 1, col * 0 - 1
        for i in asc.static_range(capacity.bit_length()):
            step = 1 << (capacity.bit_length() - i - 1)
            if left + step < n:
                if ids.get_value(left + step) < col:
                    left += step
            if right + step < n:
                if ids.get_value(right + step) < col + size:
                    right += step
        begin, end = left + 1, right + 1
    return begin, end


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _bias(logits: asc.GlobalAddress, mapping: asc.GlobalAddress, positions: asc.GlobalAddress,
          allow_counts: asc.GlobalAddress, allow_ids: asc.GlobalAddress, bias_counts: asc.GlobalAddress,
          bias_ids: asc.GlobalAddress, bias_values: asc.GlobalAddress, min_lens: asc.GlobalAddress,
          stop_counts: asc.GlobalAddress, stop_ids: asc.GlobalAddress, restore: asc.GlobalAddress,
          tile_flags: asc.GlobalAddress, output: asc.GlobalAddress, width: int, tiles: int, first: int,
          strides: asc.ConstExpr[tuple], stage: asc.ConstExpr[int], ordered: asc.ConstExpr[bool]):
    job = first + asc.get_block_idx()
    row, col = job // tiles, job % tiles * 2048
    size = (width - col).min(2048)
    slots = asc.GlobalTensor()
    slots.set_global_buffer(mapping)
    slot = slots.get_value(row).cast(asc.int32)
    lengths, pos, stops, flags, stats = (asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(),
                                         asc.GlobalTensor())
    lengths.set_global_buffer(min_lens)
    pos.set_global_buffer(positions)
    stops.set_global_buffer(stop_counts)
    flags.set_global_buffer(restore)
    stats.set_global_buffer(tile_flags + row * tiles)
    suppress = pos.get_value(row) + 1 < lengths.get_value(slot) and stops.get_value(slot) > 0
    process = True
    if stage == 2:
        process = suppress and flags.get_value(slot) != 0
        if process:
            for i in range(tiles):
                process = process and stats.get_value(i) == 0
    if process:
        src, dst, allow, allowed, biases, ids, values, endings = (asc.GlobalTensor(), asc.GlobalTensor(),
                                                                  asc.GlobalTensor(), asc.GlobalTensor(),
                                                                  asc.GlobalTensor(), asc.GlobalTensor(),
                                                                  asc.GlobalTensor(), asc.GlobalTensor())
        src.set_global_buffer(logits + row * width + col)
        dst.set_global_buffer(output + row * width + col)
        allow.set_global_buffer(allow_counts)
        allowed.set_global_buffer(allow_ids + slot * strides[0])
        biases.set_global_buffer(bias_counts)
        ids.set_global_buffer(bias_ids + slot * strides[1])
        values.set_global_buffer(bias_values + slot * strides[2])
        endings.set_global_buffer(stop_ids + slot * strides[3])
        pipe = asc.TPipe()
        buf = asc.TBuf(asc.TPosition.VECCALC)
        # UB layout (24832 B; 2048-vocab tile): fp32 x(2048)/original(2048) = 16384 B, bf16 raw[4096:] (4096 B) + aux.
        pipe.init_buffer(buf, 24832)
        x = buf.get(asc.float32)
        original, raw = x[2048:], x[4096:].reinterpret_cast(asc.bfloat16)
        asc.data_copy_pad(raw, src, asc.DataCopyExtParams(1, size * 2, 0, 0, 0),
                          asc.DataCopyPadExtParams(dtype=asc.bfloat16))
        asc.set_flag(asc.HardEvent.MTE2_V, 0)
        asc.wait_flag(asc.HardEvent.MTE2_V, 0)
        n = allow.get_value(slot)
        if stage == 1:
            asc.duplicate(x, _MASKED, count=size.ceildiv(64) * 64)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
        if n:
            asc.cast(original, raw, asc.RoundMode.CAST_NONE, count=size)
            asc.duplicate(x, _MASKED, count=size)
            asc.set_flag(asc.HardEvent.V_S, 0)
            asc.wait_flag(asc.HardEvent.V_S, 0)
            begin, end = _tile_range(allowed, n, col, size, strides[0], ordered)
            for i in asc.range(begin, end):
                offset = allowed.get_value(i) - col
                if offset >= 0 and offset < size:
                    x.set_value(offset, original.get_value(offset))
        else:
            asc.cast(x, raw, asc.RoundMode.CAST_NONE, count=size)
            asc.set_flag(asc.HardEvent.V_S, 0)
            asc.wait_flag(asc.HardEvent.V_S, 0)
        begin, end = _tile_range(ids, biases.get_value(slot), col, size, strides[1], ordered)
        for i in asc.range(begin, end):
            offset = ids.get_value(i) - col
            if offset >= 0 and offset < size:
                x.set_value(offset, x.get_value(offset) + values.get_value(i))
        if suppress:
            for i in range(stops.get_value(slot)):
                offset = endings.get_value(i) - col
                if offset >= 0 and offset < size:
                    if stage != 2 or not (_MASKED < x.get_value(offset) and x.get_value(offset) < float("inf")):
                        x.set_value(offset, _MASKED)
        if stage == 1:
            # Report whether any non-stop logit survives in this tile.
            asc.set_flag(asc.HardEvent.S_V, 0)
            asc.wait_flag(asc.HardEvent.S_V, 0)
            valid = original.reinterpret_cast(asc.uint8)
            asc.compare_scalar(valid, x, _MASKED, asc.CMPMODE.GT, count=size.ceildiv(64) * 64)
            asc.set_flag(asc.HardEvent.V_S, 0)
            asc.wait_flag(asc.HardEvent.V_S, 0)
            words = valid.reinterpret_cast(asc.int32)
            bits = row * 0
            for i in range(size.ceildiv(32)):
                bits = bits | words.get_value(i)
            flag = x[6144:].reinterpret_cast(asc.int32)
            flag.set_value(0, bits)
            asc.set_flag(asc.HardEvent.S_MTE3, 0)
            asc.wait_flag(asc.HardEvent.S_MTE3, 0)
            asc.data_copy_pad(stats[job % tiles:], flag, asc.DataCopyExtParams(1, 4, 0, 0, 0))
        asc.set_flag(asc.HardEvent.S_MTE3, 0)
        asc.wait_flag(asc.HardEvent.S_MTE3, 0)
        asc.data_copy_pad(dst, x, asc.DataCopyExtParams(1, size * 4, 0, 0, 0))


def biased_logits(logits, slots, positions, allow, bias, stops, restore, *, check_restore, ordered=False):
    rows, width = logits.shape
    tiles = (width + 2047) // 2048
    scores = logits.new_empty((rows, width), dtype=torch.float32)
    tile_flags = scores.new_empty((rows, tiles), dtype=torch.int32) if check_restore else slots
    strides = (allow[1].stride(0), bias[1].stride(0), bias[2].stride(0), stops[2].stride(0))
    # Structured decoding restores finite stop logits only when the entire row is masked.
    for stage in ((1, 2) if check_restore else (0, )):
        for first in range(0, rows * tiles, 65535):
            launch(_bias, min(65535, rows * tiles - first),
                   (logits, slots, positions, *allow, *bias, *stops, restore, tile_flags, scores),
                   (strides, stage, ordered), dimensions=(width, tiles, first))
    return scores


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _bad_words(scores: asc.GlobalAddress, mapping: asc.GlobalAddress, words: asc.GlobalAddress,
               offsets: asc.GlobalAddress, counts: asc.GlobalAddress, tokens: asc.GlobalAddress,
               prompt_lens: asc.GlobalAddress, total_lens: asc.GlobalAddress, width: int, first: int,
               strides: asc.ConstExpr[tuple]):
    row = first + asc.get_block_idx()
    slots, count, prompt, total = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    slots.set_global_buffer(mapping)
    count.set_global_buffer(counts)
    prompt.set_global_buffer(prompt_lens)
    total.set_global_buffer(total_lens)
    slot = slots.get_value(row).cast(asc.int32)
    history, ends, ids, dst = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    ends.set_global_buffer(offsets + slot * strides[1])
    ids.set_global_buffer(words + slot * strides[0])
    history.set_global_buffer(tokens + slot * strides[2])
    dst.set_global_buffer(scores + row * width)
    length = total.get_value(slot)
    generated = length - prompt.get_value(slot)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # 32B-aligned scalar buffer holding single fp32 -inf mask value for banned token writes.
    pipe.init_buffer(buf, 32)
    masked = buf.get(asc.float32)
    masked.set_value(0, _MASKED)
    asc.set_flag(asc.HardEvent.S_MTE3, 0)
    asc.wait_flag(asc.HardEvent.S_MTE3, 0)
    for word in range(count.get_value(slot)):
        start, end = ends.get_value(word), ends.get_value(word + 1)
        prefix = end - start - 1
        if prefix >= 0 and prefix <= generated:
            match = prefix >= 0
            for j in range(prefix):
                match = match and history.get_value(length - prefix + j) == ids.get_value(start + j)
            if match:
                token = ids.get_value(end - 1)
                if token >= 0 and token < width:
                    asc.data_copy_pad(dst[token:], masked, asc.DataCopyExtParams(1, 4, 0, 0, 0))


def mask_bad_words(scores, slots, words, offsets, counts, history, prompt_lens, total_lens):
    strides = (words.stride(0), offsets.stride(0), history.stride(0))
    for first in range(0, len(scores), 65535):
        launch(_bad_words, min(65535,
                               len(scores) - first),
               (scores, slots, words, offsets, counts, history, prompt_lens, total_lens), (strides, ),
               dimensions=(scores.size(1), first))


@asc.jit
def _matches(history, marker, at, length, end):
    matches = at >= 0 and at + length <= end
    if matches:
        for j in range(length):
            matches = matches and history.get_value(at + j) == marker.get_value(j)
    return matches


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _thinking(scores: asc.GlobalAddress, mapping: asc.GlobalAddress, budgets: asc.GlobalAddress,
              token_ids: asc.GlobalAddress, total_lens: asc.GlobalAddress, starts: asc.GlobalAddress,
              ends: asc.GlobalAddress, scans: asc.GlobalAddress, start_ids: asc.GlobalAddress,
              end_ids: asc.GlobalAddress, forced_ids: asc.GlobalAddress, temperatures: asc.GlobalAddress, width: int,
              first: int, spec: asc.ConstExpr[tuple]):
    pitch, start_size, end_size, forced_size = spec
    row = first + asc.get_block_idx()
    slots, limits = asc.GlobalTensor(), asc.GlobalTensor()
    slots.set_global_buffer(mapping)
    slot = slots.get_value(row).cast(asc.int32)
    limits.set_global_buffer(budgets)
    budget = limits.get_value(slot)
    if budget >= 0:
        history, lengths, last_start, last_end, scan = (asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(),
                                                        asc.GlobalTensor(), asc.GlobalTensor())
        start_seq, end_seq, forced, temps, out = (asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(),
                                                  asc.GlobalTensor(), asc.GlobalTensor())
        history.set_global_buffer(token_ids + slot * pitch)
        lengths.set_global_buffer(total_lens)
        last_start.set_global_buffer(starts + slot)
        last_end.set_global_buffer(ends + slot)
        scan.set_global_buffer(scans + slot)
        start_seq.set_global_buffer(start_ids)
        end_seq.set_global_buffer(end_ids)
        forced.set_global_buffer(forced_ids)
        temps.set_global_buffer(temperatures)
        out.set_global_buffer(scores + row * width)
        length = lengths.get_value(slot)
        start, end, cursor = last_start.get_value(0), last_end.get_value(0), scan.get_value(0)
        if cursor > length:
            start, end, cursor = row * 0 - 1, row * 0 - 1, row * 0
        if cursor == 0 and (start < 0 and end < 0):
            for offset in range(length):
                if start < 0 and end < 0:
                    i = length - offset - 1
                    if _matches(history, start_seq, i, start_size, length):
                        start = i
                    if _matches(history, end_seq, i, end_size, length):
                        end = i
        else:
            for i in asc.range(cursor, length):
                if _matches(history, start_seq, i, start_size, length):
                    start = i
                if _matches(history, end_seq, i, end_size, length):
                    end = i
        pipe = asc.TPipe()
        buf = asc.TBuf(asc.TPosition.VECCALC)
        # UB layout (128 B = 4 x 32B-aligned i32 slots): [0]=last_start, [8]=last_end, [16]=next scan cursor.
        pipe.init_buffer(buf, 128)
        state = buf.get(asc.int32)
        state.set_value(0, start)
        state.set_value(8, end)
        state.set_value(16, (length - max(start_size, end_size) + 1).max(0))
        asc.set_flag(asc.HardEvent.S_MTE3, 0)
        asc.wait_flag(asc.HardEvent.S_MTE3, 0)
        scalar = asc.DataCopyExtParams(1, 4, 0, 0, 0)
        asc.data_copy_pad(last_start, state, scalar)
        asc.data_copy_pad(last_end, state[8:], scalar)
        asc.data_copy_pad(scan, state[16:], scalar)
        if start > end and length - start - start_size >= budget:
            prefix = row * 0
            for n in asc.static_range(1, forced_size):
                if _matches(history, forced, length - n, n, length):
                    prefix = row * 0 + n
            token = forced.get_value(prefix)
            value = state[24:].reinterpret_cast(asc.float32)
            temp = temps.get_value(slot)
            value.set_value(0, 1.e9)
            if temp != 0.0 and temp != 1.0:
                value.set_value(0, 1.e9 / temp)
            asc.set_flag(asc.HardEvent.S_MTE3, 0)
            asc.wait_flag(asc.HardEvent.S_MTE3, 0)
            asc.data_copy_pad(out[token:], value, scalar)


def enforce_thinking_budget(scores, slots, budgets, history, total_lens, cache, markers, temperatures):
    spec = (history.stride(0), *(m.numel() for m in markers))
    for first in range(0, len(scores), 65535):
        launch(_thinking, min(65535,
                              len(scores) - first),
               (scores, slots, budgets, history, total_lens, *cache, *markers, temperatures), (spec, ),
               dimensions=(scores.size(1), first))
