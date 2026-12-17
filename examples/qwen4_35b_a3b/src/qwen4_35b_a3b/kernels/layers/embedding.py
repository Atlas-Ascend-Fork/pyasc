# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Fuse Qwen4 PLE bigram/trigram hashing and BF16 embedding lookup."""

import asc
import torch
from asc.runtime import config

from ..runtime.launch import launch

# Up to this many rows the one-row kernel is as fast: decode-sized inputs are latency-bound.
_ROW_KERNEL_MAX_ROWS = 256


@asc.jit
def _ple_address(table: asc.GlobalAddress, row):
    # Each pointer increment lowers to a 32-bit element offset on 950PR.
    # Splitting the row stride keeps even the last checkpoint head addressable.
    stride = row * 8
    address = table
    for _ in asc.static_range(16):
        address = address + stride
    return address


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _ple(ids: asc.GlobalAddress, ctx: asc.GlobalAddress, seq: asc.GlobalAddress, multipliers: asc.GlobalAddress,
         sizes: asc.GlobalAddress, offsets: asc.GlobalAddress, table: asc.GlobalAddress, dst: asc.GlobalAddress,
         next_ctx: asc.GlobalAddress, batches: asc.ConstExpr[int], split_length: asc.ConstExpr[int],
         eos: asc.ConstExpr[int], cached: asc.ConstExpr[bool], packed: asc.ConstExpr[bool], first: asc.ConstExpr[int],
         per_head: asc.ConstExpr[bool], save: asc.ConstExpr[bool]):
    block = asc.get_block_idx()
    row = first + block // 16 if per_head else first + block
    if split_length:
        length = split_length
    else:
        length = asc.get_block_num() // (batches * (16 if per_head else 1))
    pos = row % length
    batch = row // length
    tokens, hist, segments = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    mul, size, offset = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    src, out = asc.GlobalTensor(), asc.GlobalTensor()
    tokens.set_global_buffer(ids)
    hist.set_global_buffer(ctx)
    segments.set_global_buffer(seq)
    mul.set_global_buffer(multipliers)
    size.set_global_buffer(sizes)
    offset.set_global_buffer(offsets)
    current = tokens.get_value(row).cast(asc.int64)
    missing = current * 0 + eos
    prev = missing
    older = missing
    if pos > 0:
        prev = tokens.get_value(row - 1).cast(asc.int64)
    elif cached:
        prev = hist.get_value(batch * 2 + 1).cast(asc.int64)
    if pos > 1:
        older = tokens.get_value(row - 2).cast(asc.int64)
    elif cached:
        older = hist.get_value(batch * 2 + pos).cast(asc.int64)
    if packed and pos >= 2:
        if segments.get_value(row - 1) != segments.get_value(row - 2):
            older = missing
    if packed and pos >= 1:
        if segments.get_value(row) != segments.get_value(row - 1):
            prev = missing
    if prev == eos:
        older = missing
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout: 128 bf16 (single head) or 2048 bf16 (16 heads x 128) + optional 32 B slot for saved pair IDs.
    width = 128 if per_head else 2048
    pipe.init_buffer(buf, width * 2 + (32 if save else 0))
    data = buf.get(asc.bfloat16)
    out.set_global_buffer(dst + block * width)
    pair = (current * mul.get_value(0)) ^ (prev * mul.get_value(1))
    triple = pair ^ (older * mul.get_value(2))
    for slot in asc.range(1 if per_head else 16):
        head = block % 16 if per_head else slot
        mixed = pair
        if head >= 8:
            mixed = triple
        modulus = size.get_value(head)
        index = mixed % modulus
        if index < 0:
            index = index + modulus
        src.set_global_buffer(_ple_address(table, index + offset.get_value(head)))
        asc.data_copy(data[slot * 128:], src, count=128)
    asc.set_flag(asc.HardEvent.MTE2_MTE3, 0)
    asc.wait_flag(asc.HardEvent.MTE2_MTE3, 0)
    asc.data_copy(out, data, count=width)
    if save:
        if pos == length - 1 and (not per_head or block % 16 == 0):
            last = missing
            if pos > 0:
                last = tokens.get_value(row - 1).cast(asc.int64)
            elif cached:
                last = hist.get_value(batch * 2 + 1).cast(asc.int64)
            pair_ids = buf.get(asc.int64)[width // 4:]
            pair_ids.set_value(0, last)
            pair_ids.set_value(1, current)
            tail = asc.GlobalTensor()
            tail.set_global_buffer(next_ctx + batch * 2)
            asc.set_flag(asc.HardEvent.S_MTE3, 0)
            asc.wait_flag(asc.HardEvent.S_MTE3, 0)
            asc.data_copy_pad(tail, pair_ids, asc.DataCopyExtParams(1, 16, 0, 0, 0))


def ngram_embedding(self, input_ids, cache=None, **kwargs):
    cache = kwargs.get("past_key_values", cache)
    ids = input_ids.contiguous()
    batch, length = ids.shape
    ctx = cache.get_conv_state(self.layer_idx, state_idx=2) if cache is not None else None
    owned = getattr(cache, "pyasc_owned_states", False) and not cache.is_recording_past(self.layer_idx)
    next_ctx = ids.new_empty((batch, 2), dtype=torch.int64) if owned else ids
    segments = kwargs.get("seq_idx")
    result = ngram_rows(self, ids, ctx, segments, next_ctx if owned else None)
    if owned:
        layer = cache.layers[self.layer_idx]
        layer.conv_states[2], layer.conv_kernel_size[2] = next_ctx, 2
        layer.has_previous_state[2] = layer.is_conv_states_initialized[2] = True
    elif cache is not None:
        tail = ids.long()
        if ctx is None and length == 1:
            tail = torch.nn.functional.pad(tail, (1, 0), value=self.eos_token_id)
        cache.update_conv_state(tail, self.layer_idx, state_idx=2, conv_kernel_size=2)
    return result


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _ple_rows(ids: asc.GlobalAddress, ctx: asc.GlobalAddress, seq: asc.GlobalAddress, multipliers: asc.GlobalAddress,
              sizes: asc.GlobalAddress, offsets: asc.GlobalAddress, table: asc.GlobalAddress, dst: asc.GlobalAddress,
              next_ctx: asc.GlobalAddress, length: int, first: int, items: int, per_block: int, eos: asc.ConstExpr[int],
              cached: asc.ConstExpr[bool], packed: asc.ConstExpr[bool], save: asc.ConstExpr[bool],
              per: asc.ConstExpr[int]):
    """`_ple` with `per_block` rows per block (per_head is False here); the 16 head sizes and offsets are
    loaded once per block and the embedding rows are written with one copy. The hash arithmetic of
    `_ple` is unchanged."""
    base = asc.get_block_idx() * per_block
    valid = (items - base).min(per_block)
    tokens, hist, segments = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    mul, size, offset, src, out = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), \
        asc.GlobalTensor()
    tokens.set_global_buffer(ids)
    hist.set_global_buffer(ctx)
    segments.set_global_buffer(seq)
    mul.set_global_buffer(multipliers)
    size.set_global_buffer(sizes)
    offset.set_global_buffer(offsets)
    out.set_global_buffer(dst)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (512 + per*4096 B): 16 i64 sizes + 16 i64 offsets + pair_ids (288 B -> bf16[144..]) + per x 2048 bf16.
    pipe.init_buffer(buf, 512 + per * 4096)
    words = buf.get(asc.int64)
    sizes_ub, offsets_ub, pair_ids = words, words[16:], words[32:]
    data = buf.get(asc.bfloat16)[144:]
    asc.data_copy(sizes_ub, size, count=16)
    asc.data_copy(offsets_ub, offset, count=16)
    factor0, factor1, factor2 = mul.get_value(0), mul.get_value(1), mul.get_value(2)
    for index in asc.range(per_block):
        item = base + index
        if item < items:
            row = first + item
            pos = row % length
            batch = row // length
            current = tokens.get_value(row).cast(asc.int64)
            missing = current * 0 + eos
            prev = missing
            older = missing
            if pos > 0:
                prev = tokens.get_value(row - 1).cast(asc.int64)
            elif cached:
                prev = hist.get_value(batch * 2 + 1).cast(asc.int64)
            if pos > 1:
                older = tokens.get_value(row - 2).cast(asc.int64)
            elif cached:
                older = hist.get_value(batch * 2 + pos).cast(asc.int64)
            if packed:
                if pos >= 2:
                    if segments.get_value(row - 1) != segments.get_value(row - 2):
                        older = missing
                if pos >= 1:
                    if segments.get_value(row) != segments.get_value(row - 1):
                        prev = missing
            if prev == eos:
                older = missing
            pair = (current * factor0) ^ (prev * factor1)
            triple = pair ^ (older * factor2)
            for slot in asc.range(16):
                mixed = pair
                if slot >= 8:
                    mixed = triple
                modulus = sizes_ub.get_value(slot)
                index2 = mixed % modulus
                if index2 < 0:
                    index2 = index2 + modulus
                src.set_global_buffer(_ple_address(table, index2 + offsets_ub.get_value(slot)))
                asc.data_copy(data[index * 2048 + slot * 128:], src, count=128)
            if save:
                if pos == length - 1:
                    last = missing
                    if pos > 0:
                        last = tokens.get_value(row - 1).cast(asc.int64)
                    elif cached:
                        last = hist.get_value(batch * 2 + 1).cast(asc.int64)
                    pair_ids.set_value(0, last)
                    pair_ids.set_value(1, current)
                    tail = asc.GlobalTensor()
                    tail.set_global_buffer(next_ctx + batch * 2)
                    asc.set_flag(asc.HardEvent.S_MTE3, 0)
                    asc.wait_flag(asc.HardEvent.S_MTE3, 0)
                    asc.data_copy_pad(tail, pair_ids, asc.DataCopyExtParams(1, 16, 0, 0, 0))
    asc.set_flag(asc.HardEvent.MTE2_MTE3, 0)
    asc.wait_flag(asc.HardEvent.MTE2_MTE3, 0)
    asc.data_copy(out[base * 2048:], data, count=valid * 2048)


def ngram_rows(self, ids, ctx=None, segments=None, next_ctx=None, *, out=None):
    batch, length = ids.shape
    weight = self.ngram_embedding.weight
    if out is None:
        out = weight.new_empty((batch * length, 2048))
    elif out.shape != (batch * length, 2048) or out.dtype != weight.dtype or not out.is_contiguous():
        raise ValueError("Invalid packed n-gram output")
    args = (ids, ids if ctx is None else ctx.contiguous(), ids if segments is None else segments.contiguous(),
            self.layer_multipliers, self.ngram_heads_vocab_sizes, self.ngram_heads_offsets, weight)
    per_head = len(out) < 128
    if per_head or len(out) <= _ROW_KERNEL_MAX_ROWS:
        rows_per_launch = 4095 if per_head else 65535
        for start in range(0, len(out), rows_per_launch):
            count = min(len(out) - start, rows_per_launch)
            constants = (batch, length if count < len(out) else 0, self.eos_token_id, ctx is not None, segments
                         is not None, start, per_head, next_ctx is not None)
            launch(_ple, count * 16 if per_head else count, (*args, out[start:], ids if next_ctx is None else next_ctx),
                   constants)
        return out.view(batch, length, 2048)
    per = 32
    per_block = 8 if len(out) <= 2048 else 32
    for start in range(0, len(out), 65535):
        count = min(len(out) - start, 65535)
        constants = (self.eos_token_id, ctx is not None, segments is not None, next_ctx is not None, per)
        launch(_ple_rows, -(-count // per_block), (*args, out[start:], ids if next_ctx is None else next_ctx),
               constants, dimensions=(length, start, count, per_block))
    return out.view(batch, length, 2048)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _token_rows(ids: asc.GlobalAddress, table: asc.GlobalAddress, dst: asc.GlobalAddress,
                vocabulary: asc.ConstExpr[int], streams: asc.ConstExpr[int]):
    row = asc.get_block_idx()
    selected, src, out = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    selected.set_global_buffer(ids)
    if vocabulary:
        index = selected.get_value(row)
        if index < 0 or index >= vocabulary:
            asc.trap()
        token = index.cast(asc.int32)
    else:
        token = row
    src.set_global_buffer(table + token * 2048)
    out.set_global_buffer(dst + row * streams * 2048)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (4096 B): single 2048-bf16 token embedding broadcast across `streams` HC streams.
    pipe.init_buffer(buf, 4096)
    values = buf.get(asc.bfloat16)
    asc.data_copy(values, src, count=2048)
    asc.set_flag(asc.HardEvent.MTE2_MTE3, 0)
    asc.wait_flag(asc.HardEvent.MTE2_MTE3, 0)
    for stream in asc.static_range(streams):
        asc.data_copy(out[stream * 2048:], values, count=2048)


def token_embedding(self, input):
    weight = self.weight
    if (input.dtype not in (torch.int32, torch.int64) or not weight.is_contiguous() or weight.size(1) != 2048
            or weight.dtype != torch.bfloat16 or input.device != weight.device or self.max_norm is not None):
        return type(self).forward(self, input)
    return token_rows(weight, input)


def token_rows(weight, input, streams=1):
    ids = input.contiguous().view(-1)
    output = weight.new_empty((ids.numel(), streams * 2048))
    for start in range(0, ids.numel(), 65535):
        batch = ids[start:start + 65535]
        launch(_token_rows, len(batch), (batch, weight, output[start:]), (weight.size(0), streams))
    return output.view(*input.shape, streams * 2048)


def expand_streams(embeds):
    if embeds.ndim != 2 or embeds.size(-1) != 2048 or embeds.dtype != torch.bfloat16:
        raise ValueError("Expected Qwen4 BF16 input embeddings")
    rows = embeds.contiguous()
    output = rows.new_empty((len(rows), 8192))
    for start in range(0, len(rows), 65535):
        part = rows[start:start + 65535]
        launch(_token_rows, len(part), (part, part, output[start:]), (0, 4))
    return output


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _lexical_history(tokens: asc.GlobalAddress, ends: asc.GlobalAddress, mapping: asc.GlobalAddress,
                     result: asc.GlobalAddress, live: int, capacity: int, pitch: int, eos: asc.ConstExpr[int]):
    first = asc.get_block_idx() * 16
    rows = (capacity - first).min(16)
    ids, offsets, slots, output = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    ids.set_global_buffer(tokens)
    offsets.set_global_buffer(ends)
    slots.set_global_buffer(mapping)
    output.set_global_buffer(result + first * 2)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (128 B = 32 i32): 16 requests x 2 (older, prev) token IDs for PLE n-gram context.
    pipe.init_buffer(buf, 128)
    ctx = buf.get(asc.int32)
    for i in asc.range(rows):
        r = first + i
        prev, older = r * 0 + eos, r * 0 + eos
        if r < live:
            slot = slots.get_value(r).cast(asc.int32)
            end = offsets.get_value(slot).cast(asc.int32)
            if end > 0:
                prev = ids.get_value(slot * pitch + end - 1).cast(asc.int32)
            if end > 1:
                older = ids.get_value(slot * pitch + end - 2).cast(asc.int32)
        ctx.set_value(2 * i, older)
        ctx.set_value(2 * i + 1, prev)
    asc.set_flag(asc.HardEvent.S_MTE3, 0)
    asc.wait_flag(asc.HardEvent.S_MTE3, 0)
    asc.data_copy_pad(output, ctx, asc.DataCopyExtParams(1, rows * 8, 0, 0, 0))


def lexical_history(tokens, ends, mapping, live, result, eos):
    if (result.shape[1:] != (2, ) or result.dtype != torch.int32 or not result.is_contiguous() or tokens.ndim != 2
            or tokens.stride(1) != 1 or not ends.is_contiguous() or not mapping.is_contiguous()
            or live > min(len(mapping), len(result)) or tokens.stride(0) * len(tokens) >= 1 << 31):
        raise ValueError("Invalid Qwen4 lexical history buffers")
    if len(result):
        launch(_lexical_history, (len(result) + 15) // 16, (tokens, ends, mapping, result), (eos, ),
               dimensions=(live, len(result), tokens.stride(0)))
    return result
