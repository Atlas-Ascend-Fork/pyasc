# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Exact two- and three-token PLE hashing for Qwen4-35B-A3B."""

import ctypes

import asc
import asc.runtime.config as config
import torch
from .cache_ops import update_history
import torch.nn.functional as F


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def hash_rows(history: asc.GlobalAddress, segments: asc.GlobalAddress, context: asc.GlobalAddress,
              multiplier: asc.GlobalAddress, sizes: asc.GlobalAddress, offsets: asc.GlobalAddress,
              result: asc.GlobalAddress, length: int, eos: int, start: int, packed: asc.ConstExpr[bool],
              ragged: asc.ConstExpr[bool]):
    row = start + asc.get_block_idx()
    tokens, seq, m = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    mod, base, dst = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    tokens.set_global_buffer(history)
    seq.set_global_buffer(segments)
    m.set_global_buffer(multiplier)
    mod.set_global_buffer(sizes)
    base.set_global_buffer(offsets)
    dst.set_global_buffer(result + row * 16)
    if ragged:
        ctx = asc.GlobalTensor()
        ctx.set_global_buffer(context)
        req = length - length
        for index in asc.range(1, length):
            if seq.get_value(index) <= row:
                req = index.cast(asc.int32)
        pos = row - seq.get_value(req)
        h = row
        prev = ctx.get_value(req * 2 + 1)
        older = ctx.get_value(req * 2)
        if pos > 0:
            older = prev
            prev = tokens.get_value(row - 1)
        if pos > 1:
            older = tokens.get_value(row - 2)
    else:
        t = row % length
        h = row + 2 * (row // length) + 2
        prev = tokens.get_value(h - 1)
        older = tokens.get_value(h - 2)
        if packed and t >= 2:
            if seq.get_value(row - 1) != seq.get_value(row - 2):
                older = eos.cast(asc.int64)
        if packed and t >= 1:
            if seq.get_value(row) != seq.get_value(row - 1):
                prev = eos.cast(asc.int64)
    if prev == eos:
        older = eos.cast(asc.int64)
    pair = (tokens.get_value(h) * m.get_value(0)) ^ (prev * m.get_value(1))
    triple = pair ^ (older * m.get_value(2))
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 128)
    ids = buf.get(asc.int64)
    for i in asc.range(8):
        size2 = mod.get_value(i)
        size3 = mod.get_value(i + 8)
        id2 = pair % size2
        id3 = triple % size3
        if id2 < 0:
            id2 = id2 + size2
        if id3 < 0:
            id3 = id3 + size3
        ids.set_value(i, id2 + base.get_value(i))
        ids.set_value(i + 8, id3 + base.get_value(i + 8))
    asc.set_flag(asc.HardEvent.S_MTE3, 0)
    asc.wait_flag(asc.HardEvent.S_MTE3, 0)
    asc.data_copy(dst, ids, count=16)


def hash_ids(history, multipliers, sizes, offsets, eos, seq_idx=None):
    """History is [batch, 2 + current_length], including the previous cache tail."""
    if history.ndim != 2 or history.size(1) < 3 or history.device.type != "npu":
        raise ValueError("Expected NPU token history with two context slots and at least one token")
    if multipliers.shape != (3, ) or sizes.shape != (16, ) or offsets.shape != (16, ):
        raise ValueError("Expected three multipliers and sixteen PLE heads")
    if any(x.device != history.device or x.dtype != torch.long for x in (history, multipliers, sizes, offsets)):
        raise ValueError("PLE hash operands must be int64 on the same NPU")
    batch, columns = history.shape
    length = columns - 2
    if seq_idx is not None and (seq_idx.shape != (batch, length) or seq_idx.device != history.device):
        raise ValueError("Expected one packed sequence index per current token on the input device")
    history, multipliers, sizes, offsets = (x.contiguous() for x in (history, multipliers, sizes, offsets))
    segments = history if seq_idx is None else seq_idx.long().contiguous()
    output = history.new_empty((batch, length, 16))
    stream = ctypes.c_void_p(torch.npu.current_stream(history.device).npu_stream)
    for start in range(0, batch * length, 65535):
        blocks = min(batch * length - start, 65535)
        hash_rows[blocks, stream](history, segments, history, multipliers, sizes, offsets, output, length, eos, start,
                                  seq_idx is not None, False)
    return output


def batch_hash_ids(ids, starts, context, multipliers, sizes, offsets, eos):
    """vLLM packed token IDs, request offsets and two scheduler-owned history slots."""
    requests = starts.numel() - 1
    if (ids.ndim != 1 or starts.ndim != 1 or context.ndim != 2 or context.size(1) != 2 or requests < 0
            or context.size(0) < requests or (requests == 0 and ids.numel())):
        raise ValueError("Expected flat token IDs, cumulative request offsets and two history slots per request")
    if ids.device.type != "npu" or any(x.device != ids.device for x in (starts, context, multipliers, sizes, offsets)):
        raise ValueError("Batch hash operands must be on the same NPU")
    if any(x.dtype not in (torch.int32, torch.int64) for x in (ids, starts, context)):
        raise ValueError("Request layout and token IDs must be integers")
    if (multipliers.shape != (3, ) or sizes.shape != (16, ) or offsets.shape != (16, )
            or any(x.dtype != torch.int64 for x in (multipliers, sizes, offsets))):
        raise ValueError("Expected three int64 multipliers and sixteen PLE head sizes and offsets")
    ids, starts, context = ids.long().contiguous(), starts.int().contiguous(), context.long().contiguous()
    multipliers, sizes, offsets = (x.contiguous() for x in (multipliers, sizes, offsets))
    output = ids.new_empty((ids.numel(), 16))
    stream = ctypes.c_void_p(torch.npu.current_stream(ids.device).npu_stream)
    for start in range(0, ids.numel(), 65535):
        blocks = min(ids.numel() - start, 65535)
        hash_rows[blocks, stream](ids, starts, context, multipliers, sizes, offsets, output, requests, eos, start,
                                  False, True)
    return output


def ngram_forward(self, input_ids, cache=None, **kwargs):
    cache = kwargs.get("past_key_values", cache)
    ids = input_ids.long()
    context = cache.get_conv_state(self.layer_idx, state_idx=2) if cache is not None else None
    prefix = ids.new_full((ids.size(0), 2), self.eos_token_id) if context is None else context
    # Form a private history before the in-place cache update.
    history = torch.cat((prefix, ids), dim=1)
    if cache is not None:
        tail = F.pad(ids, (1, 0), value=self.eos_token_id) if context is None and ids.size(1) == 1 else ids
        update_history(cache, self.layer_idx, history, tail)
    hashed = hash_ids(history, self.layer_multipliers, self.ngram_heads_vocab_sizes, self.ngram_heads_offsets,
                      self.eos_token_id, kwargs.get("seq_idx"))
    return self.ngram_embedding(hashed).flatten(-2)
