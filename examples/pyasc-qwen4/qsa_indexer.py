# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Compressed-key scoring and causal sparse KV selection for Qwen4-35B-A3B."""

import asc
import asc.runtime.config as config
import torch

from group_norm import _norm
from pyasc_qwen4.delta_norm import inverse_norm
from pyasc_qwen4.qsa_index import sparse_indices, stream
from qsa import rotate


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def pack_groups(states: asc.GlobalAddress, counts: asc.GlobalAddress, window: asc.GlobalAddress, query: int,
                columns: int, slots: int, first: int):
    row = first + asc.get_block_idx()
    batch = row // query
    src, mask, dst = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    mask.set_global_buffer(counts + (batch * columns + columns - query - 1))
    t = row % query
    current = mask.get_value(t + 1)
    if current > mask.get_value(t):
        offset = current - 1 - (mask.get_value(0) // 4) * 4
        if offset < 0:
            offset = offset - offset
        src.set_global_buffer(states + row * 256)
        dst.set_global_buffer(window + (batch * slots + offset) * 256)
        pipe = asc.TPipe()
        buf = asc.TBuf(asc.TPosition.VECCALC)
        pipe.init_buffer(buf, 512)
        data = buf.get(asc.bfloat16)
        asc.data_copy(data, src, count=256)
        asc.set_flag(asc.HardEvent.MTE2_MTE3, 0)
        asc.wait_flag(asc.HardEvent.MTE2_MTE3, 0)
        asc.data_copy(dst, data, count=256)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def pool_keys(groups: asc.GlobalAddress, pooled: asc.GlobalAddress, group_count: int, first: int):
    row = first + asc.get_block_idx()
    src, dst = asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(groups + (row + row // group_count) * 1024)
    dst.set_global_buffer(pooled + row * 128)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 3072)
    data = buf.get(asc.float32)
    raw = buf.get(asc.bfloat16)[1024:]
    for i in asc.range(4):
        asc.data_copy(raw[i * 128:], src[i * 256:], count=128)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.cast(data, raw, asc.RoundMode.CAST_NONE, count=512)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.add(data, data, data[256:], count=256)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.add(data, data, data[128:], count=128)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.muls(data, data, 0.25, count=128)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(raw, data, asc.RoundMode.CAST_RINT, count=128)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(dst, raw, count=128)


def compress(states, mask, original_mask, tail):
    batch, length, _ = states.shape
    capacity = original_mask.size(-1) - 1 if original_mask.ndim == 1 else length
    groups = (capacity + 3) // 4
    window = states.new_zeros((batch, (groups + 1) * 4, 256))
    if tail is not None:
        window[:, :4].copy_(tail)
    for first in range(0, batch * length, 65535):
        pack_groups[min(batch * length - first, 65535), stream(states)](states, mask, window, length, mask.size(1),
                                                                        window.size(1), first)
    data = window.view(batch, groups + 1, 4, 256)
    new_groups = mask[:, -1] // 4 - mask[:, -length - 1] // 4
    tail = data[torch.arange(batch, device=states.device), new_groups]
    pooled = states.new_empty((batch, groups, 128))
    for first in range(0, batch * groups, 65535):
        pool_keys[min(batch * groups - first, 65535), stream(states)](window, pooled, groups, first)
    return data[:, :-1], tail, pooled


def index_norm(x, weight, eps):
    x = x.contiguous()
    rows = x.numel() // 128
    result = torch.empty_like(x)
    inv = inverse_norm(x, 1.0 / 128, eps, stream(x))
    s = stream(x)
    for first in range(0, rows, 65535):
        n = min(rows - first, 65535)
        _norm[n, s](x.view(-1, 128)[first:], weight, inv[first:], result.view(-1, 128)[first:], 128, 1)
    return result


def indexer_forward(self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
    cache = kwargs.get("past_key_values", cache)
    batch, length = hidden_states.shape[:2]
    cos, sin = position_embeddings
    q, k = self.index_qk_proj(hidden_states).split((512, 128), dim=-1)
    q = index_norm(q.reshape(batch, length, 4, 128), self.pyasc_q_scale, self.q_layernorm.eps)
    q = rotate(q, cos, sin).transpose(1, 2)
    states = torch.cat((k, cos.expand(batch, length, 64), sin.expand(batch, length, 64)), -1)
    mask = attention_mask.reshape(-1, attention_mask.size(-1)).expand(batch, -1).int().contiguous()
    previous = cache.get_compression_tail(self.layer_idx) if cache is not None else None
    groups, tail, k = compress(states, mask, attention_mask, previous)
    k = index_norm(k, self.pyasc_k_scale, self.k_layernorm.eps)
    k = rotate(k.unsqueeze(2), groups[:, :, 0, 128:192], groups[:, :, 0, 192:]).squeeze(1)
    if cache is not None:
        k = cache.update_compressed_states(k, self.layer_idx, attention_mask, length, group_size=4, tail=tail,
                                           groups=groups)
    return sparse_indices(q, k, mask)
