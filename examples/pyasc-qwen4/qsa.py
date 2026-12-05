# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Qwen4 partial rotary embedding, dynamic KV append and sparse attention."""
import ctypes

import asc
import asc.runtime.config as config
import torch
from pyasc_qwen4.gates import activation
from pyasc_qwen4.bf16_math import binary
from transformers.cache_utils import DynamicLayer
from transformers.masking_utils import build_attention_mask_from_topk
from pyasc_qwen4.qsa_attention import attention
from pyasc_qwen4.rotary import rotate
from pyasc_qwen4.selection_mask import additive_mask


def stream(x):
    return ctypes.c_void_p(torch.npu.current_stream(x.device).npu_stream)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _write_kv(keys: asc.GlobalAddress, values: asc.GlobalAddress, key_cache: asc.GlobalAddress,
              val_cache: asc.GlobalAddress, incoming: int, total: int, offset: int, start: int):
    row = asc.get_block_idx() + start
    to = (row // incoming * total + offset + row % incoming) * 256
    k, v, ko, vo = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    k.set_global_buffer(keys + row * 256)
    v.set_global_buffer(values + row * 256)
    ko.set_global_buffer(key_cache + to)
    vo.set_global_buffer(val_cache + to)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 1024)
    data = buf.get(asc.int16)
    asc.data_copy(data, k, count=256)
    asc.data_copy(data[256:], v, count=256)
    asc.set_flag(asc.HardEvent.MTE2_MTE3, 0)
    asc.wait_flag(asc.HardEvent.MTE2_MTE3, 0)
    asc.data_copy(ko, data, count=256)
    asc.data_copy(vo, data[256:], count=256)


def update_cache(cache, k, v, idx, kwargs):
    if idx >= len(cache.layers) or cache.offloading or type(cache.layers[idx]).update is not DynamicLayer.update:
        return cache.update(k, v, idx, kwargs=kwargs)
    layer = cache.layers[idx]
    if not layer.is_initialized:
        layer.lazy_initialization(k, v)
    old = layer.get_seq_length()
    batch, heads, length, width = k.shape
    new_k = k.new_empty((batch, heads, old + length, width))
    new_v = torch.empty_like(new_k)
    parts = [(k, v, length, old)]
    if old:
        parts.append((layer.keys, layer.values, old, 0))
    for keys, vals, count, offset in parts:
        rows = batch * heads * count
        keys = keys.contiguous().view(torch.int16)
        vals = vals.contiguous().view(torch.int16)
        for start in range(0, rows, 65535):
            _write_kv[min(rows - start, 65535), stream(k)](keys, vals, new_k.view(torch.int16), new_v.view(torch.int16),
                                                           count, old + length, offset, start)
    layer.keys, layer.values = new_k, new_v
    return new_k, new_v


def qsa_forward(self, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
    shape = hidden_states.shape[:-1]
    q, gate = self.q_proj(hidden_states).view(*shape, 16, 512).chunk(2, dim=-1)
    k = self.k_proj(hidden_states).view(*shape, 2, 256)
    v = self.v_proj(hidden_states).view(*shape, 2, 256).transpose(1, 2)
    cos, sin = position_embeddings
    q = rotate(self.q_norm(q), cos, sin)
    k = rotate(self.k_norm(k), cos, sin)
    if cache is not None:
        k, v = update_cache(cache, k, v, self.layer_idx, kwargs)
    indices = self.indexer(hidden_states=hidden_states, position_embeddings=position_embeddings,
                           attention_mask=attention_mask, cache=cache, **kwargs)
    if self.config._attn_implementation == "eager" and q.dtype == torch.bfloat16:
        mask = additive_mask(indices, k.size(-2))
    else:
        mask = build_attention_mask_from_topk(self.config, topk_indices=indices, query_states=q, kv_length=k.size(-2))
    y, weights = attention(q, k, v, mask, self.scaling)
    return self.o_proj(binary(y, activation(gate), multiply=True).reshape(*shape, -1)), weights
