# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Dense and compressed-group Qwen4 attention for dynamic text caches."""

import math
from types import MethodType

from qwen4_35b_a3b.kernels.attention.qsa_forward import cube_attention as _cube_attention

import torch
from transformers import DynamicCache
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    apply_rotary_pos_emb,
    prepare_compression_groups,
    select_topk_indices,
)


@torch.no_grad()
def install_attention(layer):
    projections = (layer.q_proj, layer.k_proj, layer.v_proj)
    sizes = tuple(p.out_features for p in projections)
    if (sizes == (8192, 512, 512) and all(p.in_features == 2048 and p.bias is None and p.weight.dtype == torch.bfloat16
                                          and p.weight.device.type == "npu" for p in projections)):
        packed = torch.cat([p.weight.detach() for p in projections])
        for proj, rows in zip(projections, packed.split(sizes), strict=True):
            proj.weight.set_(rows)
        layer.register_buffer("pyasc_qkv", packed, persistent=False)
    indexer = layer.indexer
    if (indexer.index_n_heads, indexer.index_kv_heads, indexer.index_head_dim, indexer.compress_ratio) == (4, 1, 128,
                                                                                                           4):
        for norm in (indexer.q_layernorm, indexer.k_layernorm):
            norm.register_buffer("pyasc_scale", 1.0 + norm.weight.detach().float(), persistent=False)
    layer.forward = MethodType(bounded_attention_forward, layer)


def visible_keys(attention_mask, length):
    counts = attention_mask[:, 1:]
    valid = counts > attention_mask[:, :-1]
    return valid[:, None, :] & valid[:, -length:, None] & (counts[:, None, :] <= counts[:, -length:, None])


def _append_compressed(indexer, keys, position_embeddings, counts, cache):
    batch, length, width = keys.shape
    cos, sin = position_embeddings
    if (hasattr(cache, "pyasc_index_buffers") and hasattr(indexer.k_layernorm, "pyasc_scale")
            and keys.dtype == cos.dtype == sin.dtype == torch.bfloat16 and cos.size(-1) == sin.size(-1) == 64):
        from qwen4_35b_a3b.kernels.attention.index_cache import append_groups
        bank = append_groups(indexer, keys, cos, sin, cache, counts.size(1) - 1)
        if bank is not None:
            return bank
    states = torch.cat((keys, cos.expand(batch, -1, -1), sin.expand(batch, -1, -1)), dim=-1)
    groups, tail = prepare_compression_groups(states, counts, indexer.compress_ratio,
                                              cache.get_compression_tail(indexer.layer_idx))
    keys, cos, sin = groups.split((width, cos.size(-1), sin.size(-1)), dim=-1)
    if (hasattr(indexer.k_layernorm, "pyasc_scale") and keys.dtype == cos.dtype == sin.dtype == torch.bfloat16
            and cos.size(-1) == 64 and groups.numel() < 1 << 31):
        from qwen4_35b_a3b.kernels.attention.rotary import index_heads
        keys = index_heads(keys, cos[:, :, 0], sin[:, :, 0], indexer.k_layernorm.pyasc_scale, indexer.k_layernorm.eps,
                           pool=True)
    else:
        keys = indexer.k_layernorm(keys.float().mean(2).to(keys.dtype))
        keys = apply_rotary_pos_emb(keys.unsqueeze(2), cos=cos[:, :, 0], sin=sin[:, :, 0], unsqueeze_dim=2)
    return cache.update_compressed_states(keys.squeeze(2), indexer.layer_idx, counts, length,
                                          group_size=indexer.compress_ratio, tail=tail, groups=groups)


def short_context_indices(self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
    if (attention_mask.ndim != 2 or attention_mask.size(-1) - 1 > self.token_budget
            or (cache is not None and not isinstance(cache, DynamicCache))):
        return type(self).forward(self, hidden_states, position_embeddings, attention_mask, cache=cache, **kwargs)

    length = hidden_states.size(1)
    if cache is not None:
        # Retain compressed keys so a later decode step can cross the sparse budget.
        keys = self.index_qk_proj(hidden_states)[..., -self.index_head_dim:]
        _append_compressed(self, keys, position_embeddings, attention_mask, cache)

    positions = torch.arange(attention_mask.size(1) - 1, device=attention_mask.device)
    return torch.where(visible_keys(attention_mask, length), positions, -1)


def _index_operands(indexer, hidden, position_embeddings, counts, cache):
    batch, length = hidden.shape[:2]
    width, heads = indexer.index_head_dim, indexer.index_n_heads
    query, raw_keys = indexer.index_qk_proj(hidden).split((heads * width, width), dim=-1)
    keys = _append_compressed(indexer, raw_keys, position_embeddings, counts, cache)
    cos, sin = position_embeddings
    query = query.reshape(batch, length, heads, width)
    if (hasattr(indexer.q_layernorm, "pyasc_scale") and query.dtype == cos.dtype == sin.dtype == torch.bfloat16
            and cos.size(-1) == 64 and hidden.numel() < 1 << 31):
        from qwen4_35b_a3b.kernels.attention.rotary import index_heads
        query = index_heads(query, cos, sin, indexer.q_layernorm.pyasc_scale, indexer.q_layernorm.eps, fp32=True)
    else:
        query = apply_rotary_pos_emb(indexer.q_layernorm(query), cos=cos, sin=sin, unsqueeze_dim=2)
    return query, keys


def unpadded_selection_mask(indexer, hidden, position_embeddings, counts, cache, *, additive_dtype=None):
    """Select complete groups and append the causal partial group in physical KV order."""
    batch, length = hidden.shape[:2]
    total = counts.size(1) - 1
    width, heads, group = indexer.index_head_dim, indexer.index_n_heads, indexer.compress_ratio
    query, keys = _index_operands(indexer, hidden, position_embeddings, counts, cache)
    if (heads == 4 and width == 128 and query.device.type == "npu" and keys.size(1) > 0
            and batch * length * heads * ((keys.size(1) + 15) // 16 * 16) < 1 << 31):
        from qwen4_35b_a3b.kernels.attention.index_score import index_scores
        scores = index_scores(query, keys)
    else:
        scores = torch.bmm(query.float().reshape(batch, length * heads, width), keys.float().transpose(1, 2))
        scores = scores.view(batch, length, heads, -1).relu().sum(-2) / math.sqrt(width)

    fused_mask = (group == 4 and indexer.token_budget == 2048 and 2048 < total and batch * length * total < 1 << 31
                  and additive_dtype == torch.bfloat16 and scores.device.type == "npu")
    if fused_mask:
        from qwen4_35b_a3b.kernels.attention.qsa_mask import select_mask
        return select_mask(scores, total, getattr(cache, "pyasc_left_padding", None),
                           layout=getattr(cache, "pyasc_mask_layout", None))
    stop = torch.arange(total - length + 1, total + 1, device=hidden.device)[:, None]
    complete = stop // group
    group_ids = torch.arange(keys.size(1), device=hidden.device)
    selected = select_topk_indices(scores.masked_fill(group_ids >= complete, -torch.inf), indexer.token_budget // group)
    # Slot zero absorbs -1. Reserve one extra group for an uncompressed cache tail.
    mask = torch.zeros(batch, length, keys.size(1) + 2, device=hidden.device, dtype=torch.bool)
    mask.scatter_(2, selected + 1, True)
    visible = mask[..., 1:].repeat_interleave(group, dim=-1)[..., :total]
    positions = torch.arange(total, device=hidden.device)
    visible = visible | ((positions >= complete * group) & (positions < stop))
    if additive_dtype is None:
        return visible
    return torch.zeros_like(visible, dtype=additive_dtype).masked_fill_(~visible, torch.finfo(additive_dtype).min)


def _supports_mask(mask, shape, device):
    return (mask is None
            or (mask.device == device and mask.dtype in (torch.float32, torch.bfloat16) and mask.ndim <= len(shape)
                and all(a == 1 or a == b for a, b in zip(reversed(mask.shape), reversed(shape)))))


def _attention_weights(scores, mask, scaling):
    batch, _, queries, keys = scores.shape
    if (scores.device.type == "npu" and scores.dtype == torch.bfloat16 and scores.is_contiguous() and keys > 0
            and _supports_mask(mask, scores.shape, scores.device)):
        shared = mask is None or (mask.shape == (batch, 1, queries, keys) and mask.dtype == scores.dtype)
        if shared and 16 <= queries and queries % 16 == 0 and keys <= 1024:
            from qwen4_35b_a3b.kernels.vision.vision_softmax import vision_softmax

            return vision_softmax(scores, scaling, mask)
        from qwen4_35b_a3b.kernels.attention.qsa_softmax import masked_softmax
        return masked_softmax(scores, mask, scaling)
    scaled = scores * scaling
    if mask is not None:
        scaled = scaled + mask
    return torch.softmax(scaled, dim=-1, dtype=torch.float32).to(scores.dtype)


def grouped_attention(q, k, v, mask, scaling, *, contiguous_output=True):
    batch, heads, length, width = q.shape
    kv_heads, keys = k.shape[1:3]
    if _supports_cube(q, k, v, mask):
        return _cube_attention(q, k, v, mask, scaling, batch * kv_heads, contiguous_output=contiguous_output)
    # Fold the query heads sharing each KV head into the row dimension of a BMM.
    queries = q.reshape(batch * kv_heads, heads // kv_heads * length, width)
    key = k.reshape(batch * kv_heads, keys, width)
    scores = torch.bmm(queries, key.transpose(1, 2)).view(batch, heads, length, keys)
    weights = _attention_weights(scores, mask, scaling)
    value = v.reshape(batch * kv_heads, keys, width)
    out = torch.bmm(weights.reshape(batch * kv_heads, -1, keys), value).view(batch, heads, length, width)
    return out.transpose(1, 2).contiguous(), weights


def _supports_cube(q, k, v, mask):
    batch, heads, length, width = q.shape
    keys = k.size(2)
    return (q.device.type == "npu" and q.dtype == k.dtype == v.dtype == torch.bfloat16
            and q.device == k.device == v.device and k.shape == v.shape and k.size(0) == batch
            and width == k.size(-1) == 256 and heads % k.size(1) == 0 and keys > 0
            and batch * heads * length * ((keys + 15) // 16 * 16) < 1 << 31
            and _supports_mask(mask, (batch, heads, length, keys), q.device))


def _update_kv(cache, layer_idx, keys, values, kwargs):
    capacity = getattr(cache, "pyasc_kv_capacity", 0)
    # DataCopyParams uint16 src_gap <= 65535 blocks (16 bf16/block = 32 B) past the 256-elem row.
    if (capacity and keys.shape == values.shape and keys.size(1) == 2 and keys.size(-1) == 256
            and keys.dtype == values.dtype == torch.bfloat16 and keys.device == values.device and all(
                t.stride(-1) == 1 and (t.size(2) == 1 or
                                       (256 <= t.stride(2) <= 65535 * 16 + 256 and t.stride(2) % 16 == 0))
                for t in (keys, values))):
        from qwen4_35b_a3b.kernels.attention.kv_cache import append_kv

        layer = cache.layers[layer_idx]
        start = layer.get_seq_length()
        if not layer.is_initialized:
            layer.lazy_initialization(keys, values)
            shape = (keys.size(0), 2, capacity, 256)
            layer.pyasc_kv_buffers = keys.new_empty(shape), values.new_empty(shape)
        buffers = getattr(layer, "pyasc_kv_buffers", None)
        if buffers is not None and start + keys.size(2) <= capacity:
            layer.keys, layer.values = append_kv(keys, values, *buffers, start)
            return layer.keys, layer.values
    # A transition from the fast path must leave the dynamic layer owning the full prefix.
    if capacity and hasattr(cache.layers[layer_idx], "pyasc_kv_buffers"):
        del cache.layers[layer_idx].pyasc_kv_buffers
    return cache.update(keys, values, layer_idx, kwargs=kwargs)


def _tiled_sparse_context(indexer, hidden, angles, counts, cache, q, k, v, gate, scale):
    """Keep only one query window of FP32 index scores and BF16 attention weights alive."""
    from qwen4_35b_a3b.kernels.attention.index_score import index_scores
    from qwen4_35b_a3b.kernels.attention.qsa_forward import sparse_window_context
    from qwen4_35b_a3b.kernels.attention.sparse_cube import compact_qsa, supports_compact_qsa
    from qwen4_35b_a3b.kernels.attention.qsa_gate import gate_output
    from qwen4_35b_a3b.kernels.attention.qsa_mask import select_mask

    batch, heads, length, width = q.shape
    total = k.size(2)
    indexed_q, bank = _index_operands(indexer, hidden, angles, counts, cache)
    output = q.new_empty((batch, length, heads * width))
    unpadded = cache.pyasc_left_padding is None and not hasattr(cache, "pyasc_mask_layout")
    compact_all = unpadded and supports_compact_qsa(q[:, :, :1], k, v, total - length, scale)
    # Cap per-window score buffer at 32M elements; align compact QSA window to 56-core multiples [56..224].
    window = (max(56, min(224, ((32 << 20) // total // 56) *
                          56)) if compact_all else max(1, min(256, (32 << 20) // (batch * heads * total))))
    for start in range(0, length, window):
        end = min(length, start + window)
        key_end = total - length + end if unpadded else total
        keys = key_end if total > 16384 else total
        scores = index_scores(indexed_q[:, start:end], bank[:, :(keys + 3) // 4])
        query_start = total - length + start
        query = q[:, :, start:end]
        if unpadded and supports_compact_qsa(query, k, v, query_start, scale):
            context = compact_qsa(query, k, v, scores, query_start)
        else:
            mask = select_mask(scores, keys, cache.pyasc_left_padding, query_start,
                               getattr(cache, "pyasc_mask_layout", None))
            context = sparse_window_context(query, k[:, :, :keys], v[:, :, :keys], mask[:, None], scale, key_end)
        gate_output(context, gate[:, start:end], output[:, start:end])
    return output


def bounded_attention_forward(self, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
    sparse = ((getattr(cache, "pyasc_sparse_unpadded", False) or getattr(cache, "pyasc_track_selection", False))
              and attention_mask.size(1) - 1 > self.indexer.token_budget and self.indexer.index_kv_heads == 1
              and self.indexer.token_budget % self.indexer.compress_ratio == 0)
    use_indices = not sparse and not hasattr(cache, "pyasc_attention_mask")
    if use_indices and (self.training or hidden_states.device.type != "npu" or hidden_states.dtype != torch.bfloat16
                        or self.head_dim != 256 or self.config._attn_implementation != "eager" or attention_mask is None
                        or attention_mask.ndim != 2 or (cache is not None and not isinstance(cache, DynamicCache))):
        return type(self).forward(self, hidden_states, position_embeddings, attention_mask, cache=cache, **kwargs)
    shape = (*hidden_states.shape[:-1], -1, self.head_dim)
    packed = getattr(self, "pyasc_qkv", None)
    # Packed QKV width 9216 = 8192 (Q + gate) + 512 (K) + 512 (V); stay within int32 element offsets.
    if (packed is not None and hidden_states.dtype == packed.dtype
            and hidden_states.numel() // 2048 <= (1 << 31) // 9216):
        from qwen4_35b_a3b.kernels.linear.routed_projection import project_shared

        result = project_shared(hidden_states.reshape(-1, 2048).contiguous(), packed)
        query, key, value = result.view(*hidden_states.shape[:-1], 9216).split((8192, 512, 512), dim=-1)
    else:
        query, key, value = self.q_proj(hidden_states), self.k_proj(hidden_states), self.v_proj(hidden_states)
    q, gate = query.unflatten(-1, (-1, 2 * self.head_dim)).chunk(2, dim=-1)
    k = key.view(shape)
    v = value.view(shape).transpose(1, 2)
    if (q.shape[0] * q.shape[1] <= (1 << 31) // 9216 and q.shape[-2:] == (16, 256) and k.shape[-2:] == (2, 256)
            and q.dtype == torch.bfloat16 and position_embeddings[0].shape[-1] == 64
            and position_embeddings[0].dtype == position_embeddings[1].dtype == q.dtype):
        from qwen4_35b_a3b.kernels.attention.rotary import rotate_qk
        if hasattr(self.q_norm, "pyasc_scale") and self.q_norm.eps == self.k_norm.eps:
            q, k = rotate_qk(q, k, *position_embeddings, (self.q_norm.pyasc_scale, self.k_norm.pyasc_scale),
                             self.q_norm.eps)
        else:
            q, k = rotate_qk(self.q_norm(q), self.k_norm(k), *position_embeddings)
    else:
        q, k = apply_rotary_pos_emb(
            self.q_norm(q).transpose(1, 2),
            self.k_norm(k).transpose(1, 2), *position_embeddings)
    if cache is not None:
        k, v = _update_kv(cache, self.layer_idx, k, v, kwargs)
    if (sparse and getattr(cache, "pyasc_owned_states", False) and hasattr(cache, "pyasc_index_buffers")
            and (k.size(2) > 8192 or q.size(0) * q.size(2) * k.size(2) > 32 << 20) and self.indexer.token_budget == 2048
            and q.dtype == torch.bfloat16):
        out = _tiled_sparse_context(self.indexer, hidden_states, position_embeddings, attention_mask, cache, q, k, v,
                                    gate, self.scaling)
        return self.o_proj(out), None
    if sparse or use_indices:
        if use_indices:
            from qwen4_35b_a3b.kernels.attention.qsa_mask import indices_mask

            indices = self.indexer(hidden_states, position_embeddings, attention_mask, cache=cache, **kwargs)
            mask = indices_mask(indices, k.size(2))
        else:
            mask = unpadded_selection_mask(self.indexer, hidden_states, position_embeddings, attention_mask, cache,
                                           additive_dtype=q.dtype)
        if _supports_cube(q, k, v, mask[:, None]):
            # Preserve the sparse reference's per-query-head grid without expanding KV in memory.
            out, weights = _cube_attention(q, k, v, mask[:, None], self.scaling,
                                           q.size(0) * q.size(1), contiguous_output=False)
        else:
            out, weights = grouped_attention(q, k, v, mask[:, None], self.scaling)
    else:
        if getattr(cache, "pyasc_track_selection", False):
            raw = self.indexer.index_qk_proj(hidden_states)[..., -self.indexer.index_head_dim:]
            _append_compressed(self.indexer, raw, position_embeddings, attention_mask, cache)
        out, weights = grouped_attention(q, k, v, cache.pyasc_attention_mask, self.scaling, contiguous_output=False)
    if (gate.shape[-2:] == (16, 256) and gate.dtype == out.dtype == torch.bfloat16 and gate.device.type == "npu"
            and max(gate.stride(0) * gate.size(0), gate.numel()) < 1 << 31):
        from qwen4_35b_a3b.kernels.attention.qsa_gate import gate_output

        out = gate_output(out, gate)
    else:
        out = out.flatten(-2) * gate.flatten(-2).sigmoid()
    return self.o_proj(out), weights
