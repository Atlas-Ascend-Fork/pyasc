# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Use the engine's lexical history and convolution slots for the shared PyAsc PLE."""

import torch
from vllm.forward_context import get_forward_context

from qwen4_35b_a3b.kernels.layers.embedding import ngram_rows
from qwen4_35b_a3b.kernels.deltanet.conv_window import paged_window
from qwen4_35b_a3b.kernels.layers.ple_gate import add_residual, normalized_gate_values
from qwen4_35b_a3b.kernels.deltanet.paged_recurrent import decode_conv
from qwen4_35b_a3b.kernels.deltanet.sequence_conv import convolve_sequence
from qwen4_35b_a3b.kernels.deltanet.speculative import ple_conv_spec
from qwen4_35b_a3b.kernels.layers.row_map import map_rows
from .packed_rows import packed_apply
from .paged_qsa import request_spans, step_tensors


def _gate_rows(layer, hidden_states, key, value, *, reduction_rows=None):
    return normalized_gate_values(hidden_states, key, value, layer.pyasc_gate_table, layer.norm_query, layer.norm_key,
                                  layer.norm_conv, reduction_rows=reduction_rows)


def ple_forward(layer, hidden_states, input_ids, query_start_loc, ngram_context):
    spans = request_spans.get()
    layers = get_forward_context().attn_metadata
    if not spans or layers is None:
        return hidden_states
    metadata = layers[layer.prefix]
    state = layer.kv_cache[0]
    if state.size(-1) != 8192:
        state = state.transpose(1, 2)
    decode = (len(hidden_states) == len(spans) and state.stride(-1) == 1
              and all(hi == lo + 1 and start > 0 for lo, hi, start in spans))
    uniform = step_tensors.get({}).get("uniform")
    if uniform:
        batch, width, _ = uniform
        values = ngram_rows(layer.ple_embedding, input_ids.view(batch, width), ngram_context[:batch]).view(-1, 2048)
    elif decode:
        values = ngram_rows(layer.ple_embedding, input_ids[:, None], ngram_context[:len(spans)])[:, 0]
    else:
        values = hidden_states.new_empty((len(hidden_states), 2048))
        for r, (lo, hi, _) in enumerate(spans):
            if hi > lo:
                ngram_rows(layer.ple_embedding, input_ids[lo:hi].reshape(1, -1), ngram_context[r:r + 1],
                           out=values[lo:hi])
    kv, _ = layer.kv_proj(values)
    key, value = kv.split(layer.kv_proj.output_sizes, dim=-1)
    gated, x = packed_apply(_gate_rows, layer, hidden_states, key, value)
    history = 3 * layer.short_conv_dilation
    capacity = history + layer.num_spec_tokens
    if state.size(1) < capacity:
        raise ValueError("Undersized PLE speculative state")
    state = state[:, -capacity:]
    if metadata.num_spec_decodes:
        out = _spec_conv(layer, metadata, x.reshape(-1, 8192), state, spans)
        return add_residual(hidden_states, gated, out.view_as(x))
    slots = metadata.state_indices_tensor[:len(spans)].reshape(len(spans), -1)[:, 0]
    state = state[:, :history]
    if decode:
        residual = (hidden_states.reshape(-1, 8192), gated.view(-1, 8192))
        return decode_conv(x.view(-1, 8192), state, slots, layer.pyasc_taps, layer.short_conv_dilation,
                           residual=residual).view_as(hidden_states)
    out = _ordinary(layer, x.view(-1, 8192), state, spans, slots)
    return add_residual(hidden_states, gated, out.view_as(x))


def _ordinary(layer, x, state, spans, slots):
    out = torch.empty_like(x)
    for (lo, hi, start), slot in zip(spans, slots.tolist(), strict=True):
        if hi == lo:
            continue
        if slot < 0 or slot >= state.size(0):
            raise ValueError("Invalid live PLE state slot")
        window = paged_window(x[lo:hi], state[slot], bool(start), update=True)
        convolve_sequence(window.T[None], layer.pyasc_taps, hi - lo, layer.short_conv_dilation,
                          out=out[lo:hi].view(1, hi - lo, 8192))
    return out


def _spec_conv(layer, meta, x, state, spans):
    n, size = meta.num_spec_decodes, meta.num_spec_decode_tokens
    mixed = meta.num_prefills or meta.num_decodes
    indices = meta.spec_token_indx[:size] if mixed else None
    dilation = layer.short_conv_dilation
    result = ple_conv_spec(
        map_rows(x, indices) if mixed else x[:size], state, layer.pyasc_taps, meta.spec_state_indices_tensor[:n],
        meta.spec_query_start_loc[:n + 1], meta.num_accepted_tokens[:n], dilation)
    if not mixed and size == len(x):
        return result
    out = torch.zeros_like(x)
    if not mixed:
        out[:size].copy_(result)
        return out
    map_rows(result, indices, out)
    # The backend sorts ordinary decodes before prefills, independently of lexical request order.
    count = meta.num_decodes + meta.num_prefills
    ordinary = meta.non_spec_token_indx[:meta.num_decode_tokens + meta.num_prefill_tokens]
    starts = meta.non_spec_query_start_loc[:count + 1].tolist()
    original = {lo: start for lo, hi, start in spans if hi > lo}
    order = ordinary.tolist()
    packed = [(lo, hi, original[order[lo]]) for lo, hi in zip(starts, starts[1:])]
    y = _ordinary(layer, map_rows(x, ordinary), state[:, :3 * dilation], packed, meta.state_indices_tensor[:count])
    return map_rows(y, ordinary, out)
