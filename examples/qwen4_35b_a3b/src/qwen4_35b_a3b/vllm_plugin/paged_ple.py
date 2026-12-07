# Copyright (c) 2026 The PyAsc Contributors.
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
from qwen4_35b_a3b.kernels.layers.group_norm import group_norm
from qwen4_35b_a3b.kernels.layers.ple_gate import add_residual, gate_values
from qwen4_35b_a3b.kernels.deltanet.paged_recurrent import decode_conv
from qwen4_35b_a3b.kernels.deltanet.sequence_conv import convolve_sequence
from .paged_qsa import request_spans


def ple_forward(layer, hidden_states, input_ids, query_start_loc, ngram_context):
    spans = request_spans.get()
    layers = get_forward_context().attn_metadata
    if not spans or layers is None:
        return hidden_states
    metadata = layers[layer.prefix]
    state = layer.kv_cache[0]
    if state.size(-1) != 8192:
        state = state.transpose(1, 2)
    slots = metadata.state_indices_tensor[:len(spans)].reshape(len(spans), -1)[:, 0]
    decode = (len(hidden_states) == len(spans) and state.stride(-1) == 1
              and all(hi == lo + 1 and start > 0 for lo, hi, start in spans))
    if decode:
        values = ngram_rows(layer.ple_embedding, input_ids[:, None], ngram_context[:len(spans)])[:, 0]
    else:
        values = hidden_states.new_empty((len(hidden_states), 2048))
        for r, (lo, hi, _) in enumerate(spans):
            if hi > lo:
                ngram_rows(layer.ple_embedding, input_ids[lo:hi].reshape(1, -1), ngram_context[r:r + 1],
                           out=values[lo:hi])
    kv, _ = layer.kv_proj(values)
    key, value = kv.split(layer.kv_proj.output_sizes, dim=-1)
    key = group_norm(key, layer.norm_key.pyasc_scale, layer.norm_key.eps)
    query = group_norm(hidden_states, layer.norm_query.pyasc_scale, layer.norm_query.eps)
    gated, x = gate_values(query, key, value, layer.pyasc_gate_table, layer.norm_conv)
    history = 3 * layer.short_conv_dilation
    if decode:
        conv = decode_conv(x.view(-1, 8192), state[:, -history:], slots, layer.pyasc_taps, layer.short_conv_dilation)
        return add_residual(hidden_states, gated, conv)
    out = torch.empty_like(x)
    for (lo, hi, start), slot in zip(spans, slots.tolist(), strict=True):
        if hi == lo:
            continue
        if slot < 0 or slot >= state.size(0):
            raise ValueError("Invalid live PLE state slot")
        window = paged_window(x[lo:hi], state[slot, -history:], bool(start), update=True)
        convolve_sequence(window.T[None], layer.pyasc_taps, hi - lo, layer.short_conv_dilation,
                          out=out[lo:hi].view(1, hi - lo, 8192))
    return add_residual(hidden_states, gated, out)
