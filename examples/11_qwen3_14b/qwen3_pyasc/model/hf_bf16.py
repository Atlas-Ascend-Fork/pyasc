# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""The HF BF16 Qwen3 decoder layer used for prefill and decode."""
from functools import partial

import torch

from qwen3_pyasc.kernels.hf_bf16_ops import (
    _head_geometry,
    _normalized_rope,
    _tensor,
    canonical_add,
    canonical_rmsnorm,
    canonical_rope as canonical_rope,
    canonical_swiglu,
)
from qwen3_pyasc.runtime.decode_buffers import decode_empty
from qwen3_pyasc.runtime.launch import launch


def canonical_layer(hidden, layer, cfg, *, mode, cos, sin, positions, k_cache, v_cache, table, slots, sequences,
                    indices, weights_layout='io', exclusive_slots=False, final_rows=None, normalized_input=None,
                    next_norm_weight=None):
    """Run one decoder layer. Decode may carry the next RMSNorm across layers.

    On final-layer prefill, an empty final_rows can select a KV-cache write only.
    """
    from qwen3_pyasc.kernels.vector_ops import cast_bf16

    _check_layer(hidden, layer, cfg, mode, weights_layout)
    projection = _layer_projection(weights_layout)
    residual_input = hidden if hidden.dtype == torch.bfloat16 else cast_bf16(hidden)
    normalized = normalized_input
    if normalized is None:
        normalized = canonical_rmsnorm(residual_input, layer.input_norm, cfg.rms_norm_eps, name='layer.input_norm')
    elif (normalized.shape != residual_input.shape or normalized.dtype != torch.bfloat16
          or normalized.device != residual_input.device):
        raise ValueError('Precomputed input normalization must match the BF16 residual')

    residual_input, projected = _self_attention(normalized, residual_input, layer, cfg, projection, mode=mode, cos=cos,
                                                sin=sin, positions=positions, k_cache=k_cache, v_cache=v_cache,
                                                table=table, slots=slots, sequences=sequences, indices=indices,
                                                exclusive_slots=exclusive_slots, final_rows=final_rows)
    if projected is None:
        return None

    residual, mlp_input = canonical_rmsnorm(residual_input, layer.post_norm, cfg.rms_norm_eps, name='layer.post_norm',
                                            residual_delta=projected)
    down = _feed_forward(mlp_input, layer, projection)
    if next_norm_weight is not None:
        return canonical_rmsnorm(residual, next_norm_weight, cfg.rms_norm_eps, name='layer.input_norm',
                                 residual_delta=down)
    return canonical_add(residual, down, name='layer.output', carry=True)


def _check_layer(hidden, layer, cfg, mode, weights_layout):
    _tensor(hidden, 'hidden')
    if mode not in ('prefill', 'decode'):
        raise ValueError('Canonical layer mode must be prefill or decode')
    if weights_layout not in ('io', 'oi', 'nz'):
        raise ValueError("weights_layout must explicitly be 'io', 'oi' or 'nz'")
    if hidden.ndim != 2 or hidden.shape[1] != cfg.hidden_size:
        raise ValueError('Canonical layer hidden must be [rows,hidden_size]')
    if cfg.hidden_size != cfg.num_attention_heads * cfg.head_dim:
        raise ValueError('Canonical layer hidden size and attention geometry differ')
    if any(getattr(layer, name, None) is not None for name in ('q_bias', 'k_bias', 'v_bias')):
        raise ValueError('The canonical Qwen3-14B layer requires bias-free Q/K/V projections')


def _layer_projection(layout):
    if layout == 'nz':
        from qwen3_pyasc.kernels.gemm.linear_nz_bf16 import linear_nz_bf16
        return partial(linear_nz_bf16, output_dtype=torch.bfloat16)
    from qwen3_pyasc.kernels.gemm.linear_bf16 import linear_bf16, linear_bf16_io
    linear = linear_bf16_io if layout == 'io' else linear_bf16

    def project(x, weight, *, name):
        return linear(x, weight, output_dtype=torch.bfloat16)

    return project


def _self_attention(normalized, residual_input, layer, cfg, projection, *, mode, cos, sin, positions, k_cache, v_cache,
                    table, slots, sequences, indices, exclusive_slots, final_rows):
    """Write K/V, attend to the causal prefix, and select the matching residual rows."""
    from qwen3_pyasc.kernels.attention.hf_paged_attention import _hf_paged_attention, hf_paged_attention

    rows, width = residual_input.shape
    q = projection(normalized, layer.q, name='q')
    k = projection(normalized, layer.k, name='k')
    v = projection(normalized, layer.v, name='v')
    q = q.view(rows, cfg.num_attention_heads, cfg.head_dim)
    k = k.view(rows, cfg.num_key_value_heads, cfg.head_dim)
    v = v.view(rows, cfg.num_key_value_heads, cfg.head_dim)
    q = _normalized_rope(q, layer.q_norm, cos, sin, positions, cfg.rms_norm_eps, 'layer.q')
    if (exclusive_slots and indices is not None and k.shape[1:] == (8, 128) and layer.k_norm.dtype == torch.float32):
        from qwen3_pyasc.kernels.norm_rope.hf_head_rope import key_norm_rope_store_kernel
        from qwen3_pyasc.kernels.attention.paged_attention import _check_inputs
        _check_inputs(q, k, v, k_cache, v_cache, table, slots, sequences, indices, 'BSND')
        tokens, _ = _head_geometry(k, layer.k_norm, cos, sin, positions, cfg.rms_norm_eps)
        # The runner checked every writable slot and its logical page before
        # entering the layer. All query windows read their own causal prefix.
        launch(key_norm_rope_store_kernel, min(40, tokens), k.device, k, layer.k_norm, cos, sin,
               positions, k_cache, tokens, cos.shape[0], float(cfg.rms_norm_eps), v, v_cache, slots, indices,
               slots.numel(), k_cache.shape[0] * 128)
        attend = partial(_hf_paged_attention, append=False)
        if mode == 'prefill' and final_rows is not None:
            if not final_rows:
                return None, None
            batch, first, count, start = sequences[-1]
            if first > 0 and final_rows == [(rows - 1, batch)] and first + count == rows:
                # Compute the full final causal window with its original mask.
                # Its predecessors are already present in this layer's cache.
                q, k, v = q[first:], k[first:], v[first:]
                positions, indices = positions[first:], indices[first:]
                residual_input = residual_input[first:]
                sequences = [(batch, 0, count, start)]
                rows = count
    else:
        k = _normalized_rope(k, layer.k_norm, cos, sin, positions, cfg.rms_norm_eps, 'layer.k')
        attend = hf_paged_attention

    # This entry appends the canonical K/V once and computes heads in parallel
    # directly from paged cache. O is kept separate so
    # its GEMM output is rounded before the residual addition.
    if mode == 'prefill' and len(sequences) > 1:
        from qwen3_pyasc.model.scheduling import hf_attention_segments
        attended = decode_empty(('hf_attention', 'group_output'), (rows, width), dtype=torch.bfloat16,
                                device=residual_input.device)
        for batch, first, count, start in hf_attention_segments(sequences):
            part = slice(first, first + count)
            attend(q[part], k[part], v[part], k_cache, v_cache, table, slots, [(batch, 0, count, start)], indices[part],
                   out=attended[part])
    else:
        attended = attend(q, k, v, k_cache, v_cache, table, slots, sequences, indices, positions=positions)
    projected = projection(attended.view(rows, width), layer.o, name='o')
    return residual_input, projected


def _feed_forward(mlp_input, layer, projection):
    if getattr(layer, 'gate_up', None) is None:
        gate = projection(mlp_input, layer.gate, name='gate')
        up = projection(mlp_input, layer.up, name='up')
        activated = canonical_swiglu(gate, up, name='layer.swiglu')
    else:
        joined = projection(mlp_input, layer.gate_up, name='gate_up')
        activated = canonical_swiglu(joined, name='layer.swiglu')
    return projection(activated, layer.down, name='down')
