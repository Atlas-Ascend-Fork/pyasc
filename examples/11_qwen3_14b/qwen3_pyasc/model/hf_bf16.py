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
                    next_norm_weight=None, contiguous_kv=False, decode_rows=0, packed_mlp_input=False, joined_qkv=None,
                    prefill_spans=None):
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
                                                exclusive_slots=exclusive_slots, final_rows=final_rows,
                                                contiguous_kv=contiguous_kv, decode_rows=decode_rows,
                                                joined_qkv=joined_qkv, prefill_spans=prefill_spans)
    if projected is None:
        return None

    residual, mlp_input = canonical_rmsnorm(residual_input, layer.post_norm, cfg.rms_norm_eps, name='layer.post_norm',
                                            residual_delta=projected, packed_output=packed_mlp_input)
    down = _feed_forward(mlp_input, layer, projection, packed_input=packed_mlp_input)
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
                    table, slots, sequences, indices, exclusive_slots, final_rows, contiguous_kv=False, decode_rows=0,
                    joined_qkv=None, prefill_spans=None):
    """Write K/V, attend to the causal prefix, and select the matching residual rows."""
    from qwen3_pyasc.kernels.attention.hf_paged_attention import _hf_paged_attention, hf_paged_attention

    rows, width = residual_input.shape
    if joined_qkv is not None:
        from qwen3_pyasc.kernels.gemm.panel_mlp import project_mlp
        if (not exclusive_slots or indices is None or joined_qkv.shape != (7168, 5120)
                or (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim) != (40, 8, 128)):
            raise ValueError('Joined QKV requires 14B geometry and exclusive paged writes')
        packed = project_mlp(normalized, joined_qkv, 512, 'qkv')
        q = decode_empty(('hf_attention', 'joined_query'), (rows, 40, 128), dtype=packed.dtype, device=packed.device)
        k = packed[:, 5120:6144].view(rows, 8, 128)
        v = packed[:, 6144:].view(rows, 8, 128)
    else:
        q = projection(normalized, layer.q, name='q').view(rows, cfg.num_attention_heads, cfg.head_dim)
        k = projection(normalized, layer.k, name='k').view(rows, cfg.num_key_value_heads, cfg.head_dim)
        v = projection(normalized, layer.v, name='v').view(rows, cfg.num_key_value_heads, cfg.head_dim)
        q = _normalized_rope(q, layer.q_norm, cos, sin, positions, cfg.rms_norm_eps, 'layer.q')
    stored = exclusive_slots and indices is not None and k.shape[1:] == (8, 128) and layer.k_norm.dtype == torch.float32
    if stored or joined_qkv is not None:
        from qwen3_pyasc.kernels.attention.paged_attention import _check_inputs
        _check_inputs(q, k, v, k_cache, v_cache, table, slots, sequences, indices, 'BSND', cached_kv=joined_qkv
                      is not None)
        if joined_qkv is not None:
            from qwen3_pyasc.kernels.norm_rope.hf_head_rope import joined_norm_rope_store
            for gamma in (layer.q_norm, layer.k_norm):
                _head_geometry(q, gamma, cos, sin, positions, cfg.rms_norm_eps)
            args = (packed, layer.q_norm, layer.k_norm, cos, sin, positions, q, k_cache, v_cache, slots, indices, rows,
                    cos.shape[0], float(cfg.rms_norm_eps), slots.numel(), k_cache.shape[0] * 128)
            if rows >= 128:
                from qwen3_pyasc.kernels.norm_rope.joined_row import joined_row_norm_rope_store
                launch(joined_row_norm_rope_store, 40, q.device, *args)
            else:
                key_blocks = min(8, rows)
                launch(joined_norm_rope_store, key_blocks + min(32, rows * 5), q.device, *args, key_blocks)
        else:
            from qwen3_pyasc.kernels.norm_rope.hf_head_rope import key_norm_rope_store_kernel
            tokens, _ = _head_geometry(k, layer.k_norm, cos, sin, positions, cfg.rms_norm_eps)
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
    if mode == 'decode' and rows > 32 and stored:
        from qwen3_pyasc.kernels.attention.contiguous_decode import contiguous_decode_attention
        attended = decode_empty(('hf_attention', 'verify_output'), (rows, width), dtype=q.dtype, device=q.device)
        for first in range(0, rows, 32):
            part = slice(first, first + 32)
            local = [(owner, row - first, count, start) for owner, row, count, start in sequences[part]]
            if contiguous_kv:
                attended[part].copy_(
                    contiguous_decode_attention(q[part], k_cache, v_cache, table, positions[part], local))
            else:
                attend(q[part], k[part], v[part], k_cache, v_cache, table, slots, local, indices[part],
                       positions=positions[part], out=attended[part])
    elif contiguous_kv and mode == 'decode' and stored and q.shape[1:] == (40, 128):
        from qwen3_pyasc.kernels.attention.contiguous_decode import contiguous_decode_attention
        attended = contiguous_decode_attention(q, k_cache, v_cache, table, positions, sequences)
    elif mode == 'prefill' and len(sequences) > 1:
        from qwen3_pyasc.model.scheduling import hf_attention_segments
        attended = decode_empty(('hf_attention', 'group_output'), (rows, width), dtype=torch.bfloat16,
                                device=residual_input.device)
        if decode_rows:
            decode = slice(0, decode_rows)
            if contiguous_kv:
                from qwen3_pyasc.kernels.attention.contiguous_decode import contiguous_decode_attention
                attended[decode].copy_(
                    contiguous_decode_attention(q[decode], k_cache, v_cache, table, positions[decode],
                                                sequences[:decode_rows]))
            else:
                attend(q[decode], k[decode], v[decode], k_cache, v_cache, table, slots, sequences[:decode_rows],
                       indices[decode], positions=positions[decode], out=attended[decode])
        scheduled = prefill_spans if prefill_spans is not None else (
            (*entry, False) for entry in hf_attention_segments(sequences[decode_rows:]))
        for batch, first, count, start, pipeline in scheduled:
            part = slice(first, first + count)
            if pipeline:
                from qwen3_pyasc.kernels.attention.pipelined_prefill import pipelined_prefill
                pipelined_prefill(q[part], k_cache, v_cache, table[batch], start, attended[part])
                continue
            attend(q[part], k[part], v[part], k_cache, v_cache, table, slots, [(batch, 0, count, start)], indices[part],
                   out=attended[part])
    else:
        attended = attend(q, k, v, k_cache, v_cache, table, slots, sequences, indices, positions=positions)
    projected = projection(attended.view(rows, width), layer.o, name='o')
    return residual_input, projected


def _feed_forward(mlp_input, layer, projection, *, packed_input=False):
    panel = getattr(layer, 'mlp_panel', 0)
    if panel:
        from qwen3_pyasc.kernels.gemm.panel_mlp import project_mlp
        rows = mlp_input.shape[0]
        packed = rows > 32 and rows % 16 == 0
        if packed_input and panel == 512 and rows >= 256 and rows % 256 == 0 and layer.gate_up.shape == (34816, 5120):
            from qwen3_pyasc.kernels.mlp.fused_gate import project_activated_gate
            activated = project_activated_gate(mlp_input, layer.gate_up)
            return project_mlp(activated, layer.down, panel, 'down', packed_input=True)
        joined = project_mlp(mlp_input, layer.gate_up, panel, 'gate_up', packed_input=packed_input,
                             packed_output=packed)
        if packed:
            # Each half occupies complete output panels in [N/16, M, 16] order.
            gate, up = joined.reshape(2, rows, -1).unbind(0)
            activated = canonical_swiglu(gate, up, name='layer.swiglu')
        else:
            activated = canonical_swiglu(joined, name='layer.swiglu')
        return project_mlp(activated, layer.down, panel, 'down', packed_input=packed)
    if getattr(layer, 'gate_up', None) is None:
        gate = projection(mlp_input, layer.gate, name='gate')
        up = projection(mlp_input, layer.up, name='up')
        activated = canonical_swiglu(gate, up, name='layer.swiglu')
    else:
        joined = projection(mlp_input, layer.gate_up, name='gate_up')
        activated = canonical_swiglu(joined, name='layer.swiglu')
    return projection(activated, layer.down, name='down')
