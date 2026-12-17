# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Four-stream residual mixing around the attention and feed-forward sublayers."""

import torch
from torch.nn import functional as F
from transformers.utils.deprecation import deprecate_kwarg

from qwen4_35b_a3b.kernels.layers.group_norm import inject_norm
from qwen4_35b_a3b.kernels.layers.hyper_connection import activate_gates, inject_streams, mix_streams, project_gates
from qwen4_35b_a3b.kernels.linear.split_projection import k_partitions


@torch.no_grad()
def pack_gate_weights(connection):
    down = connection.input_mix_weight_down
    gate = connection.block_inject_weight
    if (gate is None or down.weight.shape != (256, 8192) or gate.weight.shape != (4, 8192) or down.bias is not None
            or gate.bias is not None or down.weight.dtype != torch.bfloat16 or gate.weight.dtype != down.weight.dtype
            or gate.weight.device != down.weight.device):
        return
    # Pack 256 down + 4 gate rows (= 260), zero-padded to 16-row Cube alignment (272).
    packed = down.weight.new_zeros((272, 8192))
    for layer, rows in ((down, packed[:256]), (gate, packed[256:260])):
        rows.copy_(layer.weight)
        layer.weight.set_(rows)
    connection.register_buffer("pyasc_gate_weights", packed, persistent=False)


def mix_forward(self, hyper_input, mask=None):
    return _mix_normalized(self, hyper_input, self.hc_norm(hyper_input), mask)


def _mix_normalized(self, base, normed, mask=None):
    if hasattr(self, "pyasc_gate_weights") and normed.dtype == torch.bfloat16 and normed.numel() < 1 << 31:
        rows = normed.numel() // 8192
        parts = k_partitions(rows, 256, 8192) if rows else 1
        low_rank, weights = project_gates(self, normed, parts)
        return mix_streams(normed, self.input_mix_weight_up(low_rank), mask), base, weights
    logits = self.input_mix_weight_down(normed)
    if self.block_inject_weight is None:
        if self.hc_count == 4 and logits.dtype == torch.bfloat16 and logits.size(-1) == 256:
            low_rank, _ = activate_gates(logits)
        else:
            low_rank = F.silu(logits / self.hc_count)
        return mix_streams(normed, self.input_mix_weight_up(low_rank))
    low_rank, weights = activate_gates(logits, self.block_inject_weight(normed))
    return mix_streams(normed, self.input_mix_weight_up(low_rank)), base, weights


@deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
def decoder_forward(self, hidden_states, position_embeddings, attention_mask=None, conv_mask=None, cache=None,
                    ple_input_ids=None, **kwargs):
    if self.ple is not None:
        ple = self.ple
        if (hasattr(ple, "pyasc_gate_table") and hidden_states.dtype == torch.bfloat16
                and hidden_states.numel() < 1 << 31
                and (conv_mask is None or conv_mask.dtype in (torch.bool, torch.int32, torch.int64))):
            from qwen4_35b_a3b.kernels.layers.ple_gate import add_residual, normalized_gate_values
            embeddings = ple.ple_embedding(ple_input_ids, cache, **kwargs)
            key = ple.key_proj(embeddings)
            gated, normalized = normalized_gate_values(hidden_states, key, ple.value_proj(embeddings),
                                                       ple.pyasc_gate_table, ple.norm_query, ple.norm_key,
                                                       ple.norm_conv, conv_mask)
            hidden_states = add_residual(hidden_states, gated, ple._short_conv(normalized, cache, **kwargs))
        else:
            hidden_states = hidden_states + ple(hidden_states, ple_input_ids, cache, conv_mask=conv_mask, **kwargs)

    if (getattr(cache, "pyasc_owned_states", False) and self.layer_type == "linear_attention"
            and hidden_states.shape[1:] == (1, 8192) and hidden_states.size(0) in (1, 2, 4) and conv_mask is None
            and hidden_states.is_contiguous() and self.linear_attn.pyasc_fused_coefficients
            and self.linear_attn.norm.activation == "sigmoid" and hasattr(torch.npu, "NPUGraph")):
        layer = cache.layers[self.linear_attn.layer_idx]
        conv = cache.get_conv_state(self.linear_attn.layer_idx, state_idx=0)
        state = cache.get_recurrent_state(self.linear_attn.layer_idx, state_idx=0)
        if (conv is not None and state is not None and conv.is_contiguous() and state.is_contiguous()
                and not layer.record_past):
            from qwen4_35b_a3b.kernels.runtime.decode_graph import replay_linear
            return replay_linear(self, _linear_step, hidden_states, conv, state, layer.cumulative_length_linear)
    if (self.layer_type == "linear_attention" and conv_mask is not None
            and (getattr(cache, "pyasc_left_padding", None) is not None or hasattr(cache, "pyasc_mask_layout"))
            and hasattr(self.attn_hyper_connection, "pyasc_gate_weights") and hidden_states.dtype == torch.bfloat16
            and hidden_states.numel() < 1 << 31 and conv_mask.dtype in (torch.bool, torch.int32, torch.int64)):
        valid = conv_mask.view(torch.uint8) if conv_mask.dtype == torch.bool else conv_mask
        mixed, base, weights = self.attn_hyper_connection(hidden_states, mask=valid)
        conv_mask = None
    else:
        mixed, base, weights = self.attn_hyper_connection(hidden_states)
    if self.layer_type == "linear_attention":
        result = self.linear_attn(mixed, cache=cache, attention_mask=conv_mask, **kwargs)
    else:
        result, _ = self.self_attn(mixed, position_embeddings=position_embeddings, attention_mask=attention_mask,
                                   cache=cache, **kwargs)
    if (getattr(cache, "pyasc_owned_states", False) and base.ndim == 3 and base.size(1) == 1
            and base.size(0) in (1, 2, 4) and base.is_contiguous() and result.is_contiguous()
            and weights.is_contiguous() and hasattr(torch.npu, "NPUGraph")):
        from qwen4_35b_a3b.kernels.runtime.decode_graph import replay_tail
        return replay_tail(self, _mlp_tail, base, result, weights)
    return _mlp_tail(self, base, result, weights)


def _linear_step(layer, hidden, conv_state, state):
    from .delta_decode import cached_step
    mixed, base, weights = layer.attn_hyper_connection(hidden)
    return _mlp_tail(layer, base, cached_step(layer.linear_attn, mixed, conv_state, state), weights)


def _mlp_tail(self, base, result, weights):
    connection = self.mlp_hyper_connection
    base, normed = inject_norm(base, result, weights, connection.hc_norm)
    mixed, base, weights = _mix_normalized(connection, base, normed)
    return inject_streams(base, self.mlp(mixed), weights)
