# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Qwen4 decoder residual injection, shared expert gate and lexical gate."""
import math
from transformers.utils.deprecation import deprecate_kwarg

from .bf16_math import binary
from .gates import activation
from .mean_rows import row_sums


def moe_forward(self, hidden_states):
    rows = hidden_states.reshape(-1, hidden_states.size(-1))
    shared = self.shared_expert(rows)
    _, weights, indices = self.gate(rows)
    routed = self.experts(rows, indices, weights)
    return binary(routed, binary(activation(self.shared_expert_gate(rows)), shared,
                                 multiply=True)).view_as(hidden_states)


@deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
def lexical_forward(self, hidden_states, input_ids, cache, conv_mask=None, **kwargs):
    embeddings = self.ple_embedding(input_ids, cache, **kwargs)
    geometry = (self.hc_count, self.hidden_size)
    key = self.norm_key(self.key_proj(embeddings)).unflatten(-1, geometry)
    query = self.norm_query(hidden_states).unflatten(-1, geometry)
    value = self.value_proj(embeddings)
    product = binary(key, query, multiply=True)
    dot = row_sums(product, square=False)[:, 0].to(product.dtype).view(*product.shape[:-1], 1)
    gate = activation(dot, scale=1.0 / math.sqrt(self.hidden_size), lexical=True)
    gated = binary(gate, value.unsqueeze(-2), multiply=True).flatten(-2)
    normed = self.norm_conv(gated)
    if conv_mask is not None:
        mask = conv_mask.unsqueeze(-1).to(gated.dtype)
        gated = binary(gated, mask, multiply=True)
        normed = binary(normed, mask, multiply=True)
    return binary(gated, self._short_conv(normed, cache, **kwargs))


def inject(x, weights, residual):
    update = binary(x.unsqueeze(-2), weights.unsqueeze(-1), multiply=True)
    return binary(residual, update.flatten(-2))


@deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
def decoder_forward(self, hidden_states, position_embeddings, attention_mask=None, conv_mask=None, cache=None,
                    ple_input_ids=None, **kwargs):
    if self.ple is not None:
        hidden_states = binary(hidden_states,
                               self.ple(hidden_states, ple_input_ids, cache, conv_mask=conv_mask, **kwargs))
    x, residual, weights = self.attn_hyper_connection(hidden_states)
    if self.layer_type == "linear_attention":
        x = self.linear_attn(x, cache=cache, attention_mask=conv_mask, **kwargs)
    else:
        x, _ = self.self_attn(x, position_embeddings, attention_mask=attention_mask, cache=cache, **kwargs)
    x, residual, weights = self.mlp_hyper_connection(inject(x, weights, residual))
    return inject(self.mlp(x), weights, residual)
