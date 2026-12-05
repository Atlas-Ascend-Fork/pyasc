# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Independent Qwen4 Gated DeltaNet model forward."""
import torch
from pyasc_qwen4.cache_ops import update_state
from transformers.models.qwen4_moe.modeling_qwen4_moe import apply_mask_to_padding_states

from pyasc_qwen4.causal_conv import causal_conv
from pyasc_qwen4.delta_gates import delta_gates
from pyasc_qwen4.deltanet import chunk_prefill, delta_state as delta_state, recurrence, reduce_keys as reduce_keys, sum_keys as sum_keys


def delta_forward(self, hidden_states, cache=None, attention_mask=None, **kwargs):
    x = apply_mask_to_padding_states(hidden_states, attention_mask)
    batch, length, _ = x.shape
    mixed = causal_conv(self.in_proj_qkv(x), self.conv1d.weight, cache, self.layer_idx,
                        getattr(self, "pyasc_conv_weight", None))
    q, k, v = (t.reshape(batch, length, -1, 128)
               for t in mixed.split((self.key_dim, self.key_dim, self.value_dim), dim=-1))
    g, beta = delta_gates(self.in_proj_a(x), self.in_proj_b(x), self.pyasc_dt_bias, self.pyasc_negative_rate)
    state = cache.get_recurrent_state(self.layer_idx) if cache is not None else None
    keep = min(length, cache.get_recurrent_states_to_keep(self.layer_idx)) if cache is not None else 0
    # Caches recording rollback history require an independent state for each suffix token.
    boundary = length - keep
    slices = ([(0, boundary)] if boundary else []) + [(t, t + 1) for t in range(boundary, length)]
    outputs, history = [], []
    for lo, hi in slices:
        compute = chunk_prefill if lo == 0 and hi == boundary and (hi > 1 or state is None) else recurrence
        y, state = compute(q[:, lo:hi], k[:, lo:hi], v[:, lo:hi], g[:, lo:hi], beta[:, lo:hi], state)
        outputs.append(y)
        if keep:
            history.append(state)
    if cache is not None:
        update_state(cache, history if keep else state, self.layer_idx)
    y = torch.cat(outputs, 1).reshape(-1, 128)
    y = self.norm(y, self.in_proj_z(x).reshape(-1, 128))
    return self.out_proj(y.reshape(batch, length, self.value_dim))
