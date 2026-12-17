# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Qwen4 Gated DeltaNet projection, convolution, recurrence and output gates."""

from types import MethodType

import torch
from torch.nn import functional as F
from transformers.models.qwen4_moe.modeling_qwen4_moe import apply_mask_to_padding_states
from transformers.utils.deprecation import deprecate_kwarg

from qwen4_35b_a3b.kernels.deltanet.delta_coeff import coefficients
from qwen4_35b_a3b.kernels.deltanet.delta_conv import conv_forward
from qwen4_35b_a3b.kernels.deltanet.delta_gate import gated_norm
from qwen4_35b_a3b.kernels.linear.routed_projection import pack_projection_weights, project_shared
from qwen4_35b_a3b.kernels.deltanet.sequence_cube import diagonal_taps


@torch.no_grad()
def install_decode(layer):
    projections = (layer.in_proj_qkv, layer.in_proj_z, layer.in_proj_b, layer.in_proj_a)
    sizes = tuple(proj.out_features for proj in projections)
    packed = pack_projection_weights(projections)
    layer.register_buffer("pyasc_decode_weight", packed, persistent=False)
    layer.register_buffer("pyasc_decay_rate", -layer.A_log.detach().float().exp(), persistent=False)
    layer.pyasc_fused_coefficients = (sizes[-2:] == (32, 32) and packed.device.type == "npu"
                                      and packed.dtype == torch.bfloat16
                                      and layer.dt_bias.shape == layer.pyasc_decay_rate.shape == (32, )
                                      and layer.dt_bias.dtype == torch.bfloat16 and layer.dt_bias.is_contiguous()
                                      and layer.pyasc_decay_rate.is_contiguous())
    layer.pyasc_projection_sizes = sizes
    conv1d = layer.conv1d
    if (conv1d.weight.shape == (8192, 1, 4) and conv1d.weight.dtype == torch.bfloat16 and conv1d.groups == 8192
            and conv1d.dilation == (1, ) and conv1d.bias is None):
        conv1d.register_buffer("pyasc_conv_taps",
                               conv1d.weight.detach().reshape(8192, 4).T.contiguous(), persistent=False)
        conv1d.register_buffer("pyasc_diagonal_taps", diagonal_taps(conv1d.weight), persistent=False)
    conv = layer._kernel_funcs["causal_conv1d_forward"]
    conv.forward = MethodType(conv_forward, conv)
    layer.forward = MethodType(decode_forward, layer)


def cached_step(layer, hidden, conv_state, state):
    """Run the checkpoint's single-token DeltaNet step on explicit private state buffers."""
    from qwen4_35b_a3b.kernels.deltanet.delta_conv import cached_conv
    from qwen4_35b_a3b.kernels.deltanet.recurrent import recurrent

    batch = hidden.size(0)
    projected = project_shared(hidden.view(batch, 2048), layer.pyasc_decode_weight).unsqueeze(1)
    qkv, z, b, a = projected.split(layer.pyasc_projection_sizes, dim=-1)
    mixed = cached_conv(qkv[:, 0], conv_state, layer.conv1d.weight)
    q, k, v = mixed.split((2048, 2048, 4096), dim=-1)
    g, beta = coefficients(a, b, layer.dt_bias, layer.pyasc_decay_rate)
    y, _ = recurrent(q.view(batch, 1, 16, 128), k.view(batch, 1, 16, 128), v.view(batch, 1, 32, 128), g, beta, state,
                     inplace=True)
    normed = gated_norm(y, z, layer.norm.weight, layer.norm.variance_epsilon)
    return layer.out_proj(normed.view(batch, 1, 4096))


@deprecate_kwarg("cache_params", "5.40.0", new_name="cache")
def decode_forward(self, hidden_states, cache=None, attention_mask=None, **kwargs):
    batch, length = hidden_states.shape[:2]
    if not length or (cache is not None and cache.get_recurrent_states_to_keep(self.layer_idx) > 0):
        return type(self).forward(self, hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)
    hidden_states = apply_mask_to_padding_states(hidden_states, attention_mask)
    state = cache.get_recurrent_state(self.layer_idx, state_idx=0) if cache is not None else None
    recurrent = length == 1 and state is not None
    weight = self.pyasc_decode_weight
    if recurrent:
        if (hidden_states.dtype == weight.dtype == torch.bfloat16 and hidden_states.device.type == "npu"
                and batch * weight.size(0) < 1 << 31):
            projected = project_shared(hidden_states[:, 0].contiguous(), weight)[:, None]
        else:
            projected = F.linear(hidden_states, weight)
        qkv, z, b, a = projected.split(self.pyasc_projection_sizes, dim=-1)
    else:
        # Keep the prefill tiling policy of each projection for long sequence lengths.
        qkv, z = self.in_proj_qkv(hidden_states), self.in_proj_z(hidden_states)
        b, a = self.in_proj_b(hidden_states), self.in_proj_a(hidden_states)
    qkv = self._kernel_funcs["causal_conv1d_forward"](
        self.conv1d,
        qkv.transpose(1, 2),
        cache,
        self.layer_idx,
        activation=self.activation,
        **kwargs,
    ).transpose(1, 2)
    q, k, v = qkv.split((self.key_dim, self.key_dim, self.value_dim), dim=-1)
    if self.pyasc_fused_coefficients and a.numel() < 1 << 31:
        g, beta = coefficients(a, b, self.dt_bias, self.pyasc_decay_rate)
    else:
        g = self.pyasc_decay_rate * F.softplus(a.float() + self.dt_bias)
        beta = b.sigmoid()
    rule = "fused_recurrent_gated_delta_rule" if recurrent else "chunk_gated_delta_rule"
    previous_state = state
    if state is not None and getattr(cache, "pyasc_owned_states",
                                     False) and not cache.is_recording_past(self.layer_idx):
        kwargs["pyasc_inplace_state"] = True
    y, state = self._kernel_funcs[rule](
        q.reshape(batch, length, -1, self.head_k_dim),
        k.reshape(batch, length, -1, self.head_k_dim),
        v.reshape(batch, length, -1, self.head_v_dim),
        g=g,
        beta=beta,
        initial_state=state,
        output_final_state=cache is not None,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=kwargs.pop("cu_seq_lens_q", None),
        **kwargs,
    )
    if cache is not None and state is not previous_state:
        layer_cache = cache.layers[self.layer_idx] if getattr(cache, "pyasc_owned_states", False) else None
        if (layer_cache is not None and not layer_cache.record_past
                and not layer_cache.is_recurrent_states_initialized[0] and isinstance(state, torch.Tensor)
                and state.is_contiguous()):
            layer_cache.recurrent_states[0] = state
            layer_cache.is_recurrent_states_initialized[0] = True
        else:
            cache.update_recurrent_state(state, self.layer_idx)
    if (0 < y.numel() < 1 << 31 and self.norm.activation == "sigmoid" and y.is_contiguous()
            and y.dtype == z.dtype == self.norm.weight.dtype == torch.bfloat16):
        y = gated_norm(y, z, self.norm.weight, self.norm.variance_epsilon)
    else:
        y = self.norm(y.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim))
    return self.out_proj(y.reshape(batch, length, -1))
