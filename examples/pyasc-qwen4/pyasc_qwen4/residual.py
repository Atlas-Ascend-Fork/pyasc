# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Checkpoint BF16 rounding for the Qwen4 residual streams and lexical gates."""

import math
from types import MethodType

import torch
import torch.nn.functional as F

from .group_norm import group_norm
from .request_rows import by_request
from .projection import projection, wide_projection


def grouped_rms(x, norm, eps):
    return by_request(group_norm, x, 1.0 + norm.weight.float(), eps)


def mix(self, hidden_states):
    xn = grouped_rms(hidden_states, self.hc_norm, self.config.rms_norm_eps)
    if self.use_combine:
        packed = self.input_mix_weight_down_block_inject.weight
        down, inject = packed[:self.hc_lowrank], packed[self.hc_lowrank:self.hc_lowrank + self.hc_count]
        injection = 2 * (by_request(wide_projection, xn, inject) / self.hc_count).sigmoid()
    else:
        down, injection = self.input_mix_weight_down.weight, None
    lowrank = F.silu(by_request(wide_projection, xn, down) / self.hc_count)
    gates = projection(lowrank, self.input_mix_weight_up.weight).sigmoid()
    # Eager rounds both sigmoid and product to BF16 before reducing the four streams.
    mixed = (gates * xn).unflatten(-1, (self.hc_count, self.hidden_size)).mean(-2)
    return hidden_states, mixed, injection


def combine(self, hidden_states, block_output, injection):
    update = block_output.unsqueeze(-2) * injection.unsqueeze(-1)
    return hidden_states + update.flatten(-2)


def combine_and_mix(self, hidden_states, prev_block_output, prev_injection):
    return self.mix(self.combine(hidden_states, prev_block_output, prev_injection))


def install_mixer(mixer):
    down = mixer.input_mix_weight_down_block_inject if mixer.use_combine else mixer.input_mix_weight_down
    down.skip_weight_nz_conversion = True
    mixer.input_mix_weight_up.skip_weight_nz_conversion = True
    mixer.mix = MethodType(mix, mixer)
    mixer.combine = MethodType(combine, mixer)
    mixer.combine_and_mix = MethodType(combine_and_mix, mixer)


def paged_ple(self, hidden_states, input_ids, query_start_loc, ngram_context):
    emb = self.ple_embedding(input_ids.reshape(-1), query_start_loc, ngram_context)
    emb = self.ple_embedding.ngram_embedding.dequantize(emb, hidden_states.dtype)
    weight = self.kv_proj.weight
    key = projection(emb, weight[:self.hc_hidden_size])
    value = projection(emb, weight[self.hc_hidden_size:])
    geometry = (self.hc_count, self.hidden_size)
    key = grouped_rms(key, self.norm_key, self.norm_key.eps).unflatten(-1, geometry)
    query = grouped_rms(hidden_states, self.norm_query, self.norm_query.eps).unflatten(-1, geometry)
    score = (key * query).sum(-1, keepdim=True) / math.sqrt(self.hidden_size)
    gate = (score.abs().clamp_min(1e-6).sqrt() * score.sign()).sigmoid()
    gated = (gate * value.unsqueeze(-2)).flatten(-2)
    conv_input = grouped_rms(gated, self.norm_conv, self.norm_conv.eps)
    conv = torch.zeros_like(conv_input)
    torch.ops.vllm.qwen4_exp_ple_short_conv(conv_input, conv, None, self.prefix)
    return hidden_states + (gated + conv)
