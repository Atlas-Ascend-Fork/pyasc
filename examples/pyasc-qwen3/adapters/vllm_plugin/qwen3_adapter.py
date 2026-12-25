# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
import logging
from types import MethodType

import asc.runtime.config as config
import torch
from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM

from kernels.gemm.serving_tiles import uses_nz_attention

from .torch_ops import add_norm, attention_o, embed, dsl_mlp, input_norm, qwen_attention
from .oot_ops import Qwen3SiluAndMul, PyAscLinearMethod, PyAscPanelMethod, PyAscPanelHeadMethod
from .attention_backend import PyAscAttentionBackend
from .prefill_graph import PrefillGraphs
from .ragged_graph import RaggedGraphs


def norm_forward(self, x, residual=None):
    if residual is None:
        return input_norm(x, self.weight, self.before_projection)
    return add_norm(x, residual, self.weight, self.before_projection, True)


def embed_forward(self, input_ids):
    return embed(input_ids, self.weight)


def attention_forward(self, positions, hidden_states):
    packed, _ = self.qkv_proj(hidden_states)
    if uses_nz_attention(len(packed)):
        return attention_o(packed, positions, self.q_norm.weight, self.k_norm.weight, self.rotary_emb.cos_sin_cache,
                           self.attn.layer_name, self.o_proj.weight)
    x = torch.empty_like(hidden_states)
    qwen_attention(packed, positions, self.q_norm.weight, self.k_norm.weight, self.rotary_emb.cos_sin_cache,
                   self.attn.layer_name, x)
    return self.o_proj(x)[0]


def mlp_forward(self, hidden_states):
    return dsl_mlp(hidden_states, self.gate_up_proj.weight, self.down_proj.weight)


class PyAscQwen3ForCausalLM(Qwen3ForCausalLM):

    def __init__(self, *, vllm_config, prefix=""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        cfg = self.config
        if (cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers) != (4096, 12288, 36):
            raise ValueError("PYASC_OPS=1 requires the Qwen3-8B text configuration")
        if vllm_config.parallel_config.tensor_parallel_size != 1:
            raise ValueError("PYASC_OPS=1 requires single-card inference")
        config.set_platform(config.Backend.NPU, config.Platform("Ascend910B4"))
        logging.getLogger("vllm").info("Using PyAsc Qwen3-8B attention, projections and SwiGLU")
        self.prefill_graphs = PrefillGraphs(
            speculative=vllm_config.speculative_config is not None,
            fast_verify=vllm_config.additional_config.get("pyasc_fast_verify_inputs", False),
        )
        self.ragged_graphs = RaggedGraphs()
        self._pyasc_verified_selected = None
        self._dummy_logit = None
        self.model.embed_tokens.forward = MethodType(embed_forward, self.model.embed_tokens)
        self.model.norm.before_projection = False
        self.model.norm.forward = MethodType(norm_forward, self.model.norm)
        self.lm_head.quant_method = PyAscPanelHeadMethod()
        for layer_idx, layer in enumerate(self.model.layers):
            for norm in (layer.input_layernorm, layer.post_attention_layernorm):
                norm.before_projection = True
                norm.forward = MethodType(norm_forward, norm)
            attention = layer.self_attn
            attention.attn.pyasc_layer_idx = layer_idx
            attention.attn.pyasc_speculative = self.prefill_graphs.speculative
            attention.attn.attn_backend = PyAscAttentionBackend
            attention.forward = MethodType(attention_forward, attention)
            layer.mlp.act_fn = Qwen3SiluAndMul()
            layer.mlp.forward = MethodType(mlp_forward, layer.mlp)
            for projection in (attention.qkv_proj, attention.o_proj, layer.mlp.gate_up_proj, layer.mlp.down_proj):
                if projection is attention.qkv_proj or projection is layer.mlp.gate_up_proj:
                    projection.quant_method = PyAscPanelMethod(after_norm=projection is attention.qkv_proj)
                else:
                    projection.quant_method = PyAscLinearMethod()

    def compute_logits(self, hidden_states):
        selected = self._pyasc_verified_selected
        if selected is not None:
            self._pyasc_verified_selected = None
            if len(hidden_states) == len(selected):
                if self._dummy_logit is None or self._dummy_logit.device != hidden_states.device:
                    self._dummy_logit = hidden_states.new_zeros((1, 1))
                dummy = self._dummy_logit.expand(len(selected), self.config.vocab_size)
                dummy._pyasc_selected = selected
                return dummy
        return super().compute_logits(hidden_states)

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        if intermediate_tensors is None and inputs_embeds is None:
            hidden = self.prefill_graphs.run(self.model, input_ids, positions)
            if hidden is not None:
                return hidden
            hidden = self.ragged_graphs.run(self.model, input_ids, positions,
                                            speculative=self.prefill_graphs.speculative)
            if hidden is not None:
                return hidden
        return super().forward(input_ids, positions, intermediate_tensors, inputs_embeds)
