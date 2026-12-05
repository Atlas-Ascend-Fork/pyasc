# Copyright (c) 2026 The PyAsc Contributors.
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

from .torch_ops import add_norm, embed, mlp, qwen_attention
from .oot_ops import Qwen3SiluAndMul, PyAscLinearMethod, PyAscPanelMethod, PyAscPanelHeadMethod
from .attention_backend import PyAscAttentionBackend
from .prefill_graph import PrefillGraphs


def norm_forward(self, x, residual=None):
    if residual is None:
        return add_norm(x, torch.zeros_like(x), self.weight, self.before_projection)[0]
    return add_norm(x, residual, self.weight, self.before_projection)


def embed_forward(self, input_ids):
    return embed(input_ids, self.weight)


def attention_forward(self, positions, hidden_states):
    packed, _ = self.qkv_proj(hidden_states)
    x = torch.empty_like(hidden_states)
    qwen_attention(packed, positions, self.q_norm.weight, self.k_norm.weight, self.rotary_emb.cos_sin_cache,
                   self.attn.layer_name, x)
    return self.o_proj(x)[0]


def mlp_forward(self, hidden_states):
    # The custom op selects its physical layout at execution when the compiler
    # traces one graph for several batch sizes.
    if torch.compiler.is_compiling() or hidden_states.size(0) >= 128:
        return mlp(hidden_states, self.gate_up_proj.weight, self.down_proj.weight, True, panel_gate=True)
    gates, _ = self.gate_up_proj(hidden_states)
    return self.down_proj(self.act_fn(gates))[0]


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
        self.prefill_graphs = PrefillGraphs()
        self.model.embed_tokens.forward = MethodType(embed_forward, self.model.embed_tokens)
        self.model.norm.before_projection = False
        self.model.norm.forward = MethodType(norm_forward, self.model.norm)
        self.lm_head.quant_method = PyAscPanelHeadMethod()
        for layer in self.model.layers:
            for norm in (layer.input_layernorm, layer.post_attention_layernorm):
                norm.before_projection = True
                norm.forward = MethodType(norm_forward, norm)
            attention = layer.self_attn
            attention.attn.attn_backend = PyAscAttentionBackend
            attention.forward = MethodType(attention_forward, attention)
            layer.mlp.act_fn = Qwen3SiluAndMul()
            layer.mlp.forward = MethodType(mlp_forward, layer.mlp)
            for projection in (attention.qkv_proj, attention.o_proj, layer.mlp.gate_up_proj, layer.mlp.down_proj):
                if projection is attention.qkv_proj or projection is layer.mlp.gate_up_proj:
                    projection.quant_method = PyAscPanelMethod(after_norm=projection is attention.qkv_proj)
                else:
                    projection.quant_method = PyAscLinearMethod()

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        if intermediate_tensors is None and inputs_embeds is None:
            hidden = self.prefill_graphs.run(self.model, input_ids, positions)
            if hidden is not None:
                return hidden
        return super().forward(input_ids, positions, intermediate_tensors, inputs_embeds)
