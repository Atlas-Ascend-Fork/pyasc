# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Qwen4 MoE inference with grouped Ascend projections and PyAsc SwiGLU."""

from types import MethodType

import torch

from group_norm import group_norm
from swiglu import swiglu
from pyasc_qwen4.embedding import embedding
from pyasc_qwen4.moe import routed_experts
from pyasc_qwen4.projection import WIDE_SPLIT_K, projection, wide_projection
from qsa import qsa_forward
from qsa_indexer import indexer_forward
from deltanet import delta_forward
from pyasc_qwen4.delta_norm import gated_norm
from pyasc_qwen4.causal_conv import ple_short_conv
from pyasc_qwen4.conv_cube import cube_filters
from router import router_forward
from pyasc_qwen4.ngram import ngram_forward
from pyasc_qwen4.vision import install_vision
from pyasc_qwen4.multimodal import install_multimodal
from pyasc_qwen4.rms import norm_fp32
from pyasc_qwen4.text_position import install_text_rope
from pyasc_qwen4.gates import gated_residual
from pyasc_qwen4.compression_mask import prepare_text_masks
from pyasc_qwen4.group_norm import rms_forward
from pyasc_qwen4.generation_position import install_generation_positions
from pyasc_qwen4.decoder import decoder_forward, lexical_forward, moe_forward
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRMSNorm


def token_embedding_forward(self, ids):
    return embedding(self.weight, ids)


def projection_forward(self, x):
    return projection(x, self.weight)


def install_indexer(indexer):
    if (indexer.index_n_heads, indexer.index_kv_heads, indexer.index_head_dim, indexer.compress_ratio,
            indexer.token_budget) != (4, 1, 128, 4, 2048):
        raise ValueError("Unsupported Qwen4 QSA indexer geometry")
    for name, norm in (("pyasc_q_scale", indexer.q_layernorm), ("pyasc_k_scale", indexer.k_layernorm)):
        indexer.register_buffer(name, 1.0 + norm.weight.detach().float(), persistent=False)
    indexer.index_qk_proj.forward = MethodType(projection_forward, indexer.index_qk_proj)
    indexer.forward = MethodType(indexer_forward, indexer)


def wide_projection_forward(self, x):
    return wide_projection(x, self.weight)


def routed_forward(self, hidden_states, top_k_index, top_k_weights):
    return routed_experts(hidden_states, top_k_index, top_k_weights, self.gate_up_proj, self.down_proj)


def shared_forward(self, x):
    return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))


def residual_norm_forward(self, x):
    return group_norm(x, self.pyasc_scale, self.eps)


def install_pyasc(model):
    """Use the loaded checkpoint parameters in-place for all 40 decoder layers."""
    text = model.config.text_config
    expected = (40, 2048, 256, 8, 512, 512, "silu", 4)
    actual = (text.num_hidden_layers, text.hidden_size, text.num_experts, text.num_experts_per_tok,
              text.moe_intermediate_size, text.shared_expert_intermediate_size, text.hidden_act, text.hc_count)
    if model.config.model_type != "qwen4_moe" or actual != expected:
        raise ValueError(f"Expected Qwen4-35B-A3B BF16 expert configuration, got {actual}")
    layers = model.model.language_model.layers
    if len(layers) != text.num_hidden_layers:
        raise ValueError("Unexpected number of loaded Qwen4 decoder layers")
    for layer in layers:
        block = layer.mlp
        weight = block.experts.gate_up_proj
        if weight.device.type != "npu" or weight.dtype != torch.bfloat16:
            raise ValueError("Place the BF16 expert weights on the NPU before enabling PyAsc")
    for layer in layers:
        block = layer.mlp
        if layer.ple is not None:
            ple = layer.ple.ple_embedding
            if (ple.ngram_size, ple.heads_per_ngram) != (3, 8):
                raise ValueError("Expected two n-gram lengths with eight heads each")
            ple.forward = MethodType(ngram_forward, ple)
            conv = layer.ple.conv1d
            if conv.kernel_size != (4, ) or conv.bias is not None or conv.groups != conv.in_channels:
                raise ValueError("Expected the checkpoint's bias-free four-tap depthwise PLE convolution")
            layer.ple.register_buffer("pyasc_conv_weight", cube_filters(conv.weight.detach()), persistent=False)
            layer.ple._short_conv = MethodType(ple_short_conv, layer.ple)
        block.gate.forward = MethodType(router_forward, block.gate)
        block.forward = MethodType(moe_forward, block)
        layer.forward = MethodType(decoder_forward, layer)
        if layer.ple is not None:
            layer.ple.forward = MethodType(lexical_forward, layer.ple)
        block.experts.forward = MethodType(routed_forward, block.experts)
        block.shared_expert.forward = MethodType(shared_forward, block.shared_expert)
        if hasattr(layer, "linear_attn"):
            delta = layer.linear_attn
            delta.register_buffer("pyasc_conv_weight", cube_filters(delta.conv1d.weight.detach()), persistent=False)
            delta.register_buffer("pyasc_dt_bias", delta.dt_bias.detach().float(), persistent=False)
            delta.register_buffer("pyasc_negative_rate", -delta.A_log.detach().float().exp(), persistent=False)
            delta.forward = MethodType(delta_forward, delta)
            norm = delta.norm
            norm.forward = MethodType(gated_norm, norm)
    text_model = model.model.language_model
    if not hasattr(text_model, "pyasc_compressed_layer"):
        text_model.pyasc_compressed_layer = next(i for i, layer in enumerate(layers) if hasattr(layer, "self_attn"))
        text_model.register_forward_pre_hook(prepare_text_masks, with_kwargs=True)
    for table in text_model.modules():
        if isinstance(table, Qwen4MoeTextRMSNorm):
            table._norm = MethodType(norm_fp32, table)
            table.register_buffer("pyasc_scale", 1.0 + table.weight.detach().float(), persistent=False)
            table.forward = MethodType(rms_forward, table)
        if isinstance(table, torch.nn.Embedding) and table.embedding_dim in (128, 2048):
            table.forward = MethodType(token_embedding_forward, table)
    for layer in layers:
        if hasattr(layer, "self_attn"):
            attention = layer.self_attn
            attention.forward = MethodType(qsa_forward, attention)
            install_indexer(attention.indexer)
    for linear in [*text_model.modules(), model.lm_head]:
        if isinstance(linear, torch.nn.Linear) and linear.bias is None and linear.weight.dtype == torch.bfloat16:
            if linear.in_features <= 2048:
                linear.forward = MethodType(projection_forward, linear)
            elif tuple(linear.weight.shape) in WIDE_SPLIT_K:
                linear.forward = MethodType(wide_projection_forward, linear)
    mixers = [mixer for layer in layers for mixer in (layer.attn_hyper_connection, layer.mlp_hyper_connection)]
    for mixer in [*mixers, text_model.hyper_connection_mixer]:
        mixer.forward = MethodType(gated_residual, mixer)
        norm = mixer.hc_norm
        norm.register_buffer("pyasc_scale", 1.0 + norm.weight.detach().float(), persistent=False)
        norm.forward = MethodType(residual_norm_forward, norm)
    install_vision(model.model.visual)
    install_multimodal(model.model)
    install_generation_positions(model)
    install_text_rope(text_model.rotary_emb)
