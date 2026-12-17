# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Load Qwen4 on one NPU and install the PyAsc inference paths."""

import os
from types import MethodType

import torch

from .checkpoint import Qwen4OnNPU


def _lm_head(self, hidden):
    from qwen4_35b_a3b.kernels.linear.routed_projection import project_shared

    rows = hidden.reshape(-1, self.in_features)
    if (rows.dtype != self.weight.dtype or rows.size(0) * self.out_features >= 1 << 31 or rows.device.type != "npu"):
        return type(self).forward(self, hidden)
    scores = project_shared(rows.contiguous(), self.weight)
    return scores.view(*hidden.shape[:-1], self.out_features)


def install_pyasc(model):
    """Use the loaded checkpoint parameters in-place for all 40 decoder layers."""
    from asc.runtime import config
    from .delta_decode import install_decode
    from qwen4_35b_a3b.kernels.deltanet.delta_prefill import chunk_forward
    from .experts import install_experts
    from .hyper_connection import decoder_forward, mix_forward, pack_gate_weights
    from qwen4_35b_a3b.kernels.layers.embedding import ngram_embedding, token_embedding
    from .indexer import install_attention, short_context_indices
    from qwen4_35b_a3b.kernels.layers.group_norm import residual_norm_forward
    from qwen4_35b_a3b.kernels.layers.ple_gate import gate_table
    from qwen4_35b_a3b.kernels.layers.text_input import install_rope_table
    from qwen4_35b_a3b.kernels.runtime.launch import prepare_submission
    from qwen4_35b_a3b.kernels.deltanet.recurrent import recurrent_forward
    from qwen4_35b_a3b.kernels.deltanet.sequence_conv import pack_conv_weights, ple_short_conv
    from qwen4_35b_a3b.kernels.linear.split_projection import linear as split_linear
    from qwen4_35b_a3b.kernels.vision.vision import image_features, install_vision

    config.set_platform(config.Backend.NPU, device_id=0)
    text = model.config.text_config
    expected = (40, 2048, 256, 8, 512, 512, "silu", 4, 256)
    actual = (text.num_hidden_layers, text.hidden_size, text.num_experts, text.num_experts_per_tok,
              text.moe_intermediate_size, text.shared_expert_intermediate_size, text.hidden_act, text.hc_count,
              text.hc_lowrank)
    if model.config.model_type != "qwen4_moe" or actual != expected:
        raise ValueError(f"Expected Qwen4-35B-A3B BF16 expert configuration, got {actual}")
    language = model.model.language_model
    layers = language.layers
    if len(layers) != text.num_hidden_layers:
        raise ValueError("Unexpected number of loaded Qwen4 decoder layers")
    for layer in layers:
        block = layer.mlp
        weight = block.experts.gate_up_proj
        if weight.device.type != "npu" or weight.dtype != torch.bfloat16:
            raise ValueError("Place the BF16 expert weights on the NPU before enabling PyAsc")
    prepare_submission()
    install_vision(model.model.visual)
    if hasattr(model.model.visual, "pyasc_axial_table"):
        model.model.get_image_features = MethodType(image_features, model.model)
    if model.lm_head.bias is None and model.lm_head.weight.dtype == torch.bfloat16:
        model.lm_head.forward = MethodType(_lm_head, model.lm_head)
    for layer in layers:
        block = layer.mlp
        if layer.ple is not None:
            ple = layer.ple.ple_embedding
            if (ple.ngram_size, ple.heads_per_ngram, ple.ngram_embedding.weight.shape[1]) != (3, 8, 128):
                raise ValueError("Expected sixteen 128-wide Qwen4 PLE heads")
            ple.forward = MethodType(ngram_embedding, ple)
            layer.ple.register_buffer("pyasc_gate_table", gate_table(layer.ple.key_proj.weight.device),
                                      persistent=False)
            pack_conv_weights(layer.ple.conv1d)
            if hasattr(layer.ple.conv1d, "pyasc_taps"):
                layer.ple._short_conv = MethodType(ple_short_conv, layer.ple)
        install_experts(block)
        if layer.layer_type == "linear_attention":
            install_decode(layer.linear_attn)
            rule = layer.linear_attn._kernel_funcs["fused_recurrent_gated_delta_rule"]
            rule.forward = MethodType(recurrent_forward, rule)
            chunk = layer.linear_attn._kernel_funcs["chunk_gated_delta_rule"]
            chunk.forward = MethodType(chunk_forward, chunk)
        else:
            for norm in (layer.self_attn.q_norm, layer.self_attn.k_norm):
                norm.register_buffer("pyasc_scale", 1.0 + norm.weight.detach().float(), persistent=False)
            install_attention(layer.self_attn)
            indexer = layer.self_attn.indexer
            if indexer.index_kv_heads == 1 and indexer.token_budget % indexer.compress_ratio == 0:
                indexer.forward = MethodType(short_context_indices, indexer)
    language.embed_tokens.forward = MethodType(token_embedding, language.embed_tokens)
    install_rope_table(language)
    mixer = language.hyper_connection_mixer
    mixer.forward = MethodType(mix_forward, mixer)
    norms = [mixer.hc_norm]
    for layer in layers:
        layer.forward = MethodType(decoder_forward, layer)
        for connection in (layer.attn_hyper_connection, layer.mlp_hyper_connection):
            pack_gate_weights(connection)
            connection.forward = MethodType(mix_forward, connection)
            norms.append(connection.hc_norm)
        if layer.ple is not None:
            norms.extend((layer.ple.norm_key, layer.ple.norm_query, layer.ple.norm_conv))
    for norm in norms:
        norm.register_buffer("pyasc_scale", 1.0 + norm.weight.detach().float(), persistent=False)
        norm.forward = MethodType(residual_norm_forward, norm)
    for name, proj in language.named_modules():
        if (isinstance(proj, torch.nn.Linear) and proj.bias is None and proj.out_features % 16 == 0
                and name.rsplit(".", 1)[-1] in {
                    "q_proj", "k_proj", "v_proj", "o_proj", "index_qk_proj", "in_proj_qkv", "in_proj_z", "in_proj_b",
                    "in_proj_a", "out_proj", "input_mix_weight_down", "input_mix_weight_up", "key_proj", "value_proj"
                }):
            proj.forward = MethodType(split_linear, proj)


def load_model(model_path, *, eager=True):
    torch.npu.set_device(0)
    os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
    implementation = {"attn_implementation": "eager", "experts_implementation": "eager"} if eager else {}
    model, info = Qwen4OnNPU.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        device_map={"": "npu:0"},
        output_loading_info=True,
        **implementation,
    )
    for field in ("missing_keys", "mismatched_keys", "conversion_errors", "error_msgs"):
        if info.get(field):
            raise RuntimeError(f"Incomplete checkpoint load ({field}): {info[field]}")
    model.eval()
    return model
