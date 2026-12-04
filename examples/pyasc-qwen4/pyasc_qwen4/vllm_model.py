# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Eager, TP=1 BF16 adapter for the upstream Qwen4 Ascend model runner."""

from types import MethodType

import torch
from asc.runtime import config
from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod
from vllm.models.qwen4_exp.common.ngram_embedding import (
    Qwen4ExpPLEDeviceEmbedding,
    Qwen4ExpPLEUnquantizedEmbeddingMethod,
)
from vllm_ascend.models.qwen4_exp.model_state import AscendQwen4ExpModelState
from .checkpoint_model import Qwen4CheckpointForConditionalGeneration
from .delta_norm import gated_norm128
from .embedding import embedding
from .moe import paged_moe
from .ngram import batch_hash_ids
from .paged_delta import paged_delta_core
from .paged_qsa import paged_attention, prepare_qkv, select_paged_groups
from .projection import projection, wide_projection
from .request_rows import by_request, current_rows, request_rows
from .residual import install_mixer, paged_ple


def lookup_local(layer, input_ids):
    return embedding(layer.weight, input_ids)


def packed_ple_forward(self, input_ids, query_start_loc, ngram_context):
    ids = batch_hash_ids(input_ids.reshape(-1), query_start_loc, ngram_context, self.layer_multipliers,
                         self.ngram_heads_vocab_sizes, self.ngram_heads_offsets, self.eos_token_id)
    return self.ngram_embedding(ids).flatten(-2)


def delta_output_norm(self, x, z):
    return gated_norm128(x, z, self.weight, self.eps, self.activation)


def delta_input_projection(layer, x, bias=None):
    if bias is not None or layer.weight.shape[1] != 2048:
        raise ValueError("Expected a bias-free Qwen4 DeltaNet input projection")
    return projection(x, layer.weight)


def wide_output_projection(layer, x, bias=None):
    result = by_request(wide_projection, x, layer.weight)
    return result if bias is None else result + bias


class PyAscQwen4ModelState(AscendQwen4ExpModelState):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Eager PyAsc reads the scheduler's positions, request offsets and block
        # tables directly. The optional LI-v2/GBSA schedules are vendor-op inputs.
        self.qsa_prepared_input_adapter.prepare_attention_metadata = self.prepare_pyasc_qsa

    def prepare_inputs(self, input_batch, req_states):
        inputs = super().prepare_inputs(input_batch, req_states)
        inputs["pyasc_rows"] = request_rows(input_batch, self.max_num_tokens)
        return inputs

    @staticmethod
    def prepare_pyasc_qsa(metadata, *, full_graph):
        if full_graph:
            raise ValueError("The PyAsc QSA adapter requires eager execution")


class PyAscQwen4ForConditionalGeneration(Qwen4CheckpointForConditionalGeneration):
    """Keep engine-owned positions, packed requests, page tables, SSM slots and loaders."""

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None, *, pyasc_rows=(), **kwargs):
        token = current_rows.set(pyasc_rows)
        try:
            return super().forward(input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs)
        finally:
            current_rows.reset(token)

    @staticmethod
    def get_model_state_cls():
        return PyAscQwen4ModelState

    def __init__(self, *, vllm_config, prefix="model"):
        cfg = vllm_config.model_config
        if not cfg.enforce_eager or cfg.dtype != torch.bfloat16 or vllm_config.quant_config is not None:
            raise ValueError("The Qwen4 PyAsc adapter requires eager, unquantized BF16 execution")
        parallel = vllm_config.parallel_config
        if (parallel.tensor_parallel_size, parallel.pipeline_parallel_size, parallel.data_parallel_size) != (1, 1, 1):
            raise ValueError("The Qwen4 PyAsc adapter expects a single NPU worker")
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        config.set_platform(config.Backend.NPU, device_id=torch.npu.current_device())
        text = self.language_model.model
        main = text.embed_tokens
        if not isinstance(main.quant_method, UnquantizedEmbeddingMethod):
            raise ValueError("Unsupported main embedding storage")
        ple_tables = [m for m in text.modules() if isinstance(m, Qwen4ExpPLEDeviceEmbedding)]
        if len(ple_tables) != 1 or not isinstance(ple_tables[0].quant_method, Qwen4ExpPLEUnquantizedEmbeddingMethod):
            raise ValueError("Expected one resident, unquantized Qwen4 PLE table")
        # VocabParallelEmbedding keeps any masking/collectives around this local
        # lookup. Its checkpoint parameter and per-shard weight loader stay intact.
        for table in (main, *ple_tables):
            table.quant_method.embedding = lookup_local
        install_mixer(text.hyper_connection_mixer)
        rope = cfg.hf_text_config.rope_parameters
        for layer in text.layers:
            install_mixer(layer.attn_hyper_connection)
            install_mixer(layer.mlp_hyper_connection)
            moe = layer.mlp
            if moe.shared_expert is not None and not moe.is_sequence_parallel:
                shared = moe.shared_expert
                for linear in (moe.gate, moe.shared_expert_gate, shared.gate_up_proj, shared.down_proj):
                    linear.skip_weight_nz_conversion = True
                moe.pyasc_normalize_routes = cfg.hf_text_config.norm_topk_prob
                moe.forward = MethodType(paged_moe, moe)
            if layer.ple is not None:
                layer.ple.kv_proj.skip_weight_nz_conversion = True
                layer.ple.forward = MethodType(paged_ple, layer.ple)
                owner = layer.ple.ple_embedding
                owner.forward = MethodType(packed_ple_forward, owner)
            if hasattr(layer, "self_attn"):
                qsa = layer.self_attn
                width = qsa.rotary_emb.rotary_dim
                if width != 64 or rope["rope_type"] != "default":
                    raise ValueError("Expected the Qwen4 default 64-channel partial rotary embedding")
                frequency = torch.arange(0, width, 2, dtype=torch.float32, device="cpu") / width
                inv_freq = 1.0 / (rope["rope_theta"]**frequency)
                qsa.register_buffer("pyasc_inv_freq", inv_freq.to(qsa.q_norm.weight.device), persistent=False)
                qsa._project_qkv_gate = MethodType(prepare_qkv, qsa)
                qsa.o_proj.skip_weight_nz_conversion = True
                qsa.o_proj.quant_method.apply = wide_output_projection
                qsa.indexer._select = MethodType(select_paged_groups, qsa.indexer)
                qsa.impl.forward = MethodType(paged_attention, qsa.impl)
            if hasattr(layer, "linear_attn"):
                delta = layer.linear_attn
                delta.out_proj.skip_weight_nz_conversion = True
                delta.out_proj.quant_method.apply = wide_output_projection
                delta.pyasc_original_core = delta._forward_core
                delta._forward_core = MethodType(paged_delta_core, delta)
                norm = delta.norm
                if not norm.norm_before_gate or norm.group_size is not None or norm.activation != "sigmoid":
                    raise ValueError("Unexpected DeltaNet output-gate layout for Qwen4-35B-A3B")
                norm.forward = MethodType(delta_output_norm, norm)
                for name in ("in_proj_qkvz", "in_proj_qkv", "in_proj_z", "in_proj_ba"):
                    linear = getattr(delta, name, None)
                    if linear is not None:
                        linear.skip_weight_nz_conversion = True
                        linear.quant_method.apply = delta_input_projection
