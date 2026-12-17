# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Single-stage BF16 Qwen4 multi-token predictor for the vLLM V2 speculator."""

from types import MethodType

import torch
from vllm_ascend.models.qwen4_exp.mtp import AscendQwen4ExpMTP

from qwen4_35b_a3b.kernels.layers.embedding import token_rows
from qwen4_35b_a3b.kernels.layers.group_norm import inject_norm
from qwen4_35b_a3b.kernels.layers.hyper_connection import activate_gates, mix_streams
from qwen4_35b_a3b.kernels.layers.mtp import add_embedding, gemma_norm
from qwen4_35b_a3b.kernels.layers.row_map import map_rows
from qwen4_35b_a3b.kernels.linear.cube_tile import dense_projection, prefill_projection

from .model import install_mixer, install_moe, install_qsa, pack_mixer, pack_moe, pack_qsa, pad_mixer
from .paged_qsa import request_spans, step_tensors
from .spec_graph import draft_graph


def _compact(self, row_indices):
    for layer in self.layers:
        groups = layer.self_attn.pyasc_groups
        # Reordered source rows can overlap their destinations.
        groups[:len(row_indices)].copy_(map_rows(groups, row_indices))


def _linear(module, x):
    project = dense_projection if len(x) <= 64 else prefill_projection
    return project(x.contiguous(), module.weight)


def _predict(draft, embedding, hidden, positions):
    layer = draft.layers[0]
    eps = draft.config.rms_norm_eps
    e = gemma_norm(embedding, draft.pre_fc_norm_embedding.pyasc_scale, eps)
    h = gemma_norm(hidden.view(-1, 8192), draft.pre_fc_norm_hidden.pyasc_scale, eps)
    streams = add_embedding(_linear(draft.fc_hidden, h.view(-1, 2048)), _linear(draft.fc_embedding, e))
    # Keep all short-row expert and HC projections on the low-level Cube kernels.
    parts = [layer.attn_hyper_connection.mix(x) for x in streams.split(64)]
    mixed = torch.cat([p[1] for p in parts]) if len(parts) > 1 else parts[0][1]
    qsa = layer.self_attn
    project = dense_projection if len(mixed) <= 64 else prefill_projection
    packed = project(mixed, qsa.pyasc_input_weight)
    context = qsa(hidden_states=mixed, positions=positions, pyasc_packed=packed, return_pre_oproj=True)
    attn = _linear(qsa.o_proj, context)
    mixer = draft.hyper_connection_mixer
    feedback, sampled = [], []
    for (base, _, weights), branch in zip(parts, attn.split(64), strict=True):
        base, x, weights = layer.mlp_hyper_connection.combine_and_mix(base, branch, weights)
        base, x = inject_norm(base, layer.mlp(x), weights, mixer.hc_norm)
        low, _ = activate_gates(_linear(mixer.input_mix_weight_down, x))
        sampled.append(mix_streams(x, _linear(mixer.input_mix_weight_up, low)))
        feedback.append(base)
    if len(parts) == 1:
        return sampled[0], feedback[0]
    return torch.cat(sampled), torch.cat(feedback)


class PyAscQwen4ExpMTP(AscendQwen4ExpMTP):
    has_own_embed_tokens = False
    has_own_lm_head = False

    def __init__(self, *, vllm_config, prefix=""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        draft = self.model
        spec = vllm_config.speculative_config
        draft.pyasc_share_index = bool(
            getattr(draft.config, "index_share_for_mtp_iteration", False)
            or getattr(spec, "index_share_for_mtp_iteration", False))
        draft.pyasc_replay = vllm_config.kv_transfer_config is None and hasattr(torch.npu, "NPUGraph")
        if (len(draft.layers) != 1 or draft.hc_count != 4 or draft.hidden_size != 2048
                or vllm_config.quant_config is not None or vllm_config.model_config.dtype != torch.bfloat16):
            raise ValueError("Expected a single Qwen4-35B-A3B BF16 MTP layer")
        layer = draft.layers[0]
        install_moe(layer.mlp, draft.config.norm_topk_prob)
        install_qsa(layer.self_attn)
        for linear in (draft.fc_embedding, draft.fc_hidden, layer.self_attn.qkv_proj, layer.self_attn.o_proj):
            linear.skip_weight_nz_conversion = True
        for mixer in self._mixers():
            install_mixer(mixer)
        # 512 group IDs plus the two selection metadata fields, private to this predictor.
        layer.self_attn.register_buffer(
            "pyasc_groups",
            torch.empty((vllm_config.scheduler_config.max_num_batched_tokens, 514), dtype=torch.int32,
                        device=draft.fc_hidden.weight.device), persistent=False)
        draft.compact_topk_indices = MethodType(_compact, draft)

    def _mixers(self):
        layer = self.model.layers[0]
        return layer.attn_hyper_connection, layer.mlp_hyper_connection, self.model.hyper_connection_mixer

    @torch.no_grad()
    def load_weights(self, weights):
        seen = set()

        def checked():
            for name, weight in weights:
                if name.removeprefix("model.").startswith("mtp."):
                    if name in seen or weight.dtype != torch.bfloat16:
                        raise ValueError(f"Duplicate or non-BF16 MTP tensor {name}")
                    seen.add(name)
                yield name, weight

        loaded = super().load_weights(checked())
        if len(seen) != 31:
            raise ValueError(f"Expected 31 Qwen4 MTP tensors, got {len(seen)}")
        self.pyasc_loaded_names = frozenset(seen)
        for name, module in self.named_modules():
            pad_mixer(name, module, loaded)
        for mixer in self._mixers():
            pack_mixer(mixer)
        for norm in (self.model.pre_fc_norm_embedding, self.model.pre_fc_norm_hidden):
            norm.register_buffer("pyasc_scale", 1.0 + norm.weight.detach().float(), persistent=False)
        layer = self.model.layers[0]
        pack_moe(layer.mlp)
        pack_qsa(layer.self_attn, self.vllm_config.model_config.max_model_len)
        return loaded

    def process_weights_after_loading(self):
        # The packed ND parameters above are final. Do not convert HC weights to Ascend fused layouts.
        pass

    def embed_input_ids(self, input_ids, multimodal_embeddings=None, is_multimodal=None):
        return token_rows(self.model.embed_tokens.weight, input_ids)

    def forward(self, input_ids, positions, hidden_states=None, intermediate_tensors=None, inputs_embeds=None,
                spec_step_idx=0):
        if intermediate_tensors is not None or hidden_states is None:
            raise ValueError("Expected single-stage MTP feedback")
        if inputs_embeds is None:
            inputs_embeds = self.embed_input_ids(input_ids)
        token = step_tensors.set({})
        spans = request_spans.set(())
        try:
            axis = positions.view(-1, positions.size(-1))[0]

            def run(emb, pos, hidden):
                return _predict(self.model, emb, hidden, pos)

            if self.model.pyasc_replay:
                result = draft_graph(self.model, run, (inputs_embeds, axis, hidden_states))
                if result is not None:
                    return result
            return run(inputs_embeds, axis, hidden_states)
        finally:
            request_spans.reset(spans)
            step_tensors.reset(token)

    def compute_logits(self, hidden_states, spec_step_idx=0):
        return _linear(self.lm_head, hidden_states)
