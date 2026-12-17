# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Map vLLM checkpoint storage onto the independent PyAsc forward functions."""

from types import MethodType

import torch
from asc.runtime import config
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpVisionModel
from vllm.model_executor.models.qwen3_vl import Qwen3VLDummyInputsBuilder
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.forward_context import get_forward_context
from vllm_ascend.models.qwen3_5_vl import AscendQwen3_5VLProcessor
from vllm_ascend.models.qwen4_exp.model import AscendQwen4ExpForConditionalGeneration
from vllm.models.qwen4_exp.amd.model import Qwen4ExpProcessingInfo

from .packed_rows import packed_apply, reduction_groups
from .paged_delta import decode_step, paged_delta_forward
from .paged_ple import ple_forward
from .paged_qsa import (ModelState, decode_starts_ctx, install_attention_pages, qsa_forward, request_spans,
                        step_tensors)
from .spec_graph import target_graph
from qwen4_35b_a3b.kernels.layers.embedding import expand_streams, token_rows
from qwen4_35b_a3b.kernels.runtime.decode_graph import replay_tail
from qwen4_35b_a3b.kernels.layers.group_norm import group_norm, inject_norm
from qwen4_35b_a3b.kernels.layers.hyper_connection import (activate_gates, fused_mix_up, inject_streams, mix_streams,
                                                           project_gates)
from qwen4_35b_a3b.kernels.deltanet.sequence_cube import diagonal_taps
from qwen4_35b_a3b.kernels.layers.ple_gate import gate_table
from qwen4_35b_a3b.kernels.runtime.launch import prepare_submission
from qwen4_35b_a3b.kernels.moe.moe_forward import moe_forward
from qwen4_35b_a3b.kernels.vision.media_input import merge_packed_media
from qwen4_35b_a3b.kernels.attention.packed_rope import checkpoint_table
from qwen4_35b_a3b.kernels.linear.cube_tile import dense_projection, prefill_projection
from qwen4_35b_a3b.kernels.linear.routed_projection import pack_projection_weights, project_shared
from qwen4_35b_a3b.kernels.linear.split_projection import k_partitions, project_rows
from qwen4_35b_a3b.kernels.vision.vision import install_vision
from qwen4_35b_a3b.kernels.linear.vision_projection import cast_patches, normalize_pixels


def _embedding(layer, ids):
    return token_rows(layer.weight, ids)


def _decode_mlp(layer, hidden, output, injection):
    base, x, gate = layer.mlp_hyper_connection.combine_and_mix(hidden, output, injection)
    return base, layer.mlp(x), gate


def _decode_qsa_post(layer, hidden, pre_oproj, gate):
    return _decode_mlp(layer, hidden, layer.self_attn.o_proj(pre_oproj)[0], gate)


def _decode_qsa_post_last(layer, hidden, pre_oproj, gate):
    hidden, out, injection = _decode_mlp(layer, hidden, layer.self_attn.o_proj(pre_oproj)[0], gate)
    streams, sampled, _ = layer.pyasc_final_mixer[0].combine_and_mix(hidden, out, injection)
    return streams, sampled, gate


def _decode_pre_qsa(qsa_layer, hidden, out, injection):
    hidden, x, gate = qsa_layer.attn_hyper_connection.combine_and_mix(hidden, out, injection)
    return hidden, project_shared(x, qsa_layer.self_attn.pyasc_input_weight), gate


def _decode_linear_fresh(layer, hidden, slots):
    base, x, gate = layer.attn_hyper_connection.mix(hidden)
    return _decode_mlp(layer, base, decode_step(layer.linear_attn, x, slots), gate)


def _decode_linear(layer, hidden, output, injection, slots):
    base, x, gate = layer.attn_hyper_connection.combine_and_mix(hidden, output, injection)
    return _decode_mlp(layer, base, decode_step(layer.linear_attn, x, slots), gate)


def _is_decode_meta(meta, rows):
    return meta.num_decodes == rows and meta.num_prefills == 0 and not meta.num_spec_decodes


def _decode_linear_run(first, hidden, output, injection, slots):
    s0 = slots[0] if slots.ndim == 2 else slots
    hidden, output, injection = _decode_linear(first, hidden, output, injection, s0)
    for idx, layer in enumerate(getattr(first, "pyasc_following", ()), start=1):
        sk = slots[idx] if slots.ndim == 2 else slots
        hidden, output, injection = _decode_linear(layer, hidden, output, injection, sk)
    return hidden, output, injection


def _decode_linear_run_qsa(first, hidden, output, injection, slots):
    hidden, output, injection = _decode_linear_run(first, hidden, output, injection, slots)
    return _decode_pre_qsa(first.pyasc_tail_qsa[0], hidden, output, injection)


def _decode_linear_run_combine(first, hidden, output, injection, slots):
    hidden, output, injection = _decode_linear_run(first, hidden, output, injection, slots)
    return (first.pyasc_tail_combine[0].attn_hyper_connection.combine(hidden, output, injection), )


def _decode_fresh_run(first, hidden, slots):
    s0 = slots[0] if slots.ndim == 2 else slots
    hidden, output, injection = _decode_linear_fresh(first, hidden, s0)
    for idx, layer in enumerate(getattr(first, "pyasc_following", ()), start=1):
        sk = slots[idx] if slots.ndim == 2 else slots
        hidden, output, injection = _decode_linear(layer, hidden, output, injection, sk)
    return hidden, output, injection


def _decode_fresh_run_qsa(first, hidden, slots):
    hidden, output, injection = _decode_fresh_run(first, hidden, slots)
    return _decode_pre_qsa(first.pyasc_tail_qsa[0], hidden, output, injection)


def _decode_fresh_run_combine(first, hidden, slots):
    hidden, output, injection = _decode_fresh_run(first, hidden, slots)
    return (first.pyasc_tail_combine[0].attn_hyper_connection.combine(hidden, output, injection), )


def _mark_linear_runs(layers, final_mixer):
    seq = list(layers)
    n = len(seq)
    if (n and seq[-1].layer_type != "linear_attention" and seq[-1].ple is None and not seq[-1].use_sequence_parallel
            and not seq[-1].use_hc_sequence_parallel):
        # Store cross-layer references in 1-tuples so nn.Module does not register duplicate submodules.
        seq[-1].pyasc_final_mixer = (final_mixer, )

    def linear_no_sp(layer):
        return (layer.layer_type == "linear_attention" and not layer.use_sequence_parallel
                and not layer.use_hc_sequence_parallel)

    i = 0
    while i < n:
        layer = seq[i]
        if not linear_no_sp(layer):
            i += 1
            continue
        j = i + 1
        while j < n and linear_no_sp(seq[j]) and seq[j].ple is None:
            j += 1
        layer.pyasc_following = tuple(seq[i + 1:j])
        if j < n and not seq[j].use_sequence_parallel and not seq[j].use_hc_sequence_parallel:
            if seq[j].ple is not None:
                layer.pyasc_tail_combine = (seq[j], )
            elif seq[j].layer_type != "linear_attention":
                layer.pyasc_tail_qsa = (seq[j], )
        i = j


def _text_forward(text, input_ids, positions, intermediate_tensors=None, inputs_embeds=None, query_start_loc=None,
                  ngram_context=None, deepstack_input_embeds=None):
    if intermediate_tensors is not None or deepstack_input_embeds:
        raise ValueError("Expected a single Qwen4 pipeline stage without deepstack layers")
    if getattr(text, "pyasc_spec_prefix", None) and text.pyasc_replay:
        inputs = (input_ids, positions, inputs_embeds, query_start_loc, ngram_context)
        result = target_graph(text, lambda *args: _text_body(text, *args), inputs, request_spans.get())
        if result is not None:
            return result
    return _text_body(text, input_ids, positions, inputs_embeds, query_start_loc, ngram_context)


def _text_body(text, input_ids, positions, inputs_embeds, query_start_loc, ngram_context):
    hidden = (token_rows(text.embed_tokens.weight, input_ids, streams=4)
              if inputs_embeds is None else expand_streams(inputs_embeds))
    out = injection = None
    pre_packed = pre_gate = None
    final_streams = final_sampled = None
    spans = request_spans.get()
    decode = (text.pyasc_replay and 0 < len(hidden) <= 64 and len(spans) == len(hidden)
              and all(hi == lo + 1 and start > 0 for lo, hi, start in spans))
    metadata = get_forward_context().attn_metadata if decode else None
    if decode and metadata and any(getattr(meta, "num_spec_decodes", 0) for meta in metadata.values()):
        metadata = None
    skip = 0
    for layer in text.layers:
        if skip:
            skip -= 1
            continue
        if metadata is not None and not layer.use_sequence_parallel and not layer.use_hc_sequence_parallel:
            if layer.layer_type == "linear_attention":
                attn = layer.linear_attn
                meta = metadata[attn.prefix]
                if meta.num_decodes == len(hidden) and meta.num_prefills == 0 and not meta.num_spec_decodes:
                    if layer.ple is not None:
                        if out is not None and injection is not None:
                            hidden = layer.attn_hyper_connection.combine(hidden, out, injection)
                            out = injection = None
                        if input_ids is None or query_start_loc is None or ngram_context is None:
                            raise RuntimeError("PLE inputs were not prepared")
                        hidden = layer.ple(hidden, input_ids, query_start_loc, ngram_context)
                    rows = len(hidden)
                    slots0 = meta.non_spec_state_indices_tensor[:rows].reshape(rows, -1)[:, 0]
                    following = getattr(layer, "pyasc_following", ())
                    run_ok = (len(following) <= 2
                              and all(_is_decode_meta(metadata[m.linear_attn.prefix], rows) for m in following))
                    members = (layer, *following) if run_ok else (layer, )
                    if len(members) > 1:
                        slot_list = tuple(
                            metadata[m.linear_attn.prefix].non_spec_state_indices_tensor[:rows].reshape(rows, -1)[:, 0]
                            for m in members)
                        slots = slot_list[0] if all(s.data_ptr() == slot_list[0].data_ptr()
                                                    for s in slot_list[1:]) else slot_list
                    else:
                        slots = slots0
                    pages = tuple(page for member in members for page in member.linear_attn.kv_cache[:2])
                    if run_ok:
                        skip = len(following)
                    tail_qsa = getattr(layer, "pyasc_tail_qsa", None) if run_ok else None
                    tail_comb = getattr(layer, "pyasc_tail_combine", None) if run_ok else None
                    fresh = out is None or injection is None
                    if fresh:
                        if tail_qsa is not None:
                            hidden, pre_packed, pre_gate = replay_tail(layer, _decode_fresh_run_qsa, hidden,
                                                                       slots=slots, state_pages=pages, bucketed=True)
                            out = injection = None
                        elif tail_comb is not None:
                            (hidden, ) = replay_tail(layer, _decode_fresh_run_combine, hidden, slots=slots,
                                                     state_pages=pages, bucketed=True)
                            out = injection = None
                        else:
                            fn = _decode_fresh_run if (run_ok and following) else _decode_linear_fresh
                            hidden, out, injection = replay_tail(layer, fn, hidden, slots=slots, state_pages=pages,
                                                                 bucketed=True)
                    else:
                        if tail_qsa is not None:
                            hidden, pre_packed, pre_gate = replay_tail(layer, _decode_linear_run_qsa, hidden, out,
                                                                       injection, slots=slots, state_pages=pages,
                                                                       bucketed=True)
                            out = injection = None
                        elif tail_comb is not None:
                            (hidden, ) = replay_tail(layer, _decode_linear_run_combine, hidden, out, injection,
                                                     slots=slots, state_pages=pages, bucketed=True)
                            out = injection = None
                        else:
                            fn = _decode_linear_run if (run_ok and following) else _decode_linear
                            hidden, out, injection = replay_tail(layer, fn, hidden, out, injection, slots=slots,
                                                                 state_pages=pages, bucketed=True)
                    continue
            elif layer.ple is None:
                if pre_packed is not None:
                    packed, gate = pre_packed, pre_gate
                    pre_packed = pre_gate = None
                    pre_out = layer.self_attn(hidden_states=None, positions=positions, pyasc_packed=packed,
                                              return_pre_oproj=True)
                else:
                    if out is not None and injection is not None:
                        hidden, x, gate = layer.attn_hyper_connection.combine_and_mix(hidden, out, injection)
                    else:
                        hidden, x, gate = layer.attn_hyper_connection.mix(hidden)
                    pre_out = layer.self_attn(hidden_states=x, positions=positions, return_pre_oproj=True)
                if hasattr(layer, "pyasc_final_mixer"):
                    final_streams, final_sampled, _ = replay_tail(layer, _decode_qsa_post_last, hidden, pre_out, gate,
                                                                  bucketed=True)
                else:
                    hidden, out, injection = replay_tail(layer, _decode_qsa_post, hidden, pre_out, gate, bucketed=True)
                continue
        hidden, out, injection = layer(hidden_states=hidden, prev_block_output=out, prev_injection=injection,
                                       positions=positions, input_ids=input_ids, query_start_loc=query_start_loc,
                                       ngram_context=ngram_context)
    if final_sampled is not None:
        streams, sampled = final_streams, final_sampled
    else:
        streams, sampled, _ = text.hyper_connection_mixer.combine_and_mix(hidden, out, injection)
    if text._mtp_hidden_buffer is not None:
        text._mtp_hidden_buffer[:len(streams)].copy_(streams)
    return sampled


def _can_prefill_gemm(rows, n, k):
    # Use prefill Cube GEMM above 64-row decode path (rows >= 65) with < 2^30 element offsets.
    return (rows >= 65 and n >= 256 and n % 16 == 0 and 256 <= k <= 8192 and k % 128 == 0 and rows * k < (1 << 30)
            and n * k < (1 << 30) and rows * n < (1 << 30))


def _projection(layer, x, bias=None):
    # In the 65..255 range GDN/QSA output projection would otherwise switch
    # from a full dot product to three partial sums even for a single decode.
    if bias is None and layer.weight.shape == (2048, 4096) and len(x) > 64:
        return packed_apply(_project_rows, layer, x)
    return _project_rows(layer, x, bias)


def _project_rows(layer, x, bias=None, *, reduction_rows=None):
    w = layer.weight
    rows = x.reshape(-1, w.size(1)).contiguous()
    if bias is None and 0 < len(rows) <= 64 and w.size(1) in (256, 2048,
                                                              4096) and w.size(0) >= 128 and w.size(0) % 64 == 0:
        return dense_projection(rows, w).view(*x.shape[:-1], w.size(0))
    if bias is None and _can_prefill_gemm(len(rows), w.size(0), w.size(1)):
        return prefill_projection(rows, w).view(*x.shape[:-1], w.size(0))
    parts = k_partitions(len(rows), *w.shape) if len(rows) else 1
    return project_rows(rows, w, bias, parts).view(*x.shape[:-1], w.size(0))


def _shared_projection(layer, x, bias=None):
    if bias is not None:
        raise ValueError("Expected a bias-free Qwen4 projection")
    w = layer.weight
    rows = x.reshape(-1, w.size(1)).contiguous()
    if 0 < len(rows) <= 64 and w.size(1) in (256, 2048, 4096) and w.size(0) >= 128 and w.size(0) % 64 == 0:
        return dense_projection(rows, w).view(*x.shape[:-1], w.size(0))
    if _can_prefill_gemm(len(rows), w.size(0), w.size(1)):
        return prefill_projection(rows, w).view(*x.shape[:-1], w.size(0))
    return project_shared(rows, w).view(*x.shape[:-1], w.size(0))


def _moe(layer, x):
    routed = layer.experts.routed_experts
    return moe_forward(x, layer.pyasc_router_weight, layer.shared_expert.down_proj.weight, routed.w13_weight,
                       routed.w2_weight, layer.pyasc_normalize_routes, group_small=len(x) in (2, 3)
                       and step_tensors.get({}).get("group_small", False))


def _keep_expert_layout(layer):
    # The checkpoint loader has already written [expert, N, K]. PyAsc Cube reads that layout directly.
    for w, shape in ((layer.w13_weight, (256, 1024, 2048)), (layer.w2_weight, (256, 2048, 512))):
        if tuple(w.shape) != shape or w.dtype != torch.bfloat16 or not w.is_contiguous():
            raise ValueError(f"Unexpected BF16 Qwen4 expert storage: {w.shape}, {w.dtype}, {w.stride()}")


def _mix_normalized(layer, residual, normed):
    tokens = normed.numel() // 8192
    if layer.use_combine and 0 < tokens <= 64:
        parts = 8
    elif layer.use_combine and tokens >= 65:
        parts = 1
    else:
        parts = k_partitions(tokens, 256, 8192)
    if layer.use_combine:
        low, injection = project_gates(layer, normed, parts)
    else:
        low, injection = activate_gates(_projection(layer.input_mix_weight_down, normed))
    up = layer.input_mix_weight_up
    if (tokens >= 1 and getattr(up, "bias", None) is None and up.weight.shape == (8192, 256)
            and normed.device.type == "npu" and normed.dtype == torch.bfloat16 and tokens * 8192 < (1 << 31)):
        return residual, fused_mix_up(normed, low, up.weight), injection
    logits = _projection(up, low)
    return residual, mix_streams(normed, logits), injection


def _mix(layer, hidden_states):
    return packed_apply(_mix_rows, layer, hidden_states)


def _mix_rows(layer, hidden_states, *, reduction_rows=None):
    normed = group_norm(hidden_states, layer.hc_norm.pyasc_scale, layer.config.rms_norm_eps,
                        reduction_rows=reduction_rows)
    return _mix_normalized(layer, hidden_states, normed)


def _combine(layer, hidden_states, output, injection):
    return inject_streams(hidden_states, output, injection)


def _combine_and_mix(layer, hidden_states, output, injection):
    return packed_apply(_combine_rows, layer, hidden_states, output, injection)


def _combine_rows(layer, hidden_states, output, injection, *, reduction_rows=None):
    residual, normed = inject_norm(hidden_states, output, injection, layer.hc_norm, reduction_rows=reduction_rows)
    return _mix_normalized(layer, residual, normed)


def install_moe(block, normalize):
    block.experts.routed_experts.quant_method.process_weights_after_loading = _keep_expert_layout
    block.forward = MethodType(_moe, block)
    block.pyasc_normalize_routes = normalize
    for linear in (block.gate, block.shared_expert_gate, block.shared_expert.gate_up_proj,
                   block.shared_expert.down_proj):
        linear.skip_weight_nz_conversion = True


def install_qsa(qsa):
    qsa.qkv_proj.quant_method.apply = _shared_projection
    qsa.indexer.index_qk_proj.skip_weight_nz_conversion = True
    qsa.indexer.index_qk_proj.quant_method.apply = _projection
    qsa.forward = MethodType(qsa_forward, qsa)
    for cache in (qsa, qsa.indexer.raw_key_cache, qsa.indexer.compressed_key_cache):
        install_attention_pages(cache)


def install_mixer(mixer):
    down = mixer.input_mix_weight_down_block_inject if mixer.use_combine else mixer.input_mix_weight_down
    down.skip_weight_nz_conversion = True
    mixer.input_mix_weight_up.skip_weight_nz_conversion = True
    mixer.mix = MethodType(_mix, mixer)
    mixer.combine = MethodType(_combine, mixer)
    mixer.combine_and_mix = MethodType(_combine_and_mix, mixer)


def pad_mixer(name, module, loaded):
    merged = getattr(module, "input_mix_weight_down_block_inject", None)
    if merged is not None and module.pad_size:
        sizes = (module.hc_lowrank, module.hc_count, module.pad_size)
        if tuple(merged.output_sizes) != sizes or merged.weight.size(0) != sum(sizes):
            raise ValueError(f"Unexpected hyper-connection storage at {name}")
        merged.weight.narrow(0, sum(sizes[:2]), sizes[2]).zero_()
        loaded.add(f"{name}.input_mix_weight_down_block_inject.weight.2")


def pack_moe(block):
    shared = block.shared_expert.gate_up_proj.weight
    # Pack 1024 shared gate+up + 256 routed gates + 1 shared gate (= 1281), padded to 128-row alignment (1408).
    packed = shared.new_zeros((1408, 2048))
    packed[:1024].copy_(shared)
    packed[1024:1280].copy_(block.gate.weight)
    packed[1280:1281].copy_(block.shared_expert_gate.weight)
    block.register_buffer("pyasc_router_weight", packed, persistent=False)


def pack_qsa(qsa, max_len):
    qsa.register_buffer("pyasc_input_weight", pack_projection_weights((qsa.qkv_proj, qsa.indexer.index_qk_proj)),
                        persistent=False)
    rope = qsa.rotary_emb
    axes = getattr(rope, "mrope_section", None)
    if rope.rotary_dim != 64 or (axes and (tuple(axes) != (11, 11, 10) or not rope.mrope_interleaved)):
        raise ValueError("Expected interleaved Qwen4 (11, 11, 10) MRoPE")
    if not hasattr(rope, "pyasc_frequencies"):
        rope.register_buffer("pyasc_frequencies", checkpoint_table(rope, max_len), persistent=False)
    for norm in (qsa.q_norm, qsa.k_norm, qsa.indexer.q_layernorm, qsa.indexer.k_layernorm):
        norm.register_buffer("pyasc_scale", 1.0 + norm.weight.detach().float(), persistent=False)


def pack_mixer(mixer):
    norm = mixer.hc_norm
    norm.eps = mixer.config.rms_norm_eps
    norm.register_buffer("pyasc_scale", 1.0 + norm.weight.detach().float().reshape(-1), persistent=False)
    if mixer.use_combine:
        mixer.register_buffer("pyasc_gate_weights", mixer.input_mix_weight_down_block_inject.weight.detach(),
                              persistent=False)


class _VisionTower(Qwen4ExpVisionModel):

    @property
    def rotary_emb(self):
        return self.rotary_pos_emb


class _PixelNorm(torch.nn.Module):

    def __init__(self, on_device):
        super().__init__()
        self.on_device = on_device

    def forward(self, pixels, dtype):
        return normalize_pixels(pixels) if self.on_device else cast_patches(pixels, dtype)


@MULTIMODAL_REGISTRY.register_processor(AscendQwen3_5VLProcessor, info=Qwen4ExpProcessingInfo,
                                        dummy_inputs=Qwen3VLDummyInputsBuilder)
class PyAscQwen4ForConditionalGeneration(AscendQwen4ExpForConditionalGeneration):

    def embed_input_ids(self, input_ids, multimodal_embeddings=None, *, is_multimodal=None):
        weight = self.language_model.model.embed_tokens.weight
        if multimodal_embeddings is None or len(multimodal_embeddings) == 0:
            return token_rows(weight, input_ids)
        return merge_packed_media(weight, input_ids, is_multimodal, multimodal_embeddings)

    @staticmethod
    def get_model_state_cls():
        return ModelState

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None, *, pyasc_spans=(),
                pyasc_decode_starts=None, **kwargs):
        token = request_spans.set(pyasc_spans)
        starts_tok = decode_starts_ctx.set(pyasc_decode_starts)
        cache = step_tensors.set({"reduction_groups": reduction_groups(pyasc_spans)})
        try:
            return super().forward(input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs)
        finally:
            step_tensors.reset(cache)
            decode_starts_ctx.reset(starts_tok)
            request_spans.reset(token)

    def __init__(self, *, vllm_config, prefix=""):
        # Ascend and this plugin both register Qwen4ExpMTP. Resolve the worker's final
        # binding here, after all general entry points and before load_eagle_model.
        from . import register_mtp

        register_mtp()
        cfg = vllm_config.model_config
        parallel = vllm_config.parallel_config
        if (cfg.dtype != torch.bfloat16 or not cfg.enforce_eager or vllm_config.quant_config is not None or any(
                getattr(parallel, key) != 1
                for key in ("tensor_parallel_size", "pipeline_parallel_size", "data_parallel_size",
                            "prefill_context_parallel_size", "decode_context_parallel_size"))):
            raise ValueError("Qwen4 PyAsc requires eager unquantized BF16 on one NPU")
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        config.set_platform(config.Backend.NPU, device_id=torch.npu.current_device())
        prepare_submission()
        self.pyasc_max_len = cfg.max_model_len
        if not self.language_model_only:
            del self.visual
            self.visual = _VisionTower(self.config.vision_config).eval()
            self.input_norm = _PixelNorm(self._device_do_normalize)
        text = self.language_model.model
        text.pyasc_replay = vllm_config.kv_transfer_config is None and hasattr(torch.npu, "NPUGraph")
        if vllm_config.speculative_config is not None:
            text.pyasc_spec_prefix = next(layer.linear_attn.prefix
                                          for layer in text.layers
                                          if layer.layer_type == "linear_attention")
        text.forward = MethodType(_text_forward, text)
        _mark_linear_runs(text.layers, text.hyper_connection_mixer)
        text.embed_tokens.quant_method.embedding = _embedding
        for layer in text.layers:
            if layer.ple is not None:
                layer.ple.forward = MethodType(ple_forward, layer.ple)
            install_moe(layer.mlp, cfg.hf_text_config.norm_topk_prob)
            for owner, names in ((getattr(layer, "linear_attn", None), ("in_proj_qkvz", "in_proj_qkv", "in_proj_z",
                                                                        "in_proj_ba", "out_proj")),
                                 (getattr(layer, "self_attn",
                                          None), ("qkv_proj", "o_proj")), (getattr(layer, "ple", None), ("kv_proj", ))):
                for name in names:
                    linear = getattr(owner, name, None)
                    if linear is not None:
                        linear.skip_weight_nz_conversion = True
                        linear.quant_method.apply = _projection
            qsa = getattr(layer, "self_attn", None)
            if qsa is not None:
                install_qsa(qsa)
            delta = getattr(layer, "linear_attn", None)
            if delta is not None:
                if delta.gqa_interleaved_layout:
                    raise ValueError("Expected contiguous Qwen4 DeltaNet projection groups")
                delta.forward = MethodType(paged_delta_forward, delta)
        for mixer in self._mixers():
            install_mixer(mixer)
        self.language_model.lm_head.quant_method.apply = _shared_projection

    def _mixers(self):
        text = self.language_model.model
        yield text.hyper_connection_mixer
        for layer in text.layers:
            yield layer.attn_hyper_connection
            yield layer.mlp_hyper_connection

    def _run_visual(self, pixel_values, grid_thw):
        grids = grid_thw.tolist()
        result = self.visual(pixel_values, grid_thw, pyasc_grids=grids).pooler_output
        return result.split([t * h * w // (self._ms**2) for t, h, w in grids])

    @torch.no_grad()
    def load_weights(self, weights):
        vision = {} if self.language_model_only else dict(self.visual.named_parameters())
        loaded_vision = set()

        def text_weights():
            for name, tensor in weights:
                relative = name.removeprefix("model.").removeprefix("visual.")
                if name.startswith(("model.visual.", "visual.")) and not self.language_model_only:
                    target = vision[relative]
                    if target.shape != tensor.shape:
                        raise ValueError(f"Vision weight shape mismatch at {name}")
                    target.copy_(tensor)
                    loaded_vision.add(relative)
                else:
                    yield name, tensor

        loaded = super().load_weights(text_weights())
        if loaded_vision != vision.keys():
            raise ValueError(f"Missing vision checkpoint weights: {sorted(vision.keys() - loaded_vision)}")
        loaded.update(f"visual.{key}" for key in loaded_vision)
        for name, module in self.named_modules():
            pad_mixer(name, module, loaded)
        for layer in self.language_model.model.layers:
            block = layer.mlp
            ple = layer.ple
            if ple is not None:
                for norm in (ple.norm_query, ple.norm_key, ple.norm_conv):
                    norm.register_buffer("pyasc_scale", 1.0 + norm.weight.detach().float().reshape(-1),
                                         persistent=False)
                ple.register_buffer("pyasc_gate_table", gate_table(ple.kv_proj.weight.device), persistent=False)
                ple.register_buffer("pyasc_taps", ple.conv1d.weight.detach()[:, 0].T.contiguous(), persistent=False)
            pack_moe(block)
            qsa = getattr(layer, "self_attn", None)
            if qsa is not None:
                pack_qsa(qsa, self.pyasc_max_len)
            delta = getattr(layer, "linear_attn", None)
            if delta is not None:
                projections = ((delta.in_proj_qkv, delta.in_proj_z) if hasattr(delta, "in_proj_qkv") else
                               (delta.in_proj_qkvz, ))
                delta.register_buffer("pyasc_decode_weight", pack_projection_weights((*projections, delta.in_proj_ba)),
                                      persistent=False)
                delta.register_buffer("pyasc_rate", -delta.A_log.detach().float().exp(), persistent=False)
                delta.register_buffer("pyasc_dt_bias",
                                      delta.dt_bias.detach().to(torch.bfloat16).contiguous(), persistent=False)
                delta.register_buffer("pyasc_conv_taps",
                                      delta.conv1d.weight.detach().reshape(8192, 4).T.contiguous(), persistent=False)
                delta.register_buffer("pyasc_diagonal_taps", diagonal_taps(delta.conv1d.weight), persistent=False)
        for mixer in self._mixers():
            pack_mixer(mixer)
        if not self.language_model_only:
            # The vLLM loader constructs modules under an NPU default-device
            # context. The checkpoint initializes its axial frequencies on CPU.
            # Preserve that FP32 rounding before constructing the visual table.
            rope = self.visual.rotary_emb
            with torch.device("cpu"):
                frequencies, _ = rope.compute_axial_rope_parameters(rope.config)
            rope.inv_freq = frequencies.to(rope.inv_freq.device)
            install_vision(self.visual)
        return loaded
