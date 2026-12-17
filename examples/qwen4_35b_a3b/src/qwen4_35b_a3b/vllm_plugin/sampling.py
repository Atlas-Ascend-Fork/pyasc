# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Adapt vLLM request slots and sampling history to the independent PyAsc kernels."""

from copy import copy

import torch
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.worker.gpu.sample.bad_words import BadWordsState
from vllm.v1.worker.gpu.sample.logit_bias import LogitBiasState
from vllm.v1.worker.gpu.sample.penalties import PenaltiesState

from qwen4_35b_a3b.kernels.sampling.constraints import (
    SORT_THRESHOLD,
    biased_logits,
    enforce_thinking_budget,
    mask_bad_words,
)
from qwen4_35b_a3b.kernels.sampling.greedy import greedy_tokens
from qwen4_35b_a3b.kernels.sampling.penalty_history import initialize_penalty_history
from qwen4_35b_a3b.kernels.sampling.sampling import categorical_tokens, sampling_logits
from qwen4_35b_a3b.kernels.sampling.sampling_filter import filter_logits


def install_sampler(sampler):
    engine_sample = sampler.sample
    states = sampler.sampling_states
    history = sampler.penalties_state
    thinking = sampler.thinking_budget_state
    processors = sampler.logits_processors
    if tuple(map(type, processors)) != (LogitBiasState, PenaltiesState, BadWordsState) or sampler.use_fp64_gumbel:
        return
    bias, _, bad_words = processors
    add_bias_request = bias.add_request

    def stage_bias(slot, params):
        allowed, offsets = params.allowed_token_ids, params.logit_bias
        if len(allowed or ()) >= SORT_THRESHOLD or len(offsets or ()) >= SORT_THRESHOLD:
            # Sort once at admission so each NPU tile reads only its vocabulary range.
            params = copy(params)
            if allowed:
                params.allowed_token_ids = sorted(allowed)
            if offsets:
                params.logit_bias = dict(sorted(offsets.items()))
        return add_bias_request(slot, params)

    bias.add_request = stage_bias

    def stage_penalties():
        if history._new_penalties_reqs:
            slots = async_tensor_h2d(history._new_penalties_reqs, dtype=torch.int64, device=history.device)
            req = history.req_states
            initialize_penalty_history(slots, req.all_token_ids.gpu, req.prompt_len.gpu, req.prefill_len.gpu,
                                       history.prompt_bin_mask, history.output_bin_counts)
            history._new_penalties_reqs.clear()
        history.repetition_penalty.copy_to_uva()
        history.frequency_penalty.copy_to_uva()
        history.presence_penalty.copy_to_uva()

    history.apply_staged_writes = stage_penalties

    def sample(logits, expanded_idx_mapping, idx_mapping, idx_mapping_np, pos, input_ids, expanded_local_pos,
               seq_lens_upper_bound_np, return_logprobs=False):
        slots = idx_mapping_np
        rows, width = logits.shape
        if (rows != len(slots) or logits.dtype != torch.bfloat16 or not logits.is_contiguous()
                or not 0 < width <= 512 * 1024):
            return engine_sample(logits, expanded_idx_mapping, idx_mapping, slots, pos, input_ids, expanded_local_pos,
                                 seq_lens_upper_bound_np, return_logprobs=return_logprobs)

        greedy = (states.temperature.np[slots] == 0).all()
        penalize = history.use_penalty[slots].any()
        need_scores = sampler.return_sampling_mask or (return_logprobs
                                                       and sampler.logprobs_mode.startswith("processed"))
        has_bias = bias.use_logit_bias[slots].any()
        has_bad_words = bad_words.num_bad_words.np[slots].any()
        has_budget = thinking.enabled and thinking.use_thinking_budget[slots].any()
        if greedy and not penalize and not need_scores and not has_bias and not has_bad_words and not has_budget:
            return greedy_tokens(logits), logits

        penalties = None
        if penalize:
            penalties = (history.repetition_penalty.gpu, history.frequency_penalty.gpu, history.presence_penalty.gpu,
                         history.prompt_bin_mask, history.output_bin_counts)
        scores = logits
        if has_bias:
            scores = biased_logits(logits, expanded_idx_mapping, pos,
                                   (bias.num_allowed_token_ids.gpu, bias.allowed_token_ids.gpu),
                                   (bias.num_logit_bias.gpu, bias.logit_bias_token_ids.gpu, bias.logit_bias.gpu),
                                   (bias.min_lens.gpu, bias.num_stop_token_ids.gpu, bias.stop_token_ids.gpu),
                                   bias.restore_when_all_masked.gpu,
                                   check_restore=bias.restore_when_all_masked.np[slots].any(), ordered=True)
        if not has_bias or not greedy or penalize:
            scores = sampling_logits(scores, expanded_idx_mapping, states.temperature.gpu, penalties)
        if has_bad_words:
            req = bad_words.req_states
            mask_bad_words(scores, expanded_idx_mapping, bad_words.bad_word_token_ids.gpu,
                           bad_words.bad_word_offsets.gpu, bad_words.num_bad_words.gpu, req.all_token_ids.gpu,
                           req.prompt_len.gpu, req.total_len.gpu)
        if has_budget:
            req = thinking.req_states
            enforce_thinking_budget(scores, expanded_idx_mapping, thinking.thinking_token_budget.gpu,
                                    req.all_token_ids.gpu, req.total_len.gpu,
                                    (thinking.cached_last_start, thinking.cached_last_end, thinking.cached_scan_pos),
                                    (thinking.reasoning_start_token_ids, thinking.natural_reasoning_end_token_ids,
                                     thinking.reasoning_end_token_ids), states.temperature.gpu)
        if not greedy or need_scores:
            top_k = states.top_k.np[slots]
            if ((top_k < width).any() or (states.top_p.np[slots] < 1).any() or (states.min_p.np[slots] > 0).any()):
                filter_logits(scores, expanded_idx_mapping, states.top_k.gpu, states.top_p.gpu, states.min_p.gpu,
                              small_k=top_k.max() <= 32)
        return categorical_tokens(scores, expanded_idx_mapping, states.temperature.gpu, states.seeds.gpu, pos), scores

    sampler.sample = sample
