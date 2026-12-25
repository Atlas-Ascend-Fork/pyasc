# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Use the PyAsc sampler in the sample's single-device vLLM worker."""

import logging
import os

import torch
from asc.runtime.launcher import torch_npu_launch_batch
from vllm.v1.outputs import SamplerOutput
from vllm_ascend.sample.sampler import AscendSampler, AscendTopKTopPSampler
from vllm_ascend.worker.worker import NPUWorker

from kernels.full_sampling import sample_rows
from kernels.sampling import greedy
from kernels.topk_sampling import sample_top32


class QwenTopKTopP(AscendTopKTopPSampler):

    def __init__(self, runner, mode):
        super().__init__(logprobs_mode=mode)
        self.runner = runner

    def forward_native(self, logits, generators, k, p):
        batch = self.runner.input_batch
        ks = batch.top_k_cpu[:batch.num_reqs]
        mode = {"processed_logits": 1, "processed_logprobs": 2}.get(self.logprobs_mode, 0)
        filtered = k is not None or p is not None
        # sample_top32 hardware sort32/mrg_sort path supports 1 <= top_k <= 32 without logprobs.
        bounded = (k is not None and not mode and len(ks) == len(logits) and len(ks) > 0 and ks.min() >= 1
                   and ks.max() <= 32)
        if p is None:
            p = logits.new_ones(len(logits), dtype=torch.float32)
        if not bounded:
            if k is None:
                k = logits.new_full((len(logits), ), logits.size(1), dtype=torch.int32)
            from vllm_ascend.ascend_config import get_ascend_config

            if get_ascend_config().enable_async_exponential:
                self.async_event.synchronize()
                noise = self.q
            else:
                noise = torch.empty_like(logits, dtype=torch.float32)
                if len(generators) < len(logits):
                    noise.exponential_()
                for row, rng in generators.items():
                    noise[row].exponential_(generator=rng)
            with torch_npu_launch_batch(synchronize=False):
                return sample_rows(logits.contiguous(), k, p, noise, mode=mode, filtered=filtered)
        uniforms = logits.new_empty(len(logits))
        if len(generators) < len(logits):
            uniforms.uniform_()
        for row, rng in generators.items():
            uniforms[row:row + 1].uniform_(generator=rng)
        with torch_npu_launch_batch(synchronize=False):
            return sample_top32(logits.contiguous(), k, p, uniforms, output_dtype=torch.int64), None

    forward_oot = forward_native


class QwenSampler(AscendSampler):

    def forward(self, logits, sampling_metadata, *args, **kwargs):
        selected = getattr(logits, "_pyasc_selected", None)
        if selected is not None:
            return SamplerOutput(sampled_token_ids=selected.view(-1, 1).long(), logprobs_tensors=None)
        return super().forward(logits, sampling_metadata, *args, **kwargs)

    @staticmethod
    def greedy_sample(logits):
        with torch_npu_launch_batch(synchronize=False):
            return greedy(logits.contiguous(), output_dtype=torch.int64)


class PyAscWorker(NPUWorker):

    def init_device(self):
        super().init_device()
        runner = self.model_runner
        mode = runner.sampler.logprobs_mode
        sampler = QwenSampler(logprobs_mode=mode)
        sampler.topk_topp_sampler = QwenTopKTopP(runner, mode)
        runner.sampler = sampler

        cfg = self.vllm_config
        if cfg.speculative_config is not None:
            from .fast_inputs import FastSyncInputPrep
            from .ngram import AdaptiveNgramProposer
            from .verification_graph import VerificationGraphs
            from .verified_sampler import QwenVerificationSampler

            if (cfg.speculative_config.method != "ngram" or runner.use_async_scheduling
                    or cfg.cache_config.enable_prefix_caching or cfg.cache_config.block_size != 128
                    or cfg.kv_transfer_config is not None or cfg.lora_config is not None
                    or cfg.parallel_config.world_size != 1 or cfg.parallel_config.data_parallel_size != 1
                    or cfg.model_config.enable_sleep_mode or runner.use_aux_hidden_state_outputs
                    or not cfg.model_config.enforce_eager):
                raise ValueError("PyAsc paged verification requires single-device synchronous ngram, "
                                 "128-token pages, private KV and custom eager-mode graphs")
            runner._prepare_inputs = FastSyncInputPrep(runner)
            runner._model_forward = VerificationGraphs(runner)
            runner.drafter = AdaptiveNgramProposer(cfg, runner)
            runner.rejection_sampler = QwenVerificationSampler(runner, sampler)

    def load_model(self, *args, **kwargs):
        result = super().load_model(*args, **kwargs)
        # PyAsc Qwen3 computes RoPE inside fused_qknorm_rope_kv using the layer's own
        # cos_sin_cache and never reads vllm_ascend's global MLA/MiniMax cos/sin slices.
        try:
            import vllm_ascend.ops.rotary_embedding as ascend_rope
            ascend_rope._cos_sin_cache = None
        except Exception:
            pass
        checkpoint = os.environ.get("PYASC_CAUSAL_DRAFT")
        if checkpoint and self.vllm_config.speculative_config is not None:
            from .causal_draft import QwenCausalDraft

            before = torch.npu.memory_allocated()
            self.model_runner.drafter.small_draft = QwenCausalDraft(checkpoint)
            allocated = torch.npu.memory_allocated() - before
            logging.getLogger("vllm").info("Loaded Qwen3-0.6B causal draft (%d live NPU bytes)", allocated)
        return result

    def compile_or_warm_up_model(self):
        result = super().compile_or_warm_up_model()
        if self.vllm_config.speculative_config is None:
            from .warm_mixed import warm_mixed_graphs

            warm_mixed_graphs(self.model_runner)
        else:
            from .fast_spec_step import enabled, install_fast_spec_step
            from .warm_mixed import warm_mixed_sampling

            if enabled(self.vllm_config.additional_config):
                install_fast_spec_step(self.model_runner)
            self.model_runner._model_forward.warmup()
            warm_mixed_sampling(self.model_runner.get_model().lm_head.weight,
                                self.vllm_config.speculative_config.num_speculative_tokens)
        return result
