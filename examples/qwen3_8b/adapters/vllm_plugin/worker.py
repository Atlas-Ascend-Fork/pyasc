# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Use the PyAsc sampler in the sample's single-device vLLM worker."""

import torch
from asc.runtime.launcher import torch_npu_launch_batch
from vllm_ascend.sample.sampler import AscendSampler, AscendTopKTopPSampler
from vllm_ascend.worker.worker import NPUWorker

from kernels.sampling import greedy
from kernels.topk_sampling import sample_top32


class QwenTopKTopP(AscendTopKTopPSampler):

    def __init__(self, runner, mode):
        super().__init__(logprobs_mode=mode)
        self.runner = runner

    def forward_native(self, logits, generators, k, p):
        batch = self.runner.input_batch
        ks = batch.top_k_cpu[:batch.num_reqs]
        # The stock sampler also supports returning the full processed logprob
        # matrix and requests without a finite top-k cutoff.
        if (k is None or self.logprobs_mode in ("processed_logits", "processed_logprobs") or len(ks) != len(logits)
                or not len(ks) or ks.min() < 1 or ks.max() > 32):
            return super().forward_native(logits, generators, k, p)
        if p is None:
            p = logits.new_ones(len(logits))
        uniforms = logits.new_empty(len(logits))
        if len(generators) < len(logits):
            uniforms.uniform_()
        for row, rng in generators.items():
            uniforms[row:row + 1].uniform_(generator=rng)
        with torch_npu_launch_batch(synchronize=False):
            return sample_top32(logits.contiguous(), k, p, uniforms).long(), None

    forward_oot = forward_native


class QwenSampler(AscendSampler):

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
        cfg = runner.vllm_config
        pc = cfg.parallel_config
        if (not cfg.cache_config.enable_prefix_caching and cfg.cache_config.block_size == 128
                and cfg.speculative_config is None and cfg.kv_transfer_config is None and cfg.lora_config is None
                and pc.world_size == 1 and pc.data_parallel_size == 1
                and cfg.model_config.hf_config.model_type == "qwen3" and not cfg.model_config.enable_sleep_mode
                and not runner.use_aux_hidden_state_outputs):
            from .lookahead import Lookahead
            runner._model_forward = Lookahead(runner)
