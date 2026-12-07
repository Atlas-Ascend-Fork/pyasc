# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Run the Qwen PyAsc greedy sampler in the Ascend 0.18 worker."""
import torch
from asc.runtime.launcher import torch_npu_launch_batch
from vllm_ascend.sample.sampler import AscendSampler
from vllm_ascend.worker.worker import NPUWorker

from qwen3_pyasc.kernels.greedy import greedy


class QwenSampler(AscendSampler):

    @staticmethod
    def greedy_sample(logits):
        with torch_npu_launch_batch(synchronize=False):
            return greedy(logits.contiguous(), output_dtype=torch.int64)


class PyAscWorker(NPUWorker):

    def init_device(self):
        super().init_device()
        runner = self.model_runner
        runner.sampler = QwenSampler(logprobs_mode=runner.sampler.logprobs_mode)
        if runner.vllm_config.compilation_config.cudagraph_mode.name == 'FULL_DECODE_ONLY':
            from .engine_graph import install_engine_staging
            install_engine_staging(runner)
        cfg = runner.vllm_config
        if cfg.speculative_config is not None and cfg.speculative_config.method == 'ngram':
            from .ngram import install_ngram_rollback
            install_ngram_rollback(runner)
            if getattr(cfg.model_config.hf_config, 'pyasc_verified_suffix', False):
                from .suffix_proposer import RequestSuffixProposer
                runner.drafter.propose = RequestSuffixProposer(runner)
            else:
                from .ngram import committed_ngram_proposer
                runner.drafter.propose = committed_ngram_proposer(runner)
        if (cfg.model_config.enforce_eager
                and cfg.parallel_config.world_size == cfg.parallel_config.data_parallel_size == 1
                and not cfg.cache_config.enable_prefix_caching and cfg.cache_config.block_size == 128
                and cfg.speculative_config is None and cfg.lora_config is None and cfg.kv_transfer_config is None):
            from .lookahead import Lookahead
            runner._model_forward = Lookahead(
                runner, batch_lookahead=getattr(cfg.model_config.hf_config, 'pyasc_batch_lookahead', False))
            from .host_metadata import install_host_metadata
            install_host_metadata(runner)
