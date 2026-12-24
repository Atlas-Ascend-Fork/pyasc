# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Use PyAsc token selection for both verified rows and ordinary sampling."""
import torch
from asc.runtime.launcher import torch_npu_launch_batch
from vllm.v1.outputs import SamplerOutput

from kernels.sampling import greedy
from kernels.verified_sampling import commit_greedy
from . import VERIFY_CLEAN


class QwenVerificationSampler(torch.nn.Module):

    def __init__(self, runner, sampler):
        super().__init__()
        self.runner = runner
        self.sampler = sampler

    def prepare_sampling(self, max_topk):
        self.sampler.prepare_sampling(max_topk)

    def forward(self, metadata, draft_probs, logits, sampling_metadata):
        if draft_probs is not None:
            raise ValueError("PyAsc verification expects deterministic n-gram or causal draft IDs")
        batch = self.runner.input_batch
        plain = (sampling_metadata.all_greedy and sampling_metadata.no_penalties
                 and sampling_metadata.max_num_logprobs is None
                 and not self.runner.vllm_config.model_config.logits_processors)
        if plain:
            for req_id in batch.req_ids[:batch.num_reqs]:
                state = self.runner.requests.get(req_id)
                params = state.sampling_params if state is not None else None
                if (params is None or params.min_tokens or params.logit_bias or params.bad_words
                        or params.allowed_token_ids is not None or params.structured_outputs is not None
                        or params.extra_args or params.thinking_token_budget is not None
                        or getattr(params, "logprob_token_ids", None)):
                    plain = False
                    break
        if not plain:
            # The first target row follows the committed history. Commit one sample
            # with the regular Qwen sampler so request-specific processors, RNGs
            # and output logprobs retain their standard single-step semantics.
            first = metadata.bonus_logits_indices - metadata.bonus_logits_indices.new_tensor(metadata.num_draft_tokens)
            return self.sampler(logits=logits.index_select(0, first.long()), sampling_metadata=sampling_metadata)
        selected = getattr(logits, "_pyasc_selected", None)
        captured = getattr(selected, "_pyasc_commit", None)
        if captured is not None and captured[0] is metadata:
            return SamplerOutput(sampled_token_ids=captured[1], logprobs_tensors=None)
        with torch_npu_launch_batch(synchronize=False):
            if selected is None:
                selected = greedy(logits.contiguous(), output_dtype=torch.int32, compact=not VERIFY_CLEAN)
            output = commit_greedy(selected, metadata, trim=False)
        return SamplerOutput(sampled_token_ids=output, logprobs_tensors=None)
