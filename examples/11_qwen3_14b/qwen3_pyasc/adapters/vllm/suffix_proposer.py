# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Submit request-local proposals through vLLM's target verification and SSE delivery."""
from qwen3_pyasc.model.verified_greedy import TokenHistory


class RequestSuffixProposer:

    def __init__(self, runner):
        self.runner = runner
        self.histories = {}

    def __call__(self, sampled_token_ids, *args, **kwargs):
        runner = self.runner
        batch = runner.input_batch
        result = [[] for _ in sampled_token_ids]
        active = batch.req_ids[:len(result)]
        self.histories = {key: value for key, value in self.histories.items() if key in active}
        candidates = []
        for row, (key, sampled) in enumerate(zip(active, sampled_token_ids)):
            request = runner.requests[key]
            params = request.sampling_params
            if (not sampled or key in batch.spec_decode_unsupported_reqs or params is None or params.temperature != 0
                    or params.n != 1):
                continue
            # Synchronous 0.18 bookkeeping has already appended exactly the
            # accepted tokens. A changed request object or truncated history
            # starts a fresh predictor, including after a preemption.
            output = request.output_token_ids
            previous = self.histories.get(key)
            if previous is None or previous[0] is not request or previous[1].count > len(output):
                history = TokenHistory()
                self.histories[key] = (request, history)
            else:
                history = previous[1]
            for token in output[history.count:]:
                history.observe(token)
            if history.matches < 4 or history.count < 9:
                continue
            position = request.num_prompt_tokens + len(output) - 1
            depth = 31 if history.matches >= 15 else 15 if history.matches >= 9 else 6
            depth = min(depth, runner.speculative_config.num_speculative_tokens)
            capacity = min(depth, 127 - position % 128, runner.max_model_len - position - 1,
                           params.max_tokens - len(output) - 1)
            if capacity > 0:
                candidates.append((row, history, capacity))
        available = 256 - len(active)
        for i, (row, history, capacity) in enumerate(candidates):
            result[row] = history.propose(min(capacity, available // (len(candidates) - i)))
            available -= len(result[row])
        return result
