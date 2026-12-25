# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Reserve single-token decode rows separately from the prefill chunk budget."""

from vllm.v1.core.sched.async_scheduler import AsyncScheduler


class QwenScheduler(AsyncScheduler):
    _batch_to_drain = None

    def has_requests(self):
        # The vLLM engine also checks its outstanding batch queue. Let it
        # deliver this batch before submitting more work to the same card.
        return self._batch_to_drain is None and super().has_requests()

    def update_from_output(self, scheduler_output, model_runner_output):
        if scheduler_output is self._batch_to_drain:
            self._batch_to_drain = None
        return super().update_from_output(scheduler_output, model_runner_output)

    def _should_drain(self, output):
        # A verified next row can finish soon after the previous row. Deliver the
        # single request's output before running another step on its behalf.
        if len(self.running) == 1:
            return True
        # Drain large prefills (>= 2048) or >= 128 when concurrency > 8 or any prompt exceeds 2048 tokens.
        if max(output.num_scheduled_tokens.values()) >= 2048:
            return True
        if len(self.running) > 8 or any(r.num_prompt_tokens > 2048 for r in self.running):
            if max(output.num_scheduled_tokens.values()) >= 128:
                return True
            # A queued 3072-token prefill can delay delivery of the first or
            # last token from a long request. Drain across that boundary.
            small_batch = len(self.running) <= 8
            tail = 8 if small_batch else 2
            return any((small_batch and req.num_output_tokens <= 2) or req.max_tokens - req.num_output_tokens -
                       req.num_output_placeholders <= tail for req in self.running)
        cached = output.scheduled_cached_reqs
        if output.scheduled_new_reqs or cached.resumed_req_ids or not cached.req_ids:
            return True
        # The cached progress is from before this step. One scheduled token can
        # still be the last token of a prompt.
        for req_id, computed in zip(cached.req_ids, cached.num_computed_tokens):
            if output.num_scheduled_tokens[req_id] != 1 or computed < self.requests[req_id].num_prompt_tokens:
                return True
        # Near admission or completion, submitting another decode before
        # delivery can make an incoming prompt wait behind work already queued.
        return len(self.running) > 1 and any(
            r.num_output_tokens <= 4 or r.max_tokens - r.num_output_tokens - r.num_output_placeholders <= 8
            for r in self.running)

    def schedule(self):
        maximum = self.max_num_scheduled_tokens
        capacity = self.scheduler_config.max_num_seqs
        # Match the budget to the next prompt. A long prompt can consume a full
        # step, while several short prompts can start generating one by one.
        remaining = next((r.num_prompt_tokens - r.num_computed_tokens
                          for r in self.running
                          if r.num_prompt_tokens > r.num_computed_tokens), 0)
        if remaining == 0 and self.waiting:
            request = self.waiting.peek_request()
            remaining = max(0, request.num_prompt_tokens - request.num_computed_tokens)
        if remaining:
            # Align prefill chunk to 128-token KV pages; cap at 3072 when other requests are active/waiting.
            aligned = (remaining + 127) // 128 * 128
            prefill = min(aligned, (maximum - capacity) // 128 * 128)
            if len(self.running) + len(self.waiting) > 1:
                prefill = min(prefill, 3072)
            if prefill > 0:
                # Account for the 2-deep async pipeline when skipping requests finishing on the in-flight step.
                decodes = sum(req.num_computed_tokens >= req.num_prompt_tokens
                              and not (req.num_output_placeholders > 0 and req.num_computed_tokens + 2 -
                                       req.num_output_placeholders >= req.num_prompt_tokens + req.max_tokens)
                              for req in self.running)
                self.max_num_scheduled_tokens = min(maximum, prefill + decodes)
        try:
            output = super().schedule()
            if output.total_num_scheduled_tokens and self._should_drain(output):
                self._batch_to_drain = output
            return output
        finally:
            self.max_num_scheduled_tokens = maximum
