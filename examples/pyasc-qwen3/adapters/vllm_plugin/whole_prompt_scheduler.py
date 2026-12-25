# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Pack whole prompts, optionally spacing admissions to reduce streaming TTFT."""
import logging
from itertools import islice

from vllm.v1.core.sched.async_scheduler import AsyncScheduler


class WholePromptScheduler(AsyncScheduler):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        policy = self.vllm_config.additional_config.get("pyasc_pure_ttft_policy", "default")
        if policy not in ("default", "balanced"):
            raise ValueError("pyasc_pure_ttft_policy must be 'default' or 'balanced'")
        self._balanced = policy == "balanced" and not self.cache_config.enable_prefix_caching
        self._admitted = False
        self._drain_next = False
        self._batch_to_drain = None
        if self._balanced:
            logging.getLogger("vllm").info("Enabled PyAsc balanced Pure 8B scheduling")

    def has_requests(self):
        # EngineCore still services its outstanding batch queue while we drain.
        return self._batch_to_drain is None and super().has_requests()

    def update_from_output(self, scheduler_output, model_runner_output):
        if scheduler_output is self._batch_to_drain:
            self._batch_to_drain = None
        return super().update_from_output(scheduler_output, model_runner_output)

    def schedule(self):
        budget = self.max_num_scheduled_tokens
        self.max_num_scheduled_tokens = self._whole_prompt_budget(budget)
        try:
            output = super().schedule()
        finally:
            self.max_num_scheduled_tokens = budget
        if self._balanced:
            # When step t finishes a request, t+1 can already be in flight.
            # Deliver t+1 before submitting t+2 so a closed-loop replacement
            # can join it. Keep the two-deep async queue during bulk decode.
            if self._drain_next and output.total_num_scheduled_tokens:
                self._batch_to_drain = output
            self._admitted = bool(output.scheduled_new_reqs)
            scheduled = output.num_scheduled_tokens
            self._drain_next = len(scheduled) > 1 and self._finishing_request(scheduled)
        return output

    def _finishing_request(self, scheduled):
        # AsyncScheduler has already counted the tokens queued by this step.
        for req_id in scheduled:
            request = self.requests[req_id]
            if request.num_output_tokens + request.num_output_placeholders >= request.max_tokens:
                return True
        return False

    def _whole_prompt_budget(self, budget):
        slots = self.scheduler_config.max_num_seqs - len(self.running)
        minimum = 1 if self._balanced else 2
        if slots < minimum or len(self.waiting) < minimum or self.cache_config.enable_prefix_caching:
            return budget
        used = 0
        for request in self.running:
            if request.num_computed_tokens < request.num_prompt_tokens:
                return budget
            # Account for the 2-deep async pipeline: skip requests whose in-flight placeholder reaches max_tokens.
            if (request.num_output_placeholders and request.num_computed_tokens + 2 - request.num_output_placeholders
                    >= request.num_prompt_tokens + request.max_tokens):
                continue
            used += max(0, request.num_tokens_with_spec + request.num_output_placeholders - request.num_computed_tokens)
        first_prompt = True
        limit = budget
        for request in islice(self.waiting, slots):
            if request.num_computed_tokens or request.has_encoder_inputs or request.num_output_tokens:
                return budget
            count = request.num_prompt_tokens
            if count > limit - used:
                return budget if first_prompt else used
            if first_prompt and self._balanced:
                # A decode-only step spaces completions in small batches.
                # At high concurrency the extra steps delay the initial burst.
                # Small-batch cutoff = 8 requests; soft packing cap below = max(1024, count) tokens.
                if self._admitted and used and len(self.running) + len(self.waiting) <= 8:
                    return used
                # Reserve decode rows separately. Never split a fitting head
                # (especially a 4096-token prompt) just to satisfy the soft cap.
                limit = min(budget, used + max(1024, count))
            used += count
            first_prompt = False
        return limit
