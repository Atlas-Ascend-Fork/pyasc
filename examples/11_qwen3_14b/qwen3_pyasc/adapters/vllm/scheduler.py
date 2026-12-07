# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Keep long-prompt chunks reusable under the vLLM 0.18 async scheduler."""

from vllm.v1.core.sched.async_scheduler import AsyncScheduler


class PageAlignedScheduler(AsyncScheduler):

    def schedule(self):
        budget = self.max_num_scheduled_tokens
        prompt = next((r for r in self.running if r.num_computed_tokens < r.num_prompt_tokens), None)
        if prompt is None and self.waiting:
            prompt = self.waiting.peek_request()
        if prompt is None or prompt.num_prompt_tokens < budget:
            return super().schedule()

        remaining = max(0, prompt.num_prompt_tokens - prompt.num_computed_tokens)
        decode_rows = 0
        for request in self.running:
            if request.num_computed_tokens < request.num_prompt_tokens:
                continue
            if (request.num_output_placeholders > 0
                    and request.num_computed_tokens + 2 - request.num_output_placeholders
                    >= request.num_prompt_tokens + request.max_tokens):
                continue
            decode_rows += max(
                0, request.num_tokens_with_spec + request.num_output_placeholders - request.num_computed_tokens)

        capacity = max(0, budget - decode_rows)
        if remaining > capacity:
            capacity = min(3072, capacity // 128 * 128)
        if remaining and capacity:
            self.max_num_scheduled_tokens = min(budget, decode_rows + min(capacity, remaining))
        try:
            return super().schedule()
        finally:
            self.max_num_scheduled_tokens = budget
