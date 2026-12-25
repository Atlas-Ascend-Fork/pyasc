# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Reserve the actual verifier rows when sizing a mixed prefill/decode step."""

import os

from vllm.v1.core.sched.scheduler import Scheduler

from . import MIXED_DECODE_LIMIT


class QwenSpecScheduler(Scheduler):

    def update_draft_token_ids(self, draft_token_ids):
        super().update_draft_token_ids(draft_token_ids)
        if not os.environ.get("PYASC_CAUSAL_DRAFT"):
            return
        for req_id in draft_token_ids.req_ids:
            request = self.requests.get(req_id)
            if request is not None and request.spec_token_ids:
                # One target correction or bonus may follow the matching draft.
                room = max(0, request.max_tokens - request.num_output_tokens - 1)
                if len(request.spec_token_ids) > room:
                    request.spec_token_ids = request.spec_token_ids[:room]

    def _mixed_decode_rows(self):

        def rows(request):
            return max(0, min(request.num_tokens_with_spec, self.max_model_len - 1) - request.num_computed_tokens)

        decodes = [r for r in self.running if r.num_computed_tokens >= r.num_prompt_tokens]
        total = sum(map(rows, decodes))
        if total <= MIXED_DECODE_LIMIT:
            return total
        # A mixed graph has fewer verifier slots than a decode-only graph.
        # Avoid an eager fallback. Keep each request's target row, then share
        # the remaining slots among the longest drafts.
        left = MIXED_DECODE_LIMIT
        for i, request in enumerate(sorted(decodes, key=rows)):
            share = left // (len(decodes) - i)
            if rows(request) > share:
                committed = request.num_tokens_with_spec - len(request.spec_token_ids) - request.num_computed_tokens
                request.spec_token_ids = request.spec_token_ids[:max(0, share - committed)]
            left -= rows(request)
        return MIXED_DECODE_LIMIT - left

    def schedule(self):
        maximum = self.max_num_scheduled_tokens
        remaining = next((r.num_prompt_tokens - r.num_computed_tokens
                          for r in self.running
                          if r.num_computed_tokens < r.num_prompt_tokens), 0)
        if not remaining and self.waiting and len(self.running) < self.scheduler_config.max_num_seqs:
            first = self.waiting.peek_request()
            remaining = max(0, first.num_prompt_tokens - first.num_computed_tokens)
        if remaining:
            decode_rows = self._mixed_decode_rows()
            room = maximum - decode_rows
            # Align chunked prefills to 128-token KV pages; cap at 3072 (mixed) or 4096 (prefill-only).
            if room >= 128:
                chunk = remaining
                # A full fresh prompt can use dense K/V directly. Chunk only when
                # the remaining token budget cannot accommodate the complete prompt.
                if remaining > room:
                    chunk = min(room // 128 * 128, 3072 if decode_rows else 4096)
                self.max_num_scheduled_tokens = decode_rows + chunk
        try:
            return super().schedule()
        finally:
            self.max_num_scheduled_tokens = maximum
