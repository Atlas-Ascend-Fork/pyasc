# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Reserve single-token decode rows separately from the prefill chunk budget."""

from itertools import islice

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler

from qwen3_14b.config import PAGE, PREFILL_ROWS


class CommittedPromptScheduler(Scheduler):
    _parked_rows = 0

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        manager = self.kv_cache_manager
        if not manager.enable_caching:
            allocate = manager.allocate_slots

            def reserve(request, num_new_tokens, **options):
                if (request.num_computed_tokens or options.get('num_new_computed_tokens')
                        or options.get('num_external_computed_tokens') or options.get('delay_cache_blocks')):
                    return allocate(request, num_new_tokens, **options)
                total = min(self.max_model_len, request.num_prompt_tokens + request.max_tokens)
                needed = (total + 127) // 128
                queue = manager.block_pool.free_block_queue
                if needed <= queue.num_free_blocks:
                    blocks = sorted(queue.get_all_free_blocks(), key=lambda b: b.block_id)
                    start = 0
                    for i, block in enumerate(blocks):
                        if i and block.block_id != blocks[i - 1].block_id + 1:
                            start = i
                        if i - start + 1 == needed:
                            # Only free, unreferenced blocks participate. vLLM
                            # performs all ownership, accounting and event updates.
                            queue.popleft_n(len(blocks))
                            queue.append_n(blocks[start:i + 1] + blocks[:start] + blocks[i + 1:])
                            reserved = dict(options, num_lookahead_tokens=max(0, total - num_new_tokens))
                            result = allocate(request, num_new_tokens, **reserved)
                            if result is not None:
                                return result
                            break
                return allocate(request, num_new_tokens, **options)

            manager.allocate_slots = reserve

    def schedule(self):
        capacity = self.max_num_running_reqs
        # A re-entering request gets its input from the scheduler's committed
        # token history. Pending samples live only in the previous worker batch.
        # Keep those rows scheduled until their actual token IDs arrive.
        if (self.waiting and 0 < len(self.running) < capacity
                and all(r.num_computed_tokens >= r.num_prompt_tokens and not r.num_output_placeholders
                        for r in self.running)):
            req = self.waiting.peek_request()
            remaining = req.num_prompt_tokens - req.num_computed_tokens
            if (1 < remaining <= self.max_num_scheduled_tokens
                    and self.kv_cache_manager.block_pool.get_num_free_blocks() >= (remaining + 127) // 128):
                # Charge each admission at least one window. A full panel group
                # consumes the burst, while small arrivals can share it.
                budget = min(self.max_num_scheduled_tokens, 4 * PREFILL_ROWS)
                if self._parked_rows and self._parked_rows + remaining > budget:
                    # Give all active decodes one step before the next burst.
                    # A fresh long prompt then retains its complete 4096-row
                    # graph on the next step instead of starting a partial.
                    self.max_num_running_reqs = len(self.running)
                    self._parked_rows = 0
                    try:
                        return self._schedule_batch(drain=True)
                    finally:
                        self.max_num_running_reqs = capacity
                # Keep an unaligned prompt separate from active decode rows.
                # Parked decodes retain all their allocated pages and positions.
                parked, self.running = self.running, []
                self.max_num_running_reqs -= len(parked)
                try:
                    output = self._schedule_batch()
                finally:
                    self.running = parked + self.running
                    self.max_num_running_reqs = capacity
                # A partial page can require a new execution shape even for a short prompt.
                charge = budget if remaining % PAGE else max(PREFILL_ROWS, output.total_num_scheduled_tokens)
                self._parked_rows += charge
                return output
        self._parked_rows = 0
        return self._schedule_batch()

    def _schedule_batch(self, *, drain=False):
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
            aligned = (remaining + 127) // 128 * 128
            prefill = min(aligned, (maximum - capacity) // 128 * 128)
            if len(self.running) + len(self.waiting) > 1:
                prefill = min(prefill, 3072)
            if prefill > 0:
                decodes = sum(req.num_computed_tokens >= req.num_prompt_tokens
                              and not (req.num_output_placeholders > 0 and req.num_computed_tokens + 2 -
                                       req.num_output_placeholders >= req.num_prompt_tokens + req.max_tokens)
                              for req in self.running)
                # The 14B gate/up and down weights share 512-column panels.
                # Admit several complete short prompts together so the
                # token-local projections read those panels once per step.
                if (aligned <= 1024 and len(self.waiting) > 1
                        and self.waiting.peek_request().num_prompt_tokens == aligned):
                    prompts = min(4, (maximum - decodes) // aligned)
                    prefill = max(prefill, prompts * aligned)
                elif not decodes and remaining >= maximum:
                    prefill = maximum
                if len(self.waiting) > 1 and all(r.num_computed_tokens >= r.num_prompt_tokens for r in self.running):
                    # Reserve complete panels in queue order. Pass only live token counts to vLLM.
                    capacity_left = self.max_num_running_reqs - len(self.running)
                    free_rows = min(maximum, 4 * PREFILL_ROWS) - (decodes + PAGE - 1) // PAGE * PAGE
                    joined = 0
                    for queued in islice(self.waiting, max(0, capacity_left)):
                        size = queued.num_prompt_tokens
                        physical = (size + PAGE - 1) // PAGE * PAGE
                        if queued.num_computed_tokens or not PAGE <= size <= PREFILL_ROWS or physical > free_rows:
                            break
                        free_rows -= physical
                        joined += size
                    prefill = max(prefill, joined)
                if not self.running and remaining % PAGE and remaining <= maximum:
                    # The next request must not start in this last page's padding.
                    prefill = remaining
                self.max_num_scheduled_tokens = min(maximum, prefill + decodes)
        try:
            return super().schedule()
        finally:
            self.max_num_scheduled_tokens = maximum


class AsyncCommittedPromptScheduler(CommittedPromptScheduler, AsyncScheduler):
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

    def _schedule_batch(self, *, drain=False):
        output = super()._schedule_batch()
        # Commit the release step before readmission. Pending samples
        # would force the next prompts into a variable-width mixed graph.
        if output.total_num_scheduled_tokens and (drain or self._should_drain(output)):
            self._batch_to_drain = output
        return output
