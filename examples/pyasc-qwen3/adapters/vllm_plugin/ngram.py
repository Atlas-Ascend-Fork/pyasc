# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Choose short or long speculative continuations using each request's own history."""

# Ascend 0.23 registers DeviceOperator while initializing its operators.
import vllm_ascend.ops  # noqa: F401
from vllm_ascend.spec_decode.ngram_proposer import AscendNgramProposer
from vllm_ascend.utils import vllm_version_is

from .spec_policy import CausalGate, baseline_drafts, continuation as continuation, packed_drafts, policy_name
from .suffix_index import SuffixIndex


def _draft_rooms(proposer, batch, eligible, count):
    # The scheduler allocates real pages *after* proposals. Constrain logical
    # positions to the runner's table and leave room for the target bonus.
    # Each block_table column spans one 128-token KV page.
    capacity = min(proposer.max_model_len, batch.token_ids_cpu.shape[1],
                   batch.block_table.block_tables[0].block_table.np.shape[1] * 128)
    rooms = [0] * count
    for row in eligible:
        state = proposer.runner.requests.get(batch.req_ids[row])
        if state is None:
            continue
        size = int(batch.num_tokens_no_spec[row])
        room = min(proposer.k, capacity - size - 1, proposer.max_rows - count)
        maximum = state.sampling_params.max_tokens
        if maximum is not None:
            room = min(room, maximum - (size - int(batch.num_prompt_tokens[row])) - 1)
        rooms[row] = max(0, room)
    return rooms


class AdaptiveNgramProposer(AscendNgramProposer):

    def __init__(self, vllm_config, runner):
        threshold = vllm_config.additional_config.get("pyasc_wide_draft_max_reqs", 4)
        if type(threshold) is not int or threshold < 0:
            raise ValueError("pyasc_wide_draft_max_reqs must be a nonnegative integer")
        # The base constructor warms up by calling our batch_propose.
        self.wide_draft_max_reqs = threshold
        self.policy = policy_name(vllm_config.additional_config)
        if self.policy != "baseline":
            self.max_rows = vllm_config.scheduler_config.max_num_batched_tokens
            self.gate = CausalGate()
        self.indexed = vllm_config.additional_config.get("pyasc_incremental_ngram", False)
        self.indices = {}
        self.small_draft = None
        self.shared_draft_requests = {}
        super().__init__(vllm_config, runner)
        if self.indexed and runner is not None and not runner.use_async_scheduling and vllm_version_is("0.23.0"):
            # The base warmup only exercises the scan. Compile the indexed
            # specialization before the first visible request as well.
            import numpy as np

            history = np.empty(0, dtype=np.int32)
            SuffixIndex().lookup(history, self.min_n, self.max_n, self.k)

    if vllm_version_is("0.23.0"):

        def propose(self, sampled_token_ids, num_tokens_no_spec=None, token_ids_cpu=None, slot_mappings=None):
            # Synchronous Ascend 0.23 runs _bookkeeping_sync before this callback.
            # Accepted tokens already occupy the committed prefix of the CPU buffer.
            if self.runner.use_async_scheduling:
                return super().propose(sampled_token_ids, num_tokens_no_spec, token_ids_cpu, slot_mappings)
            batch = self.runner.input_batch
            eligible = [
                row for row, ids in enumerate(sampled_token_ids)
                if len(ids) and batch.req_ids[row] not in batch.spec_decode_unsupported_reqs
            ]
            # Only this synchronous callback guarantees append-only committed histories.
            indices = {}
            if getattr(self, "indexed", False):
                cache = {}
                for row in eligible:
                    req = batch.req_ids[row]
                    state = self.runner.requests.get(req)
                    if state is None:
                        continue
                    old, index = self.indices.get(req, (None, None))
                    if old is not state:
                        index = SuffixIndex()
                    cache[req] = state, index
                    indices[row] = index, len(sampled_token_ids[row])
                self.indices = cache
            count = len(sampled_token_ids)
            rooms = None
            if getattr(self, "policy", "baseline") != "baseline":
                from .verification_graph import is_plain_greedy

                if is_plain_greedy(self.runner):
                    rooms = _draft_rooms(self, batch, eligible, count)
            if rooms is None:
                drafts = baseline_drafts(self, count, eligible, batch.num_tokens_no_spec, batch.token_ids_cpu,
                                         indices=indices)
            else:
                # Route isolated n-grams before output clipping. A long match
                # cut to the last few tokens is still a high-confidence copy.
                drafts = packed_drafts(self, count, eligible, batch.num_tokens_no_spec, batch.token_ids_cpu,
                                       rooms=rooms if count != 1 else None, indices=indices)
            if count == 1:
                ngram = drafts[0]
                if rooms is not None:
                    drafts[0] = ngram[:rooms[0]]
            small = getattr(self, "small_draft", None)
            if small is None:
                return drafts
            active = self.runner.requests
            self.shared_draft_requests = {
                r: state
                for r, state in self.shared_draft_requests.items()
                if active.get(r) is state
            }
            if len(drafts) != 1:
                self.shared_draft_requests.update((r, active[r]) for r in batch.req_ids[:len(drafts)] if r in active)
                return drafts
            req_id = batch.req_ids[0]
            state = active.get(req_id)
            adaptive = rooms is not None and self.policy == "adaptive"
            if adaptive:
                self.gate.observe(state, int(batch.num_tokens_no_spec[0]), len(sampled_token_ids[0]))
            # Fall back to Qwen3-0.6B only for short n-gram matches (<= 4) once >= 8 tokens are generated.
            if (state is not None and eligible == [0] and req_id not in self.shared_draft_requests and len(ngram) <= 4
                    and batch.sampling_metadata.all_greedy):
                size = int(batch.num_tokens_no_spec[0])
                room = rooms[0] if rooms is not None else min(self.k, self.max_model_len - size)
                if size - int(batch.num_prompt_tokens[0]) >= 8 and size + small.depth <= small.capacity and room > 0:
                    if adaptive and not self.gate.allow(size):
                        return drafts
                    history = batch.token_ids_cpu[0, :size]
                    drafts[0] = small.propose(history, state, ngram)[:room]
            return drafts

    def batch_propose(self, num_requests, valid_ngram_requests, num_tokens_no_spec, token_ids_cpu,
                      num_speculative_tokens=None, *, indices=None):
        propose = baseline_drafts if getattr(self, "policy", "baseline") == "baseline" else packed_drafts
        return propose(self, num_requests, valid_ngram_requests, num_tokens_no_spec, token_ids_cpu,
                       num_speculative_tokens, indices=indices)
