# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Single-device synchronous n-gram fast path for already captured greedy verifiers.

Only the runner is interposed. The scheduler remains the owner of admission,
page allocation, stop handling, rejected-token rollback and draft trimming.
"""

import os

import numpy as np
import torch


def enabled(options):
    return options.get("pyasc_fast_spec_step", os.getenv("PYASC_SPEC_FAST_LOOP", "0") == "1") is True


class PackedStep:
    """One graph-stable allocation shared by all buckets on a synchronous runner.

    The page table is last, so the same single upload can omit it on a cache
    hit. The rest includes the live group descriptors and cumulative stops.
    The captured PyAsc kernels don't consume vLLM's query or sequence tensors.
    """

    def __init__(self, ids, positions, slots, table, capacity, fill_groups):
        self.fill_groups = fill_groups
        self.capacity = capacity
        device = ids.device
        pin = device.type != "cpu"
        rows, columns = table.shape
        self.rows = rows
        # Offsets in int32 words, aligned even for int64 runner storage.
        # 4 + 4*capacity = 4-int32 header + capacity 4-int32 descriptors; align sections to 8 int32 (32 B DMA block).
        offset = 0
        layout = []
        for size, dtype in ((capacity, ids.dtype), (capacity, positions.dtype), (capacity, slots.dtype),
                            (4 + 4 * capacity, torch.int32), (rows, torch.int32), (rows * columns, table.dtype)):
            assert dtype in (torch.int32, torch.int64)
            words = size * (2 if dtype == torch.int64 else 1)
            layout.append((offset, offset + words, dtype))
            offset += (words + 7) // 8 * 8
        self.host = torch.zeros(offset, dtype=torch.int32, pin_memory=pin)
        self.device = torch.zeros(offset, dtype=torch.int32, device=device)
        self.dynamic = layout[-1][0]
        self.row_words = columns * (2 if table.dtype == torch.int64 else 1)

        def views(storage):
            return [storage[lo:hi].view(dtype) for lo, hi, dtype in layout]

        tokens, pos, slots, groups, self.ends, pages = views(self.device)
        self.buffers = tokens, pos, slots, pages.view(rows, columns), groups
        self.ids, self.positions, self.slots, self.groups, self.stops, pages = (view.numpy()
                                                                                for view in views(self.host))
        self.pages = pages.reshape(rows, columns)
        # Round rows up to 4 so _commit_pairs writes whole 32 B DMA blocks (4 x 2 int32 = 8 int32).
        self.pairs = torch.empty(((rows + 3) // 4 * 4, 2), device=device, dtype=torch.int32)
        self.result = torch.empty((rows, 2), dtype=torch.int32, pin_memory=pin)
        self.ready = torch.npu.Event() if pin else None
        self.pages_live = False
        self.layout = None

    def graph_views(self, bucket):
        ids, pos, slots, table, groups = self.buffers
        return ids[:bucket], pos[:bucket], slots[:bucket], table, groups[:4 + bucket * 4]

    def pack(self, bucket, starts, last_tokens, drafts):
        """Only committed history and this step's scheduler-owned drafts are inputs."""
        n = len(drafts)
        widths = tuple(map(len, drafts))
        actual = n + sum(widths)
        # At most 63 drafts + 1 bonus = 64 rows per request (matches commit_greedy_active capacity).
        if not 0 < n <= self.rows or not actual <= bucket <= self.capacity or max(widths) > 63:
            raise ValueError("Invalid dense verifier layout")
        if self.layout != (bucket, widths):
            self.layout = bucket, widths
            counts = np.asarray(widths, dtype=np.int32) + 1
            np.cumsum(counts, out=self.stops[:n])
            self.begins = self.stops[:n] - counts
            self.owners = np.repeat(np.arange(n, dtype=np.int32), counts)
            self.relative = np.arange(actual, dtype=np.int32) - self.begins[self.owners]
            self.fill_groups(self.groups, self.stops[:n].tolist(), bucket)
            # A regular commit pitch never exceeds 64. Leave requests at
            # zero so an optional P2/P3 commit in the same graph is inert.
            self.groups[2] = 64 + n
            self.ids[actual:bucket] = self.positions[actual:bucket] = 0
            self.slots[actual:bucket] = -1
        pos = self.positions[:actual]
        np.add(starts[self.owners], self.relative, out=pos)
        # 128 = 2**7 tokens per KV page (>> 7 = page index, & 127 = offset within page).
        self.slots[:actual] = (self.pages[self.owners, pos >> 7] << 7) + (pos & 127)
        self.ids[self.begins] = last_tokens
        if actual != n:
            for start, draft in zip(self.begins.tolist(), drafts):
                if draft:
                    self.ids[start + 1:start + 1 + len(draft)] = draft

    def upload(self, n):
        end = self.dynamic if self.pages_live else self.dynamic + n * self.row_words
        self.device[:end].copy_(self.host[:end], non_blocking=True)
        self.pages_live = True

    def download(self, n):
        # Same stream as replay. There is no trailing target work to overlap
        # with a second stream. The event fences both pinned buffers.
        self.result[:n].copy_(self.pairs[:n], non_blocking=True)
        if self.ready is not None:
            self.ready.record()

    def wait(self):
        if self.ready is not None:
            self.ready.synchronize()

    def unpack(self, drafts, vocab_size):
        outputs = []
        for draft, (count, token) in zip(drafts, self.result[:len(drafts)].tolist(), strict=True):
            if not 0 <= count <= len(draft) or not 0 <= token < vocab_size:
                raise RuntimeError("Invalid compact verifier result")
            outputs.append([*draft[:count], token])
        return outputs


class FastSpecStep:
    """Submit the graph before CPU state maintenance, then join at sample_tokens."""

    def __init__(self, runner, graphs, packed, plain_greedy, output_type, draft_type):
        self.runner, self.graphs, self.packed = runner, graphs, packed
        self.plain_greedy = plain_greedy
        self.output_type, self.draft_type = output_type, draft_type
        self.execute = runner.execute_model
        self.sample = runner.sample_tokens
        self.take = runner.take_draft_token_ids
        self.pending = self.next_drafts = self.snapshot = None
        self.hits = 0

    def remember(self):
        # Seed only after the ordinary path has completed its synchronous
        # readback. A fallback may have overwritten any captured input.
        self.snapshot = None
        p, r = self.packed, self.runner
        p.pages_live = False
        batch = r.input_batch
        n = batch.num_reqs
        if not 0 < n <= p.rows or not r._prepare_inputs._can_use_fast_path():
            return
        table = batch.block_table.block_tables[0].block_table.np
        if table.shape != p.pages.shape:
            return
        ids = tuple(batch.req_ids)
        states = tuple(r.requests.get(req) for req in ids)
        if len(ids) != n or any(state is None for state in states):
            return
        p.pages[:n] = table[:n]
        self.snapshot = ids, states, np.arange(n)

    def prepare(self, output):
        if self.snapshot is None or not output.total_num_scheduled_tokens:
            return None
        r, p = self.runner, self.packed
        b = r.input_batch
        ids, states, rows = self.snapshot
        n = len(ids)
        cached = output.scheduled_cached_reqs
        if (output.scheduled_new_reqs or output.finished_req_ids or cached.resumed_req_ids
                or getattr(output, "preempted_req_ids", None) or getattr(output, "scheduled_encoder_inputs", None)
                or getattr(output, "new_block_ids_to_zero", None) or getattr(output, "kv_cache_block_copies", None)
                or getattr(output, "has_structured_output_requests", False)
                or getattr(b, "spec_decode_unsupported_reqs", None) or any(getattr(cached, "new_token_ids", ()) or ())
                or any(blocks and any(blocks) for blocks in cached.new_block_ids) or len(cached.req_ids) != n
                or len(output.num_scheduled_tokens) != n or b.num_reqs != n or tuple(b.req_ids) != ids
                or not r._prepare_inputs._can_use_fast_path() or not self.plain_greedy(r)
                or getattr(r, "num_prompt_logprobs", None) or getattr(r, "execute_model_state", None) is not None):
            return None
        total = output.total_num_scheduled_tokens
        bucket = next((size for size in self.graphs.buckets if size >= total), None)
        if bucket is None or bucket > self.graphs.head_max:
            return None
        single = self.graphs.single_row and bucket <= 32 and n <= 4
        entry = self.graphs.graphs.get((bucket, p.pages.shape[1], True, single))
        if entry is None or entry[3] is None or entry[1][0].data_ptr() != p.buffers[0].data_ptr():
            return None
        table = b.block_table.block_tables[0].block_table.np
        if not np.array_equal(table[:n], p.pages[:n]):
            return None
        starts = b.num_tokens_no_spec[:n] - 1
        if np.any(starts < b.num_prompt_tokens[:n]) or np.any(starts < 0):
            return None
        # Scheduler order can differ from persistent InputBatch order.
        computed = dict(zip(cached.req_ids, cached.num_computed_tokens, strict=True))
        drafts = []
        scheduled = output.scheduled_spec_decode_tokens
        budget = r.max_model_len - r.vllm_config.speculative_config.num_speculative_tokens
        for i, (req, state, pos) in enumerate(zip(ids, states, starts.tolist())):
            draft = scheduled.get(req, ())
            width = 1 + len(draft)
            if (r.requests.get(req) is not state or b.req_id_to_index.get(req) != i or computed.get(req) != pos
                    or state.num_tokens != pos + 1 or state.sampling_params.prompt_logprobs is not None
                    or output.num_scheduled_tokens.get(req) != width or width > 64 or pos + width > budget):
                return None
            # Keep an immutable prefix across the runner's state updates.
            drafts.append(tuple(draft))
        if total != n + sum(map(len, drafts)):
            return None
        p.pack(bucket, starts, b.token_ids_cpu[rows, starts], drafts)
        return entry[0], ids, drafts, starts

    @torch.inference_mode()
    def execute_model(self, scheduler_output, intermediate_tensors=None):
        if self.pending is not None:
            raise RuntimeError("sample_tokens must consume the previous verifier output")
        plan = self.prepare(scheduler_output) if intermediate_tensors is None else None
        if plan is None:
            self.snapshot = None
            return self.execute(scheduler_output, intermediate_tensors)
        graph, ids, drafts, starts = plan
        self.packed.upload(len(ids))
        graph.replay()
        self.packed.download(len(ids))
        # No table edits, admissions, swaps or page-zeroing on this path.
        # Keep vLLM's persistent state updates, exactly once, off the critical path.
        correction = self.runner._update_states(scheduler_output)
        if callable(correction):
            correction()
        self.pending = ids, drafts, starts
        self.hits += 1
        return None

    @torch.inference_mode()
    def sample_tokens(self, grammar_output):
        if self.pending is None:
            result = self.sample(grammar_output)
            self.remember()
            return result
        ids, drafts, starts = self.pending
        r, b = self.runner, self.runner.input_batch
        self.packed.wait()
        if (grammar_output is not None or tuple(b.req_ids) != ids
                or not np.array_equal(b.num_tokens_no_spec[:len(ids)], starts + 1)
                or not np.array_equal(b.num_computed_tokens_cpu[:len(ids)], starts)):
            raise RuntimeError("Unexpected grammar, batch or history change after dense verifier launch")
        outputs = self.packed.unpack(drafts, b.vocab_size)
        # Synchronous, non-discarded, greedy subset of _bookkeeping_sync.
        # Scheduler.update_from_output still enforces stop tokens and lengths.
        for row, (req, tokens) in enumerate(zip(ids, outputs)):
            start = int(b.num_tokens_no_spec[row])
            end = start + len(tokens)
            b.token_ids_cpu[row, start:end] = tokens
            b.is_token_ids[row, start:end] = True
            b.num_tokens_no_spec[row] = b.num_tokens[row] = end
            r.requests[req].output_token_ids.extend(tokens)
        proposals = r.drafter.propose(outputs)
        self.next_drafts = self.draft_type(req_ids=list(ids), draft_token_ids=proposals)
        self.pending = None
        return self.output_type(req_ids=list(ids), req_id_to_index=b.req_id_to_index.copy(), sampled_token_ids=outputs,
                                logprobs=None, prompt_logprobs_dict={}, pooler_output=[], num_nans_in_logits={})

    def take_draft_token_ids(self):
        if self.next_drafts is None:
            return self.take()
        result, self.next_drafts = self.next_drafts, None
        return result


def install_fast_spec_step(runner):
    from inspect import signature

    from vllm import envs
    from vllm.v1 import outputs
    from vllm_ascend.utils import vllm_version_is

    from .verification_graph import _fill_verify_groups, is_plain_greedy

    graphs = runner._model_forward
    if (not vllm_version_is("0.23.0") or not graphs.grouped or not graphs.head_max
            or getattr(envs, "VLLM_COMPUTE_NANS_IN_LOGITS", False) or not hasattr(runner, "take_draft_token_ids") or
            not all(hasattr(runner.input_batch, name) for name in ("is_token_ids", "num_tokens", "num_tokens_no_spec"))
            or not runner._prepare_inputs._can_use_fast_path()):
        return
    # Fail closed on a different runner/output ABI, before touching any
    # graph storage or bypassing any part of the upstream runner.
    try:
        signature(outputs.DraftTokenIds).bind(req_ids=[], draft_token_ids=[])
        signature(outputs.ModelRunnerOutput).bind(req_ids=[], req_id_to_index={}, sampled_token_ids=[], logprobs=None,
                                                  prompt_logprobs_dict={}, pooler_output=[], num_nans_in_logits={})
    except (AttributeError, TypeError, ValueError):
        return
    bt = runner.input_batch.block_table.block_tables[0]
    packed = PackedStep(runner.input_ids.gpu, runner.positions, bt.slot_mapping.gpu, bt.block_table.gpu,
                        graphs.buckets[-1], _fill_verify_groups)
    loop = FastSpecStep(runner, graphs, packed, is_plain_greedy, outputs.ModelRunnerOutput, outputs.DraftTokenIds)
    graphs.packed = packed
    # Packed descriptors are shared across graph keys. A regular fallback
    # must always restage its own descriptor, even for a repeated layout.
    graphs.group_layouts = None
    runner.execute_model = loop.execute_model
    runner.sample_tokens = loop.sample_tokens
    runner.take_draft_token_ids = loop.take_draft_token_ids
    runner._pyasc_fast_step = loop
