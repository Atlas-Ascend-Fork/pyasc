# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""A fixed standalone batch uses the same page planner and decoder as single requests."""
from itertools import accumulate
from weakref import ref

import torch

from qwen3_14b.config import PAGE
from qwen3_14b.kernels.sampling import greedy
from qwen3_14b.model.decode_graph import DecodeGraphs
from qwen3_14b.model.lookahead import VerifiedDecode, verified_groups
from qwen3_14b.model.pages import windows

# Multi-request suffix verification is bounded independently of page layout.
_MAX_VERIFIED_BATCH = 8


class _BatchBuffers:
    """Captured addresses stay alive; exported or concurrently owned storage is never leased again."""

    def __init__(self, shape, device, stream):
        # Multi-request batches read complete KV heads per page. Store their tokens
        # contiguously while keeping the same logical page/token/head view.
        self.storage = torch.empty(shape, dtype=torch.bfloat16, device=device)
        self.cache = self.storage if shape[3] == PAGE else self.storage.transpose(3, 4)
        self.layers = [tuple(pair.unbind()) for pair in self.cache.unbind()]
        self.graphs = DecodeGraphs()
        self.stream = stream
        self.private = True
        self.owner = None

    @classmethod
    def acquire(cls, model, owner, shape):
        stream = torch.npu.current_stream(model.device).npu_stream
        with model._batch_lock:
            previous = model._batch_buffers
            if (previous is not None and previous.private and previous.owner() is None and previous.stream == stream
                    and previous.storage.shape == shape):
                # Clear the contiguous allocation. Clearing the transposed
                # view would materialize temporary copies of the whole pool.
                previous.storage.zero_()
            else:
                model._batch_buffers = previous = None
                previous = cls(shape, model.device, stream)
            previous.owner = ref(owner)
            model._batch_buffers = previous
            return previous


class Batch:

    def __init__(self, model, capacities, *, page_order=None):
        if not capacities or any(type(n) is not int or not 1 <= n <= model.context for n in capacities):
            raise ValueError("Expected a positive, bounded capacity for every request")
        self.model = model
        self.capacities = list(capacities)
        self.pages = []
        total = 0
        for limit in capacities:
            count = (limit + PAGE - 1) // PAGE
            self.pages.append(list(range(total, total + count)))
            total += count
        if page_order is not None:
            if sorted(page_order) != list(range(total)):
                raise ValueError("Expected a permutation of the allocated physical pages")
            self.pages = [[page_order[i] for i in row] for row in self.pages]
        layout = (PAGE, 8) if len(capacities) == 1 else (8, PAGE)
        shape = (len(model.weights.layers), 2, total, *layout, 128)
        self._buffers = _BatchBuffers.acquire(model, self, shape)
        self.lengths = [0] * len(capacities)
        self.failed = False

    @property
    def cache(self):
        self._buffers.private = False
        return self._buffers.cache

    @property
    def layers(self):
        self._buffers.private = False
        return self._buffers.layers

    @property
    def graphs(self):
        self._buffers.private = False
        return self._buffers.graphs

    def append(self, requests, *, verifier=None, remaining=1):
        if len(requests) != len(self.lengths):
            raise ValueError("Expected one append per request")
        return self._append(requests, 0, verifier=verifier, remaining=remaining)

    def _append(self, requests, first, *, verifier=None, remaining=1):
        if self.failed:
            raise RuntimeError("Discard a batch after a failed device update")
        if torch.npu.current_stream(self.model.device).npu_stream != self._buffers.stream:
            self._buffers.private = False
        counts = [len(row) for row in requests]
        owners = slice(first, first + len(counts))
        starts = self.lengths[owners]
        if any(n < 1 or start + n > limit for n, start, limit in zip(counts, starts, self.capacities[owners])):
            raise ValueError("Each request must append within its own capacity")
        ids = [token for row in requests for token in row]
        if any(type(t) is not int or not 0 <= t < self.model.config.vocab_size for t in ids):
            raise ValueError("Token ID outside the model vocabulary")
        plan = windows(starts, counts, self.pages[owners], self._buffers.layers[0][0].shape[0], self.model.context)
        try:
            if verifier is None:
                hidden = self.model.forward(ids, plan, self._buffers.layers, graphs=self._buffers.graphs)
            else:
                hidden = verifier.forward(self.model, ids, plan, self._buffers.layers, self._buffers.graphs, 0,
                                          pool=self._buffers.cache if self._buffers.cache.is_contiguous() else None,
                                          remaining=remaining, logits=len(counts) == 1)
            if len(counts) == 1:
                hidden = hidden[-1:]
            elif max(counts) > 1:
                last = torch.tensor([end - 1 for end in accumulate(counts)], device=hidden.device, dtype=torch.long)
                hidden = hidden.index_select(0, last)
            logits = hidden if verifier is not None and len(counts) == 1 else self.model.logits(hidden)
        except Exception:
            self.failed = True
            self._buffers.private = False
            raise
        self.lengths[owners] = [start + n for start, n in zip(starts, counts)]
        return logits

    def generate(self, prompts, count):
        """Yield a complete row of readable IDs at each generation step."""
        row = []
        for group in self._generate(prompts, count, independent=False):
            row.extend(token for _, token in group)
            if len(row) == len(self.lengths):
                yield row
                row = []

    def generate_ready(self, prompts, count):
        """Yield (request index, token ID) groups as soon as their IDs reach the host."""
        yield from self._generate(prompts, count, independent=True)

    def _generate(self, prompts, count, independent):
        if type(count) is not int or len(prompts) != len(self.capacities) or count < 1 or any(
                not p or length + len(p) + count - 1 > cap
                for p, length, cap in zip(prompts, self.lengths, self.capacities)):
            raise ValueError("Generation exceeds batch capacity")
        if any(type(t) is not int or not 0 <= t < self.model.config.vocab_size for row in prompts for t in row):
            raise ValueError("Token ID outside the model vocabulary")
        verifier = VerifiedDecode(select_ids=True) if len(prompts) == 1 else None
        verify = independent and len(prompts) <= _MAX_VERIFIED_BATCH and min(map(len, prompts)) >= 2048 and count >= 16
        histories = [VerifiedDecode(early_probe=len(prompts) == 1) for _ in prompts] if verify else []
        targets = [n + len(p) + count - 1 for n, p in zip(self.lengths, prompts)]
        previous = []
        active = 0

        def advance():
            # Earlier groups have produced at least as many IDs as later ones.
            # Completed requests are always a prefix of the admitted rows.
            nonlocal active
            while active < len(previous) and self.lengths[active] == targets[active]:
                active += 1
            if active == len(previous):
                return []
            inputs = [[token] for token in previous[active:]]
            remaining = targets[active] - self.lengths[active]
            logits = self._append(inputs, active, verifier=verifier, remaining=remaining)
            tokens = ([verifier.selected]
                      if verifier is not None and verifier.selected is not None else greedy(logits).tolist())
            previous[active:] = tokens
            for h, token in zip(histories[active:], tokens):
                h.observe(token)
            return list(enumerate(tokens, active))

        first = 0
        while first < len(prompts):
            # The shared prefill replay processes at most 4096 prompt rows per group.
            end = first + 1
            rows = len(prompts[first])
            while end < len(prompts) and rows + len(prompts[end]) <= 4096:
                rows += len(prompts[end])
                end += 1
            logits = self._append(prompts[first:end], first, verifier=verifier, remaining=count)
            tokens = ([verifier.selected]
                      if verifier is not None and verifier.selected is not None else greedy(logits).tolist())
            previous.extend(tokens)
            for h, token in zip(histories[first:end], tokens):
                h.observe(token)
            yield list(enumerate(tokens, first))
            first = end
            # Only the independent API may publish different step numbers.
            if independent and first < len(prompts) and (group := advance()):
                yield group
        if verify:
            # Admit candidates together once the last group has enough
            # history. Each request keeps its own observations and KV cursor.
            while len(prompts) > 1 and histories[-1].seen < min(count, VerifiedDecode.min_history):
                yield advance()
            yield from verified_groups(self, previous, count, histories)
            return
        while group := advance():
            yield group


class Session:
    """Single-request interface to the same batch executor and KV storage."""

    def __init__(self, model, capacity, *, pages=None):
        self.batch = Batch(model, [capacity], page_order=pages)
        self.pages = self.batch.pages[0]

    @property
    def cache(self):
        return self.batch.cache

    def append(self, token_ids):
        return self.batch.append([token_ids])

    def generate(self, prompt, count):
        return [tokens[0] for tokens in self.batch.generate([prompt], count)]
