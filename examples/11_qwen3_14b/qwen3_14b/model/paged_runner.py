# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Caller-owned BSND page pools and packed BF16 prefill/decode."""
from collections import Counter

import torch

from qwen3_14b.config import PAGE
from qwen3_14b.kernels.sampling import greedy
from qwen3_14b.model.decode_graph import DecodeGraphs
from qwen3_14b.model.pages import windows


def _check(tensor, device, name, shape=None, dtype=torch.int32):
    if not isinstance(tensor, torch.Tensor) or tensor.dtype != dtype:
        raise TypeError(f"{name} must have dtype {dtype}")
    if tensor.device != device or not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous on {device}")
    if shape is not None and tensor.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")


def _disjoint(*tensors):
    ranges = sorted((t.data_ptr(), t.data_ptr() + t.numel() * t.element_size()) for t in tensors if t is not None)
    if any(end > start for (_, end), (start, _) in zip(ranges, ranges[1:])):
        raise ValueError("KV and output buffers must not overlap")


class PagedQwen3Runner:
    """Bind one Model and a pair of caller-owned BF16 caches to the current NPU stream."""

    def __init__(self, model, k_cache, v_cache):
        self.model = model
        self.device = model.device
        self.max_context = model.context
        self.config = model.config
        layers = len(model.weights.layers)
        _check(k_cache, self.device, "k_cache", dtype=torch.bfloat16)
        _check(v_cache, self.device, "v_cache", k_cache.shape, torch.bfloat16)
        _disjoint(k_cache, v_cache)
        if not k_cache.numel() or k_cache.numel() % (layers * PAGE * 8 * 128):
            raise ValueError("Each layer must contain complete BSND pages")
        self.k_cache = k_cache.view(layers, -1, PAGE, 8, 128)
        self.v_cache = v_cache.view_as(self.k_cache)
        self.layers = list(zip(self.k_cache.unbind(), self.v_cache.unbind()))
        self._graphs = DecodeGraphs()
        self._stream = torch.npu.current_stream(self.device)

    def close(self):
        if self._graphs is not None:
            self._stream.synchronize()
            self._graphs = None

    def _inputs(self, seq_lens, block_table, slot_mapping, rows, device):
        if self._graphs is None or torch.npu.current_stream(self.device).npu_stream != self._stream.npu_stream:
            raise RuntimeError("Use an open runner on its original NPU stream")
        _check(seq_lens, device, "seq_lens")
        _check(block_table, device, "block_table")
        _check(slot_mapping, device, "slot_mapping", (rows, ))
        batch = seq_lens.numel()
        if seq_lens.ndim != 1 or not batch or not block_table.numel() or block_table.numel() % batch:
            raise ValueError("Expected a length and equal-stride page table for each request")
        lengths = seq_lens.tolist()
        tables = block_table.view(batch, -1).tolist()
        slots = slot_mapping.tolist()
        refs = Counter()
        for length, table in zip(lengths, tables):
            if not 0 <= length <= min(self.max_context, len(table) * PAGE):
                raise ValueError("Sequence exceeds its page table or model context")
            active = table[:(length + PAGE - 1) // PAGE]
            if len(set(active)) != len(active) or any(p < 0 or p >= self.k_cache.shape[1] for p in active):
                raise ValueError("Invalid active KV pages")
            refs.update(active)
        if len(set(slots)) != rows or any(refs[s // PAGE] != 1 for s in slots):
            raise ValueError("Each write needs an exclusive page and a distinct slot")
        return lengths, tables, slots

    def _forward(self, ids, lengths, counts, offsets, tables, slots, out, *, decode):
        batch = len(lengths)
        shape = (batch, self.config.vocab_size)
        if out is None:
            out = torch.empty(shape, device=self.device, dtype=torch.float32)
        _check(out, self.device, "out", shape, torch.float32)
        _disjoint(self.k_cache, self.v_cache, out)
        if any(token < 0 or token >= shape[1] for token in ids):
            raise ValueError("Token outside vocabulary")
        plan, owners, last = [], [], []
        cursor = 0
        for i in sorted(range(batch), key=offsets.__getitem__):
            size, start = counts[i], offsets[i]
            if not 0 <= size <= lengths[i] or not 0 <= start <= len(ids) - size:
                raise ValueError("Chunk outside packed input or sequence")
            if not size:
                continue
            if start != cursor:
                raise ValueError("Packed chunks must cover the input exactly once")
            # Shared read-only prefix pages are legal. Writable pages were checked above.
            group = windows([lengths[i] - size], [size], [tables[i]], self.k_cache.shape[1], self.max_context,
                            prompt_lengths=None if decode else [lengths[i]])
            for window in group:
                window.offset += start
                if slots[window.offset:window.offset + len(window.slots)] != window.slots:
                    raise ValueError("Slot mapping disagrees with the page table")
            plan.extend(group)
            cursor += size
            owners.append(i)
            last.append(cursor - 1)
        if cursor != len(ids):
            raise ValueError("Missing input chunk")
        if len(owners) < batch:
            out.zero_()
        if not plan:
            return out
        tokens = self.model.integer(ids)
        hidden = self.model.forward(tokens, plan, self.layers, graphs=self._graphs if decode else None)
        if not decode:
            hidden = hidden.index_select(0, torch.tensor(last, dtype=torch.long, device=self.device))
        logits = self.model.logits(hidden)
        if decode:
            out.copy_(logits)
        else:
            out.index_copy_(0, torch.tensor(owners, dtype=torch.long, device=self.device), logits.float())
        return out

    def prefill(self, input_ids, seq_lens, chunk_lens, chunk_offsets, block_table, slot_mapping, *, out=None):
        """Append packed prompt chunks, returning FP32 logits in request order."""
        _check(input_ids, self.device, "input_ids")
        if input_ids.ndim != 1:
            raise ValueError("Expected a packed vector of prompt IDs")
        metadata = self._inputs(seq_lens, block_table, slot_mapping, input_ids.numel(), self.device)
        lengths, tables, slots = metadata
        _check(chunk_lens, self.device, "chunk_lens", seq_lens.shape)
        _check(chunk_offsets, self.device, "chunk_offsets", seq_lens.shape)
        return self._forward(input_ids.tolist(), lengths, chunk_lens.tolist(), chunk_offsets.tolist(), tables, slots,
                             out, decode=False)

    def decode(self, sampled_ids_in, seq_lens, block_table, slot_mapping, *, out=None, sampled_ids=None,
               next_hidden=None, host_inputs=False):
        """Return logits, padded greedy IDs and the embeddings of this step's input IDs."""
        if type(host_inputs) is not bool:
            raise TypeError("host_inputs must be bool")
        device = torch.device("cpu") if host_inputs else self.device
        _check(seq_lens, device, "seq_lens")
        batch = seq_lens.numel()
        _check(sampled_ids_in, device, "sampled_ids_in", (batch, 8))
        lengths, tables, slots = self._inputs(seq_lens, block_table, slot_mapping, batch, device)
        if sampled_ids is None:
            sampled_ids = torch.empty((batch, 8), dtype=torch.int32, device=self.device)
        if next_hidden is None:
            next_hidden = torch.empty((batch, self.config.hidden_size), dtype=torch.bfloat16, device=self.device)
        _check(sampled_ids, self.device, "sampled_ids", (batch, 8))
        _check(next_hidden, self.device, "next_hidden", (batch, self.config.hidden_size), torch.bfloat16)
        if out is not None:
            _check(out, self.device, "out", (batch, self.config.vocab_size), torch.float32)
        _disjoint(self.k_cache, self.v_cache, sampled_ids, next_hidden, out)
        ids = sampled_ids_in[:, 0].tolist()
        logits = self._forward(ids, lengths, [1] * batch, list(range(batch)), tables, slots, out, decode=True)
        next_hidden.copy_(self.model.embed(self.model.integer(ids)))
        sampled_ids.zero_()
        sampled_ids[:, 0].copy_(greedy(logits))
        return logits, sampled_ids, next_hidden


def generate_greedy(runner, pool, prompts, max_new_tokens):
    """Lease pages until exhaustion or close. Yield lists of (request index, readable token)."""
    if type(max_new_tokens) is not int or max_new_tokens < 1 or not prompts or any(not row for row in prompts):
        raise ValueError("Expected nonempty prompts and a positive output count")
    if any(type(t) is not int or not 0 <= t < runner.config.vocab_size for row in prompts for t in row):
        raise ValueError("Token outside vocabulary")
    lengths = list(map(len, prompts))
    capacities = [length + max_new_tokens - 1 for length in lengths]
    if max(capacities) > runner.max_context:
        raise ValueError("Generation exceeds the configured context")

    def integers(data):
        return torch.tensor(data, dtype=torch.int32, device="cpu")

    with pool.reserve(capacities) as pages:
        width = max(map(len, pages))
        table = integers([list(row) + [-1] * (width - len(row)) for row in pages])
        tokens = []
        first = 0
        while first < len(prompts):
            end = first + 1
            offsets = [0]
            rows = lengths[first]
            while end < len(prompts) and rows + lengths[end] <= 4096 and end - first < 16:
                offsets.append(rows)
                rows += lengths[end]
                end += 1
            ids = [t for row in prompts[first:end] for t in row]
            slots = [pages[i][p // PAGE] * PAGE + p % PAGE for i in range(first, end) for p in range(lengths[i])]
            pack = runner.model.integer
            sizes = pack(lengths[first:end])
            logits = runner.prefill(pack(ids), sizes, sizes, pack(offsets), pack(table[first:end]), pack(slots))
            current = greedy(logits).tolist()
            tokens.extend(current)
            yield list(enumerate(current, first))
            first = end
        for _ in range(1, max_new_tokens):
            slots = [row[p // PAGE] * PAGE + p % PAGE for row, p in zip(pages, lengths)]
            lengths = [n + 1 for n in lengths]
            batch = integers([[t] + [0] * 7 for t in tokens])
            _, picked, _ = runner.decode(batch, integers(lengths), table, integers(slots), host_inputs=True)
            tokens = picked[:, 0].tolist()
            yield list(enumerate(tokens))
