# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Verify request-local suffix proposals with the ordinary causal decode arithmetic."""
from collections import OrderedDict

import torch

from qwen3_14b.config import PAGE
from qwen3_14b.kernels.attention.kv_copy import bind_cache, transfer_kernel
from qwen3_14b.kernels.attention.paged_attention import _QK_SWAP, HF_DECODE_BUCKET
from qwen3_14b.kernels.launch import launch
from qwen3_14b.kernels.sampling import greedy
from qwen3_14b.model.pages import Window, windows


class KVRows:

    def __init__(self, caches, pool):
        self.packed = pool.flatten(2, 3) if pool is not None else None
        self.binding = bind_cache(caches) if pool is None else None

    def snapshot(self, slot, count):
        if self.packed is not None:
            return self.packed.narrow(2, slot, count).clone()
        desc = self.binding[0]
        value = torch.empty((40, 2, count, 8, 128), dtype=torch.bfloat16, device=desc.device)
        self._copy(slot, value, 0, count, save=True)
        return value

    def restore(self, slot, value, first, count):
        if self.packed is not None:
            self.packed.narrow(2, slot, count).copy_(value.narrow(2, first, count))
        else:
            self._copy(slot, value, first, count, save=False)

    def _copy(self, slot, value, first, count, *, save):
        desc, physical, tensors = self.binding
        capacity = value.size(2)
        if (slot < 0 or first < 0 or count < 1 or slot + count > physical or first + count > capacity
                or slot // 128 != (slot + count - 1) // 128):
            raise ValueError("Verification rows must lie in the current private KV page")
        launch(transfer_kernel, 40, value.device, desc, value, slot, first, count, capacity, save,
               tensors[0].stride(1) == 128)


class VerifiedDecode:
    min_history = 9

    def __init__(self, *, select_ids=False, early_probe=False):
        self.early_probe = early_probe
        self.select_ids = select_ids
        self.reset()

    def reset(self):
        self.identity = None
        self.position = -1
        self.history = ()
        self.successors = {}
        self.hits = 0
        self.seen = 0
        self.pending = []
        self.kv_rows = None
        self.selected = None

    def predict(self, history):
        for i in range(len(history)):
            token = self.successors.get(history[i:])
            if token is not None:
                return token
        return None

    def observe(self, token):
        self.hits = self.hits + 1 if self.predict(self.history) == token else 0
        self.seen += 1
        for i in range(len(self.history)):
            self.successors[self.history[i:]] = token
        self.history = (*self.history[-3:], token)

    def propose(self, limit):
        result = []
        history = self.history
        if self.seen < self.min_history or self.hits < 4:
            limit = min(2, limit) if self.early_probe else 0
        if limit:
            for _ in range(limit):
                token = self.predict(history)
                if token is None:
                    break
                result.append(token)
                history = (*history[-3:], token)
        return result

    def forward(self, model, ids, plan, caches, graphs, owner, *, pool=None, remaining=16, logits=False):

        def execute(tokens, windows, *, proposed=False):
            hidden = model.forward(tokens, windows, caches, graphs=graphs)
            if logits:
                return model.logits(hidden if proposed else hidden[-1:])
            return hidden

        self.selected = None
        w = plan[0]
        if owner is None or len(plan) != 1 or w.logical_rows != 1 or len(w.positions) != 1:
            if self.identity is not None:
                self.reset()
            return execute(ids, plan)
        p, slot = w.positions[0], w.slots[0]
        token = int(ids[0])
        storage = (pool.data_ptr(), ) if pool is not None else (caches[0][0].stride(), *(t.data_ptr()
                                                                                         for pair in caches
                                                                                         for t in pair))
        key = (owner, logits, storage, torch.npu.current_stream(model.device).npu_stream)
        if key != self.identity or self.position + 1 != p:
            self.reset()
            self.identity = key
        self.position = p
        self.observe(token)
        pages = tuple(w.table[0])
        if self.pending:
            predicted, target, mapping, hidden, values, saved, selected = self.pending.pop()
            if predicted == token and target == slot and mapping == pages:
                self.kv_rows.restore(slot, values, saved, 1)
                self.selected = selected
                if selected is not None:
                    # The corresponding cache row is committed before generation publishes its ID.
                    torch.npu.current_stream(model.device).synchronize()
                return hidden
            self.pending.clear()
        room = min(16, remaining, model.context - p, PAGE - p % PAGE)
        proposals = self.propose(room - 1)
        if not proposals:
            return execute(ids, plan)
        rows = 1 + len(proposals)
        positions = list(range(p, p + rows))
        virtual = Window(0, [(i, i, 1, pos) for i, pos in enumerate(positions)], [w.table[0]] * rows, positions,
                         list(range(slot, slot + rows)))
        # All speculative writes stay inside the current request's validated private page.
        if self.kv_rows is None:
            self.kv_rows = KVRows(caches, pool)
        original = self.kv_rows.snapshot(slot + 1, rows - 1)
        try:
            hidden = execute([token, *proposals], [virtual], proposed=True)
            future = self.kv_rows.snapshot(slot + 1, rows - 1)
        finally:
            self.kv_rows.restore(slot + 1, original, 0, rows - 1)
        chosen = greedy(hidden).tolist() if self.select_ids and logits else [None] * rows
        self.selected = chosen[0]
        self.pending = [(proposals[i], slot + i + 1, pages, hidden[i + 1:i + 2], future, i, chosen[i + 1])
                        for i in reversed(range(rows - 1))]
        return hidden[:1]


def captured_selection(batch, tokens, w):
    from asc.runtime.launcher import torch_npu_graph_capture, torch_npu_launch_batch

    from qwen3_14b.kernels.gemm.ordered_matmul import schedule

    buffers = batch._buffers
    model = batch.model
    device = model.device
    current = torch.npu.current_stream(device)
    key = (tuple(w.sequences), len(w.table), len(w.table[0]), current.npu_stream)
    inputs = tuple(map(model.integer, (tokens, w.slots, w.table)))
    plans = getattr(buffers, "verification_plans", None)
    if plans is None:
        buffers.verification_plans = plans = OrderedDict()
    if key not in plans:
        if len(plans) >= 3:
            current.synchronize()
            plans.popitem(last=False)
        stream = torch.npu.Stream(device=device)
        tok, slots, table = stable = tuple(t.clone() for t in inputs)
        pos = model.integer(w.positions)
        idx = torch.arange(len(tokens), device=device, dtype=torch.int32)

        def execute():
            hidden = model._window(tok, w, buffers.layers, pos, slots, idx, table)
            return greedy(model.logits(hidden))

        stream.wait_stream(current)
        with torch.npu.stream(stream):
            refs = [pos, idx, stream]
            for role, k, n in (("qkv", 5120, 7168), ("o", 5120, 5120), ("gate_up", 5120, 34816), ("down", 17408, 5120)):
                refs.append(schedule(len(tokens), role, k, n, 1, 0, device)[0])
            with torch_npu_launch_batch(synchronize=False):
                execute()
            stream.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream), torch_npu_graph_capture():
                selected = execute()
        current.wait_stream(stream)
        plans[key] = (stable, graph, selected, refs)
    else:
        plans.move_to_end(key)
        stable, graph, selected, _ = plans[key]
        for dst, src in zip(stable, inputs):
            dst.copy_(src)
    graph.replay()
    return selected.tolist()


def verified_groups(batch, last, count, histories):
    """Publish only full-model greedy matches and restore every rejected physical slot."""
    model = batch.model
    # Flatten only contiguous physical storage. Flattening a transposed page
    # view would silently restore rejected rows into a detached allocation.
    storage = batch._buffers.storage
    by_head = storage.shape[3] != PAGE
    pool = storage.flatten(2, 4 if by_head else 3)
    while active := [i for i, h in enumerate(histories) if h.seen < count]:
        starts = [batch.lengths[i] for i in active]
        pages = [batch.pages[i] for i in active]
        chunks = [[last[i], *histories[i].propose(min(PAGE - 1 - start % PAGE, count - histories[i].seen - 1))]
                  for i, start in zip(active, starts)]
        sizes = list(map(len, chunks))
        checked = windows(starts, sizes, pages, batch._buffers.cache.shape[2], model.context)
        slots = [slot for w in checked for slot in w.slots]
        tokens = [token for chunk in chunks for token in chunk]
        positions = [p for start, n in zip(starts, sizes) for p in range(start, start + n)]
        tables = [row[:p // PAGE + 1] for row, start, n in zip(pages, starts, sizes) for p in range(start, start + n)]
        if max(sizes) == 1:
            plan = [Window(0, [(j, j, 1, p) for j, p in enumerate(positions)], tables, positions, slots)]
            graphs = batch._buffers.graphs
        else:
            seq = []
            offset = 0
            for owner, (p, n) in enumerate(zip(starts, sizes)):
                while n:
                    end = min(p + n, (p // HF_DECODE_BUCKET + 1) * HF_DECODE_BUCKET)
                    for low, high, _, _ in _QK_SWAP:
                        if p < low - 1 < end:
                            end = low - 1
                        if p < high < end:
                            end = high
                    seq.append((owner, offset, end - p, p))
                    offset += end - p
                    n -= end - p
                    p = end
            width = max(map(len, pages))
            table = [row + [0] * (width - len(row)) for row in pages]
            plan = [Window(0, seq, table, positions, slots)]
            graphs = None
        indices = backup = None
        if max(sizes) > 1:
            if by_head:
                slots = [((s // PAGE) * 8 + h) * PAGE + s % PAGE for s in slots for h in range(8)]
            indices = torch.tensor(slots, device=model.device, dtype=torch.long)
            backup = pool.index_select(2, indices)
        try:
            if graphs is None:
                chosen = captured_selection(batch, tokens, plan[0])
            else:
                hidden = model.forward(tokens, plan, batch._buffers.layers, graphs=graphs)
                chosen = greedy(model.logits(hidden)).tolist()
            accepted, rejected = [], []
            offset = 0
            for owner, chunk in zip(active, chunks):
                n = 1
                while n < len(chunk) and chosen[offset + n - 1] == chunk[n]:
                    n += 1
                accepted.extend((owner, token) for token in chosen[offset:offset + n])
                rejected.extend(range(offset + n, offset + len(chunk)))
                offset += len(chunk)
            if rejected:
                if by_head:
                    rejected = [r * 8 + h for r in rejected for h in range(8)]
                rows = torch.tensor(rejected, device=model.device, dtype=torch.long)
                pool.index_copy_(2, indices.index_select(0, rows), backup.index_select(2, rows))
                torch.npu.current_stream(model.device).synchronize()
        except Exception:
            batch.failed = True
            batch._buffers.private = False
            if backup is not None:
                pool.index_copy_(2, indices, backup)
            raise
        for owner, token in accepted:
            last[owner] = token
            histories[owner].observe(token)
            batch.lengths[owner] += 1
        yield accepted
