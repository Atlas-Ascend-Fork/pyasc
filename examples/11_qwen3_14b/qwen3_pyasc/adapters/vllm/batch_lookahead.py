# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Verify eligible request-local proposals in one packed decoder forward."""
from collections import deque
from dataclasses import dataclass, field

import torch

from qwen3_pyasc.model.verified_greedy import TokenHistory
from qwen3_pyasc.kernels.attention.verification_cache import transfer_rows


@dataclass
class RequestState:
    request: object
    bank: int
    history: TokenHistory = field(default_factory=TokenHistory)
    pending: deque = field(default_factory=deque)
    position: int = -1
    pages: tuple = ()
    accepts: int = 0


class BatchLookahead:

    def __init__(self):
        self.states = {}
        self.hidden = None
        self.proposed = self.accepted = self.mismatched = 0

    def observe(self, requests, tokens, positions, slots, pages):
        live = {id(request) for request in requests}
        self.states = {key: state for key, state in self.states.items() if key in live}
        free = iter(sorted(set(range(32)) - {state.bank for state in self.states.values()}))
        steps = []
        for request, token, pos, slot, table in zip(requests, tokens, positions, slots, pages):
            key = id(request)
            active = tuple(table[:pos // 128 + 1])
            state = self.states.get(key)
            if state is None:
                state = self.states[key] = RequestState(request, next(free))
            if pos != state.position + 1 or active[:len(state.pages)] != state.pages:
                state = self.states[key] = RequestState(request, state.bank)
            state.position, state.pages = pos, active
            state.history.observe(token)
            hit = None
            if state.pending:
                expected, target, saved = state.pending.popleft()
                if expected == token and target == slot:
                    hit = saved
                    state.accepts += 1
                    self.accepted += 1
                else:
                    self.mismatched += 1
                    state.accepts = 0
                    state.pending.clear()
            steps.append((state, hit))
        return steps

    def allocate(self, model, caches):
        if self.hidden is None:
            self.hidden = torch.empty((32 * 32, model.config.hidden_size), device=model.device, dtype=torch.bfloat16)
            self.cache = self.hidden.new_empty((40, 2, 32 * 32, 8, 128))
            self.backup = self.hidden.new_empty((40, 2, 256, 8, 128))

    def decode(self, model, requests, ids, pos, meta, engine):
        size = len(requests)
        table = meta.block_tables[:size].to(torch.int32).contiguous()
        slot = meta.slot_mapping[:size].to(torch.int32).contiguous()
        lengths = list(meta.seq_lens_list[:size])
        caches = [attn.kv_cache[engine] for attn in model.attention]
        host = getattr(model, 'worker_host_metadata', None)
        contiguous = model._check_pages(caches, lengths, [1] * size, table, slot, pos, host=host)
        if host is None:
            tokens, positions, slots = torch.stack((ids, pos, slot)).tolist()
            pages = table.tolist()
        else:
            pages, slots, positions = host
            tokens = ids.tolist()
        steps = self.observe(requests, tokens, positions, slots, pages)
        accepted, from_bank, owners, inputs, query_pos, query_slots = [], [], [], [], [], []
        current, live, proposals, bank_rows = [], [], [], []
        for i, (state, hit) in enumerate(steps):
            if hit is not None:
                accepted.append(i)
                from_bank.append(hit)
                continue
            live.append(i)
            current.append(len(inputs))
            depth = 31 if state.accepts >= 8 else 6 if state.accepts >= 2 else 2
            depth = min(depth, 256 // size - 1, 127 - slots[i] % 128, model.max_context - positions[i] - 1)
            drafts = state.history.propose(depth)
            for j, token in enumerate([tokens[i], *drafts]):
                if j:
                    saved = state.bank * 32 + j - 1
                    proposals.append(len(inputs))
                    bank_rows.append(saved)
                    state.pending.append((token, slots[i] + j, saved))
                inputs.append(token)
                owners.append(i)
                query_pos.append(positions[i] + j)
                query_slots.append(slots[i] + j)
        if not accepted and not proposals:
            return None
        self.proposed += len(proposals)
        self.allocate(model, caches)
        device = model.device

        def index(values):
            return torch.tensor(values, device=device, dtype=torch.long)

        out = self.hidden.new_empty((size, self.hidden.size(1)))
        if accepted:
            saved, target = index(from_bank), index([slots[i] for i in accepted])
            transfer_rows(caches, self.cache, target, saved, save=False)
            out.index_copy_(0, index(accepted), self.hidden.index_select(0, saved))
        if not live:
            return out
        selected_table = table.index_select(0, index(owners))
        packed = (ids.new_tensor(inputs, dtype=torch.int32), pos.new_tensor(query_pos,
                                                                            dtype=torch.int32), selected_table,
                  slot.new_tensor(query_slots))
        future = index([query_slots[j] for j in proposals])
        backup_rows = torch.arange(len(proposals), device=device, dtype=torch.long)
        if proposals:
            transfer_rows(caches, self.backup, future, backup_rows, save=True)
        try:
            computed = model._decode_window(packed, [p + 1 for p in query_pos], [contiguous[i] for i in owners], caches)
            if proposals:
                target = index(bank_rows)
                self.hidden.index_copy_(0, target, computed.index_select(0, index(proposals)))
                transfer_rows(caches, self.cache, future, target, save=True)
        finally:
            if proposals:
                transfer_rows(caches, self.backup, future, backup_rows, save=False)
        out.index_copy_(0, index(live), computed.index_select(0, index(current)))
        return out
