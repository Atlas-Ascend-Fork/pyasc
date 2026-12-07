# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Request-local token proposals verified by the full causal BF16 model."""

from collections import OrderedDict
from itertools import accumulate
from threading import RLock

import torch

from qwen3_pyasc.model.scheduling import TokenWindow, make_prefill_plan
from qwen3_pyasc.runtime.decode_buffers import DecodeBufferArena
from qwen3_pyasc.runtime.qwen_launch_args import cached_launch_arguments
from qwen3_pyasc.runtime.qwen_replay import capture_prepared_launches


class TokenHistory:

    def __init__(self):
        self.suffix = ()
        self.successors = {}
        self.matches = 0
        self.count = 0

    def predict(self, suffix):
        for i in range(len(suffix)):
            if suffix[i:] in self.successors:
                return self.successors[suffix[i:]]
        return None

    def observe(self, token):
        self.matches = self.matches + 1 if self.predict(self.suffix) == token else 0
        for i in range(len(self.suffix)):
            self.successors[self.suffix[i:]] = token
        self.suffix = (*self.suffix[-3:], token)
        self.count += 1

    def propose(self, capacity):
        tokens = []
        if self.matches >= 4 and self.count >= 9:
            suffix = self.suffix
            for _ in range(capacity):
                token = self.predict(suffix)
                if token is None:
                    break
                tokens.append(token)
                suffix = (*suffix[-3:], token)
        return tokens


class _VerificationPlan:

    def __init__(self, runner, tokens, pages, slots, starts, counts):
        self.inputs = tokens, pages, slots
        self.arena = DecodeBufferArena(max_bytes=1536 * 1024**2, reuse_shapes=True)
        positions, sequences = [], []
        for owner, (start, count) in enumerate(zip(starts, counts)):
            sequences.append((owner, len(positions), count, start))
            positions.extend(range(start, start + count))
        rows = list(range(len(positions)))
        window = TokenWindow(rows, positions, sequences, [(i, i) for i in rows], rows)
        try:
            with self.arena.activate(), cached_launch_arguments(), capture_prepared_launches() as self.sequence:
                self.logits = runner._run(tokens, pages, slots, [window], len(rows), None)
                self.selected = runner.compute.greedy(self.logits, runner.config.vocab_size)
        except BaseException:
            self.arena.clear()
            raise

    def replay(self, tokens, pages, slots):
        for dest, src in zip(self.inputs, (tokens, pages, slots)):
            dest.copy_(src)
        torch.npu.synchronize(tokens.device)
        self.sequence.run()

    def close(self):
        self.sequence.close()
        self.arena.clear()


class ProposalVerifier:

    def __init__(self, runner):
        self.runner = runner
        self.plans = OrderedDict()
        self.lock = RLock()

    def close(self):
        with self.lock:
            for plan in self.plans.values():
                plan.close()
            self.plans.clear()

    def _forward(self, chunks, pages, slots, starts, counts):
        device = self.runner.device
        tokens = torch.tensor([t for chunk in chunks for t in chunk], device=device, dtype=torch.int32)
        key = tuple(starts), tuple(counts), tuple(pages.shape)
        if key in self.plans:
            plan = self.plans[key]
            self.plans.move_to_end(key)
            plan.replay(tokens, pages, slots)
        else:
            if len(self.plans) >= 3:
                self.plans.popitem(last=False)[1].close()
            plan = _VerificationPlan(self.runner, tokens, pages, slots, starts, counts)
            self.plans[key] = plan
        return plan.selected[:, 0].cpu().tolist()

    def verify(self, tables, starts, chunks):
        runner = self.runner
        counts = [len(chunk) for chunk in chunks]
        if len(tables) != len(starts) or len(starts) != len(counts) or not counts or min(counts) < 1:
            raise ValueError('provide one nonempty query chunk per request')
        ends = [p + n for p, n in zip(starts, counts)]
        if any(p < 0 or n > 128 for p, n in zip(starts, counts)) or sum(counts) > 1024:
            raise ValueError('query chunks exceed verification capacity')
        offsets = list(accumulate(counts, initial=0))
        slots = [
            row[p // 128] * 128 + p % 128 for row, start, end in zip(tables, starts, ends) for p in range(start, end)
        ]
        host_pages = torch.tensor(tables, dtype=torch.int32)
        host_slots = torch.tensor(slots, dtype=torch.int32)
        logical = make_prefill_plan(ends, counts, offsets[:-1], len(slots), runner.max_context)
        _, _, owners, checked = runner._metadata(torch.tensor(ends, dtype=torch.int32), host_pages, host_slots,
                                                 len(slots), device=torch.device('cpu'))
        runner._validate_write_plan(owners, checked, logical)
        with self.lock:
            physical = host_slots.to(runner.device)
            indices = physical.long()
            caches = [c.flatten(1, 2) for c in (runner.k_cache, runner.v_cache)]
            snapshot = [c.index_select(1, indices) for c in caches]
            try:
                predictions = self._forward(chunks, host_pages.to(runner.device), physical, starts, counts)
                accepted, rejected = [], []
                for start, end, chunk in zip(offsets, offsets[1:], chunks):
                    count = 1
                    while count < len(chunk) and predictions[start + count - 1] == chunk[count]:
                        count += 1
                    accepted.append(predictions[start:start + count])
                    rejected.extend(range(start + count, end))
                if rejected:
                    rows = torch.tensor(rejected, dtype=torch.long, device=runner.device)
                    dest = indices.index_select(0, rows)
                    for cache, prior in zip(caches, snapshot):
                        cache.index_copy_(1, dest, prior.index_select(1, rows))
                    torch.npu.synchronize(runner.device)
                return accepted
            except BaseException:
                for cache, prior in zip(caches, snapshot):
                    cache.index_copy_(1, indices, prior)
                torch.npu.synchronize(runner.device)
                raise


def verified_suffix(runner, tables, lengths, first, max_new_tokens):
    histories = [TokenHistory() for _ in first]
    for h, token in zip(histories, first):
        h.observe(token)
    last = list(first)
    while active := [i for i, h in enumerate(histories) if h.count < max_new_tokens]:
        starts = [lengths[i] + histories[i].count - 1 for i in active]
        pages = [tables[i] for i in active]
        budget = 1024 - len(active)
        chunks = []
        for owner, start in zip(active, starts):
            h = histories[owner]
            # Bound speculative writes to the current physical page.
            draft = h.propose(min(127 - start % 128, max_new_tokens - h.count - 1, budget))
            budget -= len(draft)
            chunks.append([last[owner], *draft])
        if any(len(chunk) > 1 for chunk in chunks):
            if runner._verifier is None:
                runner._verifier = ProposalVerifier(runner)
            accepted = runner._verifier.verify(pages, starts, chunks)
        else:
            ids = torch.tensor([[last[i]] + [0] * 7 for i in active], dtype=torch.int32)
            ends = torch.tensor([p + 1 for p in starts], dtype=torch.int32)
            slots = torch.tensor([row[p // 128] * 128 + p % 128 for row, p in zip(pages, starts)], dtype=torch.int32)
            _, selected, _ = runner.decode(ids, ends, torch.tensor(pages, dtype=torch.int32), slots, host_inputs=True)
            accepted = [[t] for t in selected[:, 0].cpu().tolist()]
        event = []
        for owner, tokens in zip(active, accepted):
            last[owner] = tokens[-1]
            for token in tokens:
                histories[owner].observe(token)
                event.append((owner, token))
        yield event
