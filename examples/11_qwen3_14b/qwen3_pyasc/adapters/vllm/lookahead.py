# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Request-local verified hidden rows for the vLLM 0.18 single-request worker."""
import torch
from vllm.forward_context import get_forward_context

from qwen3_pyasc.model.scheduling import contiguous_pages
from qwen3_pyasc.model.verified_greedy import TokenHistory
from .batch_lookahead import BatchLookahead


class Lookahead:

    def __init__(self, runner, *, batch_lookahead=False):
        self.runner = runner
        self.forward = runner._model_forward
        self.batch = BatchLookahead() if batch_lookahead else None
        self.head_owner = None
        self.reset()

    def reset(self):
        self.request = None
        self.position = -1
        self.history = TokenHistory()
        self.pending = []
        self.accepts = 0
        self.pages = ()

    def __call__(self, num_tokens_padded, input_ids=None, positions=None, intermediate_tensors=None, inputs_embeds=None,
                 **kwargs):
        if self.head_owner is not None:
            self.head_owner.ready_logits = None
            self.head_owner = None
        batch = self.runner.input_batch
        if (self.batch is not None and 2 <= batch.num_reqs == num_tokens_padded <= 32 and input_ids is not None
                and positions is not None and input_ids.shape == positions.shape == (batch.num_reqs, )
                and intermediate_tensors is None and inputs_embeds is None and not kwargs
                and not torch.npu.is_current_stream_capturing()):
            ctx = get_forward_context()
            if isinstance(ctx.attn_metadata, dict) and ctx.attn_metadata:
                model = self.runner.get_model()
                meta = ctx.attn_metadata[model.names[0]]
                requests = [self.runner.requests.get(r) for r in batch.req_ids[:batch.num_reqs]]
                if (meta.max_query_len == 1 and meta.num_actual_tokens == batch.num_reqs and meta.num_prefills == 0
                        and all(r is not None and r.sampling_params is not None and r.sampling_params.temperature == 0
                                and r.sampling_params.n == 1 for r in requests)):
                    if self.request is not None:
                        self.reset()
                    hidden = self.batch.decode(model, requests, input_ids, positions, meta, ctx.virtual_engine)
                    if hidden is not None:
                        return hidden
                    return self.forward(num_tokens_padded, input_ids, positions, intermediate_tensors, inputs_embeds,
                                        **kwargs)
        if self.batch is not None:
            self.batch.states.clear()
        if (num_tokens_padded == 1 and batch.num_reqs == 1 and input_ids is not None and positions is not None
                and input_ids.shape == positions.shape == (1, ) and intermediate_tensors is None
                and inputs_embeds is None and not kwargs and not torch.npu.is_current_stream_capturing()):
            request = self.runner.requests.get(batch.req_ids[0])
            ctx = get_forward_context()
            if (request is not None and request.sampling_params is not None and request.sampling_params.temperature == 0
                    and request.sampling_params.n == 1 and isinstance(ctx.attn_metadata, dict) and ctx.attn_metadata):
                model = self.runner.get_model()
                meta = ctx.attn_metadata[model.names[0]]
                if meta.max_query_len == 1 and meta.num_actual_tokens == 1 and meta.num_prefills == 0:
                    hidden = self.decode(request, model, input_ids, positions, meta, ctx.virtual_engine)
                    if hidden is not None:
                        return hidden
                    return self.forward(num_tokens_padded, input_ids, positions, intermediate_tensors, inputs_embeds,
                                        **kwargs)
        if self.request is not None:
            self.reset()
        return self.forward(num_tokens_padded, input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs)

    def decode(self, request, model, ids, positions, meta, engine):
        model.ready_logits = None
        token, pos, slot = torch.stack((ids[0], positions[0], meta.slot_mapping[0])).tolist()
        table = meta.block_tables[:1].to(torch.int32).contiguous()
        pages = tuple(table[0, :pos // 128 + 1].tolist())
        caches = [attn.kv_cache[engine] for attn in model.attention]
        if (pos < 0 or pos >= model.max_context or len(pages) <= pos // 128 or not pages or min(pages) < 0
                or max(pages) >= caches[0][0].size(0) or len(set(pages)) != len(pages)
                or slot != pages[-1] * 128 + pos % 128):
            raise ValueError('Invalid lookahead request position or destination page')
        if self.request is not request or pos != self.position + 1 or self.pages != pages[:len(self.pages)]:
            self.reset()
        self.request, self.position, self.pages = request, pos, pages
        self.history.observe(token)
        if self.pending:
            predicted, expected, hidden, kv, logits = self.pending.pop(0)
            if (predicted, expected) == (token, slot):
                for pair, saved in zip(caches, kv):
                    for cache, row in zip(pair, saved):
                        cache.flatten(0, 1)[slot].copy_(row)
                self.accepts += 1
                if logits is not None:
                    model.ready_logits = (hidden, logits)
                    self.head_owner = model
                return hidden
            self.pending.clear()
            self.accepts = 0
        depth = 31 if self.accepts >= 16 else 15 if self.accepts >= 8 else 6 if self.accepts >= 4 else 2
        drafts = self.history.propose(min(depth, 127 - slot % 128, model.max_context - pos - 1))
        if not drafts:
            return None
        count = next(n for n in (31, 15, 6, 2, 1) if n <= len(drafts))
        drafts = drafts[:count]
        rows = count + 1
        inputs = (ids.new_tensor([token, *drafts],
                                 dtype=torch.int32), torch.arange(pos, pos + rows, device=ids.device,
                                                                  dtype=torch.int32), table.expand(rows,
                                                                                                   -1).contiguous(),
                  torch.arange(slot, slot + rows, device=ids.device, dtype=torch.int32))
        # Future tokens may be rejected. Save their physical slots and
        # restore them before returning to the scheduler on every path.
        tail = slice(slot + 1, slot + rows)
        views = [[c.flatten(0, 1)[tail] for c in pair] for pair in caches]
        backup = [[v.clone() for v in pair] for pair in views]
        try:
            output = model._decode_window(inputs, list(range(pos + 1, pos + rows + 1)),
                                          [contiguous_pages(pages, pos + rows)] * rows, caches)
            verified = [[v.clone() for v in pair] for pair in views]
        finally:
            for pair, original in zip(views, backup):
                for v, old in zip(pair, original):
                    v.copy_(old)
        logits = model._project_logits(output) if rows >= 7 else None
        if logits is not None:
            model.ready_logits = (output[:1], logits[:1])
            self.head_owner = model
        self.pending = [(draft, slot + i + 1, output[i + 1:i + 2], [(k[i], v[i]) for k, v in verified],
                         logits[i + 1:i + 2] if logits is not None else None) for i, draft in enumerate(drafts)]
        return output[:1]
