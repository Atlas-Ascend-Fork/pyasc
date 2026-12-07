# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Restore rejected target-model KV slots after the engine verifies n-gram drafts."""
from functools import wraps

import torch
from vllm.forward_context import get_forward_context
from qwen3_pyasc.kernels.attention.verification_cache import transfer_rows


def committed_ngram_proposer(runner):
    batch_propose = runner.drafter.batch_propose

    def propose(sampled_token_ids):
        # Ascend 0.18 invokes the CPU proposer after _bookkeeping_sync has
        # committed sampled IDs, advanced the lengths and extended each request.
        batch = runner.input_batch
        limits = []
        for row, sampled in enumerate(sampled_token_ids):
            key = batch.req_ids[row]
            request = runner.requests[key]
            params = request.sampling_params
            remaining = 0
            if sampled and key not in batch.spec_decode_unsupported_reqs and params is not None:
                used = int(batch.num_tokens_no_spec[row])
                remaining = min(batch.max_model_len - used, params.max_tokens - len(request.output_token_ids) - 1)
            limits.append(max(0, remaining))
        active = [row for row, remaining in enumerate(limits) if remaining]
        drafts = batch_propose(len(limits), active, batch.num_tokens_no_spec, batch.token_ids_cpu)
        return [tokens[:limit] for tokens, limit in zip(drafts, limits)]

    return propose


def install_ngram_rollback(runner):
    execute = runner.execute_model
    forward = runner._model_forward
    bookkeeping = runner._bookkeeping_sync
    suggested = {}
    pending = []
    bank = None
    caches = None

    def restore(accepted):
        if not pending:
            return
        rejected = [(slot, index) for req, rank, slot, index in pending if rank >= accepted.get(req, 0)]
        if rejected:
            slot, index = zip(*rejected)

            def longs(values):
                return torch.tensor(values, device=bank.device, dtype=torch.long)

            transfer_rows(caches, bank, longs(slot), longs(index), save=False)
        pending.clear()

    @wraps(execute)
    def submit(scheduler_output, *args, **kwargs):
        nonlocal suggested
        if pending:
            raise RuntimeError('Previous n-gram target step has not finished sampling')
        suggested = scheduler_output.scheduled_spec_decode_tokens
        try:
            return execute(scheduler_output, *args, **kwargs)
        except BaseException:
            restore({})
            raise

    @wraps(forward)
    def save(*args, **kwargs):
        nonlocal bank, caches
        if suggested:
            ctx = get_forward_context()
            model = runner.get_model()
            meta = ctx.attn_metadata[model.names[0]]
            ends = meta.actual_seq_lengths_q
            slots = meta.slot_mapping[:meta.num_actual_tokens].tolist()
            planned = []
            for row, req in enumerate(runner.input_batch.req_ids[:runner.input_batch.num_reqs]):
                drafts = suggested.get(req, ())
                first = ends[row] - len(drafts)
                if first < (ends[row - 1] if row else 0):
                    raise ValueError('Draft span exceeds its scheduled target rows')
                for rank, target in enumerate(slots[first:ends[row]]):
                    planned.append((req, rank, target, len(planned)))
            if planned:
                caches = [a.kv_cache[ctx.virtual_engine] for a in model.attention]
                if bank is None:
                    capacity = runner.vllm_config.scheduler_config.max_num_seqs * runner.speculative_config.num_speculative_tokens
                    bank = torch.empty((40, 2, capacity, 8, 128), device=model.device, dtype=torch.bfloat16)
                if len(planned) > bank.size(2) or any(not 0 <= p[2] < caches[0][0].size(0) * 128 for p in planned):
                    raise ValueError('Invalid physical slots for n-gram rollback')
                dst = torch.tensor([p[2] for p in planned], device=model.device, dtype=torch.long)
                transfer_rows(caches, bank, dst, torch.arange(len(planned), device=model.device), save=True)
                pending.extend(planned)
        return forward(*args, **kwargs)

    @wraps(bookkeeping)
    def finish(*args, **kwargs):
        try:
            output = bookkeeping(*args, **kwargs)
            sampled, request_ids = output[1], output[3]
            restore({req: max(0, len(tokens) - 1) for req, tokens in zip(request_ids, sampled)})
        except BaseException:
            restore({})
            raise
        return output

    runner.execute_model = submit
    runner._model_forward = save
    runner._bookkeeping_sync = finish
