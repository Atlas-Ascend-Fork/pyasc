# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Materialize reusable mixed-batch graphs using synthetic, nonwriting KV slots."""

from copy import copy
from dataclasses import replace
import logging
from types import SimpleNamespace

import torch
from vllm.forward_context import get_forward_context, override_forward_context


class ShortDecodeGraph:
    """One extra Pure q1 graph. The runner selects it before vLLM's full graph replay."""

    def __init__(self, original, model, ctx, base, ids, positions, pages):
        self.original = original
        self.ids = ids.new_zeros(1)
        self.positions = positions.new_zeros(1)
        self.slots = base.slot_mapping.new_full((1, ), -1)
        self.table = base.block_tables.new_zeros((1, pages))
        fixed = copy(base)
        fixed.num_prefills = 0
        fixed.num_decodes = fixed.num_decode_tokens = fixed.num_actual_tokens = fixed.max_query_len = 1
        fixed.slot_mapping, fixed.block_tables = self.slots, self.table
        fixed.seq_lens_list = fixed.actual_seq_lengths_q = [1]
        self.graph = torch.npu.NPUGraph()
        fixed_ctx = replace(ctx, skip_compiled=True, attn_metadata=dict.fromkeys(ctx.attn_metadata, fixed))
        with override_forward_context(fixed_ctx):
            model.forward(self.ids, self.positions, None, None)
            with torch.npu.graph(self.graph):
                self.output = model.forward(self.ids, self.positions, None, None)

    def __call__(self, num_tokens_padded, input_ids=None, positions=None, intermediate_tensors=None, inputs_embeds=None,
                 **kwargs):
        if (num_tokens_padded == 1 and input_ids is not None and input_ids.shape == (1, ) and positions is not None
                and positions.shape == (1, ) and intermediate_tensors is None and inputs_embeds is None and not kwargs
                and not torch.npu.is_current_stream_capturing()):
            metas = get_forward_context().attn_metadata
            if isinstance(metas, dict) and metas:
                meta = next(iter(metas.values()))
                pages = self.table.size(1)
                # Ascend builds seq_lens_list on the host, including this token.
                # Never read live device positions or specialize the full graph.
                # Each page-table column spans one 128-token KV page.
                if (meta.num_prefills == 0 and meta.num_actual_tokens == meta.max_query_len == 1 and meta.seq_lens_list
                        and 0 < meta.seq_lens_list[0] <= pages * 128 and meta.block_tables.size(1) >= pages
                        and all(m is meta for m in metas.values())):
                    self.ids.copy_(input_ids)
                    self.positions.copy_(positions)
                    self.slots.copy_(meta.slot_mapping[:1])
                    self.table.copy_(meta.block_tables[:1, :pages])
                    self.graph.replay()
                    return self.output
        return self.original(num_tokens_padded, input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs)


def warm_mixed_sampling(weight, max_drafts):
    """Compile the ordinary head and commit paths that verifier graphs bypass."""
    from asc.runtime.launcher import torch_npu_launch_batch
    from kernels import p6
    from kernels.gemm.serving_tiles import projection
    from kernels.verified_sampling import commit_greedy
    from . import VERIFY_CLEAN

    if p6.HEAD:
        # Mixed steps gather a variable number of logits. The dense head
        # uses 16-row specializations through 256 and one for all larger M.
        hidden = weight.new_zeros((257, 4096))
        for rows in (48, 63, *range(64, 257, 16), 257):
            with torch_npu_launch_batch(synchronize=False):
                projection(hidden[:rows], weight)
    if VERIFY_CLEAN and max_drafts:
        # A mixed step samples strided IDs outside the packed commit graph.
        # 64 rows (63 drafts + 1 bonus), stride 16 int32 (64 B cache line); sweep 8-int32 aligned strides 8..64.
        ids = weight.new_zeros((64, 16), dtype=torch.int32)[:, 0]
        idx = torch.arange(64, dtype=torch.int32, device=weight.device)
        for stride in range(8, min(max_drafts, 63) + 9, 8):
            n = min(stride - 1, max_drafts)
            metadata = SimpleNamespace(num_draft_tokens=[n], max_spec_len=n, draft_token_ids=idx[:n],
                                       cu_num_draft_tokens=idx[n:n + 1], target_logits_indices=idx[:n],
                                       bonus_logits_indices=idx[n:n + 1])
            with torch_npu_launch_batch(synchronize=False):
                commit_greedy(ids, metadata, trim=False)


def warm_mixed_graphs(runner):
    from models.qwen3_8b.decode_step import verify_mode

    scheduler = runner.vllm_config.scheduler_config
    budget = scheduler.max_num_batched_tokens
    max_seqs = min(32, scheduler.max_num_seqs)
    max_len = runner.vllm_config.model_config.max_model_len
    mixed = max_seqs >= 2 and budget >= 512
    short_pages = 0
    if verify_mode() == "det_splitk":
        from kernels.attention.flash_verify_opt import det_chunk_pages
        from .attention_backend import DECODE_SPLITS

        if DECODE_SPLITS == 1 and runner.vllm_config.cache_config.block_size == 128:
            short_pages = det_chunk_pages()
    if not mixed and not short_pages:
        return
    model = runner.get_model()
    original = runner._model_forward
    had_override = "_model_forward" in vars(runner)
    done = False
    short = None

    def warm_then_forward(num_tokens_padded, input_ids, positions, *args, **kwargs):
        nonlocal done, short
        ctx = get_forward_context()
        metas = ctx.attn_metadata
        if not done and isinstance(metas, dict) and metas:
            done = True
            base = next(iter(metas.values()))
            if short_pages and base.block_tables.size(1) > short_pages:
                short = ShortDecodeGraph(original, model.model, ctx, base, input_ids, positions, short_pages)
            if not mixed:
                return original(num_tokens_padded, input_ids, positions, *args, **kwargs)
            for prefill in model.ragged_graphs.prefill_buckets:
                # One representative decode count per reserved-decode bucket: 0, <=16 (-> 16), and >16 (-> 32).
                for decodes in (0, 1, 17):
                    # A fully occupied token budget has fewer live prefill rows
                    # when decode requests are active. It uses the same bucket.
                    count = min(prefill, budget - decodes, max_len)
                    if decodes >= max_seqs or count <= 0 or (prefill > 512 and count <= prefill // 2):
                        continue
                    total = count + decodes
                    meta = copy(base)
                    meta.num_prefills = 1
                    meta.num_decodes = meta.num_decode_tokens = decodes
                    meta.max_query_len = count
                    meta.num_actual_tokens = total
                    meta.actual_seq_lengths_q = list(range(1, decodes + 1)) + [total]
                    meta.seq_lens_list = [1] * decodes + [count]
                    meta.block_tables = base.block_tables.new_zeros((decodes + 1, base.block_tables.size(1)))
                    meta.slot_mapping = base.slot_mapping.new_full((total, ), -1)
                    ids = input_ids.new_zeros(total)
                    pos = positions.new_zeros(total)
                    pos[decodes:] = torch.arange(count, dtype=pos.dtype, device=pos.device)
                    with override_forward_context(
                            replace(ctx, skip_compiled=True, attn_metadata=dict.fromkeys(metas, meta))):
                        model.ragged_graphs.run(model.model, ids, pos, warmup=True)
            # Equal-length groups do not always fill the entire token budget. Capture
            # partial groups too so an arrival pattern never pays for its first graph
            # in the middle of a decode step.
            lengths = [n for n in model.prefill_graphs.lengths if 1024 <= n <= min(max_len, budget)]
            for count in lengths:
                # Match PrefillGraphs limits: at most 4 prompts and 4096 total prefill tokens.
                group_limit = min(4, max_seqs, 4096 // count)
                for prompters in range(1, group_limit + 1):
                    total = prompters * count
                    for decodes in (0, 1, 17):
                        live = total + decodes
                        if decodes + prompters > max_seqs or live > budget:
                            continue
                        fixed = copy(base)
                        fixed.max_query_len = count
                        fixed.num_prefills = prompters
                        fixed.num_decode_tokens = fixed.num_decodes = decodes
                        fixed.num_actual_tokens = live
                        fixed.actual_seq_lengths_q = list(range(
                            1, decodes + 1)) + [decodes + (i + 1) * count for i in range(prompters)]
                        fixed.seq_lens_list = [1] * decodes + [count] * prompters
                        fixed.slot_mapping = base.slot_mapping.new_full((live, ), -1)
                        fixed.block_tables = base.block_tables.new_zeros(
                            (decodes + prompters, base.block_tables.size(1)))
                        ids = input_ids.new_zeros(live)
                        pos = positions.new_zeros(live)
                        pos[decodes:] = torch.arange(count, dtype=pos.dtype, device=pos.device).repeat(prompters)
                        fixed_ctx = replace(ctx, skip_compiled=True, attn_metadata=dict.fromkeys(metas, fixed))
                        with override_forward_context(fixed_ctx):
                            model.prefill_graphs.run(model.model, ids, pos)
            model.prefill_graphs.warmup(model.model, input_ids, positions, max_len, budget, max_seqs)
            logging.getLogger("vllm").info("Warmed %d equal-prompt graphs", len(model.prefill_graphs.entries))
            logging.getLogger("vllm").info("Warmed %d mixed PyAsc prefill graphs", len(model.ragged_graphs.entries))
        return original(num_tokens_padded, input_ids, positions, *args, **kwargs)

    runner._model_forward = warm_then_forward
    try:
        runner._dummy_run(1, uniform_decode=True, force_attention=True)
    finally:
        if had_override:
            runner._model_forward = original
        else:
            del runner._model_forward
    if short is not None:
        runner._model_forward = short
