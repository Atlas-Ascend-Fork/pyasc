# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Replay variable numbers of scheduled decode positions using row-local page tables."""

import logging
from contextlib import nullcontext
from copy import copy
from dataclasses import replace
from functools import partial

import torch
from asc.runtime.launcher import torch_npu_graph_capture, torch_npu_launch_batch
from vllm.forward_context import get_forward_context, override_forward_context

from kernels import p6
from kernels.gemm.raw_prefill_mm import lm_head_active
from kernels.gemm.verify_plan import verify_scope
from kernels.sampling import greedy, greedy_active
from kernels.verified_sampling import commit_greedy_active
from models.qwen3_8b.decode_step import prepare_verify_workspace, verify_mode
from . import VERIFY_BUCKETS, VERIFY_CLEAN
from .lookahead import single_row_hidden


def is_plain_greedy(runner):
    batch = runner.input_batch
    sm = getattr(batch, "sampling_metadata", None)
    if (sm is None or not sm.all_greedy or not sm.no_penalties or sm.max_num_logprobs is not None
            or runner.vllm_config.model_config.logits_processors):
        return False
    for req_id in batch.req_ids[:batch.num_reqs]:
        state = runner.requests.get(req_id)
        params = state.sampling_params if state is not None else None
        if (params is None or params.min_tokens or params.logit_bias or params.bad_words
                or params.allowed_token_ids is not None or params.structured_outputs is not None or params.extra_args
                or params.thinking_token_budget is not None or getattr(params, "logprob_token_ids", None)):
            return False
    return True


def pack_verify_groups(stops, bucket, *, row_owners=False):
    """Pack consecutive request rows into <=16-position Flash-Verify descriptors."""
    # Layout: 4-int32 header [num_groups, actual, commit_stride=1, num_reqs=0] + [owner, start, count, 0] entries.
    desc = []
    previous = 0
    for owner, end in enumerate(stops):
        for start in range(previous, end, 16):
            desc.extend((start if row_owners else owner, start, min(16, end - start), 0))
        previous = end
    for start in range(previous, bucket, 16):
        desc.extend((0, start, min(16, bucket - start), 0))
    return [len(desc) // 4, previous, 1, 0, *desc]


def _fill_verify_groups(host_np, stops, bucket, *, row_owners=False):
    """Populate a pinned int32 host staging array in place and return its written length."""
    # Reserve words [0..4) for header [num_groups, actual, commit_stride=1, num_reqs=0]; (idx - 4) >> 2 = count // 4.
    idx = 4
    previous = 0
    for owner, end in enumerate(stops):
        for start in range(previous, end, 16):
            host_np[idx] = start if row_owners else owner
            host_np[idx + 1] = start
            host_np[idx + 2] = 16 if end - start > 16 else end - start
            host_np[idx + 3] = 0
            idx += 4
        previous = end
    for start in range(previous, bucket, 16):
        host_np[idx] = 0
        host_np[idx + 1] = start
        host_np[idx + 2] = 16 if bucket - start > 16 else bucket - start
        host_np[idx + 3] = 0
        idx += 4
    host_np[0] = (idx - 4) >> 2
    host_np[1] = previous
    host_np[2] = 1
    host_np[3] = 0
    return idx


def _commit_stride(metadata, spec, batch, actual):
    if (metadata is None or spec is None or len(metadata.num_draft_tokens) != batch
            or metadata.cu_num_draft_tokens.data_ptr() != spec.data_ptr() or len(metadata.logits_indices) != actual
            or not 0 <= metadata.max_spec_len <= 63):
        return 0
    # Round (max_spec_len + 1) up to 8 int32 (32 B DMA block): ceil((k + 1) / 8) * 8 = (k + 8) // 8 * 8.
    return (metadata.max_spec_len + 8) // 8 * 8


def _stage_groups(buffers, stops, bucket, commit_stride, cache, key):
    """Only the request boundaries and commit pitch affect this private buffer."""
    if cache is not None:
        layout = (tuple(stops), commit_stride)
        if cache.get(key) == layout:
            return
    device, host, array = buffers[4:7]  # Optional P5 workspace follows the descriptor buffers.
    written = _fill_verify_groups(array, stops, bucket)
    if commit_stride:
        array[2], array[3] = commit_stride, len(stops)
    device[:written].copy_(host[:written], non_blocking=True)
    if cache is not None:
        cache[key] = layout


class VerificationGraphs:
    buckets = VERIFY_BUCKETS

    def __init__(self, runner):
        self.runner = runner
        self.original = runner._model_forward
        self.graphs = {}
        self.packed = None
        self.pool = None
        self.warming = False
        self.warming_single_row = False
        self.single_row = runner.vllm_config.additional_config.get("pyasc_single_row_reductions", False)
        self.warm_prefills = False
        options = runner.vllm_config.additional_config
        self.group_layouts = {} if options.get("pyasc_fast_verify_inputs", False) else None
        self.grouped = options.get("pyasc_grouped_verify", True)
        self.head_max = options.get("pyasc_in_graph_head_max_bucket", 64)
        if type(self.head_max) is not int or not 0 <= self.head_max <= self.buckets[-1]:
            raise ValueError("pyasc_in_graph_head_max_bucket must be an integer from 0 to 512")
        self.spec = None
        prep = getattr(runner, "_prepare_inputs", None)
        if self.grouped and options.get("pyasc_in_graph_commit", False) and hasattr(prep, "capture_spec_buffer"):
            self.spec = prep.capture_spec_buffer()
        self.verify_mode = verify_mode()
        self.workspace = None

    def warmup(self):
        cfg = self.runner.vllm_config
        maximum = min(cfg.scheduler_config.max_num_batched_tokens,
                      cfg.scheduler_config.max_num_seqs * (1 + cfg.speculative_config.num_speculative_tokens))
        self.warming = True
        try:
            limits = [(False, maximum)]
            if self.single_row:
                limits.append((True, min(32, maximum)))
            for single_row, limit in limits:
                self.warming_single_row = single_row
                for size in self.buckets:
                    self.runner._dummy_run(min(size, limit), uniform_decode=True, force_attention=True)
                    if size >= limit:
                        break
            self.warming_single_row = False
            if cfg.additional_config.get("pyasc_adaptive_drafts", False):
                self.warm_prefills = True
                self.runner._dummy_run(1, uniform_decode=True, force_attention=True)
        finally:
            self.warming_single_row = False
            self.warm_prefills = False
            self.warming = False

    def __call__(self, num_tokens_padded, input_ids=None, positions=None, intermediate_tensors=None, inputs_embeds=None,
                 **kwargs):
        if (input_ids is not None and positions is not None and positions.ndim == input_ids.ndim == 1
                and intermediate_tensors is None and inputs_embeds is None and not kwargs
                and not torch.npu.is_current_stream_capturing()):
            result = self.replay(num_tokens_padded, input_ids, positions)
            if result is not None:
                return result
        return self.original(num_tokens_padded, input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs)

    def replay(self, padded, ids, positions):
        full_model = self.runner.get_model()
        if hasattr(full_model, "_pyasc_verified_selected"):
            full_model._pyasc_verified_selected = None
        ctx = get_forward_context()
        metas = ctx.attn_metadata
        batch = self.runner.input_batch.num_reqs
        if not isinstance(metas, dict) or not metas:
            return None
        meta = next(iter(metas.values()))
        if self.warm_prefills:
            cfg = self.runner.vllm_config
            full_model.prefill_graphs.workspace = self.workspace
            full_model.prefill_graphs.warmup(
                full_model.model, ids, positions, cfg.model_config.max_model_len,
                cfg.scheduler_config.max_num_batched_tokens,
                cfg.scheduler_config.max_num_seqs * (1 + cfg.speculative_config.num_speculative_tokens),
                wide_drafts=cfg.speculative_config.num_speculative_tokens > 31)
        if self.warming:
            batch = meta.num_decodes
        if not batch or meta.num_prefills or any(m is not meta for m in metas.values()):
            return None
        stops = meta.actual_seq_lengths_q[:batch]
        if len(stops) != batch or not stops or not 0 < stops[-1] <= min(len(ids), padded, len(meta.slot_mapping)):
            return None
        actual = stops[-1]
        bucket = next((n for n in self.buckets if actual <= n), None)
        if bucket is None:
            return None
        blocks = meta.block_tables
        single_row = (self.single_row and bucket <= 32 and (self.warming_single_row if self.warming else batch <= 4))
        key = bucket, blocks.size(1), self.grouped, single_row
        packed = self.packed if bucket <= self.head_max else None
        if packed is not None and (blocks.size(1) != packed.pages.shape[1] or
                                   (batch > packed.rows and not self.warming)):
            return None
        if key in self.graphs:
            graph, buffers, output, selected, committed = self.graphs[key]
        else:
            bt = getattr(getattr(self.runner, "input_batch", None), "block_table", None)
            bts = getattr(bt, "block_tables", None) if bt is not None else None
            bt0 = bts[0] if bts and len(bts) == 1 else None
            can_alias = (self.grouped and bt0 is not None and hasattr(self.runner, "input_ids")
                         and hasattr(self.runner, "positions") and torch.is_tensor(self.runner.positions)
                         and self.runner.input_ids.gpu.shape[0] >= bucket and self.runner.positions.shape[0] >= bucket
                         and bt0.slot_mapping.gpu.shape[0] >= bucket and self.runner.input_ids.gpu.dtype == ids.dtype
                         and self.runner.positions.dtype == positions.dtype
                         and bt0.slot_mapping.gpu.dtype == meta.slot_mapping.dtype
                         and bt0.block_table.gpu.dtype == blocks.dtype and bt0.block_table.gpu.size(1) == blocks.size(1)
                         and self.runner.input_ids.gpu.device == ids.device)
            if packed is not None:
                buffers = packed.graph_views(bucket)
            elif can_alias:
                buffers = (self.runner.input_ids.gpu[:bucket], self.runner.positions[:bucket],
                           bt0.slot_mapping.gpu[:bucket], bt0.block_table.gpu)
            else:
                buffers = (ids.new_zeros(bucket), positions.new_zeros(bucket), meta.slot_mapping.new_full(
                    (bucket, ), -1), blocks.new_zeros((bucket, blocks.size(1))))
            if self.grouped:
                # 4-int32 header + up to `bucket` 4-int32 descriptors (worst case: 1 row per descriptor).
                host_buf = torch.zeros(4 + bucket * 4, dtype=torch.int32, pin_memory=ids.device.type != "cpu")
                if packed is None:
                    buffers += (ids.new_zeros(4 + bucket * 4, dtype=torch.int32), )
                buffers += (host_buf, host_buf.numpy())
        tokens, pos, slots, table = buffers[:4]
        padded_to = getattr(self.runner, "_pyasc_padded_to", 0)
        if hasattr(self.runner, "_pyasc_padded_to"):
            self.runner._pyasc_padded_to = 0
        if ids.data_ptr() != tokens.data_ptr():
            tokens[:actual].copy_(ids[:actual])
        if positions.data_ptr() != pos.data_ptr():
            pos[:actual].copy_(positions[:actual])
        if meta.slot_mapping.data_ptr() != slots.data_ptr():
            slots[:actual].copy_(meta.slot_mapping[:actual])
        if self.warming:
            # Startup has no live requests or allocated logical prompt blocks.
            pos.zero_()
            tokens.zero_()
            slots.fill_(-1)
        elif actual < bucket and (padded_to < bucket or ids.data_ptr() != tokens.data_ptr()):
            if packed is not None or ids.data_ptr() == tokens.data_ptr():
                tokens[actual:].zero_()
                pos[actual:].zero_()
            slots[actual:].fill_(-1)
        commit_meta = None if self.warming else getattr(self.runner, "_pyasc_commit_meta", None)
        commit_stride = _commit_stride(commit_meta, self.spec, batch, actual)
        if self.grouped:
            if not self.warming and blocks.data_ptr() != table.data_ptr():
                table[:batch].copy_(blocks[:batch])
            # Page tables, token IDs and candidate IDs are always live. Only
            # the descriptor owned by this particular graph is reusable.
            if self.group_layouts is not None and key not in self.graphs:
                self.group_layouts.pop(key, None)
            _stage_groups(buffers, () if self.warming else stops, bucket, commit_stride, self.group_layouts, key)
        elif actual == batch and stops == list(range(1, batch + 1)):
            table[:actual].copy_(blocks[:batch])
        else:
            # An owner may contribute several consecutive verifier rows. Expand the
            # page table once per model invocation and share it across all 36 layers.
            offsets = torch.arange(actual, device=ids.device, dtype=meta.query_start_loc.dtype)
            owners = torch.searchsorted(meta.query_start_loc[1:batch + 1].contiguous(), offsets, right=True)
            torch.index_select(blocks, 0, owners, out=table[:actual])
        if key not in self.graphs:
            fixed = copy(meta)
            fixed.max_query_len = 1
            fixed.num_prefills = 0
            fixed.num_actual_tokens = fixed.num_decodes = fixed.num_decode_tokens = bucket
            fixed.slot_mapping, fixed.block_tables = slots, table
            if self.grouped:
                group_buf = buffers[4]
                fixed.pyasc_flash_groups = (group_buf[4:].view(bucket, 4), group_buf[:4])
            if self.grouped or self.verify_mode == "det_splitk":
                # This synchronous runner replays only one target graph at a
                # time. Its verifier and mixed graphs can share scratch just
                # like the layers within a graph. Keep graph I/O private.
                if self.verify_mode == "det_splitk" and self.warming and self.workspace is None:
                    self.workspace = prepare_verify_workspace(self.buckets[-1], ids.device, self.verify_mode,
                                                              max_pages=table.size(1))
                if self.workspace is not None:
                    fixed.pyasc_verify_workspace = self.workspace.for_rows(bucket)
                else:
                    fixed.pyasc_verify_workspace = prepare_verify_workspace(bucket, ids.device, self.verify_mode,
                                                                            max_pages=table.size(1))
                # The capture context is temporary. Keep all kernel pointers alive through replay.
                buffers += (fixed.pyasc_verify_workspace, )
            fixed_ctx = replace(ctx, skip_compiled=True, attn_metadata=dict.fromkeys(metas, fixed))
            model = full_model.model
            lm_head = getattr(full_model, "lm_head", None)
            weight = getattr(lm_head, "weight", None)
            # Qwen3-8B lm_head shape: [vocab_size=151936, hidden_size=4096].
            active_head = (self.grouped and (bucket > 64 or (p6.HEAD and bucket == 64))
                           and getattr(weight, "shape", None) == (151936, 4096))
            capture_greedy = (bucket <= self.head_max and (bucket <= 64 or active_head) and lm_head is not None
                              and hasattr(lm_head, "quant_method") and hasattr(full_model, "_pyasc_verified_selected"))
            forward = (partial(single_row_hidden, model, tokens, pos, fixed) if single_row else partial(
                model.forward, tokens, pos, None, None))
            if packed is not None:
                from kernels.verified_sampling import commit_greedy_pairs

            def run_with_greedy():
                hidden = forward()
                if not capture_greedy:
                    return hidden, None, None
                if active_head:
                    logits = lm_head_active(hidden, weight, group_buf)
                    ids = greedy_active(logits, group_buf)
                else:
                    logits = lm_head.quant_method.apply(lm_head, hidden)
                    ids = greedy(logits, output_dtype=torch.int32, compact=not VERIFY_CLEAN)
                result = None if self.spec is None else commit_greedy_active(ids, self.spec, group_buf)
                if packed is not None:
                    commit_greedy_pairs(ids, tokens, packed.ends, group_buf, packed.pairs)
                return hidden, ids, result

            with override_forward_context(fixed_ctx), verify_scope(bucket):
                with torch_npu_launch_batch(synchronize=False) if (single_row or capture_greedy) else nullcontext():
                    output, selected, committed = run_with_greedy()
                if self.pool is None:
                    self.pool = torch.npu.graph_pool_handle()
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph, pool=self.pool):
                    with torch_npu_graph_capture() if (single_row or capture_greedy) else nullcontext():
                        captured, captured_selected, captured_commit = run_with_greedy()
            self.graphs[key] = graph, buffers, captured, captured_selected, captured_commit
            logging.getLogger("vllm").info("Captured PyAsc verifier for %d rows", bucket)
        else:
            graph.replay()
        if (not self.warming and selected is not None and is_plain_greedy(self.runner)
                and getattr(self.runner, "logits_indices", None) is not None
                and len(self.runner.logits_indices) == actual):
            live = selected[:actual]
            if commit_stride and committed is not None and commit_meta.logits_indices is self.runner.logits_indices:
                live._pyasc_commit = (commit_meta, committed[:batch * commit_stride].view(batch, commit_stride))
            full_model._pyasc_verified_selected = live
        if padded <= bucket:
            return output[:padded]
        result = output.new_zeros((padded, output.size(-1)))
        result[:actual].copy_(output[:actual])
        return result
