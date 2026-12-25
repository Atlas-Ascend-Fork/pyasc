# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Capture Qwen prefill with fixed input storage and scheduler-owned paged KV."""

import logging
from copy import copy
from dataclasses import replace

import torch
from vllm.forward_context import get_forward_context, override_forward_context

from kernels.attention import PAGED_ATTN, PREFILL_ATTN
from models.qwen3_8b.decode_step import prepare_decode_workspace

from . import MIXED_DECODE_LIMIT, VERIFY_BUCKETS
from .verification_graph import _fill_verify_groups


class PrefillGraphs:
    lengths = (128, 256, 512, 1024, 2048, 3072, 4096)

    def __init__(self, *, speculative=False, fast_verify=False):
        self.speculative = speculative
        self.request_tables = speculative and fast_verify
        # Pure mode uses vLLM CUDA graphs up to 32 rows; speculative captures starting at 2 rows.
        self.minimum_rows = 2 if speculative else 33
        self.prefill_buckets = (64, *self.lengths) if speculative else self.lengths
        if speculative:
            self.buckets = (0, 16, 64, *(b for b in VERIFY_BUCKETS if 128 <= b <= MIXED_DECODE_LIMIT))
        else:
            self.buckets = (0, 16, 32)
        self.capacity = 32
        self.entries = {}
        self.pool = None
        self.workspace = None

    def warmup(self, model, ids, positions, prompt_limit, token_budget, decode_limit, *, wide_drafts=False):
        """Capture common fresh-prompt shapes after KV allocation, without writing to any page."""
        ctx = get_forward_context()
        metas = ctx.attn_metadata
        meta = next(iter(metas.values()))
        # Pure captures its exact-length groups in warm_mixed_graphs. Both
        # modes exercise the padded path with one nonwriting row at the end.
        shapes = [(n, n) for n in (64, 128, 1024, 4096)] if self.speculative else []
        if PREFILL_ATTN == "paged_auto":
            shapes.append((1024, 1024 - 1))
        for size, prompt in shapes:
            # Wider verification windows can mix a long fresh prompt with up to
            # 256 decode rows at high concurrency. Capture that bucket at startup
            # so c32 requests never pause mid-batch for live graph capture.
            cap = 256 if wide_drafts and size == 1024 else (192 if wide_drafts and size > 1024 else 128)
            for decode in self.buckets:
                if size > prompt_limit or size + decode > token_budget or decode > min(cap, decode_limit):
                    continue
                rows = prompt + decode
                fixed = copy(meta)
                fixed.max_query_len = prompt
                fixed.num_prefills = 1
                fixed.num_decode_tokens = fixed.num_decodes = decode
                fixed.num_actual_tokens = rows
                fixed.actual_seq_lengths_q = list(range(1, decode + 1)) + [rows]
                fixed.seq_lens_list = [1] * decode + [prompt]
                fixed.slot_mapping = meta.slot_mapping.new_full((rows, ), -1)
                fixed.block_tables = meta.block_tables.new_zeros((decode + 1, meta.block_tables.size(1)))
                pos = positions.new_zeros(rows)
                pos[decode:] = torch.arange(prompt, dtype=pos.dtype, device=pos.device)
                with override_forward_context(replace(ctx, attn_metadata=dict.fromkeys(metas, fixed))):
                    self.run(model, ids.new_zeros(rows), pos)

    def run(self, model, ids, positions):
        if ids is None or positions.ndim != 1 or len(
                ids) < self.minimum_rows or torch.npu.is_current_stream_capturing():
            return None
        ctx = get_forward_context()
        metas = ctx.attn_metadata
        if not isinstance(metas, dict) or not metas:
            return None
        meta = next(iter(metas.values()))
        p, requests = meta.num_prefills, meta.num_decodes
        d = meta.num_decode_tokens
        # Cap uniform prefill groups at 4 prompts and 4096 total prefill tokens.
        if not 1 <= p <= 4 or not 0 <= requests <= d <= self.buckets[-1] or any(m is not meta for m in metas.values()):
            return None
        n = meta.max_query_len
        actual = meta.num_actual_tokens
        if d + p * n != actual or actual > len(ids) or p * n > 4096:
            return None
        stops = meta.actual_seq_lengths_q[:requests + p]
        ends = meta.seq_lens_list[requests:requests + p]
        if (len(ends) != p or any(end != ends[0] for end in ends) or (requests and stops[requests - 1] != d)
                or list(stops[requests:]) != [d + i * n for i in range(1, p + 1)]):
            return None
        prefix = ends[0] - n
        # Require 128-token KV page alignment and cap cached prefix at 3072 to limit graph cache growth.
        if prefix < 0 or prefix % 128 or prefix > 3072:
            return None
        live_prefill = actual - d
        dense_tail = False
        if n not in self.prefill_buckets:
            # Tail padding is causal and belongs to no physical KV slot. A
            # fresh single prompt reads dense heads, never unallocated pages.
            if p != 1 or prefix or (not self.speculative and n < 33):
                return None
            if PREFILL_ATTN in PAGED_ATTN:
                if PREFILL_ATTN != "paged_auto" or n > 1024:
                    return None
                dense_tail = True
            elif not self.speculative and d:
                return None
            aligned = next((size for size in self.prefill_buckets if n < size), None)
            if aligned is None or (aligned > 1024 and aligned - n >= 128):
                return None
            n = aligned
        # Sixteen-row alignment lets both RMSNorms write their projection
        # input in NZ order. Smaller nonaligned buckets require an extra
        # padding and layout conversion in every decoder layer.
        bucket = next(size for size in self.buckets if d <= size)
        blocks = meta.block_tables[:requests + p]
        key = bucket, p, n, prefix, blocks.size(1)
        if dense_tail:
            key += ("dense", )
        if key not in self.entries and len(self.entries) >= self.capacity:
            return None
        if key in self.entries:
            graph, static, output = self.entries[key]
        else:
            rows = bucket + p * n
            static = (ids.new_zeros(rows), positions.new_zeros(rows), meta.slot_mapping.new_full(
                (rows, ), -1), blocks.new_zeros((bucket + p, blocks.size(1))))
            if self.speculative and bucket:
                # 4-int32 verify header followed by up to `bucket` 4-int32 Flash-Verify descriptors.
                host = torch.empty(4 + bucket * 4, dtype=torch.int32, pin_memory=ids.device.type != "cpu")
                static += (ids.new_zeros(host.shape, dtype=torch.int32), host, host.numpy())
        slots = meta.slot_mapping[:actual]
        for dst, src in zip(static[:3], (ids, positions, slots)):
            if d:
                dst[:d].copy_(src[:d])
            dst[bucket:bucket + live_prefill].copy_(src[d:actual])
        if self.request_tables:
            # Grouped decode reads one table per request. Prefill still
            # starts at the fixed bucket offset in the captured graph.
            if requests:
                static[3][:requests].copy_(blocks[:requests])
        elif d == requests:
            static[3][:d].copy_(blocks[:requests])
        else:
            rows = torch.arange(d, device=ids.device, dtype=meta.query_start_loc.dtype)
            owners = torch.searchsorted(meta.query_start_loc[1:requests + 1].contiguous(), rows, right=True)
            torch.index_select(blocks[:requests], 0, owners, out=static[3][:d])
        static[3][bucket:].copy_(blocks[requests:])
        if live_prefill < p * n:
            static[2][bucket + live_prefill:].fill_(-1)
        if bucket > d:
            static[2][d:bucket].fill_(-1)
        if self.speculative and bucket:
            written = _fill_verify_groups(static[6], stops[:requests], bucket, row_owners=not self.request_tables)
            static[4][:written].copy_(static[5][:written], non_blocking=True)
        if key not in self.entries:
            fixed = copy(meta)
            fixed.max_query_len = n
            fixed.num_actual_tokens = bucket + p * n
            fixed.num_decodes = fixed.num_decode_tokens = bucket
            fixed.seq_lens_list = [1] * bucket + [prefix + n] * p
            fixed.actual_seq_lengths_q = list(range(1, bucket + 1)) + [bucket + i * n for i in range(1, p + 1)]
            fixed.slot_mapping, fixed.block_tables = static[2], static[3]
            fixed.pyasc_dense_tail = dense_tail
            if self.speculative and bucket:
                fixed.pyasc_decode_groups = (static[4][4:].view(bucket, 4), static[4][:4])
            fixed.pyasc_verify_workspace = (self.workspace.for_rows(bucket) if bucket and self.workspace is not None
                                            else prepare_decode_workspace(bucket, static[3]))
            if fixed.pyasc_verify_workspace is not None:
                static += (fixed.pyasc_verify_workspace, )
            fixed_ctx = replace(ctx, skip_compiled=True, attn_metadata=dict.fromkeys(metas, fixed))
            graph = torch.npu.NPUGraph()
            if self.pool is None:
                self.pool = torch.npu.graph_pool_handle()
            with override_forward_context(fixed_ctx):
                # The eager warmup already computes this request with its live
                # page table. Return that result on the first hit.
                output = model.forward(static[0], static[1], None, None)
                with torch.npu.graph(graph, pool=self.pool):
                    captured_output = model.forward(static[0], static[1], None, None)
            self.entries[key] = graph, static, captured_output
            logging.getLogger("vllm").info("Captured PyAsc prefill for %s decode slots and %s x %s new tokens%s",
                                           bucket, p, n, " (dense tail)" if dense_tail else "")
        else:
            graph.replay()
        if bucket == d and actual == len(ids):
            return output[:actual].clone()
        hidden = output.new_zeros((len(ids), output.shape[-1]))
        if d:
            hidden[:d].copy_(output[:d])
        hidden[d:actual].copy_(output[bucket:bucket + live_prefill])
        return hidden
