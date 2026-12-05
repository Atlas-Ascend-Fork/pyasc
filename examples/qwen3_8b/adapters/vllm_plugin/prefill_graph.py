# Copyright (c) 2026 The PyAsc Contributors.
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


class PrefillGraphs:

    def __init__(self):
        self.entries = {}
        self.pool = None

    def run(self, model, ids, positions):
        if ids is None or positions.ndim != 1 or len(ids) < 33 or torch.npu.is_current_stream_capturing():
            return None
        ctx = get_forward_context()
        metas = ctx.attn_metadata
        if not isinstance(metas, dict) or not metas:
            return None
        meta = next(iter(metas.values()))
        p, d = meta.num_prefills, meta.num_decodes
        if not 1 <= p <= 4 or not 0 <= d <= 32 or any(m is not meta for m in metas.values()):
            return None
        n = meta.max_query_len
        actual = meta.num_actual_tokens
        if d + p * n != actual or actual > len(ids) or p * n > 4096:
            return None
        stops = meta.actual_seq_lengths_q[:d + p]
        ends = meta.seq_lens_list[d:d + p]
        if (len(ends) != p or any(end != ends[0] for end in ends)
                or list(stops) != list(range(1, d + 1)) + [d + i * n for i in range(1, p + 1)]):
            return None
        prefix = ends[0] - n
        if prefix < 0 or prefix % 128 or prefix > 4096:
            return None
        live_prefill = actual - d
        lengths = (128, 256, 512, 1024, 2048, 3072, 4096)
        if n not in lengths:
            # Tail padding is causal and belongs to no physical KV slot. A
            # fresh single prompt reads dense heads, never unallocated pages.
            if p != 1 or d or prefix or n < 33:
                return None
            aligned = next((size for size in lengths if n < size), None)
            if aligned is None or (aligned > 1024 and aligned - n >= 128):
                return None
            n = aligned
        # Sixteen-row alignment lets both RMSNorms write their projection
        # input in NZ order. Smaller nonaligned buckets require an extra
        # padding and layout conversion in every decoder layer.
        bucket = (d + 15) // 16 * 16
        blocks = meta.block_tables[:d + p]
        key = bucket, p, n, prefix, blocks.size(1)
        if key not in self.entries and len(self.entries) >= 16:
            return None
        if key in self.entries:
            graph, static, output = self.entries[key]
        else:
            rows = bucket + p * n
            static = (ids.new_zeros(rows), positions.new_zeros(rows), meta.slot_mapping.new_full(
                (rows, ), -1), blocks.new_zeros((bucket + p, blocks.size(1))))
        slots = meta.slot_mapping[:actual]
        for dst, src in zip(static[:3], (ids, positions, slots)):
            if d:
                dst[:d].copy_(src[:d])
            dst[bucket:bucket + live_prefill].copy_(src[d:actual])
        if d:
            static[3][:d].copy_(blocks[:d])
        static[3][bucket:].copy_(blocks[d:])
        if live_prefill < p * n:
            static[2][bucket + live_prefill:].fill_(-1)
        if bucket > d:
            static[2][d:bucket].fill_(-1)
        if key not in self.entries:
            fixed = copy(meta)
            fixed.max_query_len = n
            fixed.num_actual_tokens = bucket + p * n
            fixed.num_decodes = fixed.num_decode_tokens = bucket
            fixed.seq_lens_list = [1] * bucket + [prefix + n] * p
            fixed.actual_seq_lengths_q = list(range(1, bucket + 1)) + [bucket + i * n for i in range(1, p + 1)]
            fixed.slot_mapping, fixed.block_tables = static[2:]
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
            logging.getLogger("vllm").info("Captured PyAsc prefill for %s decode slots and %s x %s new tokens", bucket,
                                           p, n)
        else:
            graph.replay()
        if bucket == d and actual == len(ids):
            return output[:actual].clone()
        hidden = output.new_zeros((len(ids), output.shape[-1]))
        if d:
            hidden[:d].copy_(output[:d])
        hidden[d:actual].copy_(output[bucket:bucket + live_prefill])
        return hidden
