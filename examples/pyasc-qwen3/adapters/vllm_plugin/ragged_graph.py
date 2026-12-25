# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Replay mixed Qwen batches using paged lengths supplied to the device per step."""

from bisect import bisect_left
from copy import copy
from dataclasses import replace
from itertools import accumulate
import logging
from functools import lru_cache

import torch
from vllm.forward_context import get_forward_context, override_forward_context

from kernels.attention import PAGED_ATTN, PREFILL_ATTN
from models.qwen3_8b.decode_step import prepare_decode_workspace


def build_plan(counts, lengths, decodes, reserved, rows, qcap, kcap):
    qbase = kvbase = 0
    input_base = reserved
    tiles, tasks, costs, scatter = [], [], [], [-1] * rows
    for owner, (count, length) in enumerate(zip(counts[decodes:], lengths[decodes:]), reserved):
        if count <= 0 or length < count:
            return None
        prefix = length - count
        # Align each request's packed Q/KV slice to 64-token Cube tiles.
        leading = prefix % 64
        prefix -= leading
        padded = (leading + count + 63) // 64 * 64
        kvrows = prefix + padded
        # Fused ragged KV writes encode (kvstride - 1) * 8 in a uint16 DMA stride,
        # which bounds each request's padded Q/KV span to 8192 tokens.
        if padded > 8192 or kvrows > 8192 or qbase + padded > qcap or kvbase + kvrows > kcap:
            return None
        # 8-int32 pack_ragged tile: (kind [0=Q, 1=KV], src, dst, stride, start, count, offset, owner).
        for start in range(0, padded, 64):
            lo = max(start, leading)
            hi = min(start + 64, leading + count)
            tiles.append((0, input_base + lo - leading, qbase, padded, start, max(0, hi - lo), lo - start, owner))
        for start in range(0, kvrows, 64):
            tiles.append((1, start, kvbase, kvrows, start, min(64, max(0, length - start)), 0, owner))
        # 128-token Q chunks x 32 Q heads; cost counts 512-token causal KV blocks per chunk.
        chunks = (padded + 127) // 128
        for job in range(32 * chunks):
            tasks.append((job, qbase, kvbase, padded, prefix, chunks))
            start = (job % chunks) * 128
            width = min(padded - start, 128)
            costs.append(width * ((prefix + start + width + 511) // 512))
        scatter[input_base:input_base + count] = range(qbase + leading, qbase + leading + count)
        input_base += count
        qbase += padded
        kvbase += kvrows
    if not costs:
        return None
    sums = list(accumulate(costs, initial=0))
    # Partition task list evenly across 20 AIC Cube cores (Ascend 910B4); bounds has length 21.
    bounds = [bisect_left(sums, sums[-1] * core / 20) for core in range(20)] + [len(tasks)]
    return tiles, tasks, bounds, scatter


def fused_destinations(counts, lengths, decodes, reserved, rows):
    tiles = []
    # 4-int32 prepare_rows descriptor: [q_tok_off (32 Q heads), kv_tok_off (8 KV heads), qstride, kvstride]; -1 skips.
    destinations = [[-1, 0, 0, 0] for _ in range(rows - reserved)]
    qbase = kvbase = input_row = 0
    for owner, (count, length) in enumerate(zip(counts[decodes:], lengths[decodes:]), reserved):
        past = length - count
        leading = past % 64
        qstride = (leading + count + 63) // 64 * 64
        kvstride = past - leading + qstride
        for start in range(0, qstride, 64):
            if start < leading or start + 64 > leading + count:
                tiles.append((0, 0, qbase, qstride, start, 0, 0, owner))
        for start in range(0, kvstride, 64):
            if start < past or start + 64 > length:
                tiles.append((1, start, kvbase, kvstride, start, max(0, min(64, past - start)), 0, owner))
        for local in range(count):
            destinations[input_row + local] = [
                qbase * 32 + leading + local,
                kvbase * 8 + past + local,
                qstride,
                kvstride,
            ]
        qbase += qstride
        kvbase += kvstride
        input_row += count
    return tiles, destinations


@lru_cache(maxsize=32)
def host_plan(counts, lengths, reserved, rows, qcap, kcap, dtype):
    # Only prefill geometry enters this cache. IDs, positions, page tables and
    # physical KV slots still come from the current request on every replay.
    desc = build_plan(counts, lengths, 0, reserved, rows, qcap, kcap)
    if desc is None:
        return None
    _, tasks, bounds, scatter = desc
    tiles, destinations = fused_destinations(counts, lengths, 0, reserved, rows)
    fields = ([len(tiles)] + [v for item in tiles for v in item], tasks, bounds, scatter, destinations)
    return tuple(torch.tensor(data, dtype=dtype, device="cpu", pin_memory=True).reshape(-1) for data in fields)


class RaggedGraphs:
    prefill_buckets = (512, 1024, 2048, 3072, 4096, 4608)

    def __init__(self):
        self.entries = {}
        self.pool = None
        self.plan_shapes = {}

    def run(self, model, ids, positions, *, warmup=False, speculative=False):
        if ids is None or positions.ndim != 1 or len(ids) < 256 or torch.npu.is_current_stream_capturing():
            return None
        ctx = get_forward_context()
        metas = ctx.attn_metadata
        if not isinstance(metas, dict) or not metas:
            return None
        meta = next(iter(metas.values()))
        p, d = meta.num_prefills, meta.num_decodes
        if (p < 1 or p + d > 32 or (speculative and d) or meta.num_decode_tokens != d
                or any(x is not meta for x in metas.values())):
            return None
        actual = meta.num_actual_tokens
        stops = list(meta.actual_seq_lengths_q[:p + d])
        if len(stops) != p + d or stops[-1] != actual:
            return None
        counts = [b - a for a, b in zip([0] + stops, stops)]
        if any(c != 1 for c in counts[:d]):
            return None
        # Uniform chunks outside the fixed graph buckets (e.g. 3136 or
        # 4096 after a 4K prefix) can read their pages directly. A ragged
        # plan would gather KV and round the projection up to a larger M.
        # Warmup uses a single synthetic prompt for each reusable ragged shape.
        if (not warmup and PREFILL_ATTN in PAGED_ATTN and len(set(zip(counts[d:], meta.seq_lens_list[d:d + p]))) == 1):
            return None
        reserved = 0 if not d else (16 if d <= 16 else 32)
        # Reuse a graph for fragmented prompts, including a single resumed
        # prompt. Each destination and page table is populated from live data.
        needed = actual - d
        prefill = next((cap for cap in self.prefill_buckets if cap >= needed), (needed + 511) // 512 * 512)
        rows = reserved + prefill
        # Reserve up to 32 * 64 tokens of leading-alignment slack across the max 32 requests.
        qcap = prefill + 32 * 64
        kcap = max(4608, 2 * prefill) + 32 * 64
        width = meta.block_tables.shape[1]
        key = rows, width, reserved
        shape = tuple(counts[d:]), tuple(meta.seq_lens_list[d:d + p])
        upload_plan = key not in self.entries or self.plan_shapes.get(key) != shape
        if upload_plan:
            host = host_plan(*shape, reserved, rows, qcap, kcap, meta.block_tables.dtype)
            if host is None:
                return None
        if key not in self.entries:
            # Cap cache at 3 reserved-decode buckets (0/16/32) x prefill_buckets + 2 overflow entries.
            if len(self.entries) >= 3 * len(self.prefill_buckets) + 2:
                return None
            slots = meta.slot_mapping.new_full((rows, ), -1)
            tables = meta.block_tables.new_zeros((reserved + 32, width))
            # Plan buffers: tile_count + 8-int32 tiles, 6-int32 tasks, 21 core bounds (20 AIC + end), 4-int32 dests.
            plan = (
                tables.new_zeros(1 + 8 * ((qcap + kcap) // 64)),
                tables.new_zeros((32 * ((qcap + 127) // 128 + 32), 6)),
                tables.new_zeros(21),
                tables.new_zeros(rows),
                qcap,
                kcap,
                tables.new_zeros((rows - reserved, 4)),
            )
            fixed = copy(meta)
            fixed.num_actual_tokens = rows
            fixed.slot_mapping = slots
            fixed.block_tables = tables
            fixed.pyasc_ragged_plan = plan
            fixed.pyasc_decode_slots = reserved
            static = (ids.new_zeros(rows), positions.new_zeros(rows), slots, tables, plan)
            fixed.pyasc_verify_workspace = prepare_decode_workspace(reserved, tables)
            if fixed.pyasc_verify_workspace is not None:
                static += (fixed.pyasc_verify_workspace, )
            graph = torch.npu.NPUGraph()
            captured = None
        else:
            static, graph, captured = self.entries[key]
        input_ids, pos, slots, tables, plan = static[:5]
        for dst, src in ((input_ids, ids), (pos, positions), (slots, meta.slot_mapping)):
            if d:
                dst[:d].copy_(src[:d])
            dst[reserved:reserved + actual - d].copy_(src[d:actual])
        slots[d:reserved].fill_(-1)
        slots[reserved + actual - d:].fill_(-1)
        if d:
            tables[:d].copy_(meta.block_tables[:d])
        tables[reserved:reserved + p].copy_(meta.block_tables[d:d + p])

        if upload_plan:
            for dst, src in zip((plan[0], plan[1], plan[2], plan[3], plan[6]), host):
                dst.reshape(-1)[:src.numel()].copy_(src, non_blocking=True)
            self.plan_shapes[key] = shape
        if captured is None:
            if self.pool is None:
                self.pool = torch.npu.graph_pool_handle()
            fixed_ctx = replace(ctx, skip_compiled=True, attn_metadata=dict.fromkeys(metas, fixed))
            with override_forward_context(fixed_ctx):
                hidden = model.forward(input_ids, pos, None, None)
                with torch.npu.graph(graph, pool=self.pool):
                    captured = model.forward(input_ids, pos, None, None)
            self.entries[key] = static, graph, captured
            logging.getLogger("vllm").info("Captured ragged attention for %d prefill rows and %d decode slots", prefill,
                                           reserved)
        else:
            graph.replay()
            hidden = captured
        result = hidden.new_zeros((len(ids), hidden.size(-1)))
        if d:
            result[:d].copy_(hidden[:d])
        result[d:actual].copy_(hidden[reserved:reserved + actual - d])
        return result
