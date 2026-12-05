# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Run the sample's fused QKV preparation and paged attention on scheduler-owned pages."""

import torch
from vllm.forward_context import get_forward_context
# Ascend 0.23 initializes DeviceOperator from its operator package. Loading the
# backend first in vLLM's model-inspection subprocess creates a circular import.
import vllm_ascend.ops  # noqa: F401
from vllm_ascend.attention.attention_v1 import AscendAttentionBackend

from kernels.attention.decode_paged_attn import paged_attention
from kernels.attention.split_decode import split_decode
from kernels.norm_rope.fused_qknorm_rope_kv import prepare_qkv
from models.qwen3_8b.decode_fwd import cube_splits, decode_attention
from models.qwen3_8b.prefill_fwd import prefill_chunk


def attention(packed, positions, qw, kw, rope, layer_name, output):
    ctx = get_forward_context()
    metadata = ctx.attn_metadata
    if metadata is None:
        # vLLM profiles the model before allocating KV cache.
        output.zero_()
        return
    meta = metadata[layer_name] if isinstance(metadata, dict) else metadata
    layer = ctx.no_compile_layers[layer_name]
    layer.get_attn_backend().forward_packed(packed, positions, qw, kw, rope, layer.kv_cache, meta, output)


class PyAscAttentionBackend(AscendAttentionBackend):
    """Use Ascend scheduler metadata and run fused QKV preparation on the packed projection."""

    @staticmethod
    def forward_packed(packed, positions, qw, kw, rope, cache, meta, output, *, one_row_partitions=False):
        actual = meta.num_actual_tokens
        key, value = cache[0], cache[1]
        page_size = key.shape[1]
        if page_size == 128:
            # vLLM allocates and moves complete pages. The plugin owns the layout
            # within each page for every read and write.
            key = key.view(-1, 8, 8, 128, 16)
            value = value.view_as(key)
        pos = positions[:actual].contiguous()
        slots = meta.slot_mapping[:actual].contiguous()

        def prepare(start, stop):
            return prepare_qkv(packed[start:stop], qw, kw, rope, pos[start:stop], slots[start:stop], key, value)

        def write_decodes(start, stop, pages):
            query = prepare(start, stop)
            target = output[start:stop].view_as(query)
            if key.ndim == 5:
                split_decode(query, key, value, pages, slots[start:stop], pos[start:stop],
                             splits=cube_splits(1 if one_row_partitions else len(query),
                                                pages.size(1)), scheduled=True, output=target)
            else:
                ends = torch.where(slots[start:stop] >= 0, pos[start:stop] + 1, 0)
                owners = torch.arange(len(query), device=query.device, dtype=meta.query_start_loc.dtype)
                target.copy_(decode_attention(query, key, value, pages, owners, ends))

        if meta.max_query_len > 1 and meta.num_prefills:
            start = 0
            stops = meta.actual_seq_lengths_q
            lengths = meta.seq_lens_list
            owner = 0
            while start < actual and owner < len(stops):
                stop = min(actual, stops[owner])
                if stop <= start:
                    owner += 1
                    continue
                count = stop - start
                prefix = lengths[owner] - count
                next_owner = owner + 1
                # Use one prefill attention implementation for multi-row chunks,
                # including a short first fragment admitted into a partly full batch.
                if count > 1 and prefix >= 0 and page_size % 16 == 0:
                    while (next_owner < len(stops) and stops[next_owner] == stop + count and stops[next_owner] <= actual
                           and lengths[next_owner] == lengths[owner]):
                        stop += count
                        next_owner += 1
                    prefill_chunk(packed[start:stop], qw, kw, rope, pos[start:stop], slots[start:stop], key, value,
                                  meta.block_tables[owner:next_owner], count, prefix, output=output[start:stop])
                elif count == 1:
                    while next_owner < len(stops) and stops[next_owner] == stop + 1 and stop < actual:
                        stop += 1
                        next_owner += 1
                    write_decodes(start, stop, meta.block_tables[owner:next_owner])
                else:
                    ends = torch.where(slots[start:stop] >= 0, pos[start:stop] + 1, 0)
                    owners = torch.zeros_like(ends)
                    result = decode_attention(prepare(start, stop), key, value, meta.block_tables[owner:next_owner],
                                              owners, ends)
                    output[start:stop].copy_(result.flatten(1))
                owner = next_owner
                start = stop
            output[actual:].zero_()
            return
        if meta.max_query_len == 1:
            write_decodes(0, actual, meta.block_tables)
            output[actual:].zero_()
            return
        q = prepare(0, actual)
        starts = meta.query_start_loc
        offsets = torch.arange(actual, device=packed.device, dtype=starts.dtype)
        owners = torch.searchsorted(starts[1:len(meta.actual_seq_lengths_q) + 1].contiguous(), offsets, right=True)
        ends = torch.where(slots >= 0, pos + 1, 0)
        if key.ndim == 5:
            result = decode_attention(q, key, value, meta.block_tables, owners, ends)
        else:
            result = paged_attention(q, key, value, meta.block_tables, owners, ends, splits=4)
        output[actual:].zero_()
        output[:actual].copy_(result.view(actual, 4096))
