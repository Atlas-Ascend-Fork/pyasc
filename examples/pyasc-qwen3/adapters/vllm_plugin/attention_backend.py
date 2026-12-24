# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Run the sample's fused QKV preparation and paged attention on scheduler-owned pages."""

import os

import torch
from vllm.forward_context import get_forward_context
# Ascend 0.23 initializes DeviceOperator from its operator package. Loading the
# backend first in vLLM's model-inspection subprocess creates a circular import.
import vllm_ascend.ops  # noqa: F401
from vllm_ascend.attention.attention_v1 import AscendAttentionBackend

from kernels.attention import PREFILL_ATTN
from kernels.attention.decode_paged_attn import paged_attention
from kernels.attention.flash_verify import flash_decode
from kernels.attention.split_decode import split_decode
from kernels.norm_rope.fused_qknorm_rope_kv import prepare_qkv
from models.qwen3_8b.decode_fwd import cube_splits, decode_attention
from models.qwen3_8b.decode_step import prepare_decode_workspace, verify_attention
from models.qwen3_8b.prefill_fwd import prefill_chunk

# Valid split-K divisors of 20 AIC cores on Ascend 910B4 (max 5 supported by merge_verify_kernel).
DECODE_SPLITS = int(os.getenv("PYASC_FLASH_DECODE_SPLITS", "1"))
if DECODE_SPLITS not in (1, 2, 4, 5):
    raise ValueError("PYASC_FLASH_DECODE_SPLITS must be 1, 2, 4 or 5")


def attention(packed, positions, qw, kw, rope, layer_name, output, *, allow_nz=False):
    ctx = get_forward_context()
    metadata = ctx.attn_metadata
    if metadata is None:
        # vLLM profiles the model before allocating KV cache.
        output.zero_()
        return
    meta = metadata[layer_name] if isinstance(metadata, dict) else metadata
    layer = ctx.no_compile_layers[layer_name]
    return layer.get_attn_backend().forward_packed(packed, positions, qw, kw, rope, layer.kv_cache, meta, output,
                                                   allow_nz=allow_nz, layer_idx=getattr(layer, "pyasc_layer_idx", None),
                                                   speculative=getattr(layer, "pyasc_speculative", False))


class PyAscAttentionBackend(AscendAttentionBackend):
    """Use Ascend scheduler metadata and run fused QKV preparation on the packed projection."""

    @staticmethod
    def get_builder_cls():
        builder = AscendAttentionBackend.get_builder_cls()
        from vllm.config import get_current_vllm_config
        from vllm_ascend.utils import vllm_version_is

        cfg = get_current_vllm_config()
        spec = cfg.speculative_config
        # Fused TND accepts <= 16 rows/req; 63 drafts + 1 bonus = 64 max; > 31 requires pyasc_adaptive_drafts.
        if (spec is None or spec.method != "ngram" or not 16 <= spec.num_speculative_tokens <= 63
                or not vllm_version_is("0.23.0")):
            return builder
        if spec.num_speculative_tokens > 31 and not cfg.additional_config.get("pyasc_adaptive_drafts", False):
            return builder
        from .window_metadata import paged_window_builder
        return paged_window_builder(cfg, builder)

    @staticmethod
    def forward_packed(packed, positions, qw, kw, rope, cache, meta, output, *, one_row_partitions=False,
                       allow_nz=False, layer_idx=None, speculative=False):
        actual = meta.num_actual_tokens
        key, value = cache[0], cache[1]
        page_size = key.shape[1]
        if page_size == 128:
            # vLLM allocates and moves complete pages. The plugin owns the layout
            # within each page for every read and write.
            # NZ page shape: [num_pages, kv_heads=8, head_dim/16=8, page_size=128, C0=16].
            key = key.view(-1, 8, 8, 128, 16)
            value = value.view_as(key)
        pos = positions[:actual].contiguous()
        slots = meta.slot_mapping[:actual].contiguous()
        scratch = getattr(meta, "pyasc_verify_workspace", None)

        def prepare(start, stop):
            return prepare_qkv(packed[start:stop], qw, kw, rope, pos[start:stop], slots[start:stop], key, value)

        def write_decodes(start, stop, pages):
            query = prepare(start, stop)
            target = output[start:stop].view_as(query)
            if key.ndim == 5:
                decode_groups = getattr(meta, "pyasc_decode_groups", None)
                if (decode_groups is not None and start == 0 and stop == meta.num_decode_tokens
                        and not (stop == 1 and DECODE_SPLITS > 1)):
                    verify_attention(query, key, value, pages, slots[start:stop], pos[start:stop], *decode_groups,
                                     output=target, scratch=scratch)
                else:
                    flash_decode(query, key, value, pages, slots[start:stop], pos[start:stop], scheduled=True,
                                 output=target, splits=DECODE_SPLITS, scratch=scratch)
            else:
                ends = torch.where(slots[start:stop] >= 0, pos[start:stop] + 1, 0)
                owners = torch.arange(len(query), device=query.device, dtype=meta.query_start_loc.dtype)
                target.copy_(decode_attention(query, key, value, pages, owners, ends))

        flash_groups = getattr(meta, "pyasc_flash_groups", None)
        if flash_groups is not None and key.ndim == 5:
            query = prepare(0, actual)
            target = output[:actual].view_as(query)
            if actual == 1 and DECODE_SPLITS > 1:
                # The one-row verifier bucket has exactly one request (owner 0).
                flash_decode(query, key, value, meta.block_tables, slots, pos, scheduled=True, output=target,
                             splits=DECODE_SPLITS)
            else:
                verify_attention(query, key, value, meta.block_tables, slots, pos, *flash_groups, output=target,
                                 scratch=scratch)
            return
        groups = getattr(meta, "pyasc_groups", None)
        if groups is not None:
            from kernels.attention.grouped_verify import grouped_verify
            query = prepare(0, actual)
            # Qwen3-8B hidden width: 32 Q heads * 128 head_dim = 4096.
            output[:actual].copy_(grouped_verify(query, key, value, *groups).view(actual, 4096))
            return
        plan = getattr(meta, "pyasc_ragged_plan", None)
        if plan is not None:
            from kernels.attention.ragged_tiles import prepare_and_attend
            reserved = meta.pyasc_decode_slots
            if reserved:
                q = prepare(0, reserved)
                if key.ndim == 5:
                    flash_decode(q, key, value, meta.block_tables[:reserved], slots[:reserved], pos[:reserved],
                                 scheduled=True, output=output[:reserved].view_as(q),
                                 splits=DECODE_SPLITS if reserved == 1 else 1, scratch=scratch)
                else:
                    split_decode(q, key, value, meta.block_tables[:reserved], slots[:reserved], pos[:reserved],
                                 splits=cube_splits(reserved, meta.block_tables.size(1)), scheduled=True,
                                 output=output[:reserved].view_as(q))
            prepare_and_attend(packed[reserved:actual], qw, kw, rope, pos[reserved:], slots[reserved:], key, value,
                               meta.block_tables, plan, output)
            return
        if meta.max_query_len > 1 and meta.num_prefills:
            start = 0
            stops = meta.actual_seq_lengths_q
            lengths = meta.seq_lens_list
            owner = 0
            # Ascend places all decode requests first. A verifier request may
            # span several rows, so split by the scheduler boundary, not width.
            d = getattr(meta, "num_decode_tokens", 0)
            if d and key.ndim == 5:
                owner = meta.num_decodes
                if (speculative or d > owner) and getattr(meta, "pyasc_decode_groups", None) is None:
                    # Eager fallback. The batch metadata is shared by all 36
                    # layers. Each descriptor indexes a request's own page table.
                    from .verification_graph import pack_verify_groups

                    groups = torch.tensor(pack_verify_groups(stops[:owner], d), device=slots.device, dtype=torch.int32)
                    # Packed layout: 4-int32 header at [:4], followed by 4-int32 Flash-Verify descriptors at [4:].
                    meta.pyasc_decode_groups = (groups[4:].view(-1, 4), groups[:4])
                    scratch = meta.pyasc_verify_workspace = prepare_decode_workspace(d, meta.block_tables)
                write_decodes(0, d, meta.block_tables[:owner])
                start = d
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
                    # One physical NZ pitch spans the complete projection.
                    # Mixed, ragged and padded outputs remain token-major.
                    # 64-token Cube tile alignment; 8192 cap keeps uint16 DMA stride (actual - 1) * 8 <= 65535.
                    nz = (allow_nz and PREFILL_ATTN == "baseline" and start == 0 and stop == actual == len(output)
                          and count % 64 == 0 and prefix % 64 == 0 and actual <= 8192)
                    # Padded graph rows have no physical KV slots. Read fresh
                    # dense heads with the same v2 causal tiles as paged_auto.
                    attention = "pipelined_v2" if getattr(meta, "pyasc_dense_tail", False) else PREFILL_ATTN
                    prefill_chunk(packed[start:stop], qw, kw, rope, pos[start:stop], slots[start:stop], key, value,
                                  meta.block_tables[owner:next_owner], count, prefix, output=output[start:stop],
                                  nz_output=nz, layer_idx=layer_idx, attention=attention)
                    if nz:
                        return True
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
