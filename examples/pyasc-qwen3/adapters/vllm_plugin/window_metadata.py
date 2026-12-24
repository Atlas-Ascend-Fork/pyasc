# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Ascend 0.23 metadata for larger n-gram windows on the Qwen3 PyAsc paged attention path."""
import torch

# Ascend registers DeviceOperator before importing its attention backend.
import vllm_ascend.ops  # noqa: F401
from vllm_ascend.attention.attention_v1 import (
    AscendAttentionBackend,
    AscendAttentionMetadataBuilder,
    AscendMetadata,
    AttentionMaskBuilder,
    AttentionMetadataBuilder,
    cdiv,
)
from vllm_ascend.attention.utils import split_decodes_and_prefills


def paged_window_builder(cfg, original):
    if (original is not AscendAttentionMetadataBuilder or not cfg.model_config.enforce_eager
            or cfg.model_config.hf_config.model_type != "qwen3" or cfg.model_config.dtype != torch.bfloat16
            or cfg.scheduler_config.async_scheduling or cfg.speculative_config.parallel_drafting
            or cfg.parallel_config.world_size != 1 or cfg.parallel_config.data_parallel_size != 1
            or cfg.cache_config.block_size != 128 or cfg.cache_config.enable_prefix_caching
            or cfg.kv_transfer_config is not None or cfg.lora_config is not None):
        return original
    return PyAscWindowMetadataBuilder


class PyAscWindowMetadataBuilder(AscendAttentionMetadataBuilder):
    """Use Ascend's scheduler metadata fields with PyAsc's row-local paged verification."""

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        # The fused TND attention operator accepts at most 16 rows per request.
        # This model instead consumes each scheduled row in forward_packed.
        # Initialize the common builder; keep the upstream build/reorder logic.
        AttentionMetadataBuilder.__init__(self, kv_cache_spec, layer_names, vllm_config, device)
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.compilation_config = vllm_config.compilation_config
        self.device = device
        block_size = AscendAttentionBackend.get_supported_kernel_block_sizes()[0]
        self.max_num_blocks_per_req = cdiv(self.model_config.max_model_len, block_size)
        self.speculative_config = vllm_config.speculative_config
        self.decode_threshold = 1 + self.speculative_config.num_speculative_tokens
        self.reorder_batch_threshold = self.decode_threshold
        self.chunked_prefill_enabled = vllm_config.scheduler_config.enable_chunked_prefill
        self.attn_mask_builder = AttentionMaskBuilder(device)

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        num_reqs = common_attn_metadata.num_reqs
        num_actual_tokens = common_attn_metadata.num_actual_tokens
        query_start_loc_cpu = common_attn_metadata.query_start_loc_cpu[:num_reqs + 1]
        num_decodes, num_prefills, num_decode_tokens, _ = split_decodes_and_prefills(
            common_attn_metadata, decode_threshold=self.decode_threshold)
        block_table = common_attn_metadata.block_table_tensor
        if common_attn_metadata._seq_lens_cpu is not None:
            seq_lens = common_attn_metadata._seq_lens_cpu[:num_reqs]
        elif common_attn_metadata.seq_lens_cpu is not None:
            seq_lens = common_attn_metadata.seq_lens_cpu[:num_reqs]
        else:
            seq_lens = common_attn_metadata.seq_lens[:num_reqs].to("cpu")
        slot_mapping = common_attn_metadata.slot_mapping[:num_actual_tokens]
        # Reuse device query_start_loc directly instead of per-step pin_memory().to(device).
        device_qsl = getattr(common_attn_metadata, "query_start_loc", None)
        if device_qsl is not None:
            query_start_loc = device_qsl[:num_reqs + 1]
        else:
            query_start_loc = query_start_loc_cpu.to(self.device, non_blocking=True)
        actual_seq_lengths_q = query_start_loc_cpu[1:].tolist()
        seq_lens_list = seq_lens.tolist()
        num_reqs_fia = len(actual_seq_lengths_q)
        if len(seq_lens_list) < num_reqs_fia:
            padding_len = num_reqs_fia - len(seq_lens_list)
            seq_lens_list = seq_lens_list + [1] * padding_len
            seq_lens = torch.cat([seq_lens, seq_lens.new_ones(padding_len)])
        if block_table is not None and block_table.shape[0] < num_reqs_fia:
            block_table = torch.cat(
                [block_table,
                 block_table.new_zeros((num_reqs_fia - block_table.shape[0], block_table.shape[1]))],
                dim=0,
            )
        return AscendMetadata(
            num_actual_tokens=num_actual_tokens,
            num_decode_tokens=num_decode_tokens,
            block_tables=block_table,
            query_start_loc=query_start_loc,
            seq_lens=seq_lens,
            seq_lens_cpu=seq_lens,
            seq_lens_list=seq_lens_list,
            max_query_len=common_attn_metadata.max_query_len,
            actual_seq_lengths_q=actual_seq_lengths_q,
            slot_mapping=slot_mapping,
            attn_mask=None,
            attn_state=common_attn_metadata.attn_state,
            num_prefills=num_prefills,
            num_decodes=num_decodes,
            causal=common_attn_metadata.causal,
            model_runner_type=self.model_config.runner_type,
            kvcomp_metadata=common_attn_metadata.kvcomp_metadata,
        )
