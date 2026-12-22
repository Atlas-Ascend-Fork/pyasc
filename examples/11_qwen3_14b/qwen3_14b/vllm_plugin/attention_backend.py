# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Keep the original engine row order and page ownership for the PyAsc eager adapter."""
from vllm_ascend.attention.attention_v1 import AscendAttentionBackend, AscendAttentionMetadataBuilder, AscendMetadata
from vllm_ascend.attention.utils import split_decodes_and_prefills


class RowMetadataBuilder(AscendAttentionMetadataBuilder):

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        common = common_attn_metadata
        owners, rows = common.num_reqs, common.num_actual_tokens
        decodes, prefills, decode_rows, _ = split_decodes_and_prefills(common, decode_threshold=self.decode_threshold)
        lengths = common.seq_lens_cpu[:owners]
        return AscendMetadata(num_actual_tokens=rows, num_decode_tokens=decode_rows, num_prefills=prefills,
                              num_decodes=decodes, seq_lens=lengths, seq_lens_cpu=lengths,
                              seq_lens_list=lengths.tolist(), max_query_len=common.max_query_len,
                              actual_seq_lengths_q=common.query_start_loc_cpu[1:owners + 1].tolist(),
                              query_start_loc=common.query_start_loc[:owners + 1],
                              block_tables=common.block_table_tensor, slot_mapping=common.slot_mapping[:rows],
                              attn_state=common.attn_state, causal=common.causal,
                              model_runner_type=self.model_config.runner_type)


class RowMetadataBackend(AscendAttentionBackend):

    @staticmethod
    def get_builder_cls():
        return RowMetadataBuilder


class HeadMajorPages(RowMetadataBackend):

    @staticmethod
    def get_kv_cache_shape(num_blocks, block_size, num_kv_heads, head_size):
        return (2, num_blocks, num_kv_heads, block_size, head_size)
