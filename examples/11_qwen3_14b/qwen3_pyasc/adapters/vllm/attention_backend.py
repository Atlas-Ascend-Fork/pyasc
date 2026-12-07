# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Build the Ascend 0.18 row and page metadata consumed by the PyAsc target model."""
from vllm.v1.attention.backend import AttentionMetadataBuilder
from vllm_ascend.attention.attention_v1 import AscendAttentionBackend, AscendMetadata
from vllm_ascend.attention.utils import split_decodes_and_prefills


class PyAscVerificationMetadata(AttentionMetadataBuilder[AscendMetadata]):

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        spec = vllm_config.speculative_config
        if (spec is None or spec.method != 'ngram' or spec.parallel_drafting
                or not vllm_config.model_config.enforce_eager or not 1 <= spec.num_speculative_tokens <= 31):
            raise ValueError('Expected a single-device PyAsc n-gram verification model')
        self._init_reorder_batch_threshold(supports_spec_as_decode=True)

    def reorder_batch(self, input_batch, scheduler_output):
        return False

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        common = common_attn_metadata
        n = common.num_reqs
        actual = common.num_actual_tokens
        decode, prefill, decode_rows, _ = split_decodes_and_prefills(common,
                                                                     decode_threshold=self.reorder_batch_threshold)
        lengths = common.seq_lens_cpu[:n]
        # The model applies its own per-query causal mask from these lengths.
        # Page allocation and the write-slot mapping stay with the scheduler.
        return AscendMetadata(num_actual_tokens=actual, num_decode_tokens=decode_rows, num_decodes=decode,
                              num_prefills=prefill, seq_lens=lengths, seq_lens_cpu=lengths,
                              seq_lens_list=lengths.tolist(), max_query_len=common.max_query_len,
                              actual_seq_lengths_q=common.query_start_loc_cpu[1:n + 1].tolist(),
                              query_start_loc=common.query_start_loc[:n + 1], block_tables=common.block_table_tensor,
                              slot_mapping=common.slot_mapping[:actual], attn_state=common.attn_state,
                              causal=common.causal, model_runner_type=self.vllm_config.model_config.runner_type)


class PyAscVerificationBackend(AscendAttentionBackend):

    @staticmethod
    def get_builder_cls():
        return PyAscVerificationMetadata
