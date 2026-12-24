# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
from types import SimpleNamespace

import torch

from adapters.vllm_plugin.window_metadata import (
    AscendAttentionMetadataBuilder,
    PyAscWindowMetadataBuilder,
    paged_window_builder,
)


def test_wide_window_only_selects_the_validated_paged_attention_backend():
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=True, hf_config=SimpleNamespace(model_type="qwen3"),
                                     dtype=torch.bfloat16), scheduler_config=SimpleNamespace(async_scheduling=False),
        parallel_config=SimpleNamespace(world_size=1, data_parallel_size=1),
        speculative_config=SimpleNamespace(parallel_drafting=False),
        cache_config=SimpleNamespace(block_size=128,
                                     enable_prefix_caching=False), kv_transfer_config=None, lora_config=None)
    original = AscendAttentionMetadataBuilder
    assert paged_window_builder(cfg, original) is PyAscWindowMetadataBuilder
    other_backend = object()
    assert paged_window_builder(cfg, other_backend) is other_backend
    cfg.cache_config.enable_prefix_caching = True
    assert paged_window_builder(cfg, original) is original
    cfg.cache_config.enable_prefix_caching = False
    cfg.model_config.enforce_eager = False
    assert paged_window_builder(cfg, original) is original
