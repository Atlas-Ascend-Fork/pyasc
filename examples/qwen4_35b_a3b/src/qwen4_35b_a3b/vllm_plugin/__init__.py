# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Register the released checkpoint lazily in each vLLM driver and worker."""


def register_mtp():
    from vllm import ModelRegistry

    ModelRegistry.register_model("Qwen4ExpMTP", "qwen4_35b_a3b.vllm_plugin.mtp:PyAscQwen4ExpMTP")


def register():
    from transformers import AutoConfig, CONFIG_MAPPING
    from vllm import ModelRegistry
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP
    from vllm.renderers.registry import RENDERER_REGISTRY
    from vllm.tokenizers.registry import TokenizerRegistry
    from .vllm_config import Qwen4EngineConfig

    mode = "pyasc_qwen4"
    if mode not in TokenizerRegistry.tokenizers:
        TokenizerRegistry.register(mode, "vllm.tokenizers.hf", "CachedHfTokenizer")
    if mode not in RENDERER_REGISTRY.renderers:
        RENDERER_REGISTRY.register(mode, "qwen4_35b_a3b.vllm_plugin.renderer", "Qwen4Renderer")

    if "qwen4_moe" not in CONFIG_MAPPING:
        from .vllm_config import Qwen4CheckpointConfig
        AutoConfig.register("qwen4_moe", Qwen4CheckpointConfig)
    arch = "Qwen4MoeForConditionalGeneration"
    MODELS_CONFIG_MAP[arch] = Qwen4EngineConfig
    ModelRegistry.register_model(arch, "qwen4_35b_a3b.vllm_plugin.model:PyAscQwen4ForConditionalGeneration")
    register_mtp()
