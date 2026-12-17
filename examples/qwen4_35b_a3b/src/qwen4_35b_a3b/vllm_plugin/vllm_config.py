# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Read the released checkpoint with the Qwen4Exp config used by vLLM 0.34."""

from transformers import Qwen4ExpConfig
from vllm.model_executor.models.config import Qwen4ExpForConditionalGenerationConfig


class Qwen4CheckpointConfig(Qwen4ExpConfig):
    model_type = "qwen4_moe"

    def __post_init__(self, **kwargs):
        for name, model_type in (("text_config", "qwen4_exp_text"), ("vision_config", "qwen4_exp_vision")):
            value = getattr(self, name)
            if isinstance(value, dict):
                setattr(self, name, {**value, "model_type": model_type})
        super().__post_init__(**kwargs)
        # AutoConfig needs the released class key, but vLLM rewrites the independently loaded
        # draft by its instance type, before applying any target hf_overrides.
        self.model_type = "qwen4_exp_mtp" if self.architectures == ["Qwen4ExpMTP"] else "qwen4_exp"

    def to_dict(self):
        result = super().to_dict()
        result["model_type"] = self.model_type
        return result


class Qwen4EngineConfig(Qwen4ExpForConditionalGenerationConfig):

    @staticmethod
    def verify_and_update_config(vllm_config):
        if vllm_config.cache_config.mamba_ssm_cache_dtype == "auto":
            vllm_config.cache_config.mamba_ssm_cache_dtype = "float32"
        Qwen4ExpForConditionalGenerationConfig.verify_and_update_config(vllm_config)
        if vllm_config.model_config.tokenizer_mode == "auto":
            vllm_config.model_config.tokenizer_mode = "pyasc_qwen4"
