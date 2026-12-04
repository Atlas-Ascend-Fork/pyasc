# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Read the released checkpoint with the Qwen4Exp config used by vLLM 0.34."""

from transformers import Qwen4ExpConfig


class Qwen4CheckpointConfig(Qwen4ExpConfig):
    model_type = "qwen4_moe"

    def __post_init__(self, **kwargs):
        for name, model_type in (("text_config", "qwen4_exp_text"), ("vision_config", "qwen4_exp_vision")):
            value = getattr(self, name)
            if isinstance(value, dict):
                setattr(self, name, {**value, "model_type": model_type})
        super().__post_init__(**kwargs)
