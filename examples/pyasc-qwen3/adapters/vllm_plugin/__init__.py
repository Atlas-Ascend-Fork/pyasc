# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
import os

# Shared by graph capture, CPU proposal budgeting and offline replay.
_clean = os.environ.get("PYASC_P8_VERIFY_CLEAN", "0")
if _clean not in ("0", "1"):
    raise ValueError("PYASC_P8_VERIFY_CLEAN must be 0 or 1")
VERIFY_CLEAN = _clean == "1"
MIXED_DECODE_LIMIT = 256
VERIFY_BUCKETS = (1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, *((160, ) if VERIFY_CLEAN else
                                                             ()), 192, 256, 320, 384, 448, 512)


def register():
    if os.getenv("PYASC_OPS", "0") == "1":
        from vllm import ModelRegistry

        ModelRegistry.register_model("Qwen3ForCausalLM", "adapters.vllm_plugin.qwen3_adapter:PyAscQwen3ForCausalLM")
