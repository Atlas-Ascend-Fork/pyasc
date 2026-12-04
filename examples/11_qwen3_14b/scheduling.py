# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Public imports for qwen3_pyasc.model.scheduling."""

from qwen3_pyasc.model.scheduling import (
    HF_DECODE_BUCKET,
    HF_MAX_CONTEXT,
    KVPagePool,
    TokenWindow,
    group_hf_prefill_windows,
    group_prefill_windows,
    hf_attention_segments,
    make_decode_plan,
    make_prefill_plan,
)

__all__ = [
    "HF_DECODE_BUCKET",
    "HF_MAX_CONTEXT",
    "KVPagePool",
    "TokenWindow",
    "group_hf_prefill_windows",
    "group_prefill_windows",
    "hf_attention_segments",
    "make_decode_plan",
    "make_prefill_plan",
]
