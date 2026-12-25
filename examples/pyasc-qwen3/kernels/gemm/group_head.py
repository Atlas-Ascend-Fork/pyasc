# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Store each 128-output vocabulary panel contiguously and stream the complete K dimension."""
import torch
from .panel_projection import pack_weight
from .prefill_matmul import tiled_projection

PANEL = 128


def pack_head(weight):
    n, k = weight.shape
    if n % PANEL or k % 16:
        raise ValueError("Expected an aligned vocabulary projection")
    return pack_weight(weight, PANEL)


def head(x, w):
    if x.ndim != 2 or w.ndim != 2 or x.shape[1] != w.shape[1] or w.shape[0] % PANEL:
        raise ValueError("Expected [M,K] and a grouped, aligned [N,K] vocabulary head")
    n, k = w.shape
    m = x.size(0)
    if 0 < m <= 32 and (n, k) == (151936, 4096) and x.dtype == w.dtype == torch.bfloat16:
        from .raw_decode import direct

        # Qwen3-8B lm_head (151936x4096): width=64, step=256 (64*256 = 16384 bf16 = 32 KiB L0B bank).
        return direct(x.contiguous(), w, n, 64, 256, True, PANEL)
    return tiled_projection(x, w, PANEL)
