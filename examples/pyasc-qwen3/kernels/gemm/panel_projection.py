# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""BF16 projection with one checkpoint layout shared by small decode and large prefill."""
import torch

from .prefill_matmul import tiled_projection


def pack_weight(w, panel):
    n, k = w.shape
    if n % panel or panel % 16 or k % 16:
        raise ValueError("unaligned weight panel")
    if w.device.type == "npu" and w.dtype == torch.bfloat16 and n and k and k % 256 == 0:
        from .pack_weight_dsl import pack_weight as pack_device_weight

        return pack_device_weight(w.contiguous(), panel)
    return w.view(n // panel, panel, k // 16, 16).transpose(1, 2).contiguous().view(n, k)


def to_full_nz(w, panel):
    n, k = w.shape
    return w.view(n // panel, k // 16, panel, 16).transpose(0, 1).contiguous().view(n, k)


def project(x, w, panel, sm, *, packed_input, packed_output, fixed=False):
    return tiled_projection(x, w, panel, packed_input=packed_input, packed_output=packed_output)


# Each weight has a single physical layout for both decode and prefill.
# N (24576=gate+up, 6144=QKV) -> (panel, default_decode_width, height, fixed).
PANEL_CONFIG = {24576: (512, 64, 256, False), 6144: (512, 128, 512, False)}


def serving_projection(x, w, *, packed_input=False, packed_output=False, one_row_partitions=False):
    from .raw_decode import direct

    rows = x.size(0)
    n = w.shape[0]
    panel, width, height, fixed = PANEL_CONFIG[n]
    if 0 < rows <= 32 and not (packed_input or packed_output):
        decode_rows = 1 if one_row_partitions else rows
        # Tuned decode N-tile width per projection and batch bucket (<=32 rows).
        if n == 6144 and decode_rows <= 16:
            width = 64
        elif n == 24576 and decode_rows <= 4:
            width = 128
        elif n == 24576 and decode_rows > 16:
            width = 256
        # step = 16384 // width fills one 32 KiB (16384 bf16) L0B ping-pong bank.
        return direct(x, w, n, width, 16384 // width, True, panel)
    return project(x, w, panel, height, packed_input=packed_input, packed_output=packed_output, fixed=fixed)
