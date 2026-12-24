# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import torch

from .raw_prefill_mm import prefill_projection


def pack_nz(weight):
    """Pack [N,K] BF16 checkpoint weights in physical [K/16,N,16] order."""
    n, k = weight.shape
    if weight.device.type == "npu" and weight.dtype == torch.bfloat16 and n and k and n % 16 == k % 256 == 0:
        from .pack_weight_dsl import pack_weight

        return pack_weight(weight.contiguous(), 0)
    return weight.view(n, k // 16, 16).transpose(0, 1).contiguous().view(n, k)


def tiled_projection(a, weight, panel, *, weight_nd=False, packed_input=False, packed_output=False):
    """Project with an ND, full-NZ or output-panel weight using manual Cube instructions."""
    if a.ndim != 2 or weight.ndim != 2 or a.shape[1] != weight.shape[1]:
        raise ValueError("Expected [M,K] times [N,K] weights")
    if a.dtype != torch.bfloat16 or weight.dtype != a.dtype or a.device != weight.device or a.device.type != "npu":
        raise ValueError("Expected BF16 inputs on the same NPU")
    m, k = a.shape
    n = weight.shape[0]
    if not m or not n or not k:
        return a.new_zeros((m, n))
    if k % 16 or n % 16 or (panel and (n % panel or panel % 16)):
        raise ValueError("Expected 16-aligned projection dimensions and weight panels")
    if (packed_input or packed_output) and m % 16:
        raise ValueError("Packed activations require a multiple of 16 rows")
    # Cap tiles at 128 (16-aligned): 128x128 bf16 = 32 KiB fits L0A/L0B, fp32 = 64 KiB fits CO1.
    tm = min(128, (m + 15) // 16 * 16)
    width = next(size for size in (128, 64, 32, 16) if (panel or n) % size == 0)
    step = next(size for size in (128, 64, 32, 16) if k % size == 0)
    weight = weight.contiguous()
    # Bound the grid and the DMA stride for NZ activations. Split on complete rows.
    # 65520 = 4095 * 16 (largest 16-aligned uint16 DMA stride); 65535 is the uint16 grid limit.
    limit = min(65520, (65535 // (n // width)) * tm)
    if limit < 16:
        raise ValueError("Projection exceeds the supported output width")
    if m > limit:
        chunks = []
        for start in range(0, m, limit):
            rows = min(limit, m - start)
            if packed_input:
                chunk = a.reshape(k // 16, m, 16)[:, start:start + rows].contiguous().view(rows, k)
            else:
                chunk = a[start:start + rows].contiguous()
            y = prefill_projection(chunk, weight, panel, tm, width, step, packed_input, packed_output,
                                   weight_nd=weight_nd)
            chunks.append(y.view(n // 16, rows, 16) if packed_output else y)
        return torch.cat(chunks, dim=1 if packed_output else 0).view(m, n)
    return prefill_projection(a.contiguous(), weight, panel, tm, width, step, packed_input, packed_output,
                              weight_nd=weight_nd)


def prefill_matmul(a, weight, *, nz=False, packed_input=False, packed_output=False):
    return tiled_projection(a, weight, 0, weight_nd=not nz, packed_input=packed_input, packed_output=packed_output)
