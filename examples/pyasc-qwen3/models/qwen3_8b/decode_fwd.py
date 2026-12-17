# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Decode attention shared by the standalone forward and vLLM graph capture."""

from kernels.attention.cube_decode import cube_decode
from kernels.attention.decode_paged_attn import paged_attention
from kernels.attention.flash_verify import flash_decode
from kernels.attention.split_decode import split_decode


def cube_splits(batch, columns):
    if columns <= 64:
        return 1
    return 8 if batch <= 2 else (4 if batch <= 4 else 2)


def decode_attention(query, key, value, table, owners, ends):
    batch = len(query)
    splits = 8 if batch <= 2 else (4 if batch <= 4 else 2)
    if key.ndim == 5:
        return flash_decode(query, key, value, table, owners, ends, scheduled=False)
    if key.shape[1] == 128:
        if batch >= 4:
            splits = 1 if table.size(1) <= 64 else 2
            return split_decode(query, key, value, table, owners, ends, splits=splits)
        return cube_decode(query, key, value, table, owners, ends, splits)
    return paged_attention(query, key, value, table, owners, ends, splits)
