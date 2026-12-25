# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Compatibility entry point for interleaved 128-token GQA pages."""

import asc


@asc.jit
def fence(kind: asc.ConstExpr):
    asc.set_flag(kind, 0)
    asc.wait_flag(kind, 0)


def cube_decode(q, keys, vals, table, owners, ends, splits=4):
    from .split_decode import split_decode

    # Token-major KV page shape: (page_size=128, kv_heads=8, head_dim=128).
    if keys.shape[1:] != (128, 8, 128):
        raise ValueError("Expected 128-token, token-major KV pages")
    return split_decode(q, keys, vals, table, owners, ends, splits=splits)
