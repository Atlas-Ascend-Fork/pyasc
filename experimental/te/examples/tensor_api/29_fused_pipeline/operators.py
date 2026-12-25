# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""BF16 tile programs. All schedule switches live outside these functions."""
import asc
from asc.experimental import te

options = dict(auto_sync=False, npu_arch="dav-3510", te_noalias=True,
               te_schedule="auto", te_ring_pages=3)


@asc.jit(**options)
def gqa(q: asc.GlobalAddress, k: asc.GlobalAddress, v: asc.GlobalAddress, out: asc.GlobalAddress,
        pages: int, groups: int, f: int, g: int):
    scores = (te.tile_input(q) @ te.tile_input(k).T) * (128 ** -0.5)
    y = scores.causal().softmax() @ te.tile_input(v)
    te.pipeline_store(out, y, pages, groups, f, g)


@asc.jit(**options)
def attention(q: asc.GlobalAddress, k: asc.GlobalAddress, v: asc.GlobalAddress, out: asc.GlobalAddress,
              pages: int, groups: int, f: int, g: int):
    scores = (te.tile_input(q) @ te.tile_input(k).T) * (128 ** -0.5)
    y = scores.causal().silu() @ te.tile_input(v)
    te.pipeline_store(out, y.divide_by_length(), pages, groups, f, g)


@asc.jit(**options)
def ffn(x: asc.GlobalAddress, up: asc.GlobalAddress, down: asc.GlobalAddress, out: asc.GlobalAddress,
        pages: int, groups: int, f: int, g: int):
    hidden = (te.tile_input(x) @ te.tile_input(up, shared=True).T).silu()
    y = hidden @ te.tile_input(down, shared=True)
    te.pipeline_store(out, y, pages, groups, f, g)


operators = (gqa, attention, ffn)
