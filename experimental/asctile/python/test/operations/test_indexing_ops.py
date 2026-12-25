# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

from asc.experimental import asctile
import pytest
import torch


@asctile.jit(always_compile=True)
def reindex_kernel(src_ptr: asctile.GlobalAddress, idx_ptr: asctile.GlobalAddress, out_ptr: asctile.GlobalAddress,
                   src_shape: asctile.ConstExpr, idx_shape: asctile.ConstExpr) -> None:
    src_gm = asctile.global_tensor(src_ptr, src_shape)
    idx_gm = asctile.global_tensor(idx_ptr, idx_shape)
    out_gm = asctile.global_tensor(out_ptr, idx_shape)
    src = asctile.copy_in(src_gm, [0] * len(src_shape), src_shape)
    idx = asctile.copy_in(idx_gm, [0] * len(idx_shape), idx_shape)
    result = asctile.reindex(src, idx)
    asctile.copy_out(result, out_gm, [0] * len(idx_shape))


@pytest.mark.parametrize("src_shape", ([128], [16, 8], [4, 32]))
@pytest.mark.parametrize("idx_shape", ([16], [2, 32]))
@pytest.mark.parametrize("index_dtype", (torch.int8, torch.int16, torch.int32, torch.int64))
def test_reindex(require_c310, src_shape, idx_shape, index_dtype):
    require_c310()
    src_count = 1
    for s in src_shape:
        src_count *= s
    src = torch.randn(src_count, dtype=torch.float32).reshape(src_shape)
    upper = min(src_count, torch.iinfo(index_dtype).max + 1)
    idx = torch.randint(0, upper, idx_shape, dtype=torch.int32).to(index_dtype)
    out = torch.zeros(idx_shape, dtype=torch.float32)
    reindex_kernel[1](src, idx, out, src_shape, idx_shape)
    golden = src.reshape(-1)[idx.to(torch.int64)]
    torch.testing.assert_close(out, golden)
