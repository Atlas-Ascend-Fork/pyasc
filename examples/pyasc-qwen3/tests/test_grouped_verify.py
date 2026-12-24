# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
import asc.runtime.config as config
import pytest
import torch
import torch_npu  # noqa: F401

from kernels.attention.grouped_verify import grouped_verify
from kernels.attention.split_decode import split_decode


@pytest.mark.parametrize("starts,counts", [
    ([125, 1023, 2046, 382], [4, 2, 4, 1]),
    ([4094, 4097, 191, 1015, 1, 4090], [4, 4, 1, 3, 2, 4]),
])
def test_grouped_verifier_matches_independent_rows(starts, counts):
    config.set_platform(config.Backend.NPU, config.Platform("Ascend910B4"))
    rng = torch.Generator().manual_seed(7183)
    pages = (max(starts) + max(counts) + 127) // 128
    q = torch.randn(sum(counts), 32, 128, generator=rng).bfloat16().npu()
    key, value = torch.randn(2, pages, 8, 8, 128, 16, generator=rng).bfloat16().npu()
    table = torch.stack([torch.randperm(pages, generator=rng) for _ in starts]).int().npu()
    qrows, restore, grouped_ends, owners, lengths = [], [], [], [], []
    for owner, (start, count) in enumerate(zip(starts, counts)):
        indices = list(range(len(owners), len(owners) + count))
        restore.extend(range(len(qrows), len(qrows) + count))
        qrows.extend(indices + [indices[-1]] * (4 - count))
        ends = list(range(start + 1, start + count + 1))
        grouped_ends.append(ends + [ends[-1]] * (4 - count))
        lengths.extend(ends)
        owners.extend([owner] * count)
    args = [torch.tensor(x, device=q.device) for x in (grouped_ends, qrows, restore)]
    expected = split_decode(q, key, value, table, torch.tensor(owners, device=q.device),
                            torch.tensor(lengths, device=q.device), splits=1)
    actual = grouped_verify(q, key, value, table, *args)
    torch.testing.assert_close(actual.cpu(), expected.cpu(), atol=0.0005, rtol=0.002)
