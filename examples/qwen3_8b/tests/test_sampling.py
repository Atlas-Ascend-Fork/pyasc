# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import asc.runtime.config as config
import pytest
import torch
import torch_npu  # noqa: F401 - registers the NPU backend with PyTorch

from kernels.sampling import greedy, sample
from kernels.topk_sampling import sample_top32


def test_greedy_final_partial_tile_and_ties():
    config.set_platform(config.Backend.NPU, config.Platform("Ascend910B4"))
    x = torch.zeros(3, 8203)
    x[0, -1] = 4
    x[1, [0, 8192]] = 5
    got = greedy(x.npu(), output_dtype=torch.int64)
    assert got.dtype == torch.int64
    assert got.cpu().tolist() == [8202, 0, 0]


def test_greedy_neighboring_rows_have_independent_outputs():
    config.set_platform(config.Backend.NPU, config.Platform("Ascend910B4"))
    x = torch.zeros(32, 256, dtype=torch.bfloat16, device="npu")
    rows = torch.arange(32, device=x.device)
    for step in range(10):
        winners = (rows * 17 + step) % 256
        x.zero_()
        x[rows, winners] = 1
        assert torch.equal(greedy(x).long(), winners)


@pytest.mark.parametrize("temp,k,p", [(0, 0, 1), (0.7, 10, 0.8), (1.2, 0, 1)])
def test_sample(temp, k, p):
    config.set_platform(config.Backend.NPU, config.Platform("Ascend910B4"))
    x = torch.randn(4, 256, generator=torch.Generator().manual_seed(51)).bfloat16()
    x[0, :2] = 8
    u = torch.tensor([0.1, 0.5, 0.7, 0.999])
    got = sample(x.npu(), temp, k, p, uniforms=u.npu()).cpu()
    if temp == 0:
        ref = x.argmax(-1)
    else:
        values, idx = x.float().sort(dim=-1, descending=True, stable=True)
        values, idx = values[:, :k or x.size(1)], idx[:, :k or x.size(1)]
        cdf = (values / temp).softmax(-1).cumsum(-1)
        end = (cdf < p).sum(-1).clamp_max(values.size(1) - 1)
        pos = (cdf <= (u * cdf.gather(1, end[:, None]).flatten())[:, None]).sum(-1)
        ref = idx.gather(1, pos[:, None]).flatten()
    assert got.tolist() == ref.tolist()


def test_batched_topk_full_vocab():
    config.set_platform(config.Backend.NPU, config.Platform("Ascend910B4"))
    x = torch.randn(4, 151936, generator=torch.Generator().manual_seed(713))
    x[0, 7:10] = 10.0
    ks = torch.tensor([1, 5, 20, 32], dtype=torch.int32)
    ps = torch.tensor([1.0, 0.5, 0.95, 0.01])
    u = torch.tensor([0.04, 0.91, 0.71, 0.1])
    assert greedy(x.npu()).cpu().tolist() == x.argmax(-1).tolist()
    got = sample_top32(x.npu(), ks.npu(), ps.npu(), u.npu()).cpu()
    vals, ids = x.sort(dim=-1, descending=True, stable=True)
    for row, k in enumerate(ks):
        cdf = vals[row, :k].softmax(0).cumsum(0)
        cutoff = int(torch.searchsorted(cdf, ps[row]).clamp_max(k - 1))
        choice = torch.searchsorted(cdf, cdf[cutoff] * u[row], right=True)
        assert got[row] == ids[row, choice]


@pytest.mark.parametrize("k", [0, 20])
def test_bf16_sampling_with_odd_vocabulary(k):
    config.set_platform(config.Backend.NPU, config.Platform("Ascend910B4"))
    x = torch.randn(32, 4099, generator=torch.Generator().manual_seed(41)).bfloat16()
    x[:, [1, 1025, 3073, 4098]] = 5
    u = torch.linspace(0.01, 0.99, len(x))
    values, ids = x.float().sort(dim=-1, descending=True, stable=True)
    values = values[:, :k or x.size(1)]
    cdf = (values / 0.6).softmax(-1).cumsum(-1)
    cutoff = (cdf < 0.95).sum(-1, keepdim=True)
    choice = (cdf <= u[:, None] * cdf.gather(1, cutoff)).sum(-1, keepdim=True)
    expected = ids.gather(1, choice).flatten()
    got = sample(x.npu(), 0.6, k, 0.95, uniforms=u.npu()).cpu()
    assert torch.equal(got, expected)
