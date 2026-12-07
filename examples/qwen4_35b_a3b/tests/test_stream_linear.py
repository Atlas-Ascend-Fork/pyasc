# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import pytest
import torch

from asc.runtime import config
from qwen4_35b_a3b.kernels.linear.routed_projection import project_shared
from qwen4_35b_a3b.kernels.linear.stream_linear import plan_for, span_for, stream_linear


@pytest.fixture(scope="module", autouse=True)
def setup_npu():
    config.set_platform(config.Backend.NPU, device_id=0)


# One or two row counts per (K, N-bucket) tiling class: 16 rows is the largest with base_m 16.
SHAPES = [(1296, 2048, 1), (1296, 2048, 16), (1296, 2048, 17), (1296, 2048, 32), (4096, 2048, 1), (12288, 2048, 17),
          (8192, 256, 1), (256, 8192, 17), (2064, 2304, 32)]


def reference(x, weight):
    """FP64 CPU reference values and the FP64 absolute-term sums for the error bound."""
    xd, wd = x.double().cpu(), weight.double().cpu()
    return xd @ wd.t(), xd.abs() @ wd.abs().t()


def check_output(got, ref64, absum, k, label):
    """Every element within one BF16 ulp of the FP64 reference, except outputs that
    are catastrophically cancelled, where the FP32 accumulation bound applies."""
    err = (got.double().cpu() - ref64).abs()
    ulp = torch.maximum(ref64.abs(), got.double().cpu().abs()) * 2**-8
    bound = ulp + absum * k * 2**-20 + 1e-30
    over = (err > bound).sum().item()
    assert over == 0, f"{label}: {over} elements above the FP32 accumulation bound"
    within_1ulp = (err <= ulp + 1e-30).sum().item() / ref64.numel()
    print(f"  {label}: within-1-ulp fraction {within_1ulp:.7f}")


@pytest.mark.parametrize("n,k,m", SHAPES)
def test_stream_linear_matches_fp64(n, k, m):
    torch.manual_seed(n + k + m)
    weight = torch.randn(n, k, device="npu", dtype=torch.bfloat16) * 0.1
    x = torch.randn(m, k, device="npu", dtype=torch.bfloat16) * 0.5
    got = stream_linear(x, weight)
    ref64, absum = reference(x, weight)
    check_output(got, ref64, absum, k, f"N={n} K={k} M={m}")
    old = project_shared(x, weight)
    identical = (old == got).sum().item() / got.numel()
    print(f"  N={n} K={k} M={m}: bit-exact vs project_shared fraction {identical:.7f}")
    assert torch.equal(got, old)


@pytest.mark.parametrize("m", [1, 16, 32])
def test_stream_linear_language_model_head(m):
    # Same K class as the table shape; the FP64 CPU reference would need 4 GB, so
    # compare against the NPU FP32 matmul with the same accumulation bound.
    torch.manual_seed(248320 + m)
    n, k = 248320, 2048
    weight = torch.randn(n, k, device="npu", dtype=torch.bfloat16) * 0.1
    x = torch.randn(m, k, device="npu", dtype=torch.bfloat16) * 0.5
    got = stream_linear(x, weight)
    wf = weight.float()
    ref = torch.nn.functional.linear(x.float(), wf)
    absum = x.float().abs() @ wf.abs().t()
    del wf
    err = (got.float() - ref).abs()
    bound = ref.abs() * 2**-7 + absum * k * 2**-20 + 1e-30
    assert bool((err <= bound).all())
    old = project_shared(x, weight)
    print(f"  N={n} K={k} M={m}: bit-exact vs project_shared fraction {(old == got).sum().item() / got.numel():.7f}")
    assert torch.equal(got, old)
    del weight, x, got, ref, absum, err, bound, old
    torch.npu.empty_cache()


def test_stream_linear_plan_and_limits():
    for n, k in [(12288, 2048), (640, 2048), (248320, 2048), (256, 8192), (8192, 256)]:
        span = span_for(n)
        assert span % 16 == 0 and -(-n // span) <= 28
        assert len(plan_for(n, k, 1)) == 4
    torch.manual_seed(99)
    weight = torch.randn(64, 256, device="npu", dtype=torch.bfloat16) * 0.1
    with pytest.raises(ValueError):
        stream_linear(torch.randn(33, 256, device="npu", dtype=torch.bfloat16), weight)
    empty = stream_linear(torch.zeros(0, 256, device="npu", dtype=torch.bfloat16), weight)
    assert empty.shape == (0, 64)
    got = stream_linear(torch.randn(3, 256, device="npu", dtype=torch.bfloat16), weight)
    assert got.shape == (3, 64)
