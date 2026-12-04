# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
import pytest
import torch
import torch.nn.functional as F
from types import SimpleNamespace
from unittest.mock import patch

from verify_wide_projection import error_stats, reduction_probe, verify


def test_bf16_distance_across_zero():
    # Negative tiny values, negative zero and positive values sorted around zero.
    actual = torch.tensor([-32766, -32767, -32768, 1, 2], dtype=torch.int16).view(torch.bfloat16)
    reference = torch.zeros_like(actual)
    stats = error_stats(actual, reference)
    assert (stats["max_ulp"], stats["over_one_ulp"], stats["changed"]) == (2, 2, 4)


def test_bf16_partial_rounding_control():
    x = torch.ones((1, 4096), dtype=torch.bfloat16)
    w = torch.zeros_like(x)
    w[0, 0], w[0, 256], w[0, 512] = 256, 1, -256
    ref = F.linear(x, w)
    result = reduction_probe(x, w, ref, ref)["values"]
    assert result["fp64_sum_once_bf16"] == [[1.0]]
    assert result["round_each_256"] == [[0.0]]


def test_cached_replay_detects_route_changes_with_identical_logits():

    class Gate(torch.nn.Module):

        def forward(self, x):
            scores, ids = x.topk(8, dim=-1)
            return x, scores, ids

    class Layer(torch.nn.Module):

        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(2064, 16, bias=False)
            self.mlp = torch.nn.Module()
            self.mlp.gate = Gate()

        def forward(self, x):
            self.mlp.gate(self.proj(x))
            return x

    class Model(torch.nn.Module):

        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.language_model = torch.nn.Module()
            self.model.language_model.layers = torch.nn.ModuleList([Layer()])
            self.calls = []

        def forward(self, input_ids, cache, **kwargs):
            self.calls.append((input_ids.tolist(), cache))
            x = input_ids.unsqueeze(-1).expand(-1, -1, 2064).bfloat16()
            x = self.model.language_model.layers[0](x)
            logits = x[:, -1:, :16] + torch.arange(16, dtype=x.dtype)
            return SimpleNamespace(cache=(cache or 0) + x.size(1), logits=logits)

    model = Model().bfloat16()
    with torch.no_grad():
        w = model.model.language_model.layers[0].proj.weight
        w.zero_()
        w[:, 0] = torch.arange(16)

    def reverse_scores(x, w):
        return F.linear(x, w).flip([-1])

    for swap, candidate in [(False, F.linear), (True, reverse_scores)]:
        report = []
        model.calls.clear()
        assert verify(model, torch.tensor([[1, 2]]), 1, candidate, report.append) == (not swap)
        assert model.calls[:2] == model.calls[2:]
        assert [cache for _, cache in model.calls[:2]] == [None, 2]
        assert all(row["same_top1"] for row in report if row["kind"] == "logits")
        assert any(row["changed_sets"] for row in report if row["kind"] == "route") == swap

    report = []
    assert not verify(model, torch.tensor([[1, 2]]), 1, reverse_scores, report.append, shape=(16, 2064), phase="decode")
    assert [row["step"] for row in report if row["kind"] == "projection"] == [1]
    assert [row["changed_sets"] for row in report if row["kind"] == "route"] == [0, 1]

    report.clear()
    assert verify(model, torch.tensor([[1, 2]]), 1, reverse_scores, report.append, other_candidate=F.linear)
    assert all(row["order_only"] == 0 for row in report if row["kind"] == "route")
    measured = [row for row in report if row["kind"] == "same_input"]
    assert len(measured) == 2
    assert all(row["other_vs_first"]["changed"] and not row["other_vs_native"]["changed"] for row in measured)

    def swap_leaders(x, w):
        y = F.linear(x, w)
        y[..., -2:] = y[..., -2:].flip([-1])
        return y

    report.clear()
    assert not verify(model, torch.tensor([[1, 2]]), 1, swap_leaders, report.append, exact=True)
    routes = [r for r in report if r["kind"] == "route"]
    assert [r["order_only"] for r in routes] == [2, 1]
    assert all(r["changed_sets"] == 0 for r in routes)


@pytest.mark.parametrize("n,k", [(4, 8192), (256, 8192), (2048, 4096)])
@pytest.mark.parametrize("rows", [1, 17, 128, 129, 1024, 2078, 4096])
def test_split_k_matches_native(n, k, rows):
    from asc.runtime import config
    from projection import _validated_wide_device, wide_projection

    torch.npu.set_device(0)
    config.set_platform(config.Backend.NPU, device_id=0)
    rng = torch.Generator().manual_seed(941)
    x = torch.randn((1, rows, k), generator=rng).bfloat16().npu()
    w = torch.randn((n, k), generator=rng).bfloat16().npu()
    native = F.linear(x, w)
    with patch.object(F, "linear", wraps=F.linear) as fallback:
        actual = wide_projection(x, w)
    if _validated_wide_device(x.device) and not torch.are_deterministic_algorithms_enabled():
        assert fallback.call_count == int(rows == 129)
    torch.testing.assert_close(actual, native, rtol=0, atol=0)


@pytest.mark.parametrize("n,k", [(2048, 4096), (256, 8192), (4, 8192)])
@pytest.mark.parametrize("rows", [1, 17])
@pytest.mark.parametrize("cube_bf16_output", [False, True])
def test_wide_projection_tail_on_npu(n, k, rows, cube_bf16_output):
    from asc.runtime import config
    from projection import projection

    torch.npu.set_device(0)
    config.set_platform(config.Backend.NPU, device_id=0)
    # Exact integer products at both ends of K expose dropped or misaddressed
    # tiles without introducing a tolerance for accumulation-order changes.
    w = torch.zeros(n, k, dtype=torch.bfloat16, device="npu:0")
    w[:, 0] = torch.arange(n, device=w.device) % 7
    w[:, -1] = torch.arange(n, device=w.device) % 11
    x = w.new_zeros((1, rows, k))
    x[0, :, 0] = torch.arange(rows, device=w.device) % 5
    x[0, :, -1] = 2
    expected = F.linear(x, w)
    actual = projection(x, w, cube_bf16_output=cube_bf16_output)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
