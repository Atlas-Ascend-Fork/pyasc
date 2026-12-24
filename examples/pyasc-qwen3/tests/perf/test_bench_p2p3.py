# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""CPU checks for the NPU benchmark's input selection, reference and byte counts."""

from contextlib import nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_p2p3 as bench


@pytest.mark.parametrize("case", ["draft", "all"])
def test_draft_selection_without_cli_flag(monkeypatch, tmp_path, case):
    monkeypatch.delenv("DRAFT_MODEL", raising=False)
    monkeypatch.setattr(bench, "DEFAULT_DRAFT", tmp_path)
    argv = ["--case", case]
    assert not bench.parse_args(argv).draft_model
    (tmp_path / "config.json").touch()
    (tmp_path / "model.safetensors").touch()
    assert bench.parse_args(argv).draft_model == tmp_path
    monkeypatch.setenv("DRAFT_MODEL", "from-env")
    assert bench.parse_args(argv).draft_model == "from-env"
    assert bench.parse_args(argv + ["--draft-model", "from-cli"]).draft_model == "from-cli"


def test_synthetic_pair_shapes_without_allocating_checkpoint(monkeypatch):

    def empty(*shape, **kwargs):
        return torch.empty(*shape, device="meta", dtype=torch.bfloat16)

    draft = type("Draft", (), {"_init_runtime": lambda self, positions, theta: None})
    monkeypatch.setitem(sys.modules, "adapters.vllm_plugin.causal_draft", SimpleNamespace(QwenCausalDraft=draft))
    monkeypatch.setitem(sys.modules, "asc.runtime.launcher", SimpleNamespace(torch_npu_launch_batch=nullcontext))
    monkeypatch.setitem(sys.modules, "kernels.gemm.pack_weight_dsl", SimpleNamespace(pack_weight=lambda x, panel: x))
    monkeypatch.setattr(bench, "rand", empty)
    monkeypatch.setattr(bench, "torch", SimpleNamespace(ones=empty, cat=torch.cat, bfloat16=torch.bfloat16))
    old, new = bench.synthetic_drafts()
    assert old.head is new.head and old.head.shape == (151936, 1024)
    assert len(old.weights) == len(new.weights) == 28
    for a, b in zip(old.weights, new.weights):
        assert a[1].shape == (6144, 1024) and b[1].shape == (4096, 1024)
        assert all(a[i] is b[i] for i in (0, 2, 3, 4, 5, 6, 7))


def test_fp32_reference_follows_nz_pages_and_head_groups():
    rng = torch.Generator().manual_seed(47)
    q = torch.randn(1, 32, 128, generator=rng).bfloat16()
    k, v = torch.randn(2, 2, 8, 8, 128, 16, generator=rng).bfloat16()
    reference = bench.fp32_reference(q, k, v, torch.tensor([[1, 0]]))
    assert reference(0).count_nonzero() == 0
    result = reference(129)
    for h in (0, 3, 4, 17, 31):

        def unpack(cache):
            return cache.flip(0)[:, h // 4].transpose(1, 2).reshape(-1, 128)[:129].float()

        p = (unpack(k) @ q[0, h].float() / 128**0.5).softmax(0)
        torch.testing.assert_close(result[0, h], p @ unpack(v))


@pytest.mark.parametrize("length", [40000, 40960])
def test_kv_bandwidth_counts_payload_and_prefix_separately(length):
    for splits, ordered in ((1, False), (2, False), (4, False), (2, True), (4, True)):
        metrics = bench.kv_metrics(length, splits, ordered, 8, 200)
        assert metrics["kv_bytes"] == length * 4096
        extra = (20 if splits == 2 else 30) * 1024 * 2048 if ordered else 0
        assert metrics["kv_read_bytes"] == length * 4096 + extra
        assert metrics["kv_gb_s"] == round(length * 4096 / 200_000, 3)
        assert metrics["kv_read_gb_s"] == round((length * 4096 + extra) / 200_000, 3)


def test_cold_decode_counts_all_layers_and_includes_serial_control():
    args = bench.parse_args(["--case", "splitk", "--splits", "5", "2", "5"])
    assert args.splits == [1, 5, 2]
    assert 64 in args.buckets
    fast = bench.kv_metrics(40000, 5, False, 8, 8000, layers=36)
    ordered = bench.kv_metrics(40000, 5, True, 8, 8000, layers=36)
    assert fast["kv_gb_s"] == ordered["kv_gb_s"] == 737.28
    assert fast["kv_bytes"] == fast["kv_read_bytes"] == 36 * 40000 * 4096
    assert ordered["kv_read_bytes"] == fast["kv_bytes"] + 36 * 32 * 1024 * 2048


@pytest.mark.parametrize("layout", ["sequential", "permuted"])
def test_cold_page_capacity_and_order(monkeypatch, layout):
    monkeypatch.setattr(torch.Tensor, "npu", lambda self: self, raising=False)
    calls = []
    monkeypatch.setattr(bench, "_cold_graphs", lambda *args: calls.append(args))
    bench.cold_decode(bench.parse_args(["--case", "splitk", "--cold-layout", layout]))
    assert [n for _, lengths, *_ in calls for n in lengths] == [1024, 4096, 16384, 32768, 40000]
    for _, lengths, table, pages, dtype in calls:
        assert 32 <= table.size(1) <= 320 and max(lengths) <= pages * 128
        order = table[0, :pages]
        assert torch.equal(order.sort().values, torch.arange(pages))
        if layout == "sequential":
            assert pages == (lengths[0] + 127) // 128 and dtype == torch.int64
            assert torch.equal(order, torch.arange(pages))
        else:
            assert pages == 320 and dtype == torch.int32
