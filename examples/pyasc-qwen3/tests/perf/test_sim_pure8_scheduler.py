# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""CPU checks for closed-loop admission, completion and mixed-graph coverage."""
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace as State

import pytest

import sim_pure8_scheduler as sim


@pytest.mark.parametrize("n,out", [(1024, 256), (4096, 128)])
def test_single_lane_includes_first_token_in_output_count(n, out):
    timings = sim.Timings()
    expected = 3.5 + timings.step_ms(n, 1, 0)
    for policy in (sim.DEFAULT, sim.BALANCED):
        result = sim.simulate(1, n, out, policy)
        assert result.latencies == pytest.approx([expected] * 4)
        assert result.out_tok_s == pytest.approx(out * 1000 / (expected + (out - 1) * timings.step_ms(n, 0, 1)))


def test_first_burst_and_closed_loop_refills():
    burst = sim.simulate(8, 1024, 256, waves=1)
    full = sim.simulate(8, 1024, 256)
    assert len(full.latencies) == 32
    assert full.latencies[:8] == burst.latencies
    # One admission before the other clients arrive, one queued decode,
    # then groups of four and three. Later waves do not restart at t=0.
    assert burst.shapes == {(0, 1, 1024), (16, 4, 1024), (16, 3, 1024)}
    assert burst.latencies[1] == pytest.approx(107.5 + 21.45 + 364.033 - 0.45)
    assert full.latencies[8] < full.latencies[9] < full.latencies[13]
    assert sim.simulate(8, 4096, 128, sim.Policy(1024)) == sim.simulate(8, 4096, 128)


def test_frozen_workloads_share_one_model():
    before = sim.replay(sim.DEFAULT, sim.Timings())
    after = sim.replay(sim.BALANCED, sim.Timings())
    assert len(before) == len(after) == 11
    for name, (c, _, _) in sim.CASES.items():
        assert len(after[name].latencies) == c * 4
        assert after[name].ttft_ms <= before[name].ttft_ms
        assert after[name].out_tok_s >= 0.99 * before[name].out_tok_s
        if c > 1:
            assert after[name].ttft_ms < 0.7 * before[name].ttft_ms
    assert before["code/c32_in1024_out256"] == before["seed17/c32_in1024_out256"]


@pytest.mark.parametrize("attention", ["baseline", "paged_v2", "paged_auto"])
def test_warm_mixed_covers_replayed_shapes(monkeypatch, attention):
    # Exercise the actual warmup loops, shape guards, cache keys and capacity
    # with CPU tensors. No model, hardware or vLLM installation required.
    import torch

    @dataclass
    class Context:
        attn_metadata: dict
        skip_compiled: bool = False

    base = State(block_tables=torch.zeros((1, 320), dtype=torch.int32), slot_mapping=torch.zeros(1))
    stack = [Context({"layer": base})]

    @contextmanager
    def override(ctx):
        stack.append(ctx)
        try:
            yield
        finally:
            stack.pop()

    monkeypatch.setitem(sys.modules, "vllm.forward_context",
                        State(get_forward_context=lambda: stack[-1], override_forward_context=override))
    monkeypatch.setitem(sys.modules, "adapters.vllm_plugin.verification_graph", State(_fill_verify_groups=None))
    monkeypatch.setattr(
        torch, "npu",
        State(is_current_stream_capturing=lambda: False, NPUGraph=object, graph_pool_handle=object,
              graph=lambda *a, **kw: nullcontext()), raising=False)

    def load(name):
        file = Path(__file__).resolve().parents[2] / "adapters/vllm_plugin" / f"{name}.py"
        spec = importlib.util.spec_from_file_location(f"adapters.vllm_plugin._test_{name}", file)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    # CPU-only PyTorch has no pinned allocator. Keep the real ragged plans.
    tensor = torch.tensor
    monkeypatch.setattr(torch, "tensor", lambda *a, pin_memory=False, **kw: tensor(*a, **kw))
    prefill = load("prefill_graph")
    ragged = load("ragged_graph")
    prefill.PREFILL_ATTN = ragged.PREFILL_ATTN = attention
    graphs = prefill.PrefillGraphs()
    model = State(model=State(forward=lambda ids, *_: ids[:, None]), prefill_graphs=graphs,
                  ragged_graphs=ragged.RaggedGraphs())
    config = State(scheduler_config=State(max_num_seqs=32, max_num_batched_tokens=4608),
                   model_config=State(max_model_len=40960))
    runner = State(vllm_config=config, get_model=lambda: model, _model_forward=lambda *_: None)
    runner._dummy_run = lambda n, **kw: runner._model_forward(n, torch.zeros(n), torch.zeros(n))
    load("warm_mixed").warm_mixed_graphs(runner)
    assert len(graphs.entries) == (27 if attention == "paged_auto" else 24) <= graphs.capacity
    if attention == "paged_auto":
        assert all((d, 1, 1024, 0, 320, "dense") in graphs.entries for d in (0, 16, 32))
    assert len(model.ragged_graphs.entries) == 18
    for policy in (sim.DEFAULT, sim.BALANCED, sim.Policy(2048), sim.Policy(3072)):
        for c, n, out in sim.SHAPES:
            for bucket, p, length in sim.simulate(c, n, out, policy).shapes:
                assert (bucket, p, length, 0, 320) in graphs.entries
