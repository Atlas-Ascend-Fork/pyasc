# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Exercise the scheduler hooks on CPU without importing a vLLM runtime."""
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace as State

import pytest

from adapters.vllm_plugin.serve import serve_command


class AsyncStub:

    def __init__(self, options, prefix=False):
        self.vllm_config = State(additional_config=options)
        self.cache_config = State(enable_prefix_caching=prefix)
        self.scheduler_config = State(max_num_seqs=32)
        self.max_num_scheduled_tokens = 4608
        self.requests = {}
        self.running = []
        self.waiting = []
        self.output = State(total_num_scheduled_tokens=0, num_scheduled_tokens={}, scheduled_new_reqs=[])

    def schedule(self):
        self.seen_budget = self.max_num_scheduled_tokens
        return self.output

    def has_requests(self):
        return bool(self.waiting or self.running)

    def update_from_output(self, scheduler_output, model_runner_output):
        return model_runner_output


@pytest.fixture
def scheduler_cls(monkeypatch):
    # Load a private copy so other tests can still use their real AsyncScheduler.
    monkeypatch.setitem(sys.modules, "vllm.v1.core.sched.async_scheduler", State(AsyncScheduler=AsyncStub))
    source = Path(__file__).resolve().parents[1] / "adapters/vllm_plugin/whole_prompt_scheduler.py"
    spec = importlib.util.spec_from_file_location("_whole_prompt_scheduler", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.WholePromptScheduler


BALANCED = {"pyasc_pure_ttft_policy": "balanced"}


def request(prompt=1024, generated=0, pending=0, computed=0):
    return State(num_prompt_tokens=prompt, num_computed_tokens=computed, num_output_tokens=generated,
                 num_output_placeholders=pending, num_tokens_with_spec=prompt + generated, has_encoder_inputs=False,
                 max_tokens=256)


@pytest.mark.parametrize("options", [{}, {"pyasc_pure_ttft_policy": "default"}])
@pytest.mark.parametrize("lengths,slots,budget", [
    ([1024] * 4, 32, 4608),
    ([1024] * 5, 32, 4096),
    ([4096] * 2, 32, 4096),
    ([4096] * 2, 1, 4608),
    ([6000, 100], 32, 4608),
    ([1024, 4096], 32, 1024),
])
def test_original_budget(scheduler_cls, options, lengths, slots, budget):
    scheduler = scheduler_cls(options)
    scheduler.scheduler_config.max_num_seqs = slots
    scheduler.waiting = [request(n) for n in lengths]
    scheduler.schedule()
    assert scheduler.seen_budget == budget and scheduler.max_num_scheduled_tokens == 4608
    assert scheduler.has_requests() and not scheduler._drain_next


@pytest.mark.parametrize("lengths,budget", [
    ([1024] * 4, 1024),
    ([4096] * 2, 4096),
    ([2048, 1024], 2048),
    ([512, 512, 512], 1024),
    ([768, 512], 768),
    ([6000, 10], 4608),
])
def test_soft_cap_preserves_whole_head_and_decode_rows(scheduler_cls, lengths, budget):
    scheduler = scheduler_cls(BALANCED)
    scheduler.waiting = [request(n) for n in lengths]
    # Two live rows plus a terminal output already in flight.
    scheduler.running = [
        request(generated=4, computed=1027),
        request(generated=4, pending=1, computed=1028),
        request(generated=255, pending=1, computed=1279)
    ]
    scheduler.schedule()
    assert scheduler.seen_budget == min(4608, budget + 2)
    assert scheduler.max_num_scheduled_tokens == 4608


@pytest.mark.parametrize("reason", ["prefix", "resumed", "encoder", "output", "partial", "full"])
def test_unsupported_batches_keep_upstream_budget(scheduler_cls, reason):
    scheduler = scheduler_cls(BALANCED, prefix=reason == "prefix")
    scheduler.waiting = [request(), request()]
    if reason == "resumed":
        scheduler.waiting[0].num_computed_tokens = 256
    if reason == "encoder":
        scheduler.waiting[0].has_encoder_inputs = True
    if reason == "output":
        scheduler.waiting[0].num_output_tokens = 1
    if reason == "partial":
        scheduler.running = [request(computed=512)]
    if reason == "full":
        scheduler.running = [request(computed=1024, generated=1)] * 32
    scheduler.schedule()
    assert scheduler.seen_budget == 4608


@pytest.mark.parametrize("n,waiting,expected", [(1024, 1, 1), (4096, 7, 1), (1024, 8, 1025)])
def test_interleave_one_decode_only_for_small_batches(scheduler_cls, n, waiting, expected):
    scheduler = scheduler_cls(BALANCED)
    scheduler.output = State(total_num_scheduled_tokens=n, num_scheduled_tokens={"a": n}, scheduled_new_reqs=["a"])
    scheduler.schedule()
    scheduler.running = [request(n, pending=1, computed=n)]
    scheduler.waiting = [request(n) for _ in range(waiting)]
    scheduler.output = State(total_num_scheduled_tokens=1, num_scheduled_tokens={"a": 1}, scheduled_new_reqs=[])
    scheduler.schedule()
    assert scheduler.seen_budget == expected
    scheduler.schedule()
    assert scheduler.seen_budget == 1 + n


@pytest.mark.parametrize("options,prefix,drain", [(BALANCED, False, True), (BALANCED, True, False), ({}, False, False)])
def test_drain_only_the_step_after_a_terminal_submission(scheduler_cls, options, prefix, drain):
    scheduler = scheduler_cls(options, prefix)
    scheduler.requests = {
        "a": request(generated=254, pending=2, computed=1279), "b": request(generated=10, pending=1, computed=1034)
    }
    scheduler.running = list(scheduler.requests.values())
    scheduler.output = State(total_num_scheduled_tokens=2, num_scheduled_tokens={"a": 1, "b": 1}, scheduled_new_reqs=[])
    terminal = scheduler.schedule()
    assert scheduler.has_requests()
    scheduler.output = State(total_num_scheduled_tokens=1, num_scheduled_tokens={"b": 1}, scheduled_new_reqs=[])
    following = scheduler.schedule()
    assert scheduler.has_requests() is not drain
    assert scheduler.update_from_output(terminal, 1) == 1
    assert scheduler.has_requests() is not drain
    assert scheduler.update_from_output(following, 2) == 2
    assert scheduler.has_requests()
    scheduler.schedule()
    assert scheduler.has_requests()


def test_no_gate_on_empty_step_or_single_request(scheduler_cls):
    scheduler = scheduler_cls(BALANCED)
    scheduler.running = [request(generated=255, pending=1, computed=1279)]
    scheduler.output = State(total_num_scheduled_tokens=1, num_scheduled_tokens={"a": 1}, scheduled_new_reqs=[])
    scheduler.schedule()
    assert not scheduler._drain_next
    scheduler._drain_next = True
    scheduler.output = State(total_num_scheduled_tokens=0, num_scheduled_tokens={}, scheduled_new_reqs=[])
    scheduler.schedule()
    assert scheduler.has_requests() and not scheduler._drain_next


def test_restores_budget_on_exception(scheduler_cls, monkeypatch):
    scheduler = scheduler_cls(BALANCED)
    scheduler.waiting = [request()] * 4

    def fail(self):
        assert self.max_num_scheduled_tokens == 1024
        raise ArithmeticError

    monkeypatch.setattr(AsyncStub, "schedule", fail)
    with pytest.raises(ArithmeticError):
        scheduler.schedule()
    assert scheduler.max_num_scheduled_tokens == 4608 and scheduler.has_requests()


def test_opt_in_via_serve(scheduler_cls):
    args, _ = serve_command(["model", "--additional-config", json.dumps(BALANCED)], [], environ={})
    options = json.loads(args[args.index("--additional-config") + 1])
    assert options["ascend_compilation_config"] == {"fuse_qknorm_rope": False}
    assert scheduler_cls(options)._balanced
    with pytest.raises(ValueError, match="pyasc_pure_ttft_policy"):
        scheduler_cls({"pyasc_pure_ttft_policy": True})
