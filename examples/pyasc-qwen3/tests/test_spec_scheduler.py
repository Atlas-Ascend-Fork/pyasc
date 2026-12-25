# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
from types import SimpleNamespace

import pytest
from vllm.v1.core.sched.scheduler import Scheduler

from adapters.vllm_plugin.spec_scheduler import QwenSpecScheduler


class Waiting(list):

    def peek_request(self):
        return self[0]


def test_optional_draft_reserves_one_remaining_target_token(monkeypatch):
    scheduler = object.__new__(QwenSpecScheduler)
    request = SimpleNamespace(max_tokens=12, num_output_tokens=10, spec_token_ids=[3, 4, 5])
    scheduler.requests = {"a": request}
    drafts = SimpleNamespace(req_ids=["a", "finished"])
    monkeypatch.setattr(Scheduler, "update_draft_token_ids", lambda self, draft: None)
    monkeypatch.delenv("PYASC_CAUSAL_DRAFT", raising=False)
    scheduler.update_draft_token_ids(drafts)
    assert request.spec_token_ids == [3, 4, 5]
    monkeypatch.setenv("PYASC_CAUSAL_DRAFT", "/draft")
    scheduler.update_draft_token_ids(drafts)
    assert request.spec_token_ids == [3]
    request.num_output_tokens = 11
    scheduler.update_draft_token_ids(drafts)
    assert request.spec_token_ids == []


@pytest.mark.parametrize(("budget", "prompt", "expected"), [(4608, 4096, 4129), (4128, 4096, 3105), (4130, 4097, 4130)])
def test_mixed_prefill_reserves_all_live_verification_rows(monkeypatch, budget, prompt, expected):
    scheduler = object.__new__(QwenSpecScheduler)
    scheduler.max_num_scheduled_tokens = budget
    scheduler.max_model_len = 4608
    scheduler.scheduler_config = SimpleNamespace(max_num_seqs=32)
    # Three running requests each have one current token plus ten draft positions.
    decode = SimpleNamespace(num_prompt_tokens=1024, num_computed_tokens=1040, num_tokens_with_spec=1051)
    scheduler.running = [decode] * 3
    scheduler.waiting = Waiting([SimpleNamespace(num_prompt_tokens=prompt, num_computed_tokens=0)])
    monkeypatch.setattr(Scheduler, "schedule", lambda self: self.max_num_scheduled_tokens)
    assert scheduler.schedule() == expected
    assert scheduler.max_num_scheduled_tokens == budget


def test_long_prompt_without_active_decodes_uses_4096_chunks(monkeypatch):
    scheduler = object.__new__(QwenSpecScheduler)
    scheduler.max_num_scheduled_tokens = 4608
    scheduler.max_model_len = 40960
    scheduler.scheduler_config = SimpleNamespace(max_num_seqs=32)
    scheduler.running = []
    scheduler.waiting = Waiting([SimpleNamespace(num_prompt_tokens=32768, num_computed_tokens=0)])
    monkeypatch.setattr(Scheduler, "schedule", lambda self: self.max_num_scheduled_tokens)
    assert scheduler.schedule() == 4096
    assert scheduler.max_num_scheduled_tokens == 4608


@pytest.mark.parametrize("prompt", [0, 1024, 4096])
def test_320_rows_only_clip_draft_tails_when_admitting_a_prompt(monkeypatch, prompt):

    class Decode:
        num_prompt_tokens = 1024
        num_computed_tokens = 1090

        def __init__(self, width):
            self.spec_token_ids = list(range(width - 1))

        @property
        def num_tokens_with_spec(self):
            return self.num_computed_tokens + 1 + len(self.spec_token_ids)

    widths = [2, 2, 1, 2, 9, 4, 1, 32, 1, 1, 4, 4, 1, 2, 4, 4, 20, 32, 32, 4, 20, 4, 32, 32, 9, 4, 32, 20, 1, 4]
    scheduler = object.__new__(QwenSpecScheduler)
    scheduler.max_num_scheduled_tokens = 4608
    scheduler.max_model_len = 40960
    scheduler.scheduler_config = SimpleNamespace(max_num_seqs=32)
    scheduler.running = [Decode(n) for n in widths]
    scheduler.waiting = Waiting([SimpleNamespace(num_prompt_tokens=prompt, num_computed_tokens=0)] if prompt else [])
    monkeypatch.setattr(Scheduler, "schedule", lambda self: self.max_num_scheduled_tokens)
    assert scheduler.schedule() == (prompt + 256 if prompt else 4608)
    assert scheduler.max_num_scheduled_tokens == 4608
    assert sum(len(r.spec_token_ids) + 1 for r in scheduler.running) == (256 if prompt else 320)
    for r, width in zip(scheduler.running, widths):
        assert len(r.spec_token_ids) < width
        assert r.spec_token_ids == list(range(len(r.spec_token_ids)))
