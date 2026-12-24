# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
import numpy as np

from adapters.vllm_plugin.ngram import continuation


def test_unmatched_history_and_boundaries():
    history = np.array([3, 8, 13, 21], dtype=np.int32)
    assert not len(continuation(history, 1, 4, 12))
    repeated = np.array([1, 2] * 12, dtype=np.int32)
    assert not len(continuation(repeated, 1, 4, 0))
    assert continuation(repeated, 1, 4, 5).tolist() == [1, 2, 1, 2, 1]


def test_short_match_limits_work_and_favors_recent_continuation():
    history = np.array([2, 7, 1, 2, 9, 8, 2], dtype=np.int32)
    assert continuation(history, 1, 4, 8).tolist() == [9]
    assert not len(continuation(history, 2, 4, 8))


def test_batch_draft_budget_respects_context_and_skips_ineligible_rows():
    from types import SimpleNamespace

    from adapters.vllm_plugin.ngram import AdaptiveNgramProposer

    proposer = SimpleNamespace(k=15, min_n=1, max_n=4, max_model_len=40, wide_draft_max_reqs=4)
    histories = np.tile(np.array([1, 2] * 20, dtype=np.int32), (5, 1))
    sizes = np.array([24, 39, 40, 24, 24])
    small = AdaptiveNgramProposer.batch_propose(proposer, 4, [0, 1, 2], sizes, histories)
    assert [len(draft) for draft in small] == [15, 1, 0, 0]
    larger = AdaptiveNgramProposer.batch_propose(proposer, 5, [0, 3], sizes, histories)
    assert [len(draft) for draft in larger] == [12, 0, 0, 12, 0]
    proposer.wide_draft_max_reqs = 5
    widened = AdaptiveNgramProposer.batch_propose(proposer, 5, [0, 1, 2, 3], sizes, histories)
    assert [len(draft) for draft in widened] == [15, 1, 0, 15, 0]
    capped = AdaptiveNgramProposer.batch_propose(proposer, 5, [0], sizes, histories, num_speculative_tokens=3)
    assert [len(draft) for draft in capped] == [3, 0, 0, 0, 0]


def test_wide_window_allocates_only_available_verification_rows():
    from types import SimpleNamespace
    from adapters.vllm_plugin.ngram import AdaptiveNgramProposer

    policy = SimpleNamespace(k=63, min_n=1, max_n=4, max_model_len=256, wide_draft_max_reqs=16)
    histories = np.tile(np.array([3, 7] * 32, dtype=np.int32), (32, 1))
    sizes = np.full(32, 64)
    propose = AdaptiveNgramProposer.batch_propose
    assert len(propose(policy, 1, [0], sizes, histories)[0]) == 63
    assert [len(d) for d in propose(policy, 2, [0], sizes, histories)] == [31, 0]
    assert [len(d) for d in propose(policy, 32, range(32), sizes, histories)] == [15] * 32
    assert len(propose(policy, 1, [0], sizes, histories, num_speculative_tokens=3)[0]) == 3
    policy.max_model_len = 66
    assert len(propose(policy, 1, [0], sizes, histories)[0]) == 2
    policy.k, policy.max_model_len = 31, 256
    assert [len(d) for d in propose(policy, 32, range(32), sizes, histories)] == [12] * 32


def test_synchronous_proposal_does_not_append_committed_tokens_again():
    from types import SimpleNamespace
    from adapters.vllm_plugin.ngram import AdaptiveNgramProposer
    from vllm_ascend.utils import vllm_version_is

    if not vllm_version_is("0.23.0"):
        return
    history = np.array([[1, 2] * 20], dtype=np.int32)
    original = history.copy()
    batch = SimpleNamespace(req_ids=["a"], spec_decode_unsupported_reqs=set(), num_tokens_no_spec=np.array([39]),
                            token_ids_cpu=history)
    proposer = object.__new__(AdaptiveNgramProposer)
    proposer.wide_draft_max_reqs = 4
    proposer.runner = SimpleNamespace(input_batch=batch, use_async_scheduling=False)
    proposer.k, proposer.min_n, proposer.max_n, proposer.max_model_len = 15, 1, 4, 40
    assert proposer.propose([[2, 1, 2, 1]]) == [[2]]
    np.testing.assert_array_equal(history, original)


def test_causal_draft_skips_shared_requests_and_accepts_reused_ids():
    from types import SimpleNamespace
    from adapters.vllm_plugin.ngram import AdaptiveNgramProposer, vllm_version_is

    if not vllm_version_is("0.23.0"):
        return
    history = np.tile(np.arange(32, dtype=np.int32), (2, 1))
    batch = SimpleNamespace(req_ids=["a", "b"], spec_decode_unsupported_reqs=set(), num_tokens_no_spec=[32, 32],
                            num_prompt_tokens=[16, 16], token_ids_cpu=history,
                            sampling_metadata=SimpleNamespace(all_greedy=True))
    proposer = object.__new__(AdaptiveNgramProposer)
    proposer.wide_draft_max_reqs, proposer.k, proposer.max_model_len = 16, 63, 96
    proposer.min_n, proposer.max_n = 1, 4
    proposer.shared_draft_requests = {}
    proposer.small_draft = SimpleNamespace(depth=6, capacity=2048, propose=lambda *args: [10, 11])
    proposer.runner = SimpleNamespace(input_batch=batch, use_async_scheduling=False,
                                      requests={"a": object(), "b": object()})
    assert proposer.propose([[1], [1]]) == [[], []]
    del proposer.runner.requests["b"]
    batch.req_ids = ["a"]
    assert proposer.propose([[1]]) == [[]]
    proposer.runner.requests["a"] = object()
    assert proposer.propose([[1]]) == [[10, 11]]
    batch.sampling_metadata.all_greedy = False
    assert proposer.propose([[1]]) == [[]]


def test_proposer_initialization_sets_policy_before_base_warmup(monkeypatch):
    from types import SimpleNamespace
    from adapters.vllm_plugin.ngram import AdaptiveNgramProposer, AscendNgramProposer

    observed = []

    def warm(proposer, config, runner):
        observed.append(proposer.wide_draft_max_reqs)

    monkeypatch.setattr(AscendNgramProposer, "__init__", warm)
    for options in ({}, {"pyasc_wide_draft_max_reqs": 16}):
        AdaptiveNgramProposer(SimpleNamespace(additional_config=options), None)
    assert observed == [4, 16]
