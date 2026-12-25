# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
import json
from types import SimpleNamespace

import pytest

from adapters.vllm_plugin.serve import configure_vllm_version, serve_command


def test_editable_abi_selection_respects_explicit_version(monkeypatch):
    import os

    monkeypatch.delenv("VLLM_VERSION", raising=False)
    monkeypatch.setattr("importlib.metadata.version", lambda name: "0.23.1+empty")
    configure_vllm_version()
    assert "VLLM_VERSION" not in os.environ
    monkeypatch.setattr("importlib.metadata.version", lambda name: "0.23.0+empty")
    configure_vllm_version()
    assert os.environ["VLLM_VERSION"] == "0.23.0"
    monkeypatch.setenv("VLLM_VERSION", "custom")
    configure_vllm_version()
    assert os.environ["VLLM_VERSION"] == "custom"


def option(args, name):
    return args[args.index(name) + 1]


def test_no_spec_keeps_whole_prompt_async():
    args, draft = serve_command(["model"], [], environ={})
    assert draft is None
    assert "--speculative-config" not in args and "--async-scheduling" in args
    assert option(args, "--scheduler-cls").endswith(".WholePromptScheduler")
    assert option(args, "--max-model-len") == "40960"
    assert option(args, "--max-num-batched-tokens") == "4608"


@pytest.mark.parametrize("opts", [
    ["--speculative-config", '{"method":"ngram"}'],
    ['--speculative-config={"method":"ngram"}'],
])
def test_spec_selects_paged_verification(opts):
    args, draft = serve_command(["model", *opts], [], environ={})
    assert draft is None
    assert option(args, "--scheduler-cls").endswith(".QwenSpecScheduler")
    assert "--no-async-scheduling" in args and "--enforce-eager" in args
    assert json.loads(option(args, "--speculative-config")) == {
        "method": "ngram", "num_speculative_tokens": 63, "prompt_lookup_min": 1, "prompt_lookup_max": 4
    }
    assert json.loads(option(args, "--additional-config"))["pyasc_adaptive_drafts"]


def test_explicit_window_is_preserved():
    args, draft = serve_command(["model", "--speculative-config", '{"method":"ngram","num_speculative_tokens":15}'], [],
                                environ={})
    assert json.loads(option(args, "--speculative-config"))["num_speculative_tokens"] == 15


def test_draft_checkpoint_is_an_explicit_hybrid_option():
    args, draft = serve_command(
        ["model", "--speculative-config", '{"method":"ngram"}', "--pyasc-causal-draft", "draft"], [], environ={})
    assert draft == "draft" and "--pyasc-causal-draft" not in args
    with pytest.raises(SystemExit):
        serve_command(["model", "--pyasc-causal-draft", "draft"], [], environ={})


@pytest.mark.parametrize(("spec", "path", "expected"), [
    (None, "draft", False),
    ("ngram", None, False),
    ("ngram", "draft", True),
])
def test_loads_small_weights_only_for_explicit_hybrid(monkeypatch, spec, path, expected):
    from adapters.vllm_plugin import causal_draft, worker

    sentinel = object()
    monkeypatch.setattr(worker.NPUWorker, "load_model", lambda self: 73)
    monkeypatch.setattr(causal_draft, "QwenCausalDraft", lambda checkpoint: sentinel)
    monkeypatch.setattr(worker.torch.npu, "memory_allocated", lambda: 0)
    if path:
        monkeypatch.setenv("PYASC_CAUSAL_DRAFT", path)
    else:
        monkeypatch.delenv("PYASC_CAUSAL_DRAFT", raising=False)
    instance = object.__new__(worker.PyAscWorker)
    instance.vllm_config = SimpleNamespace(speculative_config=spec)
    instance.model_runner = SimpleNamespace(drafter=SimpleNamespace(small_draft=None))
    assert instance.load_model() == 73
    assert (instance.model_runner.drafter.small_draft is sentinel) == expected
