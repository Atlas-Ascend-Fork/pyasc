# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
from types import SimpleNamespace

import pytest

from adapters.vllm_plugin.verification_graph import VerificationGraphs


@pytest.mark.parametrize(("enabled", "budget"), [(False, 5), (True, 5), (True, 40)])
def test_warmup_covers_each_reachable_verifier_bucket(enabled, budget):
    cfg = SimpleNamespace(additional_config={"pyasc_single_row_reductions": enabled, "pyasc_adaptive_drafts": True},
                          scheduler_config=SimpleNamespace(max_num_batched_tokens=budget, max_num_seqs=8),
                          speculative_config=SimpleNamespace(num_speculative_tokens=15))
    runner = SimpleNamespace(_model_forward=None, vllm_config=cfg)
    graphs = VerificationGraphs(runner)
    seen = []

    def dummy(rows, *, uniform_decode, force_attention):
        assert uniform_decode and force_attention and graphs.warming
        seen.append((rows, graphs.warming_single_row, graphs.warm_prefills))

    runner._dummy_run = dummy
    graphs.warmup()
    standard = [1, 2, 4, 5] if budget == 5 else [1, 2, 4, 8, 16, 24, 32, 40]
    narrow = [n for n in standard if n <= 32] if enabled else []
    assert seen == ([(n, False, False) for n in standard] + [(n, True, False) for n in narrow] + [(1, False, True)])
    assert not graphs.warming and not graphs.warming_single_row and not graphs.warm_prefills
