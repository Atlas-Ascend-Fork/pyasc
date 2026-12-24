# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
from types import SimpleNamespace

import pytest

from adapters.vllm_plugin.scheduler import QwenScheduler


@pytest.mark.parametrize("batch,prompt,scheduled,computed,generated,pending,new,resumed,drain", [
    (1, 1024, 1, 1024, 1, 1, False, False, True),
    (4, 1024, 1, 1024, 100, 2, False, False, False),
    (4, 1024, 1, 1024, 4, 1, False, False, True),
    (4, 1024, 1, 1024, 247, 1, False, False, True),
    (4, 1024, 1, 1024, 246, 1, False, False, False),
    (4, 1024, 1, 1023, 0, 0, False, False, True),
    (8, 1024, 1, 1024, 10, 1, True, False, True),
    (8, 1024, 1, 1024, 10, 1, False, True, True),
    (8, 4096, 2048, 0, 0, 0, False, False, True),
    (8, 4096, 1, 4096, 2, 1, False, False, True),
    (8, 4096, 1, 4096, 4, 1, False, False, False),
    (8, 4096, 1, 4096, 247, 1, False, False, True),
    (8, 4096, 1, 4096, 246, 1, False, False, False),
    (32, 1024, 1, 1024, 3, 2, False, False, False),
])
def test_drain_policy(batch, prompt, scheduled, computed, generated, pending, new, resumed, drain):
    scheduler = object.__new__(QwenScheduler)
    request = SimpleNamespace(num_prompt_tokens=prompt, num_output_tokens=generated, max_tokens=256,
                              num_output_placeholders=pending)
    ids = [str(i) for i in range(batch)]
    scheduler.requests = dict.fromkeys(ids, request)
    scheduler.running = list(scheduler.requests.values())
    cached = SimpleNamespace(req_ids=ids, num_computed_tokens=[computed] * batch,
                             resumed_req_ids={ids[0]} if resumed else set())
    output = SimpleNamespace(num_scheduled_tokens=dict.fromkeys(ids, scheduled),
                             scheduled_new_reqs=[request] if new else [], scheduled_cached_reqs=cached)
    assert scheduler._should_drain(output) == drain
