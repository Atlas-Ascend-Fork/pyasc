# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
from types import SimpleNamespace

import pytest
import torch

from adapters.vllm_plugin.lookahead import Lookahead


class FakeGraph:

    def __init__(self):
        self.calls = []

    def run(self, ids, positions, meta, drafts):
        self.calls.append((ids.item(), positions.item(), meta.slot_mapping.item(), tuple(drafts)))
        return torch.tensor([ids.item(), *drafts]).view(-1, 1)


def state():
    runner = SimpleNamespace(_model_forward=None, model_config=SimpleNamespace(max_model_len=4608))
    look = Lookahead(runner)
    graph = FakeGraph()
    look.graphs = {(rows, 36): graph for rows in (2, 3, 7, 16, 32)}
    return look, graph


def step(look, req, token, pos, slot):
    meta = SimpleNamespace(slot_mapping=torch.tensor([slot]), block_tables=torch.empty(1, 36))
    return look.decode(req, torch.tensor([token]), torch.tensor([pos]), meta)


@pytest.mark.parametrize("mismatch", ["none", "token", "position", "slot", "request"])
def test_reuse_requires_request_position_token_and_physical_slot(mismatch):
    look, graph = state()
    req = object()
    for i, token in enumerate([2, 3, 2]):
        result = step(look, req, token, 10 + i, 266 + i)
    assert result.item() == 2 and graph.calls == [(2, 12, 268, (3, 2))]
    result = step(look,
                  object() if mismatch == "request" else req, 7 if mismatch == "token" else 3,
                  17 if mismatch == "position" else 13, 397 if mismatch == "slot" else 269)
    if mismatch == "none":
        assert result.item() == 3 and step(look, req, 2, 14, 270).item() == 2
        assert len(graph.calls) == 1 and not look.pending
    elif mismatch == "slot":
        assert result.item() == 3 and len(graph.calls) == 2
    else:
        assert result is None and not look.pending


def test_second_draft_mismatch_discards_the_stale_hidden_row():
    look, graph = state()
    req = object()
    for pos, tok in enumerate([2, 3, 2, 3]):
        step(look, req, tok, pos, pos)
    assert len(graph.calls) == 1 and len(look.pending) == 1
    assert step(look, req, 9, 4, 4) is None and not look.pending


@pytest.mark.parametrize("last,drafts", [(126, (3, )), (127, ()), (4606, (3, )), (4607, ())])
def test_no_future_write_crosses_a_page_or_context(last, drafts):
    look, graph = state()
    req = object()
    for i, tok in enumerate([2, 3, 2]):
        step(look, req, tok, last - 2 + i, last - 2 + i)
    assert [x[3] for x in graph.calls] == ([drafts] if drafts else [])


def test_sustained_hits_expand_verification_and_rejection_resets_it():
    look, graph = state()
    req = object()
    for pos in range(67):
        result = step(look, req, 1 + pos % 2, pos, pos + 256)
        if result is not None:
            assert result.item() == 1 + pos % 2
    assert {len(call[3]) for call in graph.calls} >= {2, 6, 31}
    assert look.pending
    assert step(look, req, 9, 67, 323) is None
    assert look.accepted == 0 and not look.pending


def test_warm_verification_respects_page_boundary():
    look, graph = state()
    req = object()
    for pos in range(72, 135):
        step(look, req, 1 + pos % 2, pos, pos + 256)
    for _, pos, slot, drafts in graph.calls:
        assert slot // 128 == (slot + len(drafts)) // 128
        assert pos // 128 == (pos + len(drafts)) // 128
