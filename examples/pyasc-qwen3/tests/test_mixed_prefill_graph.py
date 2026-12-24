# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
from contextlib import contextmanager
from dataclasses import dataclass
from types import SimpleNamespace

import torch
import torch_npu  # noqa: F401
from adapters.vllm_plugin import prefill_graph


@dataclass
class Context:
    attn_metadata: dict
    skip_compiled: bool = False


def test_ragged_decode_owners_and_short_prompt_change_on_graph_replay(monkeypatch):
    contexts = []
    monkeypatch.setattr(prefill_graph, "get_forward_context", lambda: contexts[-1])

    @contextmanager
    def override(ctx):
        contexts.append(ctx)
        try:
            yield
        finally:
            contexts.pop()

    monkeypatch.setattr(prefill_graph, "override_forward_context", override)
    graphs = prefill_graph.PrefillGraphs(speculative=True)

    def forward(ids, positions, *_):
        meta = contexts[-1].attn_metadata["layer"]
        first_page = meta.block_tables[:, 0].long()
        pages = torch.cat((first_page[:meta.num_decodes], first_page[-1:].expand(meta.max_query_len)))
        return torch.stack((ids, positions, meta.slot_mapping, pages), dim=-1)

    model = SimpleNamespace(forward=forward)
    for widths, prompt, offset in (([7, 3], 55, 17), ([2, 1, 3], 21, 103)):
        rows = sum(widths) + prompt
        ids = torch.arange(offset, rows + offset, device="npu")
        positions = ids + 4
        slots = ids + 500
        lengths = torch.tensor([*widths, prompt]).cumsum(0).tolist()
        pages = torch.arange(offset, offset + len(widths) + 1, device="npu", dtype=torch.int32)
        table = pages[:, None]
        meta = SimpleNamespace(num_prefills=1, num_decodes=len(widths), num_decode_tokens=sum(widths),
                               max_query_len=prompt, num_actual_tokens=rows, actual_seq_lengths_q=lengths,
                               seq_lens_list=[57] * len(widths) + [prompt], block_tables=table, slot_mapping=slots,
                               query_start_loc=torch.tensor([0, *lengths], device="npu", dtype=torch.int32))
        with override(Context({"layer": meta})):
            actual = graphs.run(model, ids, positions)
        expected_pages = torch.tensor([p for p, n in enumerate([*widths, prompt], offset) for _ in range(n)],
                                      device="npu")
        assert torch.equal(actual, torch.stack((ids, positions, slots, expected_pages), dim=-1))
        _, buffers, _ = next(iter(graphs.entries.values()))
        assert (buffers[2][sum(widths):16] == -1).all().item()
        assert (buffers[2][16 + prompt:] == -1).all().item()
    assert len(graphs.entries) == 1
