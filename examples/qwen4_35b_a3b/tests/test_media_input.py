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
from asc.runtime import config

from qwen4_35b_a3b.model.multimodal import media_spans
from qwen4_35b_a3b.kernels.vision.media_input import gather_media


def test_media_spans():
    layout = media_spans([[0, 0, 1, 1, 0, 2, 2, 0, 2, 2, 0], [0] * 11], [[0] + [1] * 10, [1] * 11], [[1, 2, 4]],
                         [[2, 4, 2]], 2)
    spans, deltas, totals = layout
    assert totals == {1: 2, 2: 4} and deltas == [0, 0]
    assert [(r.first, r.source) for r in spans if r.kind == 2] == [(5, 0), (8, 2)]
    assert media_spans([[1, 0]], [[1, 1]], [[1, 4, 4]], [], 2) is None


@pytest.mark.parametrize("padding", [True, False])
def test_media_embeddings_and_angles(padding):
    config.set_platform(config.Backend.NPU, device_id=0)
    types = [[0] * 3 + [1] * 6 + [0] * 2, [0] * 4 + [2] * 6 + [0]]
    mask = [[int(not padding)] + [1] * 10, [1] * 11]
    spans, deltas, _ = media_spans(types, mask, [[1, 4, 6]], [[1, 6, 4]], 2)
    assert deltas == [-3, -3]
    device = "npu"
    weight = torch.randn(64, 2048, dtype=torch.bfloat16, device=device)
    table = torch.randn(32, 128, device=device, dtype=weight.dtype)
    text = SimpleNamespace(embed_tokens=SimpleNamespace(weight=weight), pyasc_text_rope=table,
                           rotary_emb=SimpleNamespace(mrope_section=[11, 11, 10]))
    tokens = torch.randint(0, 64, (2, 11), device=device)
    features = {kind: torch.randn(6, 2048, dtype=weight.dtype, device=device) for kind in (1, 2)}
    hidden, (cos, sin) = gather_media(text, tokens, features, spans)
    ple = torch.empty_like(tokens)
    gather_media(text, tokens, features, spans, ple, 11)
    expected_ids = tokens.masked_fill(tokens.new_tensor(mask) == 0, 11)
    torch.testing.assert_close(ple, expected_ids, rtol=0, atol=0)
    pieces = {kind: value.split((2, 1, 3)) for kind, value in features.items()}
    torch.testing.assert_close(gather_media(text, tokens, pieces, spans), (hidden, (cos, sin)), rtol=0, atol=0)
    expected = weight[tokens]
    expected[0, 3:9], expected[1, 4:10] = features[1], features[2]
    torch.testing.assert_close(hidden, expected.repeat(1, 1, 4), rtol=0, atol=0)
    ref = torch.empty(2, 11, 128, dtype=weight.dtype)
    cpu = table.cpu()
    for s in spans:
        for i in range(s.count):
            pos = [s.position + i] * 3 if s.kind == 0 else [0] * 3
            if s.kind > 0:
                pos = [s.position, s.position + i // s.width, s.position + i % s.width]
            for j in range(128):
                axis = (j % 32) % 3
                ref[s.batch, s.first + i, j] = cpu[pos[axis], j]
    torch.testing.assert_close(torch.cat((cos, sin), -1).cpu(), ref, rtol=0, atol=0)
