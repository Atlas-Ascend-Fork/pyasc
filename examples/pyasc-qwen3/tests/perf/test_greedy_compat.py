# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
import copy
import hashlib
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import greedy_compat


def test_capture_rejects_self_consistent_replacement(tmp_path):
    dataset = tmp_path / "prompts.json"
    cases = {"c1_in1024_out256": ["replacement"]}
    digest = hashlib.sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest()
    dataset.write_text(json.dumps(dict(cases=cases, dataset_sha256=digest, seed=17)))
    with pytest.raises(ValueError, match="verified seed-17"):
        greedy_compat.capture(SimpleNamespace(dataset=dataset, output=tmp_path / "out"))
    assert not (tmp_path / "out").exists()


def test_compare_counts_positions_after_first_difference():
    reference = [dict(index=i, prompt_ids=[12], ids=[1, 2, 3, 4]) for i in range(4)]
    candidate = copy.deepcopy(reference)
    candidate[2]["ids"] = [1, 7, 3, 8]
    result = greedy_compat.compare_case(reference, candidate, (1, 1, 4))
    assert result["equal_requests"] == 3 and result["equal_positions"] == 14
    mismatch, = result["differences"]
    assert (mismatch["index"], mismatch["output_index"]) == (2, 1)
    candidate[2]["ids"].pop()
    with pytest.raises(ValueError, match="length"):
        greedy_compat.compare_case(reference, candidate, (1, 1, 4))


@pytest.mark.parametrize("finish,terminated,ok", [("length", True, True), ("stop", True, False),
                                                  ("length", False, False)])
def test_stream_collects_multi_token_events(monkeypatch, finish, terminated, ok):
    blocks = [
        dict(text="", index=0, prompt_token_ids=[11], token_ids=[7, 8]),
        dict(text="x", index=0, token_ids=[9], finish_reason=finish)
    ]
    stream = b"".join(b"data: " + json.dumps(dict(id="r", choices=[item])).encode() + b"\n\n" for item in blocks)
    if terminated:
        stream += b"data: [DONE]\n"
    monkeypatch.setattr(greedy_compat, "urlopen", lambda *a, **kw: io.BytesIO(stream))
    args = ("http://localhost", "model", [11], 1, 3, "r")
    if ok:
        result = greedy_compat.capture_request(*args)
        assert result["ids"] == [7, 8, 9]
        assert [n for _, n in result["events"]] == [2, 1]
        assert result["finish_reason"] == "length" and result["stream_done"]
    else:
        with pytest.raises(ValueError, match="incomplete"):
            greedy_compat.capture_request(*args)
