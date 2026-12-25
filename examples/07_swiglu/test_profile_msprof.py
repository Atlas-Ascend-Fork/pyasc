# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import importlib.util
from pathlib import Path
import statistics

import pytest

SOURCE = Path(__file__).with_name("profile_msprof.py")


def test_profile_statistics_use_actual_timed_samples(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("profile_msprof", SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    durations = [100.0] * module.WARMUP + [10.0, 20.0, 30.0, 40.0]
    rows = [{"Task Duration(us)": value, "Block Dim": "2"} for value in durations]
    monkeypatch.setattr(module, "run", lambda *args: None)
    monkeypatch.setattr(module, "read_basic", lambda *args: (rows, Path("OpBasicInfo.csv")))
    monkeypatch.setattr(module, "read_pipe", lambda *args: ([], Path("PipeUtilization.csv")))

    row = module.profile_one(Path.cwd(), tmp_path, "bench", "demo", {"stub": "SwiGlu"}, "stub", (1, 2, 4))

    timed = durations[module.WARMUP:]
    assert row["task_avg_us"] == pytest.approx(25.0)
    assert row["task_min_us"] == 10.0
    assert row["task_max_us"] == 40.0
    assert row["task_std_us"] == pytest.approx(statistics.pstdev(timed))
    assert row["used_rows"] == 4
    assert row["matched_rows"] == len(rows)
