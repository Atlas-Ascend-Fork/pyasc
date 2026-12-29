# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Pipeline tests through the registered TE passes. No device required."""
import json
from types import SimpleNamespace

import pytest

from asc.experimental import te
from asc.experimental.te._te_trace import lower_te_to_emitasc, trace_te_module
from asc.experimental.te.pipeline import validate_launch


def program(x, w, v, out, n, rows, f, g, normalize, shared, scale, divide, extra_reader):
    score = (te.tile_input(x) @ te.tile_input(w, shared=shared).T) * scale
    if not shared:
        score = score.causal()
    if extra_reader:
        extra = score.silu() @ te.tile_input(v, shared=shared)
        te.pipeline_store(out, extra, n, rows, f, g)
    h = score.softmax() if normalize else score.silu()
    y = h @ te.tile_input(v, shared=shared)
    te.pipeline_store(out, y.divide_by_length() if divide else y, n, rows, f, g)


def lower(mode="events", ring=3, normalize=True, shared=False, scale=0.25, divide=False, dtype="bf16",
          extra_reader=False):
    opts = SimpleNamespace(te_schedule=mode, te_noalias=True, auto_sync=False, te_ring_pages=ring)
    trace = trace_te_module(
        program, [dtype] * 4 + ["i32"] * 4, constexprs=dict(normalize=normalize, shared=shared, scale=scale,
                                                            divide=divide, extra_reader=extra_reader))
    try:
        trace.finalize()
        module = trace.module
        ir = str(module)
        lower_te_to_emitasc(module, target="3510", options=opts)
        assert module.verify()
        return json.loads(module.op.get_str_attr("asc.te_pipeline_plan")), ir, str(module)
    finally:
        trace.close()


@pytest.mark.parametrize("ring", [3, 4])
@pytest.mark.parametrize("online,shared,divide", [(True, False, False), (False, False, True), (False, True, False),
                                                  (False, False, False)])
def test_native_progress(ring, online, shared, divide):
    plan, ir, text = lower("events+sink", ring, online, shared, divide=divide)
    assert ir.count("te.tile_contract") == 2 and "te.pipeline_store" in ir
    assert "te.pipeline_store(" not in text and "te.tile_contract" not in text
    assert "ascendc.if_aic" in text and "ascendc.if_aiv" in text
    assert text.count("scf.for") >= 4 and text.count("pytile::product") == 2
    assert "asc_sync_intra_wait" in text and "asc_sync_intra_arrive" in text
    assert plan["wait"] == [0, int(ring == 3)] and plan["ub"] <= 248 * 1024
    for f in range(4):
        for g in range(4):
            s = ring // 2
            ok = f < s + 2
            if online or divide:
                ok = ok and g < 3 and f <= g + s and g <= f + 1
            else:
                ok = ok and g == 0
            assert bool(plan["legal"] & (1 << (4 * f + g))) == ok


def test_ownership_and_scale():
    a, ir, early = lower()
    b, ir2, late = lower("events+sink+reuse")
    assert ir == ir2 and a["wait"] == [0, 0] and b["wait"] == [0, 1]
    assert early != late and b["life"] == [1, 0, 0]
    assert lower(scale=0.125)[2] != early
    for tag, life in [("", [1, 0, 0]), ("+share_first", [1, 2, 0]), ("+share_second", [1, 0, 2]),
                      ("+share_first+share_second", [1, 2, 2])]:
        p, _, _ = lower("events+reuse+pair" + tag, 4, False, True)
        assert p["life"] == life and p["o"] == 0
    with pytest.raises(ValueError, match="illegal issue"):
        validate_launch(a, (None, ) * 4 + (22, 5, 2, 0), 32)


@pytest.mark.parametrize("kwargs", [
    dict(mode="events+pair"),
    dict(mode="events+share_first"),
    dict(ring=2),
    dict(dtype="f16"),
    dict(mode="serial"),
    dict(extra_reader=True),
    dict(normalize=True, shared=True),
    dict(divide=True),
])
def test_rejected_descriptors(kwargs):
    with pytest.raises((ValueError, RuntimeError)):
        lower(**kwargs)
