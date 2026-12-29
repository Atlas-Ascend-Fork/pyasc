# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host-only tests exercising the registered pass through the production TE lowering."""

import re
from types import SimpleNamespace

import pytest

import asc
from asc.experimental import te
from asc.experimental.te._te_trace import lower_te_to_emitasc, trace_te_module


def _lower(fn, mode="auto", noalias=False, types=("f32", "f32"), **constants):
    trace = trace_te_module(fn, list(types), constexprs=constants)
    try:
        trace.finalize()
        options = SimpleNamespace(te_schedule=mode, te_noalias=noalias, auto_sync=False)
        lower_te_to_emitasc(trace.module, target="3510", options=options)
        assert trace.module.verify()
        return str(trace.module)
    finally:
        trace.close()


def _ops(text):
    return re.findall(r'emitasc.call_opaque "([^"]+)"', text)


def _local(offset):
    return te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.ub, dtype=te.f32, offset=offset),
                          te.make_nd_ext_layout(1, 64))


def _global(ptr):
    return te.make_tensor(te.make_mem_ptr(ptr), te.make_nd_ext_layout(1, 64))


def lifetime(x, y, offset):
    a, b, c = _local(0), _local(offset), _local(1024)
    src = _global(x)
    te.copy(te.CopyGM2UB(), a, src)
    te.add(c, a, a)
    te.mul(c, c, a)
    te.copy(te.CopyGM2UB(), b, _global(y))
    te.copy(te.CopyGM2UB(), a, src)
    te.sub(c, c, a)


@pytest.mark.parametrize("offset,loads", [(0, 3), (224, 3), (256, 2), (512, 2)])
def test_surviving_definition_and_last_reader(offset, loads):
    ops = _ops(_lower(lifetime, offset=offset))
    assert ops.count("copy") == loads
    notify = "PyAscTeEventNotify<pipe_t::PIPE_V, pipe_t::PIPE_MTE2>"
    if loads == 3:
        assert ops[ops.index("PyAscTeMul") + 1] == notify
        assert ops.index(notify) < ops.index(notify.replace("Notify", "Wait"))
    else:
        assert notify not in ops


def independent(x, y):
    a, b, c = _local(0), _local(256), _local(512)
    p, q = _global(x), _global(y)
    te.copy(te.CopyGM2UB(), a, p)
    te.mul(c, a, a)
    te.copy(te.CopyGM2UB(), b, q)
    te.add(c, c, b)


def test_prefetch_and_wait_are_independent():
    early = _ops(_lower(independent, "events+prefetch"))
    late = _ops(_lower(independent, "events+sink+prefetch"))
    plain = _ops(_lower(independent, "events+sink"))
    wait = "PyAscTeEventWait<pipe_t::PIPE_MTE2, pipe_t::PIPE_V>"
    assert early.index(wait) < early.index("copy", early.index("copy") + 1)
    assert late[late.index("PyAscTeMul") - 1] == wait
    assert late.index("copy", late.index("copy") + 1) < late.index(wait)
    assert plain.index("PyAscTeMul") < plain.index("copy", plain.index("copy") + 1)
    assert _ops(_lower(independent, "serial")).count("sync_pipe") == 4
    assert wait not in _ops(_lower(independent, "manual"))


def alias(x, out):
    a = _local(0)
    src = _global(x)
    te.copy(te.CopyGM2UB(), a, src)
    te.copy(te.CopyUB2GM(), _global(out), a)
    te.copy(te.CopyGM2UB(), a, src)


def test_gm_alias_default_and_explicit_contract():
    assert _ops(_lower(alias)).count("copy") == 3
    assert _ops(_lower(alias, noalias=True)).count("copy") == 2


def invariant(x, out):
    a, c = _local(0), _local(256)
    src, dst = _global(x), _global(out)
    for _ in range(4):
        te.copy(te.CopyGM2UB(), a, src)
        te.mul(c, a, a)
        te.copy(te.CopyUB2GM(), dst, c)


def test_positive_trip_loop_and_backedge_fence():
    prefix, body = _lower(invariant, noalias=True).split("scf.for")
    assert "copy" in _ops(prefix) and "sync_pipe" in _ops(prefix)
    assert _ops(body).count("copy") == 1
    assert _ops(body)[-1] == "sync_pipe"
    assert _ops(_lower(invariant).split("scf.for")[1]).count("copy") == 2


def dynamic(x, out, n):
    a, c = _local(0), _local(256)
    src, dst = _global(x), _global(out)
    for _ in range(n):
        te.copy(te.CopyGM2UB(), a, src)
        te.add(c, a, a)
        te.copy(te.CopyUB2GM(), dst, c)


def test_do_not_speculate_zero_trip():
    text = _lower(dynamic, noalias=True, types=("f32", "f32", "i32"))
    assert "copy" not in _ops(text.split("scf.for")[0])


def manual(x, out):
    te.copy(te.CopyGM2UB(), _local(0), _global(x))
    te.set_flag(asc.HardEvent.MTE2_V, 0)
    te.wait_flag(asc.HardEvent.MTE2_V, 0)


def test_manual_flags_and_unknown_options():
    with pytest.raises(ValueError):
        _lower(independent, "events+bogus")
    with pytest.raises(RuntimeError):
        _lower(manual)
    assert any("EventWait" in op for op in _ops(_lower(manual, "manual")))


def single(x, out, rows):
    a, b = _local(0), _local(256)
    src = te.make_tensor(te.make_mem_ptr(x), te.make_nd_ext_layout(rows, 64))
    dst = te.make_tensor(te.make_mem_ptr(out), te.make_nd_ext_layout(rows, 64))
    for j in range(rows):
        te.copy(te.CopyGM2UB(), a, src.slice((j, 0), (1, 64)))
        te.mul(b, a, a)
        te.copy(te.CopyUB2GM(), dst.slice((j, 0), (1, 64)), b)


def test_pair_requires_disjoint_gm_and_even_trip_count():
    for rows, noalias, copies in ((4, True, 4), (3, True, 2), (4, False, 2)):
        lowered = _lower(single, "events+pair+prefetch+sink", noalias=noalias, rows=rows)
        assert _ops(lowered).count("copy") == copies
        if copies == 4:
            assert "step %c2" in lowered
            assert _ops(lowered).index("PyAscTeMul") > _ops(lowered).index("copy", _ops(lowered).index("copy") + 1)


def mixed(x, scale, out, overlap):
    half = te.make_nd_ext_layout(16, 32)
    whole = te.make_nd_ext_layout(32, 32)
    gm = te.make_tensor(te.make_mem_ptr(x), whole)
    weights = te.make_tensor(te.make_mem_ptr(scale), whole)
    dst = te.make_tensor(te.make_mem_ptr(out), whole)
    src = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l1, dtype=te.f32, offset=0), whole)
    slot, w, tmp, z = [
        te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.ub, dtype=te.f32, offset=i), half)
        for i in (0, 2048, 4096, 6144)
    ]
    with te.advanced.cube_vector_tile() as stage:
        with stage.cube():
            te.copy(te.CopyGM2L1(), src, gm)
            stage.publish(slot, src)
        with stage.vector():
            row = stage.sub_block_id() * 16
            te.copy(te.CopyGM2UB(), w, weights.slice((row, 0), (16, 32)))
            te.add(tmp, slot, w)
            te.mul(z, tmp, slot if overlap else w)
            te.copy(te.CopyUB2GM(), dst.slice((row, 0), (16, 32)), z)


def test_mixed_release_follows_the_actual_last_use():

    def order(mode, overlap):
        return _ops(_lower(mixed, mode, noalias=True, types=("f32", ) * 3, overlap=overlap))

    direct = order("auto", False)
    late = order("auto", True)
    base = order("events", False)
    acquire, release = "PyAscTeMixedAcquire", "PyAscTeMixedRelease"
    assert direct.index(acquire) == direct.index("PyAscTeAdd") - 1
    assert direct.index(release) < direct.index("PyAscTeMul")
    assert late.index(release) > late.index("PyAscTeMul")
    assert base[base.index(release) - 1] == "copy"
