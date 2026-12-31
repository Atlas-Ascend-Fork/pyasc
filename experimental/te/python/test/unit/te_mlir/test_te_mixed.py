# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Bounded MIX protocol validation without an NPU or external compiler."""
import pytest

from asc.experimental import te
from asc.experimental.te._mixed import cube_vector_tile
from asc.experimental.te._te_trace import trace_te_module

ir = pytest.importorskip("asc._C.ir", reason="asc._C / libpyasc pybind11 bindings not importable")
passes = pytest.importorskip("asc._C.passes", reason="asc._C / libpyasc pybind11 bindings not importable")


def _views(rows=16, source="l0c"):
    ub = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.ub, dtype=te.f32, offset=0),
                        te.make_nd_ext_layout(rows, 32))
    if source == "l0c":
        src = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l0c, dtype=te.f32, offset=0),
                             te.make_l0c_layout(32, 32, dtype=te.f32))
    else:
        src = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l1, dtype=te.f32, offset=0),
                             te.make_nd_ext_layout(32, 32))
    return ub, src


def _valid():
    ub, src = _views()
    with cube_vector_tile() as stage:
        with stage.cube():
            stage.publish(ub, src)
        with stage.vector():
            te.add(ub, ub, ub)


def _valid_l1():
    ub, src = _views(source="l1")
    with cube_vector_tile() as stage:
        with stage.cube():
            stage.publish(ub, src)
        with stage.vector():
            stage.sub_block_id()
            te.add(ub, ub, ub)


def _valid_loop():
    ub, src = _views()
    for _ in range(19):
        with cube_vector_tile() as stage:
            with stage.cube():
                stage.publish(ub, src)
            with stage.vector():
                te.mul(ub, ub, ub)


def _wrong_shape():
    ub, src = _views(rows=32)
    with cube_vector_tile() as stage:
        with stage.cube():
            stage.publish(ub, src)
        with stage.vector():
            te.add(ub, ub, ub)


def _wrong_domain():
    ub, src = _views()
    with cube_vector_tile() as stage:
        with stage.cube():
            te.add(ub, ub, ub)
            stage.publish(ub, src)
        with stage.vector():
            te.mul(ub, ub, ub)


def _nested_loop():
    ub, src = _views()
    with cube_vector_tile() as stage:
        with stage.cube():
            stage.publish(ub, src)
        with stage.vector():
            for _ in range(2):
                te.add(ub, ub, ub)


def _publish_not_last():
    ub, src = _views()
    with cube_vector_tile() as stage:
        with stage.cube():
            stage.publish(ub, src)
            te.make_local_mem_ptr(te.AddressSpace.l1, dtype=te.f32, offset=0)
        with stage.vector():
            te.add(ub, ub, ub)


def _duplicate_publish():
    ub, src = _views()
    with cube_vector_tile() as stage:
        with stage.cube():
            stage.publish(ub, src)
            stage.publish(ub, src)


def _outside_action():
    ub, src = _views()
    te.add(ub, ub, ub)
    with cube_vector_tile() as stage:
        with stage.cube():
            stage.publish(ub, src)
        with stage.vector():
            te.add(ub, ub, ub)


def _noncontiguous_l1():
    ub, _ = _views()
    src = te.make_tensor(te.make_local_mem_ptr(te.AddressSpace.l1, dtype=te.f32, offset=0),
                         te.make_layout((32, 32), stride=(64, 1)))
    with cube_vector_tile() as stage:
        with stage.cube():
            stage.publish(ub, src)
        with stage.vector():
            te.add(ub, ub, ub)


def _missing_vector():
    ub, src = _views()
    with cube_vector_tile() as stage:
        with stage.cube():
            stage.publish(ub, src)


def _lower(trace, target="3510"):
    trace.finalize()
    pm = passes.PassManager(trace.module.get_context())
    pm.add_pipeline(f"te-lower-mixed{{target={target}}}")
    pm.run(trace.module)


@pytest.mark.parametrize("kernel,callee", [(_valid, "PyAscTeMixedPublishL0C"), (_valid_l1, "PyAscTeMixedPublishL1"),
                                           (_valid_loop, "PyAscTeMixedPublishL0C")])
def test_mixed_regions_lower_to_guarded_drained_protocol(kernel, callee):
    trace = trace_te_module(kernel, [])
    try:
        before = str(trace.module)
        assert "te.mixed_tile" in before and "te.publish" in before
        _lower(trace)
        assert trace.module.verify()
        text = str(trace.module)
        assert "te.mixed_tile" not in text and "te.publish" not in text
        assert text.count("ascendc.if_aic") == 2
        assert text.count("ascendc.if_aiv") == 1
        for helper in (callee, "PyAscTeMixedAcquire", "PyAscTeMixedRelease", "PyAscTeMixedDrain"):
            assert helper in text
    finally:
        trace.close()


@pytest.mark.parametrize("kernel,match", [(_wrong_shape, "16x32"), (_wrong_domain, "vector arithmetic"),
                                          (_nested_loop, "nested loops"), (_publish_not_last, "end with"),
                                          (_outside_action, "inside participant regions"),
                                          (_noncontiguous_l1, "row-major 32x32 L1")])
def test_mixed_rejects_invalid_program_before_lowering(kernel, match):
    trace = trace_te_module(kernel, [])
    try:
        with pytest.raises(Exception, match=match):
            _lower(trace)
        assert "te.mixed_tile" in str(trace.module)
    finally:
        trace.close()


def test_mixed_rejects_unknown_target():
    trace = trace_te_module(_valid, [])
    try:
        with pytest.raises(Exception, match="target=3510"):
            _lower(trace, "2201")
    finally:
        trace.close()


@pytest.mark.parametrize("field,value", [("protocol", "unchecked"), ("ready_flag", 16), ("release_flag", 3),
                                         ("ack_flag", 16), ("ack_flag", 3), ("ack_flag", 4)])
def test_mixed_checks_untrusted_typed_ir_attributes(field, value):
    trace = trace_te_module(_valid, [])
    try:
        stage = next(op for op in trace.func.get_region(0).get_block(0).get_operations() if op.name == "te.mixed_tile")
        ctx = trace.module.get_context()
        attr = ir.get_string_attr(ctx, value) if isinstance(value, str) else trace._b.get_i64_attr(int(value))
        stage.set_attr(field, attr)
        with pytest.raises(Exception, match="distinct ready/release"):
            _lower(trace)
    finally:
        trace.close()


@pytest.mark.parametrize("ready,release", [(-1, 4), (16, 4), (3, 3), (True, 4), (3, 16)])
def test_mixed_flags_are_distinct_compile_time_immediates(ready, release):
    with pytest.raises(ValueError):
        cube_vector_tile(ready_flag=ready, release_flag=release)


@pytest.mark.parametrize("ack", [-1, 16, True, 3, 4])
def test_mixed_ack_flag_is_distinct_and_bounded(ack):
    with pytest.raises(ValueError):
        cube_vector_tile(ack_flag=ack)


@pytest.mark.parametrize("kernel,match", [(_duplicate_publish, "exactly once"), (_missing_vector, "one vector region")])
def test_mixed_frontend_requires_complete_participation(kernel, match):
    with pytest.raises(ValueError, match=match):
        trace_te_module(kernel, [])


def test_mixed_requires_active_trace():
    with pytest.raises(te.UnsupportedFeatureError, match="active @asc.jit"):
        with cube_vector_tile():
            pass


def _nested_stage():
    ub, src = _views()
    with cube_vector_tile() as stage:
        with stage.cube():
            stage.publish(ub, src)
        with stage.vector():
            with cube_vector_tile():
                pass


def _reused_stage():
    ub, src = _views()
    stage = cube_vector_tile()
    with stage:
        with stage.cube():
            stage.publish(ub, src)
        with stage.vector():
            te.add(ub, ub, ub)
    with stage:
        pass


def _duplicate_region():
    ub, src = _views()
    with cube_vector_tile() as stage:
        with stage.cube():
            stage.publish(ub, src)
        with stage.cube():
            stage.publish(ub, src)


def _vector_before_publish():
    ub, src = _views()
    with cube_vector_tile() as stage:
        with stage.vector():
            te.add(ub, ub, ub)
        with stage.cube():
            stage.publish(ub, src)


def _publish_wrong_types():
    ub, src = _views()
    with cube_vector_tile() as stage:
        with stage.cube():
            stage.publish(ub, 42)


def _sub_block_id_in_cube():
    ub, src = _views()
    with cube_vector_tile() as stage:
        with stage.cube():
            stage.sub_block_id()
            stage.publish(ub, src)
        with stage.vector():
            te.add(ub, ub, ub)


@pytest.mark.parametrize("kernel,match", [
    (_nested_stage, "nested or reused"),
    (_reused_stage, "nested or reused"),
    (_duplicate_region, "exactly once"),
    (_vector_before_publish, "publish before the vector region"),
    (_publish_wrong_types, "traced Tensor API tensors"),
    (_sub_block_id_in_cube, "only available inside the vector region"),
])
def test_mixed_frontend_rejects_region_protocol_violations(kernel, match):
    with pytest.raises((ValueError, TypeError), match=match):
        trace_te_module(kernel, [])
