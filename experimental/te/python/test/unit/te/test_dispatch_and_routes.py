# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Backend protocol, host validation, and copy-route inference (no MLIR)."""

import pytest

from asc.experimental import te
from asc.experimental.te._dispatch import emit, has_backend, use_backend
from types import SimpleNamespace

from asc.experimental.te import _routes
from asc.experimental.te._routes import infer_copy_operation, is_copy_route_supported
from asc.experimental.te._te_values import layout_pattern_index


class Recorder:

    def __init__(self):
        self.calls = []

    def emit(self, operation, *args, **kwargs):
        event = (operation, args, kwargs)
        self.calls.append(event)
        return event


def _gm_l1():
    src = te.make_tensor(te.make_gm_mem_ptr("gm", "half"), te.make_nd_ext_layout(16, 16))
    dst = te.make_tensor(te.make_l1_mem_ptr("l1", "half"), te.make_nz_layout(16, 16, dtype="half"))
    return dst, src


def test_host_folds_work_without_backend():
    assert not has_backend()
    assert te.make_shape(2, 3) == (2, 3)
    assert te.rank((2, (3, 4))) == 2
    assert te.size((2, (3, 4))) == 24
    atom = te.make_copy(te.CopyGM2L1())
    assert isinstance(atom, te.CopyAtom)
    assert atom.arch == "GM2L1"


def test_actions_raise_without_backend():
    dst, src = _gm_l1()
    atom = te.make_copy(te.CopyGM2L1())
    with pytest.raises(te.UnsupportedFeatureError):
        te.copy(atom, dst, src)
    with pytest.raises(te.UnsupportedFeatureError):
        te.mmad(te.make_mmad(te.MmadOperation()), dst, src, src)
    folded = te.coalesce(te.make_layout((4, 5), stride=(5, 1)))
    assert isinstance(folded, te.Layout)
    with pytest.raises(te.UnsupportedFeatureError):
        emit("copy", atom, dst, src)


def test_ordinary_copy_is_atom_first_and_returns_none():
    dst, src = _gm_l1()
    atom = te.make_copy(te.CopyGM2L1())
    recorder = Recorder()
    with use_backend(recorder):
        assert te.copy(atom, dst, src) is None
    operation, args, kwargs = recorder.calls[-1]
    assert operation == "copy"
    emitted_atom, emitted_dst, emitted_src = args[:3]
    assert emitted_atom.arch == "GM2L1"
    assert emitted_dst is dst
    assert emitted_src is src
    assert not kwargs.get("return_token", False)


def test_ordinary_mmad_still_returns_none():
    c = te.make_tensor(te.make_l0c_mem_ptr("c", "float"), te.make_l0c_layout(16, 16, dtype="f32"))
    a = te.make_tensor(te.make_l0a_mem_ptr("a", "half"), te.make_nz_layout(16, 16, dtype="half"))
    b = te.make_tensor(te.make_l0b_mem_ptr("b", "half"), te.make_zn_layout(16, 16, dtype="half"))
    recorder = Recorder()
    with use_backend(recorder):
        assert te.mmad(te.MmadOperation(), c, a, b) is None
    assert recorder.calls[-1][0] == "mmad"
    assert not recorder.calls[-1][2].get("return_token", False)


class _AtomHandle:
    """What a trace backend hands back for make_copy - a value te.copy can carry."""

    def __init__(self, host):
        self.host = host
        self.value = host

    def to_ir(self):
        return self.value


class AtomRecorder(Recorder):
    """A Recorder that answers make_copy with a handle, like the real backend.

    The implicit-atom form calls make_copy itself, so unlike the explicit form
    it cannot be handed a pre-folded atom from outside the backend.
    """

    def emit(self, operation, *args, **kwargs):
        event = super().emit(operation, *args, **kwargs)
        return _AtomHandle(args[0]) if operation == "make_copy" else event


def test_implicit_copy_infers_the_atom_from_the_tensor_pair():
    # CANN 9.3.0's copy(dst, src): same atom the explicit form would need.
    dst, src = _gm_l1()
    recorder = AtomRecorder()
    with use_backend(recorder):
        assert te.copy(dst, src) is None
    assert [call[0] for call in recorder.calls] == ["make_copy", "copy"]
    operation, args, kwargs = recorder.calls[-1]
    emitted_atom, emitted_dst, emitted_src = args[:3]
    assert emitted_atom.host.arch == "GM2L1"
    assert emitted_dst is dst
    assert emitted_src is src
    assert not kwargs.get("return_token", False)


def test_implicit_and_explicit_copy_emit_the_same_atom():
    # The explicit form folds its atom on the host, so build that one outside
    # the backend; the implicit form infers its own.
    dst, src = _gm_l1()
    atom = te.make_copy(te.CopyGM2L1())
    explicit = Recorder()
    with use_backend(explicit):
        te.copy(atom, dst, src)
    implicit = AtomRecorder()
    with use_backend(implicit):
        te.copy(dst, src)
    assert implicit.calls[-1][1][0].host.arch == explicit.calls[-1][1][0].arch
    assert implicit.calls[-1][1][1:] == explicit.calls[-1][1][1:]


def test_implicit_copy_third_positional_is_the_quant_operand():
    dst, src = _gm_l1()
    recorder = AtomRecorder()
    with use_backend(recorder):
        te.copy(dst, src, 3)
    assert list(recorder.calls[-1][1][3:]) == [3]


def test_implicit_copy_rejects_giving_quant_twice():
    dst, src = _gm_l1()
    with pytest.raises(TypeError, match="quant"):
        te.copy(dst, src, 3, quant=4)


def test_implicit_copy_rejects_a_pair_no_route_admits():
    # No copy route moves GM <- GM, so there is no atom to infer.
    _, src = _gm_l1()
    other_gm = te.make_tensor(te.make_gm_mem_ptr("gm2", "half"), te.make_nd_ext_layout(16, 16))
    recorder = AtomRecorder()
    with use_backend(recorder):
        with pytest.raises(te.UnsupportedFeatureError):
            te.copy(other_gm, src)
    assert recorder.calls == []


def test_implicit_copy_still_requires_both_operands():
    dst, _ = _gm_l1()
    with pytest.raises(TypeError, match="destination and a source"):
        te.copy(te.make_copy(te.CopyGM2L1()), dst)


def test_copy_rejects_unknown_host_route_before_emit():
    dst, src = _gm_l1()
    atom = te.make_copy(te.CopyL12L0A())
    recorder = Recorder()
    with use_backend(recorder):
        with pytest.raises(te.UnsupportedFeatureError):
            te.copy(atom, dst, src)
    assert recorder.calls == []


def test_infer_copy_operation_for_normative_cube_slice():
    dst, src = _gm_l1()
    assert infer_copy_operation(dst, src) == "CopyGM2L1"
    assert is_copy_route_supported("CopyGM2L1", dst, src)

    l0a = te.make_tensor(te.make_l0a_mem_ptr("l0a", "half"), te.make_nz_layout(16, 16, dtype="half"))
    l1 = dst
    assert infer_copy_operation(l0a, l1) == "CopyL12L0A"

    gm = src
    l0c = te.make_tensor(te.make_l0c_mem_ptr("l0c", "float"), te.make_l0c_layout(16, 16, dtype="f32"))
    assert infer_copy_operation(gm, l0c) == "CopyL0C2GM"


def test_l0c2l1_route_is_inferred_from_nz_layouts():
    l1 = te.make_tensor(te.make_l1_mem_ptr("l1", "half"), te.make_nz_layout(16, 16, dtype="half"))
    l0c = te.make_tensor(te.make_l0c_mem_ptr("l0c", "float"), te.make_l0c_layout(16, 16, dtype="f32"))
    assert infer_copy_operation(l1, l0c) == "CopyL0C2L1"
    assert is_copy_route_supported("CopyL0C2L1", l1, l0c)


def test_ub2ub_route_is_inferred_for_matching_layouts():
    src = te.make_tensor(te.make_ub_mem_ptr("src", "half"), te.make_nd_ext_layout(16, 16))
    dst = te.make_tensor(te.make_ub_mem_ptr("dst", "half"), te.make_nd_ext_layout(16, 16))
    assert infer_copy_operation(dst, src) == "CopyUB2UB"
    assert is_copy_route_supported("CopyUB2UB", dst, src)


def test_backend_must_provide_emit():
    with pytest.raises(TypeError):
        with use_backend(object()):
            pass


def test_advanced_copy_returns_token_and_wait_uses_backend():
    dst, src = _gm_l1()
    atom = te.make_copy(te.CopyGM2L1())
    recorder = Recorder()
    with use_backend(recorder):
        first = te.advanced.copy(atom, dst, src)
        second = te.advanced.copy(atom, dst, src)
        joined = te.advanced.join(first, second)
        assert te.advanced.wait(joined) is None
    assert isinstance(first, te.advanced.AsyncToken)
    assert first.resource == "MTE2"
    assert [call[0] for call in recorder.calls] == ["copy", "copy", "join", "wait"]


def test_advanced_join_rejects_cross_resource_tokens():
    l1, gm = _gm_l1()
    l0a = te.make_tensor(te.make_l0a_mem_ptr("l0a", "half"), te.make_nz_layout(16, 16, dtype="half"))
    ingress_atom = te.make_copy(te.CopyGM2L1())
    load_atom = te.make_copy(te.CopyL12L0A())
    recorder = Recorder()
    with use_backend(recorder):
        ingress = te.advanced.copy(ingress_atom, l1, gm)
        load = te.advanced.copy(load_atom, l0a, l1)
        with pytest.raises(ValueError, match="same resource"):
            te.advanced.join(ingress, load)


def test_advanced_wait_without_backend_raises():
    with pytest.raises(TypeError):
        te.advanced.wait("not-a-token")


def test_validation_skips_a_jit_handle_but_inference_names_its_pattern():
    """Only inference may read a traced layout's pattern index.

    check_copy_route treats a JIT handle as pattern-unknown on purpose: the
    handle's layout is the emitter's model, not always the pattern the emitted
    C++ routes on, so legality stays with the compiler. Inference has no such
    option - it must choose - so it names the index.
    """
    traced = SimpleNamespace(engine_name="L1", layout=SimpleNamespace(pattern=0))  # 0 == ND
    assert _routes._pattern(traced) is None
    assert _routes._named_pattern(traced) == "ND"

    # A host tensor still reads through both.
    dst, src = _gm_l1()
    assert _routes._pattern(dst) == _routes._named_pattern(dst) == "NZ"


def test_inference_breaks_the_l0a_tie_with_the_traced_pattern():
    # (L0A, L1) admits both L12L0A and L12L0ScaleA, so the engine pair alone is
    # ambiguous; the traced index is what resolves it.
    l0a = SimpleNamespace(engine_name="L0A", layout=SimpleNamespace(pattern=layout_pattern_index("NZ")))
    l1 = SimpleNamespace(engine_name="L1", layout=SimpleNamespace(pattern=layout_pattern_index("NZ")))
    assert infer_copy_operation(l0a, l1) == "CopyL12L0A"


def test_region_copy_is_positional_and_resolves_zero_coord():
    dst, src = _gm_l1()
    atom = te.make_copy(te.CopyGM2L1())
    recorder = Recorder()
    with use_backend(recorder):
        te.copy(atom, dst, src, (1, 2), te.zero_coord, (4, 4))
    _, args, kwargs = recorder.calls[-1]
    assert args[:3] == (atom, dst, src)
    assert kwargs["dst_coord"] == (1, 2)
    # zero_coord resolves to an all-zero coordinate of the copy shape's structure.
    assert kwargs["src_coord"] == (0, 0)
    assert kwargs["copy_shape"] == (4, 4)


def test_region_copy_accepts_keyword_arguments():
    dst, src = _gm_l1()
    atom = te.make_copy(te.CopyGM2L1())
    recorder = Recorder()
    with use_backend(recorder):
        te.copy(atom, dst, src, dst_coord=(0, 0), src_coord=(1, 1), copy_shape=(2, 2))
    assert recorder.calls[-1][2]["copy_shape"] == (2, 2)


def test_region_copy_rejects_a_coord_that_does_not_match_the_shape():
    # Upstream: is_copy_coord_shape_compatible_v requires is_same_structure_v.
    dst, src = _gm_l1()
    atom = te.make_copy(te.CopyGM2L1())
    with pytest.raises(ValueError, match="does not match the copy shape"):
        te.copy(atom, dst, src, (0, 0, 0), (0, 0), (4, 4))


def test_a_bare_int_is_not_a_region_coordinate():
    # Upstream requires a tuple for each coordinate, so ints are not a region -
    # this stays the quant form and the compiler rejects the call, exactly where
    # upstream's overload resolution would.
    from asc.experimental.te.algorithm import _is_region_tuple, _split_region_args

    assert not _is_region_tuple(0)
    assert not _is_region_tuple("x")
    assert _is_region_tuple((4, 4))
    assert _is_region_tuple(((1, 4), (1, 8)))
    assert _is_region_tuple(te.zero_coord)
    # Three ints stay quant operands; a trailing coord triple is a region.
    assert _split_region_args((0, 0, 0)) == ([0, 0, 0], None)
    assert _split_region_args(((0, 0), (0, 0), (4, 4)))[1] == ((0, 0), (0, 0), (4, 4))
    # Upstream puts quant first, so it survives ahead of the region triple.
    assert _split_region_args((7, (0, 0), (0, 0), (4, 4))) == ([7], ((0, 0), (0, 0), (4, 4)))


def test_region_copy_rejects_mixing_positional_and_keyword():
    dst, src = _gm_l1()
    atom = te.make_copy(te.CopyGM2L1())
    with pytest.raises(TypeError, match="not both"):
        te.copy(atom, dst, src, (0, 0), (0, 0), (4, 4), copy_shape=(4, 4))


def test_a_plain_quant_operand_is_still_not_a_region():
    # A scalar is not a coordinate tuple, so the quant form cannot be mistaken
    # for the region form.
    dst, src = _gm_l1()
    atom = te.make_copy(te.CopyGM2L1())
    recorder = Recorder()
    with use_backend(recorder):
        te.copy(atom, dst, src, 3)
    _, args, kwargs = recorder.calls[-1]
    assert args[3:] == (3, )
    assert "copy_shape" not in kwargs


def test_every_positional_copy_form_dispatches_the_same_shape():
    """The eight copy.h overloads, as the six distinct positional spellings.

    The implicit-atom region forms are the ones a naive parse gets wrong: with
    no atom to consume the first slot, the coordinates arrive one position
    earlier, so peeling them off `params` alone puts them in the quant slot.
    """
    gm = te.make_tensor(te.make_gm_mem_ptr("g", "half"), te.make_nd_ext_layout(8, 8))
    ub = te.make_tensor(te.make_ub_mem_ptr("u", "half"), te.make_nd_ext_layout(8, 8))
    region = ((0, 0), (0, 0), (4, 4))

    def run(call):
        recorder = AtomRecorder()
        with use_backend(recorder):
            call()
        _, args, kwargs = recorder.calls[-1]
        atom = args[0]
        arch = getattr(atom, "host", atom).arch
        return arch, kwargs.get("copy_shape"), tuple(args[3:])

    atom = te.make_copy(te.CopyGM2UB())
    assert run(lambda: te.copy(atom, ub, gm)) == ("GM2UB", None, ())
    assert run(lambda: te.copy(atom, ub, gm, *region)) == ("GM2UB", (4, 4), ())
    assert run(lambda: te.copy(ub, gm)) == ("GM2UB", None, ())
    assert run(lambda: te.copy(ub, gm, 7)) == ("GM2UB", None, (7, ))
    # The two that regressed.
    assert run(lambda: te.copy(ub, gm, *region)) == ("GM2UB", (4, 4), ())
    assert run(lambda: te.copy(ub, gm, 7, *region)) == ("GM2UB", (4, 4), (7, ))


def test_implicit_copy_rejects_a_second_operand_after_the_source():
    # Upstream's implicit form takes at most one quant operand, so a second one
    # is a mistake rather than something to forward.
    gm = te.make_tensor(te.make_gm_mem_ptr("g", "half"), te.make_nd_ext_layout(8, 8))
    ub = te.make_tensor(te.make_ub_mem_ptr("u", "half"), te.make_nd_ext_layout(8, 8))
    with pytest.raises(TypeError, match="unexpected operands"):
        te.copy(ub, gm, 7, 8)
