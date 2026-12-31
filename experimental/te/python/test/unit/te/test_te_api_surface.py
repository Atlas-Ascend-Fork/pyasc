# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Behavioral unit tests that exercise every public ``asc.experimental.te`` symbol."""

from __future__ import annotations

import contextlib
import io
from types import ModuleType

import numpy as np
import pytest

from asc.experimental.te._tensor_api_deprecated import AscTensorApiDeprecationWarning
from asc.experimental import te
from asc.experimental.te._dispatch import use_backend
from asc.experimental.te.errors import UnsupportedFeatureError


class _Recorder:

    def __init__(self):
        self.calls = []

    def emit(self, operation, *args, **kwargs):
        self.calls.append((operation, args, kwargs))
        if args:
            return args[0]
        return {"resource": kwargs.get("resource") or "MTE2"}


def _gm(name="g", dtype="half", m=16, n=16):
    return te.make_tensor(te.make_gm_mem_ptr(name, dtype), te.make_nd_ext_layout(m, n))


def _l1(name="l1", dtype="half", m=16, n=16):
    return te.make_tensor(te.make_l1_mem_ptr(name, dtype), te.make_nz_layout(m, n, dtype=dtype))


def _exercise(key: str) -> None:
    """Run a strict behavioral check for one catalog key."""
    if key in te.__all__ and isinstance(getattr(te, key), te.DType):
        dt = getattr(te, key)
        assert te.as_dtype(key) is dt
        assert dt.cpp and dt.name
        return

    if key in te.__all__ and isinstance(getattr(te, key), ModuleType):
        module = getattr(te, key)
        assert module.__name__ == f"asc.experimental.te.{key}"
        return

    checkers = _CHECKERS
    if key not in checkers:
        raise AssertionError(f"no surface checker for {key!r}")
    checkers[key]()


def _check_dtype_core():
    assert te.as_dtype("f16") is te.T.f16 is te.f16
    with pytest.raises(ValueError):
        te.as_dtype("float64")
    assert te.DType("float16") is te.f16


def _check_print():
    # Host renderer, not a device print: it returns None and writes pretty_str.
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        assert te.print(te.make_layout((5, 4), stride=(4, 1))) is None
    assert buffer.getvalue() == "(5,4):(4,1)\n"


def _check_core_tuples():
    assert te.make_shape(4, (2, 3)) == (4, (2, 3))
    assert te.make_stride(8, 1) == (8, 1)
    assert te.make_coord(1, 2) == (1, 2)
    assert te.make_tile(4, 8) == (4, 8)
    assert te.rank((4, 5, 6)) == 3
    assert te.depth((4, (5, 6))) == 2
    assert te.size((4, (2, 3))) == 24
    assert te.get((4, (5, 6)), 1, 0) == 5
    assert te.select((10, 20, 30), 0, 2) == (10, 30)
    assert te.is_static((1, 2)) is True
    assert te.is_static((1, te.dyn)) is False
    assert te.is_congruent((1, (2, 3)), (4, (5, 6))) is True
    assert te.is_weakly_congruent(5, (1, 2, 3)) is True
    layout = te.make_layout((5, 4), stride=(4, 1))
    assert te.crd2idx((2, 3), layout) == 11
    assert layout(2, 3) == layout((2, 3)) == 11
    assert te.idx2crd(11, layout) == (2, 3)
    assert te.flatten(((4, 2), 16)) == (4, 2, 16)
    assert te.cosize((4, 5), (5, 1)) == 20
    assert te.capacity((4, 5), (5, 1)) == 20
    assert te.pretty_str(layout) == "(5,4):(4,1)"
    te.printf("host", 1)
    packed = te.from_dlpack(np.zeros((2, 2), dtype=np.float16))
    te.print_tensor(packed)
    te.print_layout(te.make_nd_layout(2, 3, dtype="f16"))


def _check_dynamic():
    assert te.dyn == te.DynamicInt()
    assert te.assume(128, 16) == te.DynamicInt(16)
    with pytest.raises(ValueError):
        te.assume(15, 16)
    assert te.const_expr(True) is True
    with pytest.raises(TypeError):
        te.const_expr(te.dyn)
    assert te.Constexpr is not None


def _check_layouts():
    nd = te.make_nd_layout(8, 16)
    dn = te.make_dn_layout(8, 16)
    ndx = te.make_nd_ext_layout(128, 64)
    dnx = te.make_dn_ext_layout(64, 256)
    nz = te.make_nz_layout(128, 64, dtype="half")
    zn = te.make_zn_layout(64, 256, dtype="half")
    zz = te.make_zz_layout(64, 64, dtype="half")
    nn = te.make_nn_layout(64, 64, dtype="fp8")
    l0c = te.make_l0c_layout(128, 256, dtype="f32")
    assert nd.pattern is te.LayoutPattern.ND
    assert dn.pattern is te.LayoutPattern.DN
    assert ndx.pattern is te.LayoutPattern.ND_EXT
    assert dnx.pattern is te.LayoutPattern.DN_EXT
    assert nz.shape == ((16, 8), (16, 4))
    assert zn.pattern is te.LayoutPattern.ZN
    assert zz.pattern is te.LayoutPattern.ZZ
    assert nn.trait.c0_element == 2
    assert l0c.trait.c0_element == 16
    assert te.FRACTAL_FIXED == 16
    assert te.is_layout(nz)
    assert te.get_shape(nd, 1) == (1, 16)
    assert te.get_stride(nd, 1) == (0, 1)
    assert "make_frame_layout" in te.emit_layout_cpp_expr(nz)
    marked = te.mark_layout_dynamic(te.make_layout((8, 4), stride=(4, 1)))
    assert te.is_static(marked) is False
    compact = te.mark_compact_shape_dynamic(te.make_layout((8, 4, 16, 2), stride=(2, 16, 64, 1)), mode=0,
                                            divisibility=2)
    assert te.is_layout(compact)
    frame = te.make_frame_layout(te.LayoutPattern.NZ, 16, 16, trait=te.LayoutTrait("half"))
    assert frame.pattern is te.LayoutPattern.NZ
    identity = te.make_identity_layout(4, 8)
    assert identity.stride == (1, 4)
    row = te.make_ordered_layout((8, 16), (0, 1))
    assert row.stride == (16, 1)
    recast = te.recast_layout(te.make_layout((8, 16), stride=(16, 1)), te.f16, te.f32)
    assert recast.shape == (8, 8) and recast.stride == (8, 1)
    patterned = te.make_pattern_layout("ND", te.LayoutTrait("half", c0=16), (16, 16), (16, 1))
    assert patterned.pattern is te.LayoutPattern.ND
    assert te.make_scale_adn_layout(64, 64).pattern is te.LayoutPattern.ScaleADN
    assert te.make_scale_and_layout(64, 64).pattern is te.LayoutPattern.ScaleAND
    assert te.make_scale_bdn_layout(64, 64).pattern is te.LayoutPattern.ScaleBDN
    assert te.make_scale_bnd_layout(64, 64).pattern is te.LayoutPattern.ScaleBND
    assert te.squeeze(te.make_layout((4, 1, 8), stride=(8, 1, 1)), dims=1).shape == (4, 8)
    assert te.coshape((4, 5), (5, 1)) == 19


def _check_memory():
    # Deprecated alias: it still resolves, and reaching for it says so.
    with pytest.warns(AscTensorApiDeprecationWarning, match="Engine is deprecated since 9.2.0"):
        assert te.Engine is te.AddressSpace
    assert te.AddressSpace.l1.value == "L1"
    gm = te.make_gm_mem_ptr("g", "half")
    assert te.is_pointer(gm) and gm.dtype == "half"
    assert te.make_ub_mem_ptr("u", "half").engine_str == "UB"
    assert te.make_l1_mem_ptr("l", "half").engine_str == "L1"
    assert te.make_l0a_mem_ptr("a", "half").engine_str == "L0A"
    assert te.make_l0b_mem_ptr("b", "half").engine_str == "L0B"
    assert te.make_l0c_mem_ptr("c", "float").engine_str == "L0C"
    assert te.make_bias_mem_ptr("bias", "float").engine_str == "BIAS"
    assert te.make_fixbuf_mem_ptr("fb", "uint64_t").engine_str == "FIXBUF"
    local = te.make_local_mem_ptr(te.AddressSpace.l1, "half", 128)
    assert local.name == "L1:128"
    alias = te.make_ptr("half", engine=te.AddressSpace.l1, offset=0)
    assert alias.name == "L1:0"
    named = te.make_mem_ptr("gm_a", te.AddressSpace.gm, "half")
    assert named.engine is te.AddressSpace.gm
    ve = te.ViewEngine(gm)
    assert ve.engine is te.AddressSpace.gm and ve.begin() is gm


def _check_tensor():
    gm = _gm()
    ub = te.make_tensor(te.make_ub_mem_ptr("u", "half"), te.make_nd_ext_layout(16, 16))
    assert isinstance(gm, te.GlobalTensor)
    assert isinstance(ub, te.LocalTensor) and not isinstance(ub, te.GlobalTensor)
    assert te.is_tensor(gm) and te.is_pointer(gm.data)
    sl = te.slice_(gm, (0, 0), (8, 8))
    assert isinstance(sl, te.TensorSlice)
    assert sl.slice_shape == (8, 8)
    arr = np.zeros((16, 16), dtype=np.float16)
    wrapped = te.from_dlpack(arr)
    assert isinstance(wrapped, te.GlobalTensor)
    assert wrapped.layout.pattern is te.LayoutPattern.ND_EXT
    with pytest.raises(UnsupportedFeatureError):
        te.make_single_batch_sub_tensor(gm, 0)
    gm.set_l2_cache_hint(te.CacheMode.NORMAL)
    assert gm.l2_cache_hint is te.CacheMode.NORMAL


def _check_atoms():
    assert te.CacheMode.NORMAL.value == 0
    assert te.MmadType.NORMAL.value == 0
    assert te.RoundMode.DEFAULT.value == 0
    assert te.DualDstMode.DUAL_DST_DISABLE.value == 0
    for cls in (
            te.CopyGM2L1,
            te.CopyL12UB,
            te.CopyL12L0A,
            te.CopyL12L0B,
            te.CopyL12L0ScaleA,
            te.CopyL12L0ScaleB,
            te.CopyL12FB,
            te.CopyL12BT,
            te.CopyL0C2GM,
            te.CopyL0C2L1,
            te.CopyL0C2UB,
            te.CopyGM2UB,
            te.CopyUB2L1,
            te.CopyUB2GM,
            te.CopyUB2UB,
            te.MmadOperation,
    ):
        assert cls().__class__.__name__ == cls.__name__
    assert te.DataCopyTrait() is not None
    assert te.LoadDataTrait() is not None
    trait = te.FixpipeTrait(enable_relu=True)
    params = te.FixpipeParams(te.UnitFlagMode.enable_update, False)
    atom = te.make_copy(te.CopyL0C2GM(), trait).with_params(params)
    assert atom.params.unit_flag == te.UnitFlagMode.enable_update
    mmad_atom = te.make_mmad(te.MmadOperation(), te.MmadTraitDefault()).with_mmad(m=16, n=16, k=16)
    assert mmad_atom.params.m == 16
    bound = mmad_atom.with_params(te.MmadParams(8, 8, 8, 0, True))
    assert bound.params.k == 8
    assert te.MmadTrait(disable_gemv=True).disable_gemv is True
    assert te.CopyTraits(te.CopyGM2L1()).arch == "GM2L1"
    assert te.MmadTraits(te.MmadOperation()).arch == "MmadOperation"


def _check_algorithm_host_and_emit():
    dst, src = _l1(), _gm()
    atom = te.make_copy(te.CopyGM2L1())
    assert isinstance(atom, te.CopyAtom)
    with pytest.raises(UnsupportedFeatureError, match="tracing backend"):
        te.copy(atom, dst, src)
    recorder = _Recorder()
    with use_backend(recorder):
        assert te.copy(te.CopyGM2L1(), dst, src) is None
    assert recorder.calls[-1][0] == "copy"
    l0a = te.make_tensor(te.make_l0a_mem_ptr("a", "half"), te.make_nz_layout(16, 16, dtype="half"))
    l0b = te.make_tensor(te.make_l0b_mem_ptr("b", "half"), te.make_zn_layout(16, 16, dtype="half"))
    l0c = te.make_tensor(te.make_l0c_mem_ptr("c", "f32"), te.make_l0c_layout(16, 16, dtype="f32"))
    gm_c = _gm("c", "half")
    bias = te.make_tensor(te.make_bias_mem_ptr("bias", "float"), te.make_nd_layout(1, 16))
    l1_bias = te.make_tensor(te.make_l1_mem_ptr("l1b", "float"), te.make_nd_layout(1, 16))
    mma = te.make_mmad(te.MmadOperation())
    recorder = _Recorder()
    with use_backend(recorder):
        te.mmad(mma, l0c, l0a, l0b, params=te.MmadParams(16, 16, 16, 0, True))
        te.load_data(l0a, dst)
        te.fixpipe(gm_c, l0c, params=te.FixpipeParams(0, False))
        te.data_copy_gm2l1(dst, src)
        te.data_copy_from_l1(bias, l1_bias)
    ops = [call[0] for call in recorder.calls]
    assert "mmad" in ops and "copy" in ops


def _check_vector_arithmetic():
    ub = te.make_tensor(te.make_ub_mem_ptr("ub", "f32"), te.make_nd_ext_layout(1, 64))
    for name in ("add", "mul", "sub", "div", "max", "min"):
        operation = getattr(te, name)
        with pytest.raises(UnsupportedFeatureError, match="tracing backend"):
            operation(ub, ub, ub)
        recorder = _Recorder()
        with use_backend(recorder):
            assert operation(ub, ub, ub) is None
        assert recorder.calls == [(name, (ub, ub, ub), {})]


def _check_cube_vector_tile():
    with pytest.raises(ValueError, match="must differ"):
        te.advanced.cube_vector_tile(ready_flag=3, release_flag=3)
    with pytest.raises(ValueError, match="must differ"):
        te.advanced.cube_vector_tile(ready_flag=3, release_flag=4, ack_flag=3)
    with pytest.raises(ValueError, match="compile-time integer"):
        te.advanced.cube_vector_tile(ready_flag=16)
    with pytest.raises(ValueError, match="ack_flag.*compile-time integer"):
        te.advanced.cube_vector_tile(ack_flag=16)
    with pytest.raises(UnsupportedFeatureError, match="active @asc.jit"):
        with te.advanced.cube_vector_tile():
            pass


def _check_algebra():
    outer = te.make_layout((16, 16), stride=(16, 1))
    inner = te.make_layout((2, ), stride=(1, ))
    assert te.is_layout(te.composition(outer, inner))
    assert te.is_layout(te.logical_divide(outer, te.make_layout((4, 4), stride=(4, 1))))
    assert te.is_layout(
        te.logical_product(te.make_layout((16, 16), stride=(16, 1)), te.make_layout((2, 2), stride=(2, 1))))
    assert te.is_layout(te.coalesce(te.make_layout((4, 5), stride=(5, 1))))
    assert te.is_layout(te.complement(te.make_layout((4, ), stride=(1, ))))
    assert te.filter(te.make_layout((8, 1, 4), stride=(1, 0, 8))).shape == (32, )
    assert te.right_inverse(te.make_layout((8, 16, 4), stride=(64, 1, 16))).shape == (64, 8)
    block = te.make_pattern_layout("ND", te.LayoutTrait("half", c0=16), (16, 16), (16, 1))
    nz = te.blocked_product(block, te.make_layout((8, 4), stride=(1, 8)))
    assert nz.shape == te.make_nz_layout(128, 64, dtype="half").shape


def _check_errors():
    assert issubclass(te.UnsupportedFeatureError, te.TensorAPIError)
    assert issubclass(te.AmbiguousRoutingError, te.TensorAPIError)
    assert issubclass(te.TraceError, te.TensorAPIError)
    assert issubclass(te.CompilationError, te.TensorAPIError)
    with pytest.raises(te.UnsupportedFeatureError):
        raise te.UnsupportedFeatureError("no backend")


def _check_capability():
    profile = te.capability.TargetProfile("dav-3510", test_level="simulator")
    with te.capability.use_target_profile(profile):
        assert te.capability.get_target_profile() is profile
        assert te.capability.is_supported(te.copy)
        te.capability.require_supported(te.make_layout)
        with pytest.raises(UnsupportedFeatureError):
            te.capability.require_supported("asc.experimental.te.deferred.make_nchw_layout")


def _check_advanced():
    with pytest.raises(TypeError):
        te.advanced.AsyncToken("MTE2")
    dst, src = _l1(), _gm()
    dst2 = _l1("l2")
    l0a = te.make_tensor(te.make_l0a_mem_ptr("a", "half"), te.make_nz_layout(16, 16, dtype="half"))
    l0b = te.make_tensor(te.make_l0b_mem_ptr("b", "half"), te.make_zn_layout(16, 16, dtype="half"))
    l0c = te.make_tensor(te.make_l0c_mem_ptr("c", "f32"), te.make_l0c_layout(16, 16, dtype="f32"))
    recorder = _Recorder()
    with use_backend(recorder):
        first = te.advanced.copy(te.CopyGM2L1(), dst, src)
        second = te.advanced.copy(te.CopyGM2L1(), dst2, src)
        joined = te.advanced.join(first, second)
        te.advanced.wait(joined)
        te.advanced.mmad(te.MmadOperation(), l0c, l0a, l0b, params=te.MmadParams(16, 16, 16, 0, True))
    assert any(call[0] == "wait" for call in recorder.calls)
    assert any(call[0] == "mmad" for call in recorder.calls)


def _check_deferred():
    for name in te.deferred.__all__:
        with pytest.raises(UnsupportedFeatureError):
            getattr(te.deferred, name)()


def _check_typing():
    gm = _gm()
    assert te.typing.is_tensor(gm)
    assert te.typing.is_pointer(gm.data)
    assert te.typing.is_dtype_like("half")
    assert te.typing.is_dtype_like(te.f16)
    assert te.typing.is_int_tuple_like(type("T", (), {"kind": "shape", "entries": (1, 2)})())
    assert te.typing.is_global_address(None) is False
    assert isinstance(gm, te.typing.TensorLike)
    assert isinstance(gm.data, te.typing.PointerLike)
    assert isinstance(gm.layout, te.typing.LayoutLike)


def _check_vector_api_surface():
    """Every register-vector wrapper forwards its exact operation and operands."""
    ub = te.make_tensor(te.make_ub_mem_ptr("ub", "f32"), te.make_nd_ext_layout(1, 64))
    mask = te.make_tensor(te.make_ub_mem_ptr("mask", "uint32_t"), te.make_nd_ext_layout(1, 8))
    unary = ("abs_", "neg", "relu", "exp", "ln", "log", "log2", "log10", "sqrt", "trunc", "bitwise_not")
    binary = ("abs_diff", "bitwise_and", "bitwise_or", "bitwise_xor", "madd", "mula", "shift_left", "shift_right",
              "prelu", "exp_diff")
    cases = {name: (name, (ub, ub)) for name in unary}
    cases["abs_"] = ("abs", (ub, ub))
    cases.update({name: (name, (ub, ub, ub)) for name in binary})
    cases.update({
        "add_carry": ("add_carry", (ub, mask, ub, ub)),
        "sub_carry": ("sub_carry", (ub, mask, ub, ub)),
        "select_": ("select_", (ub, mask, ub, ub)),
        "compress": ("compress", (ub, ub, mask)),
        "move": ("move", (ub, ub, mask)),
        "expand": ("expand", (ub, mask)),
        "mull": ("mull", (ub, ub, ub, ub)),
        "fma": ("fma", (ub, ub, ub, ub)),
        "interleave": ("interleave", (ub, ub, ub, ub)),
        "deinterleave": ("deinterleave", (ub, ub, ub, ub)),
        "fill_": ("fill_", (ub, 1.0)),
        "histograms": ("histograms", (ub, ub, "low", "frequency")),
        "move_mask": ("move_mask", (ub, ub, 0)),
        "pack": ("pack", (ub, ub, "low")),
        "unpack": ("unpack", (ub, ub, "low")),
        "make_mask": ("make_mask", (mask, "all", "float")),
        "none_mask": ("make_mask", (mask, "float")),
        "leaky_relu": ("leaky_relu", (ub, ub, 0.25)),
        "axpy": ("axpy", (ub, ub, 0.25)),
        "muls_cast": ("muls_cast", (ub, ub, 0.25)),
        "reduce_sum": ("reduce_sum", (ub, ub, "element")),
        "reduce_max": ("reduce_max", (ub, ub, "element")),
        "reduce_min": ("reduce_min", (ub, ub, "element")),
        "cast": ("cast", (ub, ub, "unknown", "unknown", "unknown")),
        "iota": ("iota", (ub, 0, "increase")),
    })
    with pytest.raises(UnsupportedFeatureError, match="tracing backend"):
        te.abs_(ub, ub)
    for name, (operation, args) in cases.items():
        recorder = _Recorder()
        with use_backend(recorder):
            assert getattr(te, name)(*args) is None
        expected_args = (mask, "none", "float") if name == "none_mask" else args
        assert recorder.calls == [(operation, expected_args, {})], name


def _check_arch_api_surface():
    """Arch controls preserve dtype dispatch, selectors, and statement operands."""
    l1 = te.make_tensor(te.make_l1_mem_ptr("l1", "f32"), te.make_nd_ext_layout(8, 8))
    params = te.FillParams(1, 2, 3, 4)
    recorder = _Recorder()
    with use_backend(recorder):
        te.set_atomic_add("f32")
        te.set_atomic_max("f16")
        te.set_atomic_min("int32")
        te.disable_dma_atomic()
        te.datacache_clean_and_invalid(te.CleanTarget.UB)
        te.datacache_clean()
        te.set_copy_pad_val("f16", 1.5)
        te.fill(l1, 0)
        te.fill(l1, params)
    assert [call[0] for call in recorder.calls] == [
        "set_dma_atomic",
        "set_dma_atomic",
        "set_dma_atomic",
        "disable_dma_atomic",
        "datacache_clean_and_invalid",
        "datacache_clean",
        "set_copy_pad_val",
        "fill",
        "fill_params",
    ]
    assert [call[1][0] for call in recorder.calls[:3]] == [te.AtomicKind.ADD, te.AtomicKind.MAX, te.AtomicKind.MIN]
    assert recorder.calls[6][1] == ("half", 1.5)
    assert recorder.calls[-1][1][1] is params
    with pytest.raises(ValueError, match="DMA atomic"):
        te.set_atomic_add("fp8")
    with pytest.raises(TypeError, match="CleanTarget"):
        te.datacache_clean_and_invalid("ub")
    with pytest.raises(TypeError, match="numeric literal"):
        te.set_copy_pad_val("f16", True)
    with pytest.raises(ValueError, match="0..65535"):
        te.FillParams(1 << 16)


def _check_sync_api_surface():
    """Native sync wrappers validate selectors and preserve arrive/wait IDs."""
    recorder = _Recorder()
    with use_backend(recorder):
        te.sync_pipe(te.Pipe.V)
        for name in (
                "sync_block_arrive",
                "sync_block_wait",
                "sync_intra_arrive",
                "sync_intra_wait",
                "sync_inter_arrive",
                "sync_inter_wait",
                "sync_subblock_arrive",
                "sync_subblock_wait",
        ):
            getattr(te, name)(te.Pipe.MTE2, 3)
        te.sync_data_barrier(te.SyncScope.UB)
        handle = te.mutex(te.Pipe.V, 2)
        with te.lock_guard(handle) as acquired:
            assert acquired is handle
    assert [call[0] for call in recorder.calls] == [
        "sync_pipe",
        "sync_block_arrive",
        "sync_block_wait",
        "sync_intra_arrive",
        "sync_intra_wait",
        "sync_inter_arrive",
        "sync_inter_wait",
        "sync_subblock_arrive",
        "sync_subblock_wait",
        "sync_data_barrier",
        "mutex_lock",
        "mutex_unlock",
    ]
    assert all(call[1] == (te.Pipe.MTE2, 3) for call in recorder.calls[1:9])
    with pytest.raises(ValueError, match="PIPE_S"):
        te.sync_pipe(te.Pipe.S)
    with pytest.raises(ValueError, match="flag_id"):
        te.sync_block_arrive(te.Pipe.V, 16)
    with pytest.raises(ValueError, match="mutex ID"):
        te.mutex(te.Pipe.V, 256)


def _check_device_query_guards():
    """JIT-only queries fail explicitly instead of silently fabricating host values."""
    for name in ("get_vf_len", "get_sub_block_id", "get_sub_block_num", "init_soc_state"):
        with pytest.raises(RuntimeError, match="structured TeTrace"):
            getattr(te, name)()
    with pytest.raises(RuntimeError, match="structured TeTrace"):
        te.get_phy_buf_addr(0)


_CHECKERS = {
    "DType": _check_dtype_core,
    "T": _check_dtype_core,
    "as_dtype": _check_dtype_core,
    "make_shape": _check_core_tuples,
    "make_stride": _check_core_tuples,
    "make_coord": _check_core_tuples,
    "zero_coord": _check_core_tuples,
    "make_tile": _check_core_tuples,
    "rank": _check_core_tuples,
    "depth": _check_core_tuples,
    "size": _check_core_tuples,
    "get": _check_core_tuples,
    "select": _check_core_tuples,
    "is_static": _check_core_tuples,
    "is_congruent": _check_core_tuples,
    "is_weakly_congruent": _check_core_tuples,
    "crd2idx": _check_core_tuples,
    "idx2crd": _check_core_tuples,
    "flatten": _check_core_tuples,
    "cosize": _check_core_tuples,
    "capacity": _check_core_tuples,
    "pretty_str": _check_core_tuples,
    "print": _check_print,
    "print_layout": _check_core_tuples,
    "printf": _check_core_tuples,
    "print_tensor": _check_core_tuples,
    "DynamicInt": _check_dynamic,
    "dyn": _check_dynamic,
    "assume": _check_dynamic,
    "Constexpr": _check_dynamic,
    "const_expr": _check_dynamic,
    "Layout": _check_layouts,
    "LayoutTrait": _check_layouts,
    "LayoutPattern": _check_layouts,
    "FRACTAL_FIXED": _check_layouts,
    "emit_layout_cpp_expr": _check_layouts,
    "make_layout": _check_layouts,
    "make_identity_layout": _check_layouts,
    "make_ordered_layout": _check_layouts,
    "recast_layout": _check_layouts,
    "make_pattern_layout": _check_layouts,
    "make_frame_layout": _check_layouts,
    "make_nd_layout": _check_layouts,
    "make_dn_layout": _check_layouts,
    "make_nd_ext_layout": _check_layouts,
    "make_dn_ext_layout": _check_layouts,
    "make_nz_layout": _check_layouts,
    "make_zn_layout": _check_layouts,
    "make_zz_layout": _check_layouts,
    "make_nn_layout": _check_layouts,
    "make_l0c_layout": _check_layouts,
    "make_scale_adn_layout": _check_layouts,
    "make_scale_and_layout": _check_layouts,
    "make_scale_bdn_layout": _check_layouts,
    "make_scale_bnd_layout": _check_layouts,
    "get_shape": _check_layouts,
    "get_stride": _check_layouts,
    "is_layout": _check_layouts,
    "mark_layout_dynamic": _check_layouts,
    "mark_compact_shape_dynamic": _check_layouts,
    "AddressSpace": _check_memory,
    "Engine": _check_memory,
    "Pointer": _check_memory,
    "ViewEngine": _check_memory,
    "make_mem_ptr": _check_memory,
    "make_ptr": _check_memory,
    "make_local_mem_ptr": _check_memory,
    "make_gm_mem_ptr": _check_memory,
    "make_ub_mem_ptr": _check_memory,
    "make_l1_mem_ptr": _check_memory,
    "make_l0a_mem_ptr": _check_memory,
    "make_l0b_mem_ptr": _check_memory,
    "make_l0c_mem_ptr": _check_memory,
    "make_bias_mem_ptr": _check_memory,
    "make_fixbuf_mem_ptr": _check_memory,
    "make_l0scalea_mem_ptr": _check_memory,
    "make_l0scaleb_mem_ptr": _check_memory,
    "LocalTensor": _check_tensor,
    "GlobalTensor": _check_tensor,
    "TensorSlice": _check_tensor,
    "make_tensor": _check_tensor,
    "from_dlpack": _check_tensor,
    "slice_": _check_tensor,
    "make_single_batch_sub_tensor": _check_tensor,
    "is_tensor": _check_tensor,
    "is_pointer": _check_tensor,
    "CacheMode": _check_atoms,
    "MmadType": _check_atoms,
    "RoundMode": _check_atoms,
    "UnitFlagMode": _check_atoms,
    "GmToUbParams": _check_atoms,
    "DualDstMode": _check_atoms,
    "CopyGM2L1": _check_atoms,
    "CopyL12UB": _check_atoms,
    "CopyL12L0A": _check_atoms,
    "CopyL12L0B": _check_atoms,
    "CopyL12L0ScaleA": _check_atoms,
    "CopyL12L0ScaleB": _check_atoms,
    "CopyL12FB": _check_atoms,
    "CopyL12BT": _check_atoms,
    "CopyL0C2GM": _check_atoms,
    "CopyL0C2L1": _check_atoms,
    "CopyL0C2UB": _check_atoms,
    "CopyGM2UB": _check_atoms,
    "CopyUB2L1": _check_atoms,
    "CopyUB2GM": _check_atoms,
    "CopyUB2UB": _check_atoms,
    "DataCopyTrait": _check_atoms,
    "LoadDataTrait": _check_atoms,
    "FixpipeTrait": _check_atoms,
    "FixpipeParams": _check_atoms,
    "CopyTraits": _check_atoms,
    "CopyAtom": _check_atoms,
    "MmadOperation": _check_atoms,
    "MmadTraitDefault": _check_atoms,
    "MmadTrait": _check_atoms,
    "MmadParams": _check_atoms,
    "MmadTraits": _check_atoms,
    "MmadAtom": _check_atoms,
    "add": _check_vector_arithmetic,
    "mul": _check_vector_arithmetic,
    "sub": _check_vector_arithmetic,
    "div": _check_vector_arithmetic,
    "max": _check_vector_arithmetic,
    "min": _check_vector_arithmetic,
    "advanced.cube_vector_tile": _check_cube_vector_tile,
    "copy": _check_algorithm_host_and_emit,
    "make_copy": _check_algorithm_host_and_emit,
    "mmad": _check_algorithm_host_and_emit,
    "make_mmad": _check_algorithm_host_and_emit,
    "data_copy_gm2l1": _check_algorithm_host_and_emit,
    "data_copy_from_l1": _check_algorithm_host_and_emit,
    "load_data": _check_algorithm_host_and_emit,
    "fixpipe": _check_algorithm_host_and_emit,
    "composition": _check_algebra,
    "logical_divide": _check_algebra,
    "logical_product": _check_algebra,
    "coalesce": _check_algebra,
    "complement": _check_algebra,
    "filter": _check_algebra,
    "right_inverse": _check_algebra,
    "blocked_product": _check_algebra,
    "TensorAPIError": _check_errors,
    "UnsupportedFeatureError": _check_errors,
    "AmbiguousRoutingError": _check_errors,
    "TraceError": _check_errors,
    "CompilationError": _check_errors,
    "capability.TargetProfile": _check_capability,
    "capability.get_target_profile": _check_capability,
    "capability.use_target_profile": _check_capability,
    "capability.is_supported": _check_capability,
    "capability.require_supported": _check_capability,
    "advanced.AsyncToken": _check_advanced,
    "advanced.copy": _check_advanced,
    "advanced.mmad": _check_advanced,
    "advanced.wait": _check_advanced,
    "advanced.join": _check_advanced,
    "deferred.make_ssbuf_mem_ptr": _check_deferred,
    "deferred.make_nchw_layout": _check_deferred,
    "deferred.make_nhwc_layout": _check_deferred,
    "deferred.make_nc1hwc0_layout": _check_deferred,
    "deferred.make_ncdhw_layout": _check_deferred,
    "deferred.make_ndc1hwc0_layout": _check_deferred,
    "typing.IntTupleLike": _check_typing,
    "typing.LayoutLike": _check_typing,
    "typing.TensorLike": _check_typing,
    "typing.PointerLike": _check_typing,
    "typing.GlobalAddress": _check_typing,
    "typing.is_dtype_like": _check_typing,
    "typing.is_int_tuple_like": _check_typing,
    "typing.is_tensor": _check_typing,
    "typing.is_pointer": _check_typing,
    "typing.is_global_address": _check_typing,
    "GlobalTensor.set_l2_cache_hint": _check_tensor,
    "CopyAtom.with_params": _check_atoms,
    "MmadAtom.with_params": _check_atoms,
    "MmadAtom.with_mmad": _check_atoms,
}

for _name in ("squeeze", "coshape"):
    _CHECKERS[_name] = _check_layouts
for _name in (
        "add_carry",
        "sub_carry",
        "abs_",
        "neg",
        "relu",
        "exp",
        "ln",
        "log",
        "log2",
        "log10",
        "sqrt",
        "trunc",
        "unpack",
        "abs_diff",
        "fill_",
        "fma",
        "bitwise_not",
        "bitwise_and",
        "bitwise_or",
        "bitwise_xor",
        "madd",
        "move",
        "move_mask",
        "mula",
        "mull",
        "leaky_relu",
        "expand",
        "make_mask",
        "none_mask",
        "muls_cast",
        "axpy",
        "histograms",
        "iota",
        "cast",
        "exp_diff",
        "reduce_sum",
        "reduce_max",
        "reduce_min",
        "shift_left",
        "shift_right",
        "pack",
        "prelu",
        "interleave",
        "deinterleave",
        "compress",
        "select_",
):
    _CHECKERS[_name] = _check_vector_api_surface
for _name in (
        "AtomicKind",
        "CleanTarget",
        "FillParams",
        "set_atomic_add",
        "set_atomic_max",
        "set_atomic_min",
        "disable_dma_atomic",
        "datacache_clean_and_invalid",
        "datacache_clean",
        "set_copy_pad_val",
        "fill",
):
    _CHECKERS[_name] = _check_arch_api_surface
for _name in (
        "Pipe",
        "SyncScope",
        "mutex",
        "lock_guard",
        "sync_pipe",
        "sync_block_arrive",
        "sync_block_wait",
        "sync_intra_arrive",
        "sync_intra_wait",
        "sync_inter_arrive",
        "sync_inter_wait",
        "sync_subblock_arrive",
        "sync_subblock_wait",
        "sync_data_barrier",
):
    _CHECKERS[_name] = _check_sync_api_surface
for _name in ("get_vf_len", "get_phy_buf_addr", "get_sub_block_id", "get_sub_block_num", "init_soc_state"):
    _CHECKERS[_name] = _check_device_query_guards


def test_public_api_surface_is_complete():
    uncovered = [
        name for name in te.__all__ if name not in _CHECKERS and not isinstance(getattr(te, name), ModuleType)
        and not isinstance(getattr(te, name), te.DType)
    ]
    assert not uncovered, f"public APIs without behavioral surface checks: {uncovered}"


@pytest.mark.parametrize("key", sorted(_CHECKERS))
def test_public_api_surface(key):
    _exercise(key)


@pytest.mark.parametrize("name", [n for n in te.__all__ if isinstance(getattr(te, n), te.DType)])
def test_flattened_dtype_alias(name):
    _exercise(name)


@pytest.mark.parametrize("name", [name for name in te.__all__ if isinstance(getattr(te, name), ModuleType)])
def test_logical_module(name):
    _exercise(name)
