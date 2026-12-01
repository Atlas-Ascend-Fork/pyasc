# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""A bounded, single-slot 1-AIC/2-AIV tile handoff for dav-3510.

The stage owns its cross-core ready/release flags. The caller remains responsible
for ordinary intra-core producer/consumer dependencies inside each region.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar

from .errors import UnsupportedFeatureError

_PROTOCOL = "cube_vector_epilogue_v1"
_ACTIVE_STAGE = ContextVar("asc_te_mixed_stage", default=None)

_HELPERS = r"""
constexpr asc::te::l0c_to_ub_trait PyAscTeMixedL0CTrait = {
    asc::te::round_mode::default_round, false, false, asc::te::dual_dst_mode::split_m};
struct PyAscTeMixedL0CTraitSpec {
    using trait_type = asc::te::l0c_to_ub_trait;
    static constexpr const trait_type value = PyAscTeMixedL0CTrait;
};
template<int Ready, typename Dst, typename Src>
__aicore__ inline void PyAscTeMixedPublishL0C(Dst dst, Src src) {
    asc::te::sync_pipe(pipe_t::PIPE_ALL);
    // A split_m fixpipe copy takes the full 32x32 source M; each AIV receives
    // 16 rows, so the destination view is the logical 32x32 tile over the
    // 16x32 per-AIV buffer.
    auto whole = asc::te::make_tensor(
        dst.data(),
        asc::te::make_frame_layout<
            asc::te::nd_ext_layout_ptn, asc::te::layout_trait_default<typename Dst::element_type>>(32, 32));
    auto atom = asc::te::make_copy(asc::te::copy_l0c_to_ub{}, PyAscTeMixedL0CTraitSpec{})
                    .with(asc::te::l0c_to_ub_params{asc::te::unit_flag_mode::disable, 0});
    asc::te::copy(atom, whole, src);
    asc::te::sync_block_arrive(pipe_t::PIPE_FIX, Ready);
}
template<int Ready, typename Dst, typename Src>
__aicore__ inline void PyAscTeMixedPublishL1(Dst dst, Src src) {
    asc::te::sync_pipe(pipe_t::PIPE_ALL);
    // Each AIV receives one 16x32 f32 half. The native copy_l1_to_ub atom has
    // no sub-block selector and always targets sub-block 0, so this single
    // hardware gap uses the compiler builtin instead: nBurst 1, lenBurst 64 in
    // 32B units (2048B = 16x32 f32), the source halves 512 elements apart.
    auto dst_ptr = dst.data().get();
    auto src_ptr = src.data().get();
    copy_cbuf_to_ubuf((__ubuf__ void*)dst_ptr, (__cbuf__ void*)src_ptr, false, 1, 64, 0, 0);
    copy_cbuf_to_ubuf((__ubuf__ void*)dst_ptr, (__cbuf__ void*)(src_ptr + 16 * 32), true, 1, 64, 0, 0);
    asc::te::sync_block_arrive(pipe_t::PIPE_MTE1, Ready);
}
template<int Ready>
__aicore__ inline void PyAscTeMixedAcquire() {
    // A consumer may start on V, MTE2, or MTE3. Block scalar issue so the
    // handoff precedes all of them, including a direct UB-to-GM consumer.
    asc::te::sync_block_wait(pipe_t::PIPE_S, Ready);
}
template<int Release, int Ack>
__aicore__ inline void PyAscTeMixedRelease() {
    asc::te::sync_pipe(pipe_t::PIPE_ALL);
    asc::te::sync_block_arrive(pipe_t::PIPE_MTE3, Release);
    // Keep both consumers participating until the AIC has received the
    // complete release quorum, including the final stage in the kernel.
    asc::te::sync_block_wait(pipe_t::PIPE_S, Ack);
}
template<int Release, int Ack>
__aicore__ inline void PyAscTeMixedDrain() {
    asc::te::sync_block_wait(pipe_t::PIPE_S, Release);
    asc::te::sync_block_arrive(pipe_t::PIPE_MTE1, Ack);
}
"""


class _CubeVectorTile:

    def __init__(self, ready_flag: int, release_flag: int, ack_flag: int):
        for name, value in (("ready_flag", ready_flag), ("release_flag", release_flag), ("ack_flag", ack_flag)):
            if type(value) is not int or not 0 <= value <= 15:
                raise ValueError(f"{name} must be a compile-time integer in [0, 15]")
        if len({ready_flag, release_flag, ack_flag}) != 3:
            raise ValueError("ready_flag, release_flag, and ack_flag must differ")
        self.ready_flag = ready_flag
        self.release_flag = release_flag
        self.ack_flag = ack_flag
        self._used = False
        self._domain = None
        self._seen = set()
        self._published = False

    def __enter__(self):
        from .jit import _structured_trace

        if self._used or _ACTIVE_STAGE.get() is not None:
            raise ValueError("MIX stages cannot be nested or reused")
        trace = _structured_trace()
        if trace is None:
            raise UnsupportedFeatureError("cube_vector_tile requires an active @asc.jit Tensor API trace")
        self._used = True
        self._trace = trace
        self._token = _ACTIVE_STAGE.set(self)
        attrs = {
            "ready_flag": trace._b.get_i64_attr(self.ready_flag),
            "release_flag": trace._b.get_i64_attr(self.release_flag),
            "ack_flag": trace._b.get_i64_attr(self.ack_flag),
            "protocol": trace._b.get_str_attr(_PROTOCOL),
        }
        self._op = trace._create("te.mixed_tile", attributes=attrs, regions=2)
        self._cube = self._op.get_region(0).append_block()
        self._vector = self._op.get_region(1).append_block()
        trace.module.set_attr("asc.te_mixed_protocol", trace._b.get_str_attr(_PROTOCOL))
        if not getattr(trace, "_has_mixed_helpers", False):
            saved = trace._b.save_insertion_point()
            trace._b.set_insertion_point(trace.func)
            trace._b.create_emitasc_VerbatimOp(_HELPERS)
            trace._b.restore_insertion_point(saved)
            trace._has_mixed_helpers = True
        return self

    def __exit__(self, exc_type, exc, tb):
        _ACTIVE_STAGE.reset(self._token)
        if exc_type is None and (self._seen != {"cube", "vector"} or not self._published):
            raise ValueError("MIX stage requires one cube region ending in publish and one vector region")
        return False

    @contextmanager
    def _region(self, domain):
        if _ACTIVE_STAGE.get() is not self or self._domain is not None or domain in self._seen:
            raise ValueError("each MIX participant region must occur exactly once and cannot be nested")
        if domain == "vector" and not self._published:
            raise ValueError("the cube region must publish before the vector region")
        self._domain = domain
        self._seen.add(domain)
        block = self._cube if domain == "cube" else self._vector
        self._trace._push_block(block)
        try:
            yield self
            self._trace._create("te.yield")
        finally:
            self._trace._pop_block()
            self._domain = None

    def cube(self):
        """Trace the AIC producer. Its final action must be ``stage.publish``."""
        return self._region("cube")

    def vector(self):
        """Trace the same consumer program for both AIV participants."""
        return self._region("vector")

    def publish(self, dst, src):
        """Publish a 32×32 f32 L0C/L1 tile into two 16×32 dense UB tiles.

        ``dst`` is an identically addressed local UB view in both AIVs. The
        supported source and destination mappings are verified before lowering.
        """
        from ._te_values import TeTensor

        if _ACTIVE_STAGE.get() is not self or self._domain != "cube" or self._published:
            raise ValueError("publish must occur exactly once inside the cube region")
        if not isinstance(dst, TeTensor) or not isinstance(src, TeTensor):
            raise TypeError("publish operands must be traced Tensor API tensors")
        self._trace._create("te.publish", operands=[dst.value, src.value])
        self._published = True

    def sub_block_id(self):
        """Return 0 or 1 for the consuming AIV; useful for GM output slices."""
        from ._te_values import TraceInt

        if _ACTIVE_STAGE.get() is not self or self._domain != "vector":
            raise ValueError("sub_block_id is only available inside the vector region")
        # Native Tensor API accessor; ``te-lower-mixed`` admits this call in the
        # AIV participant only.
        idx = self._trace.te_cpp_call("asc::te::get_sub_block_id", [], result_type="int64_t")
        return TraceInt(self._trace._b.create_arith_TruncIOp(idx, self._trace._i32), self._trace)


def cube_vector_tile(*, ready_flag: int = 3, release_flag: int = 4, ack_flag: int = 7):
    """Create a dav-3510 MIX_AIC_1_2 handoff stage with a drained single slot.

    Both regions execute exactly once per stage, and both AIVs must participate.
    Ready, release, and acknowledgement flags must be distinct integers in
    [0, 15]. Dynamic control flow inside a region is rejected. Put a stage inside a
    uniform outer loop to reuse its buffers after both consumers complete.
    """
    return _CubeVectorTile(ready_flag, release_flag, ack_flag)


__all__ = ["cube_vector_tile"]
