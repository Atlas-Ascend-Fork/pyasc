# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Normalize 512 selected four-token groups and the causal tail for compact QSA."""

import asc
from asc.runtime import config

from .qsa_softmax import scale_scores
from ..runtime.launch import launch


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _compact_softmax(scores: asc.GlobalAddress, dst: asc.GlobalAddress, queries: int, start: int):
    """Direct 2048+tail BF16 softmax on compact [queries, 16, 2064] QK products."""
    # Compact QSA scores have shape [queries, 16 Q heads, 2064], where 2064 = 2048 selected keys
    # (512 four-token groups) + 16-aligned causal tail slot (up to 3 tail tokens).
    total_rows = queries * 16
    bid, bnum = asc.get_block_idx(), asc.get_block_num()
    n_it = (total_rows - bid).ceildiv(bnum) if total_rows > bid else bid * 0

    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (40960 B = 40 KiB; 2080 = 2064 rounded up to 32-elem/64B alignment for ping-pong banks):
    #   val     [0 : 2080] fp32      ( 8320 B, byte     0.. 8320) — active row scores / exp values
    #   tmp     [2080 : 4160] fp32   ( 8320 B, byte  8320..16640) — reduce_max scratch & broadcast denom
    #   stat    [4160 : 4416] fp32   ( 1024 B, byte 16640..17664) — max/sum scalars (17664 B = 8832 bf16)
    #   raw_in  [8832 : 12992] bf16  ( 8320 B, byte 17664..25984) — 2-bank input  (2 * 2080 = 4160 bf16)
    #   raw_out [12992 : 17152] bf16 ( 8320 B, byte 25984..34304) — 2-bank output (2 * 2080 = 4160 bf16)
    pipe.init_buffer(buf, 40960)
    val = buf.get(asc.float32)
    tmp = val[2080:]
    stat = tmp[2080:]
    raw_in = buf.get(asc.bfloat16)[8832:]
    raw_out = raw_in[4160:]

    x_g, o_g = asc.GlobalTensor(), asc.GlobalTensor()
    for it in asc.range(n_it):
        row = bid + it * bnum
        q_idx = row // 16
        # Causal tail within the last partial 4-token group (0..3 tokens) after the 2048 selected tokens.
        tail = (start + q_idx + 1) % 4
        n = 2048 + tail
        bank = it % 2
        off = bank * 2080
        # Row pitch is 2064 bf16 elems (2048 selected + 16-aligned tail slot).
        x_g.set_global_buffer(scores + row * 2064)
        o_g.set_global_buffer(dst + row * 2064)
        if it >= 2:
            asc.wait_flag(asc.HardEvent.V_MTE2, bank)
        asc.data_copy_pad(raw_in[off:], x_g, asc.DataCopyExtParams(1, n * 2, 0, 0, 0),
                          asc.DataCopyPadExtParams(dtype=asc.bfloat16))
        asc.set_flag(asc.HardEvent.MTE2_V, bank)
        asc.wait_flag(asc.HardEvent.MTE2_V, bank)

        # Scale by 1/sqrt(head_dim=256) = 1/16 in fp32, rounded back to bf16 to match reference QSA.
        scale_scores(val, raw_in[off:], n, 1 / 16)
        asc.cast(val, raw_in[off:], asc.RoundMode.CAST_NONE, count=n)
        if it + 2 < n_it:
            asc.set_flag(asc.HardEvent.V_MTE2, bank)
        asc.pipe_barrier(asc.PipeID.PIPE_V)

        asc.reduce_max(stat, val, tmp, count=n)
        asc.set_flag(asc.HardEvent.V_S, 0)
        asc.wait_flag(asc.HardEvent.V_S, 0)
        asc.adds(val, val, 0.0 - stat.get_value(0), count=n)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.exp(val, val, count=n)
        asc.pipe_barrier(asc.PipeID.PIPE_V)

        # Preserve 2048-token reduction order: 32 repeats x 64 fp32 elems (8 blocks/repeat) -> 32 partial sums
        # at stat[32:64], reduced to stat[0] (using stat[96:] as scratch), then fold the 0..3 tail tokens.
        asc.whole_reduce_sum(stat[32:], val, mask=64, repeat_time=32, dst_rep_stride=1, src_blk_stride=1,
                             src_rep_stride=8)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.reduce_sum(stat, stat[32:], stat[96:], count=32)
        asc.set_flag(asc.HardEvent.V_S, 0)
        asc.wait_flag(asc.HardEvent.V_S, 0)
        denom = stat.get_value(0)
        for ti in asc.range(tail):
            denom = denom + val.get_value(2048 + ti)
        asc.duplicate(tmp, denom, count=n)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.div(val, val, tmp, count=n)
        asc.pipe_barrier(asc.PipeID.PIPE_V)

        if it >= 2:
            asc.wait_flag(asc.HardEvent.MTE3_V, bank)
        # Zero the 16-elem tail pad [2048:2064] before casting the n valid weights so tail Cube GEMM sees zeros.
        asc.duplicate(raw_out[off + 2048:].reinterpret_cast(asc.int16), 0, count=16)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.cast(raw_out[off:], val, asc.RoundMode.CAST_RINT, count=n)
        asc.set_flag(asc.HardEvent.V_MTE3, bank)
        asc.wait_flag(asc.HardEvent.V_MTE3, bank)
        asc.data_copy(o_g, raw_out[off:], count=2064)
        if it + 2 < n_it:
            asc.set_flag(asc.HardEvent.MTE3_V, bank)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def compact_weights(scores, start):
    """Compute compact [queries, 16, 2064] BF16 attention weights directly from QK products."""
    queries = scores.size(0)
    weights = scores.new_empty((queries, 16, 2064))
    launch(_compact_softmax, min(56, queries * 16), (scores, weights), (), dimensions=(queries, start))
    return weights
