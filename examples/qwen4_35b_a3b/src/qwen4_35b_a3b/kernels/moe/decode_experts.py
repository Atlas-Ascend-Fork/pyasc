# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Reuse selected expert weights across the tokens of a decode batch."""

import asc
import torch
from asc.runtime import config

from ..runtime.launch import launch
from .routed_combine import combine_assignments
from .swiglu import swiglu

# An eight-word header is followed by four words per expert group, then two route maps.
_GROUPS = 8


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _group_routes(ids: asc.GlobalAddress, desc: asc.GlobalAddress, routes: int, capacity: asc.ConstExpr[int]):
    previous = _GROUPS + 4 * capacity
    order = previous + capacity
    size = order + capacity
    src, out = asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(ids)
    out.set_global_buffer(desc)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout ((capacity*2 + 256 + size + 16) * 4 B):
    #   selected (capacity i64 = 2*capacity i32), seen (256 i32 expert->group map),
    #   data (size i32 descriptor: 8-word header + 4*capacity records + previous + order).
    pipe.init_buffer(buf, (capacity * 2 + 256 + size + 16) * 4)
    selected = buf.get(asc.int64)
    seen = buf.get(asc.int32)[capacity * 2:]
    data = seen[256:]
    asc.duplicate(seen, -1, count=256)
    asc.data_copy(selected, src, count=routes)
    asc.set_flag(asc.HardEvent.MTE2_S, 0)
    asc.wait_flag(asc.HardEvent.MTE2_S, 0)
    asc.set_flag(asc.HardEvent.V_S, 0)
    asc.wait_flag(asc.HardEvent.V_S, 0)
    groups = asc.get_block_idx()
    for route in asc.range(routes):
        expert = selected.get_value(route).cast(asc.int32)
        group = seen.get_value(expert)
        if group >= 0:
            pos = _GROUPS + group * 4
            cnt = data.get_value(pos + 2)
            if cnt < 16:
                data.set_value(previous + route, data.get_value(pos + 1))
                data.set_value(pos + 1, route)
                data.set_value(pos + 2, cnt + 1)
            else:
                group = groups
                seen.set_value(expert, group)
                pos = _GROUPS + group * 4
                data.set_value(pos, expert)
                data.set_value(pos + 1, route)
                data.set_value(pos + 2, 1)
                groups = groups + 1
        else:
            group = groups
            seen.set_value(expert, group)
            pos = _GROUPS + group * 4
            data.set_value(pos, expert)
            data.set_value(pos + 1, route)
            data.set_value(pos + 2, 1)
            groups = groups + 1
    first = asc.get_block_idx()
    for group in asc.range(groups):
        pos = _GROUPS + group * 4
        count = data.get_value(pos + 2)
        route = data.get_value(pos + 1)
        data.set_value(pos + 3, first)
        for lane in asc.range(count):
            data.set_value(order + route, first + lane)
            route = data.get_value(previous + route)
        first = first + count
    # Header words: [0]=num_groups, [4]=shared_id(0), [6]=shared_rows(batch=routes//8), [7]=shared_first_row(routes).
    # Each 4-word group record holds [expert, head_route, count (<=16), first_packed_row].
    data.set_value(0, groups)
    # The down projection consumes the shared rows immediately after the routed rows.
    data.set_value(4, 0)
    data.set_value(6, routes // 8)
    data.set_value(7, routes)
    asc.set_flag(asc.HardEvent.S_MTE3, 0)
    asc.wait_flag(asc.HardEvent.S_MTE3, 0)
    hdr_cnt = ((_GROUPS + groups * 4) + 7) // 8 * 8
    ord_cnt = (routes + 7) // 8 * 8
    asc.data_copy(out, data, count=hdr_cnt)
    asc.data_copy(out[order:], data[order:], count=ord_cnt)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _group_hist(ids: asc.GlobalAddress, ranks: asc.GlobalAddress, hist: asc.GlobalAddress, routes: int):
    tile = asc.get_block_idx()
    start = tile * 64
    length = (routes - start).min(64)
    src, r_out, h_out = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(ids + start)
    r_out.set_global_buffer(ranks + start)
    h_out.set_global_buffer(hist + tile * 256)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (2048 B = 512 i32): selected[0..64) i64 (128 i32), rank[128..192) i32 (64 routes/tile),
    # counts[192..448) i32 (256 routed experts).
    pipe.init_buffer(buf, 2048)
    selected = buf.get(asc.int64)
    rank = buf.get(asc.int32)[128:]
    counts = rank[64:]
    asc.duplicate(counts, 0, count=256)
    asc.data_copy(selected, src, count=length)
    asc.set_flag(asc.HardEvent.MTE2_S, 0)
    asc.wait_flag(asc.HardEvent.MTE2_S, 0)
    asc.set_flag(asc.HardEvent.V_S, 0)
    asc.wait_flag(asc.HardEvent.V_S, 0)
    for i in asc.range(length):
        expert = selected.get_value(i).cast(asc.int32)
        seen = counts.get_value(expert)
        rank.set_value(i, seen)
        counts.set_value(expert, seen + 1)
    asc.set_flag(asc.HardEvent.S_MTE3, 0)
    asc.wait_flag(asc.HardEvent.S_MTE3, 0)
    asc.data_copy(h_out, counts, count=256)
    asc.data_copy(r_out, rank, count=(length + 7) // 8 * 8)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _group_scan(hist: asc.GlobalAddress, slot_base: asc.GlobalAddress, desc: asc.GlobalAddress, routes: int,
                tiles: int):
    hg, sg, dg = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    hg.set_global_buffer(hist)
    sg.set_global_buffer(slot_base)
    dg.set_global_buffer(desc)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # Up to 8 tiles (routes <= 512): (8 * 2 + 2) * 1024 + 8192 = 26624 B.
    pipe.init_buffer(buf, 26624)
    h = buf.get(asc.int32)
    prefix = h[8 * 256:]
    totals = prefix[8 * 256:]
    base = totals[256:]
    data = base[256:]
    asc.data_copy(h, hg, count=tiles * 256)
    asc.duplicate(prefix, 0, count=256)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    for t in asc.range(1, tiles):
        asc.add(prefix[t * 256:], prefix[(t - 1) * 256:], h[(t - 1) * 256:], count=256)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.add(totals, prefix[(tiles - 1) * 256:], h[(tiles - 1) * 256:], count=256)
    asc.set_flag(asc.HardEvent.V_S, 0)
    asc.wait_flag(asc.HardEvent.V_S, 0)
    groups = asc.get_block_idx()
    first = asc.get_block_idx()
    for expert in asc.range(256):
        cnt = totals.get_value(expert)
        base.set_value(expert, first)
        if cnt > 0:
            chunks = cnt.ceildiv(16)
            for ch in asc.range(chunks):
                take = (cnt - ch * 16).min(16)
                pos = _GROUPS + groups * 4
                data.set_value(pos, expert)
                data.set_value(pos + 2, take)
                data.set_value(pos + 3, first)
                first = first + take
                groups = groups + 1
    # Header words: [0]=num_groups, [4]=shared_id(0), [6]=shared_rows(batch=routes//8), [7]=shared_first_row(routes).
    # Each 4-word group record holds [expert, head_route, count (<=16), first_packed_row].
    data.set_value(0, groups)
    data.set_value(4, 0)
    data.set_value(6, routes // 8)
    data.set_value(7, routes)
    asc.set_flag(asc.HardEvent.S_V, 0)
    asc.wait_flag(asc.HardEvent.S_V, 0)
    for t in asc.range(tiles):
        asc.add(prefix[t * 256:], prefix[t * 256:], base, count=256)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.set_flag(asc.HardEvent.S_MTE3, 0)
    asc.wait_flag(asc.HardEvent.S_MTE3, 0)
    asc.data_copy(sg, prefix, count=tiles * 256)
    hdr_cnt = ((_GROUPS + groups * 4) + 7) // 8 * 8
    asc.data_copy(dg, data, count=hdr_cnt)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _pack_grouped_inputs(x: asc.GlobalAddress, desc: asc.GlobalAddress, dst: asc.GlobalAddress, routes: int,
                         capacity: asc.ConstExpr[int]):
    order = _GROUPS + 5 * capacity
    rec = asc.GlobalTensor()
    rec.set_global_buffer(desc)
    bid, bnum = asc.get_block_idx(), asc.get_block_num()
    n_it = (routes - bid).ceildiv(bnum) if routes > bid else bid * 0
    src_g, dst_g = asc.GlobalTensor(), asc.GlobalTensor()
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (8192 B): 2 ping-pong banks of 2048-bf16 hidden rows (route // 8 maps top-8 route to token).
    pipe.init_buffer(buf, 8192)
    ub = buf.get(asc.bfloat16)
    for it in asc.range(n_it):
        route = bid + it * bnum
        bank = it % 2
        off = bank * 2048
        dst_row = rec.get_value(order + route)
        src_g.set_global_buffer(x + (route // 8) * 2048)
        dst_g.set_global_buffer(dst + dst_row * 2048)
        if it >= 2:
            asc.wait_flag(asc.HardEvent.MTE3_MTE2, bank)
        asc.data_copy(ub[off:], src_g, count=2048)
        asc.set_flag(asc.HardEvent.MTE2_MTE3, bank)
        asc.wait_flag(asc.HardEvent.MTE2_MTE3, bank)
        asc.data_copy(dst_g, ub[off:], count=2048)
        if it + 2 < n_it:
            asc.set_flag(asc.HardEvent.MTE3_MTE2, bank)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _pack_grouped_fused(x: asc.GlobalAddress, ids: asc.GlobalAddress, ranks: asc.GlobalAddress,
                        slot_base: asc.GlobalAddress, order_out: asc.GlobalAddress, dst: asc.GlobalAddress, batch: int):
    bid, bnum = asc.get_block_idx(), asc.get_block_num()
    n_it = (batch - bid).ceildiv(bnum) if batch > bid else bid * 0
    xg, ig, rg, sbg, og, dg = (asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(),
                               asc.GlobalTensor(), asc.GlobalTensor())
    sbg.set_global_buffer(slot_base)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (8704 B): x_ub[0..4096) bf16 (8192 B, 2 ping-pong 2048-dim rows),
    # id_ub at i64[1024..1032) (8 routed experts), rnk_ub at i32[2080..2096), ord_ub at i32[2096..2112).
    pipe.init_buffer(buf, 8704)
    x_ub = buf.get(asc.bfloat16)
    id_ub = buf.get(asc.int64)[1024:]
    rnk_ub = buf.get(asc.int32)[2080:]
    ord_ub = rnk_ub[16:]
    for it in asc.range(n_it):
        tok = bid + it * bnum
        bank = it % 2
        xo = bank * 2048
        tile = tok // 8
        xg.set_global_buffer(x + tok * 2048)
        ig.set_global_buffer(ids + tok * 8)
        rg.set_global_buffer(ranks + tok * 8)
        og.set_global_buffer(order_out + tok * 8)
        if it >= 2:
            asc.wait_flag(asc.HardEvent.MTE3_MTE2, bank)
        asc.data_copy(x_ub[xo:], xg, count=2048)
        asc.data_copy(id_ub, ig, count=8)
        asc.data_copy(rnk_ub, rg, count=8)
        asc.set_flag(asc.HardEvent.MTE2_S, bank)
        asc.set_flag(asc.HardEvent.MTE2_MTE3, bank)
        asc.wait_flag(asc.HardEvent.MTE2_S, bank)
        for k in asc.static_range(8):
            expert = id_ub.get_value(k).cast(asc.int32)
            dst_row = sbg.get_value(tile * 256 + expert) + rnk_ub.get_value(k)
            ord_ub.set_value(k, dst_row)
        asc.set_flag(asc.HardEvent.S_MTE3, bank)
        asc.wait_flag(asc.HardEvent.MTE2_MTE3, bank)
        asc.wait_flag(asc.HardEvent.S_MTE3, bank)
        asc.data_copy(og, ord_ub, count=8)
        for k in asc.static_range(8):
            dst_row = ord_ub.get_value(k)
            dg.set_global_buffer(dst + dst_row * 2048)
            asc.data_copy(dg, x_ub[xo:], count=2048)
        if it + 2 < n_it:
            asc.set_flag(asc.HardEvent.MTE3_MTE2, bank)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, omit_ffts_address=True)
def _grouped_gate_up(x_packed: asc.GlobalAddress, weights: asc.GlobalAddress, desc: asc.GlobalAddress,
                     output: asc.GlobalAddress, width: asc.ConstExpr[int], step: asc.ConstExpr[int],
                     slab: asc.ConstExpr[int]):
    # Expert gate+up projection: K=2048 hidden -> N=1024 (512 gate + 512 up), M padded to 16.
    # Cube SRAM: A1 [0..4*a_slab B), B1 [4*a_slab B..) double-buffered; A2/B2 double-buffered (256 bf16/fractal);
    # CO1 ping-pong acc0/acc1 = 16 x width fp32 (16 * width * 4 B each).
    depth = 2048
    n_cols = 1024 // width
    groups_k = depth // slab
    n_slots = slab // step
    a_size, a_slab = 16 * step, 16 * slab
    b_size, b_slab = width * step, width * slab
    a1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A1, 0, 2 * a_slab)
    b1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B1, 4 * a_slab, 2 * b_slab)
    a2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A2, 0, 2 * a_size)
    b2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B2, 0, 2 * b_size)
    acc0 = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 0, 16 * width)
    acc1 = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 16 * width * 4, 16 * width)

    records = asc.GlobalTensor()
    records.set_global_buffer(desc)
    total = records.get_value(0) * n_cols
    bid, bnum = asc.get_block_idx(), asc.get_block_num()
    n_jobs = (total - bid).ceildiv(bnum) if total > bid else bid * 0
    total_g = n_jobs * groups_k
    total_s = total_g * n_slots
    src, w, dst = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()

    for ji in asc.range(n_jobs):
        job = bid + ji * bnum
        acc_b = ji % 2
        pos = _GROUPS + (job // n_cols) * 4
        column = (job % n_cols) * width
        expert = records.get_value(pos)
        height = records.get_value(pos + 2)
        first = records.get_value(pos + 3)
        src.set_global_buffer(x_packed + first * depth)
        w.set_global_buffer(weights + (expert * 1024 + column) * depth)
        dst.set_global_buffer(output + first * 1024 + column)
        for g in asc.range(groups_k):
            ig = ji * groups_k + g
            bank = ig % 2
            ao, bo = bank * a_slab, bank * b_slab
            if ig >= 2:
                asc.wait_flag(asc.HardEvent.MTE1_MTE2, bank)
            asc.data_copy(a1[ao:], src[g * slab:], asc.Nd2NzParams(1, height, slab, 0, depth, 16, 1, 0))
            asc.data_copy(b1[bo:], w[g * slab:], asc.Nd2NzParams(1, width, slab, 0, depth, width, 1, 0))
            asc.set_flag(asc.HardEvent.MTE2_MTE1, bank)
            asc.wait_flag(asc.HardEvent.MTE2_MTE1, bank)
            for slot in asc.static_range(n_slots):
                isub = ig * n_slots + slot
                sb = slot % 2
                if isub >= 2:
                    asc.wait_flag(asc.HardEvent.M_MTE1, sb + 4)
                asc.load_data(a2[sb * a_size:], a1[ao + slot * a_size:],
                              asc.LoadData2DParams(0, step // 16, 1, 0, 0, False, 0))
                asc.load_data(b2[sb * b_size:], b1[bo + slot * b_size:],
                              asc.LoadData2DParams(0, b_size // 256, 1, 0, 0, False, 0))
                if slot + 1 == n_slots and ig + 2 < total_g:
                    asc.set_flag(asc.HardEvent.MTE1_MTE2, bank)
                asc.set_flag(asc.HardEvent.MTE1_M, sb)
                asc.wait_flag(asc.HardEvent.MTE1_M, sb)
                if slot == 0:
                    if g == 0 and ji >= 2:
                        asc.wait_flag(asc.HardEvent.FIX_M, acc_b)
                if acc_b == 0:
                    asc.mmad(
                        acc0, a2[sb * a_size:], b2[sb * b_size:],
                        asc.MmadParams(m=16, n=width, k=step, unit_flag=0, cmatrix_source=False,
                                       cmatrix_init_val=(g * n_slots + slot == 0)))
                else:
                    asc.mmad(
                        acc1, a2[sb * a_size:], b2[sb * b_size:],
                        asc.MmadParams(m=16, n=width, k=step, unit_flag=0, cmatrix_source=False,
                                       cmatrix_init_val=(g * n_slots + slot == 0)))
                if isub + 2 < total_s:
                    asc.set_flag(asc.HardEvent.M_MTE1, sb + 4)
        asc.set_flag(asc.HardEvent.M_FIX, acc_b)
        asc.wait_flag(asc.HardEvent.M_FIX, acc_b)
        if acc_b == 0:
            asc.fixpipe(
                dst, acc0,
                asc.FixpipeParamsV220(n_size=width, m_size=height, src_stride=16, dst_stride=1024,
                                      quant_pre=asc.QuantModes.F322BF16), asc.FixpipeConfig.cfg_row_major())
        else:
            asc.fixpipe(
                dst, acc1,
                asc.FixpipeParamsV220(n_size=width, m_size=height, src_stride=16, dst_stride=1024,
                                      quant_pre=asc.QuantModes.F322BF16), asc.FixpipeConfig.cfg_row_major())
        if ji + 2 < n_jobs:
            asc.set_flag(asc.HardEvent.FIX_M, acc_b)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY, omit_ffts_address=True)
def _grouped_down(x: asc.GlobalAddress, weights: asc.GlobalAddress, desc: asc.GlobalAddress, shared: asc.GlobalAddress,
                  output: asc.GlobalAddress, shared_groups: asc.ConstExpr[int], width: asc.ConstExpr[int],
                  step: asc.ConstExpr[int], slab: asc.ConstExpr[int]):
    # Expert down projection: K=512 intermediate -> N=2048 hidden (plus shared expert groups after routed groups).
    # Cube SRAM layout mirrors _grouped_gate_up with depth=512.
    depth = 512
    n_cols = 2048 // width
    groups_k = depth // slab
    n_slots = slab // step
    a_size, a_slab = 16 * step, 16 * slab
    b_size, b_slab = width * step, width * slab
    a1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A1, 0, 2 * a_slab)
    b1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B1, 4 * a_slab, 2 * b_slab)
    a2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A2, 0, 2 * a_size)
    b2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B2, 0, 2 * b_size)
    acc0 = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 0, 16 * width)
    acc1 = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 16 * width * 4, 16 * width)

    records = asc.GlobalTensor()
    records.set_global_buffer(desc)
    groups = records.get_value(0)
    total = (groups + shared_groups) * n_cols
    bid, bnum = asc.get_block_idx(), asc.get_block_num()
    n_jobs = (total - bid).ceildiv(bnum) if total > bid else bid * 0
    total_g = n_jobs * groups_k
    total_s = total_g * n_slots
    a, b, out = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()

    for ji in asc.range(n_jobs):
        job = bid + ji * bnum
        acc_b = ji % 2
        group, col = job // n_cols, (job % n_cols) * width
        pos = _GROUPS + group * 4
        if group >= groups:
            pos = job * 0 + 4
        first, height = records.get_value(pos + 3), records.get_value(pos + 2)
        base = weights + records.get_value(pos) * 2048 * depth
        if group >= groups:
            base = shared
            if shared_groups > 1:
                sh_idx = group - groups
                first = first + sh_idx * 16
                height = (height - sh_idx * 16).min(16)
        a.set_global_buffer(x + first * depth)
        b.set_global_buffer(base + col * depth)
        out.set_global_buffer(output + first * 2048 + col)
        for grp in asc.static_range(groups_k):
            ig = ji * groups_k + grp
            bank = ig % 2
            ao, bo = bank * a_slab, bank * b_slab
            if ig >= 2:
                asc.wait_flag(asc.HardEvent.MTE1_MTE2, bank)
            asc.data_copy(a1[ao:], a[grp * slab:], asc.Nd2NzParams(1, height, slab, 0, depth, 16, 1, 0))
            asc.data_copy(b1[bo:], b[grp * slab:], asc.Nd2NzParams(1, width, slab, 0, depth, width, 1, 0))
            asc.set_flag(asc.HardEvent.MTE2_MTE1, bank)
            asc.wait_flag(asc.HardEvent.MTE2_MTE1, bank)
            for slot in asc.static_range(n_slots):
                isub = ig * n_slots + slot
                sb = slot % 2
                if isub >= 2:
                    asc.wait_flag(asc.HardEvent.M_MTE1, sb + 4)
                asc.load_data(a2[sb * a_size:], a1[ao + slot * a_size:],
                              asc.LoadData2DParams(0, step // 16, 1, 0, 0, False, 0))
                asc.load_data(b2[sb * b_size:], b1[bo + slot * b_size:],
                              asc.LoadData2DParams(0, b_size // 256, 1, 0, 0, False, 0))
                if slot + 1 == n_slots and ig + 2 < total_g:
                    asc.set_flag(asc.HardEvent.MTE1_MTE2, bank)
                asc.set_flag(asc.HardEvent.MTE1_M, sb)
                asc.wait_flag(asc.HardEvent.MTE1_M, sb)
                if slot == 0:
                    if grp == 0 and ji >= 2:
                        asc.wait_flag(asc.HardEvent.FIX_M, acc_b)
                if acc_b == 0:
                    asc.mmad(
                        acc0, a2[sb * a_size:], b2[sb * b_size:],
                        asc.MmadParams(m=16, n=width, k=step, unit_flag=0, cmatrix_source=False,
                                       cmatrix_init_val=(grp * n_slots + slot == 0)))
                else:
                    asc.mmad(
                        acc1, a2[sb * a_size:], b2[sb * b_size:],
                        asc.MmadParams(m=16, n=width, k=step, unit_flag=0, cmatrix_source=False,
                                       cmatrix_init_val=(grp * n_slots + slot == 0)))
                if isub + 2 < total_s:
                    asc.set_flag(asc.HardEvent.M_MTE1, sb + 4)
        asc.set_flag(asc.HardEvent.M_FIX, acc_b)
        asc.wait_flag(asc.HardEvent.M_FIX, acc_b)
        if acc_b == 0:
            asc.fixpipe(
                out, acc0,
                asc.FixpipeParamsV220(n_size=width, m_size=height, src_stride=16, dst_stride=2048,
                                      quant_pre=asc.QuantModes.F322BF16), asc.FixpipeConfig.cfg_row_major())
        else:
            asc.fixpipe(
                out, acc1,
                asc.FixpipeParamsV220(n_size=width, m_size=height, src_stride=16, dst_stride=2048,
                                      quant_pre=asc.QuantModes.F322BF16), asc.FixpipeConfig.cfg_row_major())
        if ji + 2 < n_jobs:
            asc.set_flag(asc.HardEvent.FIX_M, acc_b)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def grouped_decode(x, ids, weights, gate_up, down, shared_down, projected, out=None):
    batch = len(x)
    routes = ids.numel()
    capacity = 64 if routes <= 64 else (128 if routes <= 128 else (256 if routes <= 256 else 512))
    shared_groups = (batch + 15) // 16
    order = _GROUPS + 5 * capacity
    size = order + capacity
    desc = torch.empty(size, dtype=torch.int32, device=x.device)
    x_packed = x.new_empty((routes, 2048))
    if batch > 16:
        tiles = (routes + 63) // 64
        ranks = desc.new_empty(routes)
        hist = desc.new_empty((tiles, 256))
        slot_base = desc.new_empty((tiles, 256))
        launch(_group_hist, tiles, (ids, ranks, hist), (), dimensions=(routes, ))
        launch(_group_scan, 1, (hist, slot_base, desc), (), dimensions=(routes, tiles))
        launch(_pack_grouped_fused, min(56, batch), (x, ids, ranks, slot_base, desc[order:], x_packed), (),
               dimensions=(batch, ))
    else:
        launch(_group_routes, 1, (ids, desc), (capacity, ), dimensions=(routes, ))
        launch(_pack_grouped_inputs, min(56, routes), (x, desc, x_packed), (capacity, ), dimensions=(routes, ))
    packed = x.new_empty((routes, 1024))
    launch(_grouped_gate_up, 28, (x_packed, gate_up, desc, packed), (128, 128, 256))
    active = swiglu(*packed.chunk(2, dim=-1), shared=projected)
    result = x.new_empty((len(active), 2048))
    launch(_grouped_down, 28, (active, down, desc, shared_down, result), (shared_groups, 128, 128, 512))
    # projected columns: [shared_gate(512), shared_up(512), router_logits(256), shared_expert_gate(1) at 1280].
    # 28 AIC / 56 AIV cores on Ascend 950PR; 64 routes/tile = 8 tokens x 8 top-k experts.
    return combine_assignments(result[:routes], weights, ids, desc[order:order + routes], result[routes:],
                               projected[:, 1280:], out=out)
