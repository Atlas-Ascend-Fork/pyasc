# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Pipeline two independent BF16 query tiles across each Cube and its two Vector cores."""
from functools import lru_cache
from itertools import groupby

import asc
import asc.lib.runtime as rt
from asc.runtime.config import KernelType
import torch
from qwen3_pyasc.kernels.attention.hf_paged_attention import _hf_probability_rows, _tiling, _SCALE
from qwen3_pyasc.kernels.gemm.linear_bf16 import _workspace
from qwen3_pyasc.runtime.decode_buffers import decode_empty
from qwen3_pyasc.runtime.launch import launch
from qwen3_pyasc.runtime.qwen_launch_args import readonly_launch_argument


@asc.jit(kernel_type=KernelType.AIV_ONLY)
def _pack_pages(k: asc.GlobalAddress, v: asc.GlobalAddress, table: asc.GlobalAddress, dense_k: asc.GlobalAddress,
                dense_v: asc.GlobalAddress, pages: int, capacity: int):
    kt, vt, pt, ko, vo = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(
    ), asc.GlobalTensor()
    kt.set_global_buffer(k)
    vt.set_global_buffer(v)
    pt.set_global_buffer(table)
    ko.set_global_buffer(dense_k)
    vo.set_global_buffer(dense_v)
    asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, pt)
    tile = asc.LocalTensor(asc.bfloat16, asc.TPosition.VECCALC, 0, 128 * 128)
    job = asc.get_block_idx()
    head = job % 8
    logical = job // 8
    page = pt.get_value(logical).cast(asc.int32)
    if page >= 0 and page < capacity:
        src = (page * 128 * 8 + head) * 128
        dest = (head * pages + logical) * 128 * 128
        for which in asc.static_range(2):
            if which == 0:
                asc.data_copy(tile, kt[src:], asc.DataCopyParams(128, 8, 56, 0))
            else:
                asc.data_copy(tile, vt[src:], asc.DataCopyParams(128, 8, 56, 0))
            asc.set_flag(asc.HardEvent.MTE2_MTE3, 0)
            asc.wait_flag(asc.HardEvent.MTE2_MTE3, 0)
            if which == 0:
                asc.data_copy(ko[dest:], tile, count=128 * 128)
            else:
                asc.data_copy(vo[dest:], tile, count=128 * 128)
            asc.set_flag(asc.HardEvent.MTE3_MTE2, 0)
            asc.wait_flag(asc.HardEvent.MTE3_MTE2, 0)


@asc.jit(kernel_type=KernelType.AIV_ONLY)
def _move_heads(x: asc.GlobalAddress, y: asc.GlobalAddress, count: asc.ConstExpr[int], pack: asc.ConstExpr[bool],
                head_major_tile: asc.ConstExpr[bool]):
    src, dst = asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(x)
    dst.set_global_buffer(y)
    block = asc.get_block_idx()
    if head_major_tile:
        first = block // 40 * count
        head = block % 40
    else:
        core = block // 5 % 16
        first = (block // 80 * 2 + core % 2) * count
        head = core // 2 * 5 + block % 5
    offset = (first * 40 + head) * 128
    local = asc.LocalTensor(asc.bfloat16, asc.TPosition.VECCALC, 0, count * 128)
    if pack:
        asc.data_copy(local, src[offset:], asc.DataCopyParams(count, 8, 312, 0))
    else:
        asc.data_copy(local, src[block * count * 128:], count=count * 128)
    asc.set_flag(asc.HardEvent.MTE2_MTE3)
    asc.wait_flag(asc.HardEvent.MTE2_MTE3)
    if pack:
        asc.data_copy(dst[block * count * 128:], local, count=count * 128)
    else:
        asc.data_copy(dst[offset:], local, asc.DataCopyParams(count, 8, 0, 312))
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit
def _masked_rows(mask: asc.GlobalAddress, tile: asc.ConstExpr[int], scores: asc.GlobalAddress, probs: asc.GlobalAddress,
                 first: int, start: int, queries: asc.ConstExpr[int], width: asc.ConstExpr[int],
                 group: asc.ConstExpr[int], stripe: asc.ConstExpr[int]):
    sg, pg = asc.GlobalTensor(), asc.GlobalTensor()
    sg.set_global_buffer(scores)
    pg.set_global_buffer(probs)
    # Each row retains its own HF max, 64-lane sum and BF16 rounding.
    total = group * width
    fp = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 0, total)
    # After scaled scores have been rounded and expanded again, this raw
    # input tile is dead until the final BF16 output cast.
    raw = asc.LocalTensor(asc.bfloat16, asc.TPosition.VECCALC, 4 * total, total)
    tmp = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 4 * total, group * 64)
    stat = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 4 * total + group * 256, group * 8)
    stride = (tile + 255) // 256 * 32
    mask_gm = asc.GlobalTensor()
    mask_gm.set_global_buffer(mask)
    extra = 4 * total + group * 288
    mask_ub = asc.LocalTensor(asc.uint8, asc.TPosition.VECCALC, extra, stride * group)
    stage = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, extra, group * 64 * stripe)
    mask_row = start + first % queries - (width - tile)
    asc.data_copy(raw, sg[first * width:], count=total)
    asc.set_flag(asc.HardEvent.MTE2_V)
    asc.wait_flag(asc.HardEvent.MTE2_V)
    asc.cast(fp, raw, asc.RoundMode.CAST_NONE, count=total)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.muls(fp, fp, _SCALE, count=total)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(raw, fp, asc.RoundMode.CAST_RINT, count=total)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(fp, raw, asc.RoundMode.CAST_NONE, count=total)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.set_flag(asc.HardEvent.V_MTE2)
    asc.wait_flag(asc.HardEvent.V_MTE2)
    asc.data_copy(mask_ub, mask_gm[mask_row * stride:], count=stride * group)
    asc.set_flag(asc.HardEvent.MTE2_V)
    asc.wait_flag(asc.HardEvent.MTE2_V)
    for row in range(group):
        last_tile = row * width + width - tile
        asc.select(fp[last_tile:], mask_ub[row * stride:], fp[last_tile:], -3e38,
                   sel_mode=asc.SelMode.VSEL_TENSOR_SCALAR_MODE, count=tile)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    for row in asc.static_range(group):
        asc.whole_reduce_max(tmp[row * 64:], fp[row * width:], 64, width // 64, 1, 1, 8,
                             asc.ReduceOrder.ORDER_ONLY_VALUE)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.whole_reduce_max(stat, tmp, width // 64, group, 1, 1, 8, asc.ReduceOrder.ORDER_ONLY_VALUE)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.brcb(tmp, stat, (group + 7) // 8, asc.BrcbRepeatParams(1, 8))
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    broadcast = asc.BinaryRepeatParams(1, 1, 0, 8, 8, 0)
    for row in asc.static_range(group):
        asc.sub(fp[row * width:], fp[row * width:], tmp[row * 8:], 64, width // 64, broadcast)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.exp(fp, fp, count=total)
    asc.duplicate(tmp, 0.0, count=group * 64)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    if width // 8 <= 255:
        pitch = asc.BinaryRepeatParams(1, 1, 1, 8, 8, width // 8)
        for col in asc.static_range(width // 64):
            asc.add(tmp, tmp, fp[col * 64:], 64, group, pitch)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
    else:
        for part in asc.static_range(width // (stripe * 64)):
            for owner in asc.static_range(group):
                asc.copy(stage[owner * 64:], fp[owner * width + part * stripe * 64:], 64, stripe,
                         asc.CopyRepeatParams(1, 1, 8 * group, 8))
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            for col in asc.static_range(stripe):
                asc.add(tmp, tmp, stage[col * group * 64:], 64, group, asc.BinaryRepeatParams(1, 1, 1, 8, 8, 8))
                asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.whole_reduce_sum(stat, tmp, 64, group, 1, 1, 8)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.brcb(tmp, stat, (group + 7) // 8, asc.BrcbRepeatParams(1, 8))
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    for row in asc.static_range(group):
        asc.div(fp[row * width:], fp[row * width:], tmp[row * 8:], 64, width // 64, broadcast)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(raw, fp, asc.RoundMode.CAST_RINT, count=total)
    asc.set_flag(asc.HardEvent.V_MTE3)
    asc.wait_flag(asc.HardEvent.V_MTE3)
    asc.data_copy(pg[first * width:], raw, count=total)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@lru_cache(maxsize=8)
def _diagonal(tile, device):
    rows = []
    for row in range(tile):
        rows.append(
            [min(255, (1 << min(8, max(0, row + 1 - byte * 8))) - 1) for byte in range((tile + 255) // 256 * 32)])
    return torch.tensor(rows, dtype=torch.uint8, device=device)


@asc.jit(matmul_cube_only=True, kernel_type=KernelType.MIX_AIC_1_2, insert_sync=False, auto_sync=False)
def _pipelined(q: asc.GlobalAddress, mask: asc.GlobalAddress, keys: asc.GlobalAddress, values: asc.GlobalAddress,
               scores: asc.GlobalAddress, probs: asc.GlobalAddress, out: asc.GlobalAddress, scratch: asc.GlobalAddress,
               tq: asc.adv.TCubeTiling, tp: asc.adv.TCubeTiling, count: asc.ConstExpr[int], width: asc.ConstExpr[int],
               tiles: asc.ConstExpr[int], group: asc.ConstExpr[int], stripe: asc.ConstExpr[int], start: int, span: int):
    query, key, value, score, prob, output = (asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(),
                                              asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor())
    query.set_global_buffer(q)
    key.set_global_buffer(keys)
    value.set_global_buffer(values)
    score.set_global_buffer(scores)
    prob.set_global_buffer(probs)
    output.set_global_buffer(out)
    core = asc.get_block_idx() // asc.get_task_ratio()
    rows = 5 * count
    # CANN ReduceMax on each Vector subcore obtains the active TPipe for its events.
    pipe = asc.TPipe()
    if asc.ascend_is_aic():
        cfg = asc.adv.MatmulConfig(enable_get_tensor_c=False, enable_set_bias=False, enable_quant_vector=False,
                                   enable_set_define_data=False, iterate_mode=asc.IterateMode.ITERATE_MODE_ALL,
                                   enable_mix_dual_master=True)
        nd = asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, asc.bfloat16, False)
        trans = asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, asc.bfloat16, True)
        final = asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, asc.bfloat16)
        bias = asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, asc.float32)
        qk = asc.adv.Matmul(a=nd, b=trans, c=final, bias=bias, matmul_config=cfg)
        pv = asc.adv.Matmul(a=nd, b=nd, c=final, bias=bias, matmul_config=cfg)
        asc.adv.register_matmul(pipe, scratch, qk, tq)
        asc.adv.register_matmul(pipe, scratch + 8 * 1024 * 1024, pv, tp)
        for slot in asc.static_range(tiles):
            base = (slot * 16 + core) * rows
            live = width - (tiles - slot - 1) * count * 2
            qk.set_org_shape(rows, width, 128, 128)
            qk.set_tensor_a(query[base * 128:], False)
            qk.set_tensor_b(key[(core // 2) * span * 128:], True)
            qk.set_tail(rows, live, 128)
            qk.iterate_all(score[base * width:])
            asc.pipe_barrier(asc.PipeID.PIPE_ALL)
            asc.cross_core_set_flag(2 * slot, mode_id=2, pipe=asc.PipeID.PIPE_FIX)
        for slot in asc.static_range(tiles):
            asc.cross_core_wait_flag(2 * slot + 1, mode_id=0, pipe=asc.PipeID.PIPE_S)
            base = (slot * 16 + core) * rows
            live = width - (tiles - slot - 1) * count * 2
            pv.set_org_shape(rows, 128, width, width)
            pv.set_tensor_a(prob[base * width:], False)
            pv.set_tensor_b(value[(core // 2) * span * 128:], False)
            pv.set_tail(rows, 128, live)
            pv.iterate_all(output[base * 128:])
        qk.end()
        pv.end()
    if asc.ascend_is_aiv():
        for slot in asc.static_range(tiles):
            asc.cross_core_wait_flag(2 * slot, mode_id=0, pipe=asc.PipeID.PIPE_S)
            begin = start + (2 * slot + core % 2) * count
            base = (slot * 16 + core) * rows * width
            for row in asc.range(asc.get_sub_block_idx(), rows // group, 2):
                if width <= 4096:
                    _masked_rows(mask, tiles * count * 2, scores + base, probs + base, row * group, begin, count, width,
                                 group, stripe)
                else:
                    _hf_probability_rows(scores + base, probs + base, row * group, begin, count, width, group)
            asc.cross_core_set_flag(2 * slot + 1, mode_id=2, pipe=asc.PipeID.PIPE_MTE3)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def _use_resident_prefill(span):
    return 3072 <= span <= 4096


def prepare_prompt_spans(sequences, arena):
    """Reserve graph-owned storage for contiguous token ranges of each logical request."""
    from qwen3_pyasc.model.scheduling import hf_attention_segments

    plan = []
    sizes = {}
    for owner, entries in groupby(hf_attention_segments(sequences), key=lambda entry: entry[0]):
        spans = list(entries)
        _, first, _, start = spans[0]
        rows = sum(count for _, _, count, _ in spans)
        offset = 0
        aligned = start >= 0 and start % 128 == 0 and 512 <= rows <= 4096 and start + rows <= 4224
        for _, row, count, position in spans:
            aligned = aligned and row == first + offset and position == start + offset and count % 128 == 0
            offset += count
        if not aligned:
            plan.extend((*entry, False) for entry in spans)
            continue
        plan.append((owner, first, rows, start, True))
        span = start + rows
        tile = 256 if rows == 4096 else 128
        score_rows = 40 * 128 if _use_resident_prefill(span) else 2 * 8 * 5 * tile
        for roles, elements in [(('keys', 'values'), 8 * span * 128), (('query', 'out'), rows * 5120),
                                (('scores', 'probs'), score_rows * span)]:
            for role in roles:
                key = ('pipeline_attention', role)
                sizes[key] = max(sizes.get(key, 0), elements)
    if not sizes:
        return None
    arena.capacities.update(sizes)
    arena.max_bytes += 2 * sum(sizes.values())
    return plan


def probability_layout(width):
    # The BF16 staging tile overlaps the reductions only after its final read.
    # The scalar fallback above 4096 columns uses four complete rows of scratch.
    if width > 4096:
        return 4, 1
    group = 32 if width <= 1024 else 16 if width <= 2048 else 8
    if width // 8 <= 255:
        return group, 1
    # The vector repeat stride is eight bits. Transpose groups of 64 columns
    # into the remaining UB when the original row stride cannot be expressed.
    for stripe in (16, 8, 4, 2, 1):
        if width % (64 * stripe) == 0 and 4 * group * width + group * (288 + 256 * stripe) <= 192 * 1024:
            return group, stripe
    raise ValueError('Unsupported aligned probability tile')


def pipelined_prefill(q, k, v, pages, start, out):
    rows = len(q)
    span = start + rows
    if (q.shape != (rows, 40, 128) or k.ndim != 4 or k.shape[1:] != (128, 8, 128) or v.shape != k.shape or k.size(0) < 1
            or out.shape != (rows, 5120) or pages.ndim != 1 or pages.dtype != torch.int32 or pages.numel() < span // 128
            or not 512 <= rows <= 4096 or rows % 128 or start < 0 or start % 128 or span > 4224
            or any(x.dtype != torch.bfloat16 for x in (q, k, v, out))
            or any(x.device != q.device or not x.is_contiguous() for x in (q, k, v, pages, out))):
        raise ValueError('Expected a page-aligned 14B prompt and contiguous BF16 BSND cache')

    def buf(name, shape):
        return decode_empty(('pipeline_attention', name), shape, dtype=q.dtype, device=q.device)

    tile = 256 if rows == 4096 else 128
    count = tile // 2
    keys, values = [buf(role, (8, span, 128)) for role in ('keys', 'values')]
    query, packed = [buf(role, (rows, 5120)) for role in ('query', 'out')]
    launch(_pack_pages, 8 * (span // 128), q.device, k, v, pages, keys, values, span // 128, k.size(0))
    if _use_resident_prefill(span):
        from qwen3_pyasc.kernels.attention.resident_prefill import resident_prefill
        scores, probs = [buf(role, (40, 128, span)) for role in ('scores', 'probs')]
        return resident_prefill(q, keys, values, query, packed, scores, probs, out, start, span)
    scores, probs = [buf(role, (min(2, rows // tile), 16, 5 * count, span)) for role in ('scores', 'probs')]
    launch(_move_heads, rows // tile * 80, q.device, q, query, count, True, False)
    for i in range(0, rows, 2 * tile):
        tiles = min(2, (rows - i) // tile)
        width = start + i + tiles * tile
        group, stripe = probability_layout(width)
        tq = readonly_launch_argument(_tiling(5 * count, width, 128, True, rt.current_device(), rt.get_soc_version()))
        tp = readonly_launch_argument(_tiling(5 * count, 128, width, False, rt.current_device(), rt.get_soc_version()))
        launch(_pipelined, 16, q.device, query[i:], _diagonal(tiles * tile, q.device), keys, values, scores, probs,
               packed[i:], _workspace(q.device), tq, tp, count, width, tiles, group, stripe, start + i, span)
    launch(_move_heads, rows // tile * 80, q.device, packed, out, count, False, False)
    return out
