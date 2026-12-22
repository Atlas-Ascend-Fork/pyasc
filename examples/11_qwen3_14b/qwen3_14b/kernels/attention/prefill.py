# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

from functools import lru_cache

import asc
import torch
from asc.runtime.config import KernelType

from qwen3_14b.config import HF_MAX_CONTEXT
from qwen3_14b.kernels.attention.paged_attention import _SCALE
from qwen3_14b.kernels.gemm.cube import product, query_key
from qwen3_14b.kernels.launch import launch


@asc.jit(kernel_type=KernelType.AIV_ONLY)
def _pack_pages(k: asc.GlobalAddress, v: asc.GlobalAddress, table: asc.GlobalAddress, dense_k: asc.GlobalAddress,
                dense_v: asc.GlobalAddress, pages: int, capacity: int, stride: int = 0,
                head_major: asc.ConstExpr[bool] = False):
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
    owner = job // (8 * pages)
    logical = job // 8 % pages
    page = pt.get_value(owner * stride + logical).cast(asc.int32)
    if page >= 0 and page < capacity:
        src = (page * 128 * 8 + head) * 128
        if head_major:
            src = (page * 8 + head) * 128 * 128
        dest = ((owner * 8 + head) * pages + logical) * 128 * 128
        for which in asc.static_range(2):
            if which == 0:
                asc.data_copy(tile, kt[src:], asc.DataCopyParams(128, 8, 0 if head_major else 56, 0))
            else:
                asc.data_copy(tile, vt[src:], asc.DataCopyParams(128, 8, 0 if head_major else 56, 0))
            asc.set_flag(asc.HardEvent.MTE2_MTE3, 0)
            asc.wait_flag(asc.HardEvent.MTE2_MTE3, 0)
            if which == 0:
                asc.data_copy(ko[dest:], tile, count=128 * 128)
            else:
                asc.data_copy(vo[dest:], tile, count=128 * 128)
            asc.set_flag(asc.HardEvent.MTE3_MTE2, 0)
            asc.wait_flag(asc.HardEvent.MTE3_MTE2, 0)


@asc.jit
def _masked_rows(mask: asc.GlobalAddress, tile: asc.ConstExpr[int], scores: asc.GlobalAddress, probs: asc.GlobalAddress,
                 first: int, start: int, queries: asc.ConstExpr[int], width: int, capacity: asc.ConstExpr[int],
                 narrow: asc.ConstExpr[bool], group: asc.ConstExpr[int], stripe: asc.ConstExpr[int]):
    sg, pg = asc.GlobalTensor(), asc.GlobalTensor()
    sg.set_global_buffer(scores)
    pg.set_global_buffer(probs)
    # Each row retains its own HF max, 64-lane sum and BF16 rounding.
    total = group * width
    storage = group * capacity
    fp = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 0, storage)
    # After scaled scores have been rounded and expanded again, this raw
    # input tile is dead until the final BF16 output cast.
    raw = asc.LocalTensor(asc.bfloat16, asc.TPosition.VECCALC, 4 * storage, storage)
    tmp = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 4 * storage, group * 64)
    stat = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 4 * storage + group * 256, group * 8)
    stride = (tile + 255) // 256 * 32
    mask_gm = asc.GlobalTensor()
    mask_gm.set_global_buffer(mask)
    extra = 4 * storage + group * 288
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
    if narrow:
        pitch = asc.BinaryRepeatParams(1, 1, 1, 8, 8, width // 8)
        for col in asc.range(width // 64):
            asc.add(tmp, tmp, fp[col * 64:], 64, group, pitch)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
    else:
        for part in asc.range(width // (stripe * 64)):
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


def probability_layout(width):
    # The BF16 staging tile overlaps the reductions only after its final read.
    # Above 4096 columns only four complete rows fit in scratch.
    group = 32 if width <= 1024 else 16 if width < 2048 else 8 if width <= 4096 else 4
    if width // 8 <= 255:
        return group, 1
    # Four 64-column steps divide every complete 256-token panel.
    # Keep the two-step fallback for an odd number of pages.
    return group, 4 if width % 256 == 0 else 2


@asc.jit(matmul_cube_only=True, kernel_type=KernelType.MIX_AIC_1_2, insert_sync=False, auto_sync=False)
def _resident(q: asc.GlobalAddress, mask: asc.GlobalAddress, keys: asc.GlobalAddress, values: asc.GlobalAddress,
              scores: asc.GlobalAddress, probs: asc.GlobalAddress, out: asc.GlobalAddress, width: int,
              capacity: asc.ConstExpr[int], narrow: asc.ConstExpr[bool], fragments: asc.ConstExpr[int],
              group: asc.ConstExpr[int], stripe: asc.ConstExpr[int], start: int, span: int, rotate: asc.ConstExpr[bool],
              origin: int, direction: int, low: int, high: int, rows: int, owners: int = 1):
    query, key, value = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    score, prob, output = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    query.set_global_buffer(q)
    key.set_global_buffer(keys)
    value.set_global_buffer(values)
    score.set_global_buffer(scores)
    prob.set_global_buffer(probs)
    output.set_global_buffer(out)
    core = asc.get_block_idx() // asc.get_task_ratio()
    if asc.ascend_is_aic():
        # Prime both heads, then replace only the slot whose PV just finished.
        # The other head can still be in the vector reduction at this point.
        for turn in asc.range(fragments * owners + 1):
            for slot in asc.static_range(2):
                head = slot * 20 + core
                if turn > 0:
                    fragment = (turn - 1) % fragments
                    owner = (turn - 1) // fragments
                    visible = start + (fragment + 1) * 128
                    asc.cross_core_wait_flag(2 * slot + 1, mode_id=0, pipe=asc.PipeID.PIPE_S)
                    dest = (owner * rows + fragment * 128) * 5120 + head * 128
                    depth = width if rotate else visible
                    product(prob[head * 128 * width:], value[(owner * 8 + head // 5) * span * 128:], output[dest:], 128,
                            128, depth, width, 128, 5120, False, rotate=rotate, origin=origin, direction=direction)
                if turn < fragments * owners:
                    fragment = turn % fragments
                    owner = turn // fragments
                    visible = start + (fragment + 1) * 128
                    qa = (owner * rows + fragment * 128) * 5120 + head * 128
                    kb = (owner * 8 + head // 5) * span * 128
                    for section in asc.static_range(3):
                        begin = core * 0
                        end = low.min(visible)
                        if section == 1:
                            begin, end = low.min(visible), high.min(visible)
                        elif section == 2:
                            begin, end = high.min(visible), visible
                        if end > begin:
                            query_key(query[qa:], key[kb + begin * 128:], score[head * 128 * width + begin:], 128,
                                      end - begin, width, 128, 5120, section == 1)
                    asc.cross_core_set_flag(2 * slot, mode_id=2, pipe=asc.PipeID.PIPE_FIX)
    if asc.ascend_is_aiv():
        for part in asc.range(fragments * owners):
            fragment = part % fragments
            for slot in asc.static_range(2):
                head = slot * 20 + core
                asc.cross_core_wait_flag(2 * slot, mode_id=0, pipe=asc.PipeID.PIPE_S)
                base = head * 128 * width
                for row in asc.range(asc.get_sub_block_idx(), 128 // group, 2):
                    _masked_rows(mask, fragments * 128, scores + base, probs + base, row * group,
                                 start + fragment * 128, 128, width, capacity, narrow, group, stripe)
                asc.cross_core_set_flag(2 * slot + 1, mode_id=2, pipe=asc.PipeID.PIPE_MTE3)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def resident_prefill(q, keys, values, scores, probs, out, start, span, spec, row_offset, depth, bounds, owners=1):
    rows = len(q) // owners
    device = q.device
    low, high = bounds
    for first in range(0, rows, 256):
        count = min(256, rows - first)
        width = start + first + count
        origin, direction = 0, 1
        if spec:
            run, shift, stripes = spec
            index = (row_offset + first) // run
            if index < stripes:
                direction = -1 if index % 2 else 1
                origin = (index // 2 * shift // 256 - index % 2) % ((depth + 255) // 256)
                if origin >= width // 256:
                    origin = width // 256 - 1 if direction < 0 else 0
        rotate = bool(origin or direction < 0)
        group, stripe = probability_layout(width)
        # Up to 32K live BF16 elements share an allocation class. Masks, output
        # pitch and sequential 64-lane sums continue to use the actual width.
        capacity = min(32768 // group, (HF_MAX_CONTEXT + 127) // 128 * 128)
        launch(_resident, 20, device, q[first:], _diagonal(count, device), keys, values, scores, probs, out[first:],
               width, capacity, width // 8 <= 255, count // 128, group, stripe, start + first, span, rotate, origin,
               direction, low, high, rows, owners)
    return out


def run(q, k, v, table, start, logical_rows, row_offset, *, out=None, bounds=(0, 0), owners=1):
    from qwen3_14b.kernels.attention.paged_attention import _PV_TILING
    depth = start - row_offset + logical_rows
    spec = _PV_TILING.get((logical_rows, depth))
    rows = len(q) // owners
    span = start + rows
    keys = q.new_empty((owners * 8, span, 128))
    values = q.new_empty((owners * 8, span, 128))
    if out is None:
        out = q.new_empty((len(q), 5120))
    scores, probs = (q.new_empty((40, 128, span)) for _ in range(2))
    launch(_pack_pages, owners * 8 * (span // 128), q.device, k, v, table, keys, values, span // 128, k.size(0),
           table.shape[-1],
           k.stride(1) == 128)
    return resident_prefill(q, keys, values, scores, probs, out, start, span, spec, row_offset, depth, bounds, owners)
