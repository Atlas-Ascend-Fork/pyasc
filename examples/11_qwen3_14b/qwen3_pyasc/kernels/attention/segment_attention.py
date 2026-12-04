# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Sequential mixed attention with persistent QK/PV resources per launch.

Page order, Cube tiling, FP32 reduction and BF16 rounding match the separate
operators. One AIV subcore per Cube owns vector rows; both join every SyncAll.
The existing 16 MiB workspace is partitioned into two fixed 8 MiB regions.
"""
import math
import torch
import asc
import asc.runtime.config as config
from qwen3_pyasc.runtime.qwen_launch_args import readonly_launch_argument
from qwen3_pyasc.runtime.launch import launch
from qwen3_pyasc.kernels.gemm.linear_bf16 import _build_tiling, _workspace
from qwen3_pyasc.kernels.three_groups import _gather_paged_history_owned

STATE_STRIDE = 128
_WORKSPACE_HALF = 8 * 1024 * 1024


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.MIX_AIC_1_2, insert_sync=False, auto_sync=False)
def _segment_attention_kernel(
        q: asc.GlobalAddress, keys: asc.GlobalAddress, values: asc.GlobalAddress, output: asc.GlobalAddress,
        queries: asc.GlobalAddress, scores: asc.GlobalAddress, probabilities: asc.GlobalAddress,
        page_output: asc.GlobalAddress, max_state: asc.GlobalAddress, sum_state: asc.GlobalAddress,
        alpha: asc.GlobalAddress, beta: asc.GlobalAddress, accumulated: asc.GlobalAddress, attended: asc.GlobalAddress,
        scratch: asc.GlobalAddress, tq: asc.adv.TCubeTiling, tp: asc.adv.TCubeTiling, tokens: asc.ConstExpr[int],
        qheads: asc.ConstExpr[int], kvheads: asc.ConstExpr[int], dim: asc.ConstExpr[int], rows: asc.ConstExpr[int],
        padded: asc.ConstExpr[int], tile: asc.ConstExpr[int], history: int, start: int, pages: int,
        rounded: asc.ConstExpr[bool], reciprocal: asc.ConstExpr[bool], scale: asc.ConstExpr[float],
        projection_weight: asc.GlobalAddress, projected: asc.GlobalAddress, projection_input: asc.GlobalAddress,
        projection_rows: int, to: asc.adv.TCubeTiling, fuse_projection: asc.ConstExpr[bool],
        history_kc: asc.GlobalAddress, history_vc: asc.GlobalAddress, history_table: asc.GlobalAddress,
        history_batch: int, history_end: int, table_stride: asc.ConstExpr[int], physical_pages: asc.ConstExpr[int],
        gather_history: asc.ConstExpr[bool]):
    core = asc.get_block_idx() // asc.get_task_ratio()
    blocks = asc.get_block_num()
    if gather_history:
        if asc.ascend_is_aiv():
            if asc.get_sub_block_idx() == 0:
                for gather_head in asc.range(core, kvheads, blocks):
                    _gather_paged_history_owned(history_kc, history_vc, history_table, keys, values, history_batch,
                                                history_end, history, table_stride, physical_pages, kvheads, dim, False,
                                                gather_head)
        asc.sync_all(is_aiv_only=False)
    pipe = asc.TPipe()
    qgm, kgm, vgm, outgm = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    querygm, scoregm, probgm, pvgm = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    attendedgm = asc.GlobalTensor()
    qgm.set_global_buffer(q)
    kgm.set_global_buffer(keys)
    vgm.set_global_buffer(values)
    outgm.set_global_buffer(output)
    attendedgm.set_global_buffer(attended)
    querygm.set_global_buffer(queries)
    scoregm.set_global_buffer(scores)
    probgm.set_global_buffer(probabilities)
    pvgm.set_global_buffer(page_output)
    mm_config = asc.adv.MatmulConfig(enable_get_tensor_c=False, enable_set_bias=False, enable_quant_vector=False,
                                     enable_set_define_data=False, iterate_mode=asc.IterateMode.ITERATE_MODE_ALL,
                                     enable_mix_dual_master=True)
    # Distinct object types avoid reusing a nested helper's first transpose constant.
    qk = asc.adv.Matmul(a=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, qgm.dtype, False),
                        b=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, kgm.dtype,
                                             True), c=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND,
                                                                         scoregm.dtype),
                        bias=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND,
                                                asc.float32), matmul_config=mm_config)
    pv = asc.adv.Matmul(a=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, probgm.dtype, False),
                        b=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, vgm.dtype, False),
                        c=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND,
                                             pvgm.dtype), bias=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND,
                                                                                  asc.float32), matmul_config=mm_config)
    if asc.ascend_is_aic():
        asc.adv.register_matmul(pipe, scratch, qk, tq)
        asc.adv.register_matmul(pipe, scratch + _WORKSPACE_HALF, pv, tp)
    vector = asc.LocalTensor(q.dtype, asc.TPosition.VECCALC, 0, dim)
    for head in asc.range(kvheads):
        if asc.ascend_is_aiv():
            if asc.get_sub_block_idx() == 0:
                for row in asc.range(core, padded, blocks):
                    if row < rows:
                        source = ((row % tokens) * qheads + head * (qheads // kvheads) + row // tokens) * dim
                        asc.data_copy(vector, qgm[source:], count=dim)
                        asc.set_flag(asc.HardEvent.MTE2_MTE3)
                        asc.wait_flag(asc.HardEvent.MTE2_MTE3)
                    else:
                        asc.duplicate(vector, 0.0, count=dim)
                        asc.set_flag(asc.HardEvent.V_MTE3)
                        asc.wait_flag(asc.HardEvent.V_MTE3)
                    asc.data_copy(querygm[row * dim:], vector, count=dim)
                    asc.set_flag(asc.HardEvent.MTE3_MTE2)
                    asc.wait_flag(asc.HardEvent.MTE3_MTE2)
                    asc.set_flag(asc.HardEvent.MTE3_V)
                    asc.wait_flag(asc.HardEvent.MTE3_V)
        asc.sync_all(is_aiv_only=False)
        for page in asc.range(pages):
            offset = head * history * dim + page * tile * dim
            if asc.ascend_is_aic():
                if core < tq.used_core_num:
                    mb = tq.m.ceildiv(tq.single_core_m)
                    for block in asc.range(core, mb * tq.n.ceildiv(tq.single_core_n), tq.used_core_num):
                        mi, ni = block % mb, block // mb
                        qk.set_org_shape(tq.m, tq.n, tq.k_a, tq.k_b)
                        qk.set_tensor_a(querygm[mi * tq.k_a * tq.single_core_m:], False)
                        qk.set_tensor_b(kgm[offset + ni * tq.single_core_n * tq.k_b:], True)
                        qk.set_tail((tq.m - mi * tq.single_core_m).min(tq.single_core_m),
                                    (tq.n - ni * tq.single_core_n).min(tq.single_core_n))
                        qk.iterate_all(scoregm[mi * tq.n * tq.single_core_m + ni * tq.single_core_n:])
            asc.sync_all(is_aiv_only=False)
            if asc.ascend_is_aiv():
                if asc.get_sub_block_idx() == 0:
                    for row in asc.range(core, padded, blocks):
                        probability_row(scores, probabilities, max_state, sum_state, alpha, beta, start, tokens,
                                        page * tile, page == 0, scale, True, rounded, rows, tile, row)
            asc.sync_all(is_aiv_only=False)
            if asc.ascend_is_aic():
                if core < tp.used_core_num:
                    mb_pv = tp.m.ceildiv(tp.single_core_m)
                    for block_pv in asc.range(core, mb_pv * tp.n.ceildiv(tp.single_core_n), tp.used_core_num):
                        mi_pv, ni_pv = block_pv % mb_pv, block_pv // mb_pv
                        pv.set_org_shape(tp.m, tp.n, tp.k_a, tp.k_b)
                        pv.set_tensor_a(probgm[mi_pv * tp.k_a * tp.single_core_m:], False)
                        pv.set_tensor_b(vgm[offset + ni_pv * tp.single_core_n:], False)
                        pv.set_tail((tp.m - mi_pv * tp.single_core_m).min(tp.single_core_m),
                                    (tp.n - ni_pv * tp.single_core_n).min(tp.single_core_n))
                        pv.iterate_all(pvgm[mi_pv * tp.n * tp.single_core_m + ni_pv * tp.single_core_n:])
            asc.sync_all(is_aiv_only=False)
            if asc.ascend_is_aiv():
                if asc.get_sub_block_idx() == 0:
                    for row in asc.range(core, rows, blocks):
                        online_row(page_output, accumulated, alpha, beta, dim, page == 0, row)
            asc.sync_all(is_aiv_only=False)
        if asc.ascend_is_aiv():
            if asc.get_sub_block_idx() == 0:
                for row in asc.range(core, rows, blocks):
                    normalize_row(accumulated, sum_state, attended, dim, reciprocal, row)
        asc.sync_all(is_aiv_only=False)
        if asc.ascend_is_aiv():
            if asc.get_sub_block_idx() == 0:
                for row in asc.range(core, rows, blocks):
                    target = ((row % tokens) * qheads + head * (qheads // kvheads) + row // tokens) * dim
                    asc.data_copy(vector, attendedgm[row * dim:], count=dim)
                    asc.set_flag(asc.HardEvent.MTE2_MTE3)
                    asc.wait_flag(asc.HardEvent.MTE2_MTE3)
                    asc.data_copy(outgm[target:], vector, count=dim)
                    asc.set_flag(asc.HardEvent.MTE3_MTE2)
                    asc.wait_flag(asc.HardEvent.MTE3_MTE2)
        asc.sync_all(is_aiv_only=False)
    if asc.ascend_is_aic():
        qk.end()
        pv.end()
        if fuse_projection:
            # All attention rows have been scattered and synchronized above.
            # Reclaim the previous Matmul resources before registering O.
            pipe.reset()
            oa, ow, oc = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
            oa.set_global_buffer(projection_input)
            ow.set_global_buffer(projection_weight)
            oc.set_global_buffer(projected)
            om = asc.adv.Matmul(a=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, oa.dtype, False),
                                b=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, ow.dtype,
                                                     False), c=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND,
                                                                                  oc.dtype),
                                bias=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, asc.float32))
            asc.adv.register_matmul(pipe, scratch, om, to)
            if core < to.used_core_num:
                mb_o = to.m.ceildiv(to.single_core_m)
                for tile_o in asc.range(core, mb_o * to.n.ceildiv(to.single_core_n), to.used_core_num):
                    mi_o, ni_o = tile_o % mb_o, tile_o // mb_o
                    remain = projection_rows - mi_o * to.single_core_m
                    if remain > 0:
                        om.set_org_shape(to.m, to.n, to.k_a, to.k_b)
                        om.set_tensor_a(oa[mi_o * to.k_a * to.single_core_m:], False)
                        om.set_tensor_b(ow[ni_o * to.single_core_n:], False)
                        om.set_tail((to.m - mi_o * to.single_core_m).min(to.single_core_m).min(remain),
                                    (to.n - ni_o * to.single_core_n).min(to.single_core_n))
                        om.iterate_all(oc[mi_o * to.n * to.single_core_m + ni_o * to.single_core_n:])
            om.end()
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def attention_segment(q, keys, values, output, start, count, tile, mode, *, projection_weight=None, projection_out=None,
                      projection_input=None, projection_rows=None, history_source=None):
    from qwen3_pyasc.runtime.decode_buffers import decode_empty
    heads, history, dim = keys.shape
    rows = count * (q.shape[1] // heads)
    padded = (rows + 15) // 16 * 16
    device = q.device

    def alloc(name, shape, dtype=torch.float32):
        return decode_empty(('attention', name), shape, dtype=dtype, device=device)

    query = alloc('query', (padded, dim), q.dtype)
    scores = alloc('scores', (padded, tile))
    probs = alloc('probabilities', (padded, tile), q.dtype)
    pv = alloc('pv', (padded, dim))
    state = [alloc(('state', index), (rows, STATE_STRIDE)) for index in range(4)]
    acc = alloc('accumulated', (rows, dim))
    attended = alloc('attended', (rows, dim), q.dtype)
    tq = _build_tiling(padded, tile, dim, False, True, torch.float32)
    tp = _build_tiling(padded, dim, tile, False, False, torch.float32)
    readonly_launch_argument(tq)
    readonly_launch_argument(tp)
    fuse_projection = projection_weight is not None
    if fuse_projection:
        projection_input = output if projection_input is None else projection_input
        projection_rows = count if projection_rows is None else projection_rows
        to = _build_tiling((projection_rows + 15) // 16 * 16, projection_weight.shape[1], q.shape[1] * dim, False,
                           False, torch.float32)
        readonly_launch_argument(to)
    else:
        projection_weight, projection_out, projection_input, projection_rows, to = keys, scores, output, 0, tq
    history_args = (keys, values, keys, 0, 0, 1, 1, False) if history_source is None else (*history_source, True)
    launch(_segment_attention_kernel,
           max(tq.used_core_num, tp.used_core_num,
               to.used_core_num), device, q, keys, values, output, query, scores, probs, pv, *state, acc, attended,
           _workspace(device), tq, tp, count, q.shape[1], heads, dim, rows, padded, tile, history, start,
           (start + count + tile - 1) // tile, mode != 'decode', mode == 'decode', 1.0 / math.sqrt(dim),
           projection_weight, projection_out, projection_input, projection_rows, to, fuse_projection, *history_args)


@asc.jit
def probability_row(scores: asc.GlobalAddress, probabilities: asc.GlobalAddress, max_state: asc.GlobalAddress,
                    sum_state: asc.GlobalAddress, alpha_state: asc.GlobalAddress, beta_state: asc.GlobalAddress,
                    absolute_start: int, tokens: int, page_start: int, first_page: bool, scale: asc.ConstExpr[float],
                    fp32_scores: asc.ConstExpr[bool], rounded_denominator: asc.ConstExpr[bool], valid_rows: int,
                    attention_tile: asc.ConstExpr[int], row: int):
    """Create BF16 page exponentials and update FP32 online softmax scalars."""
    scores_gm, probability_gm = (asc.GlobalTensor(), asc.GlobalTensor())
    max_gm, sum_gm = (asc.GlobalTensor(), asc.GlobalTensor())
    alpha_gm, beta_gm = (asc.GlobalTensor(), asc.GlobalTensor())
    scores_gm.set_global_buffer(scores)
    probability_gm.set_global_buffer(probabilities)
    max_gm.set_global_buffer(max_state)
    sum_gm.set_global_buffer(sum_state)
    alpha_gm.set_global_buffer(alpha_state)
    beta_gm.set_global_buffer(beta_state)
    if row >= valid_rows:
        zero = asc.LocalTensor(probabilities.dtype, asc.TPosition.VECCALC, 0, attention_tile)
        asc.duplicate(zero, 0.0, count=attention_tile)
        asc.set_flag(asc.HardEvent.V_MTE3)
        asc.wait_flag(asc.HardEvent.V_MTE3)
        asc.data_copy(probability_gm[row * attention_tile:], zero, count=attention_tile)
        asc.pipe_barrier(asc.PipeID.PIPE_ALL)
    else:
        if not first_page:
            asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, max_gm)
            asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, sum_gm)
        asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, alpha_gm)
        asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, beta_gm)
        score_bf16 = asc.LocalTensor(scores.dtype, asc.TPosition.VECCALC, 0, attention_tile)
        score_f32 = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, attention_tile * 4, attention_tile)
        exp_f32 = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, attention_tile * 8, attention_tile)
        exp_bf16 = asc.LocalTensor(probabilities.dtype, asc.TPosition.VECCALC, attention_tile * 12, attention_tile)
        exp_rounded_f32 = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, attention_tile * 14, attention_tile)
        max_local = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, attention_tile * 18, 8)
        sum_local = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, attention_tile * 18 + 32, 8)
        reduce_tmp = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, attention_tile * 18 + 64, attention_tile)
        alpha_vec = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, attention_tile * 22 + 64, 8)
        beta_vec = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, attention_tile * 22 + 96, 8)
        valid = (absolute_start + row % tokens - page_start + 1).min(attention_tile)
        if valid <= 0:
            asc.duplicate(exp_bf16, 0.0, count=attention_tile)
            asc.set_flag(asc.HardEvent.V_MTE3)
            asc.wait_flag(asc.HardEvent.V_MTE3)
            asc.data_copy(probability_gm[row * attention_tile:], exp_bf16, count=attention_tile)
            alpha_gm.set_value(row * STATE_STRIDE, 1.0)
            beta_gm.set_value(row * STATE_STRIDE, 0.0)
        else:
            if fp32_scores:
                asc.data_copy(score_f32, scores_gm[row * attention_tile:], count=attention_tile)
            else:
                asc.data_copy(score_bf16, scores_gm[row * attention_tile:], count=attention_tile)
            asc.set_flag(asc.HardEvent.MTE2_V)
            asc.wait_flag(asc.HardEvent.MTE2_V)
            if not fp32_scores:
                asc.cast(score_f32, score_bf16, asc.RoundMode.CAST_NONE, count=attention_tile)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.muls(score_f32, score_f32, scale, count=attention_tile)
            asc.set_flag(asc.HardEvent.V_S)
            asc.wait_flag(asc.HardEvent.V_S)
            for column in asc.range(valid, attention_tile):
                score_f32.set_value(column, -3e+38)
            asc.set_flag(asc.HardEvent.S_V)
            asc.wait_flag(asc.HardEvent.S_V)
            asc.reduce_max(max_local, score_f32, reduce_tmp, count=attention_tile)
            asc.set_flag(asc.HardEvent.V_S)
            asc.wait_flag(asc.HardEvent.V_S)
            page_max = max_local.get_value(0)
            asc.set_flag(asc.HardEvent.S_V)
            asc.wait_flag(asc.HardEvent.S_V)
            asc.adds(score_f32, score_f32, -page_max, count=attention_tile)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.exp(exp_f32, score_f32, count=attention_tile)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.cast(exp_bf16, exp_f32, asc.RoundMode.CAST_RINT, count=attention_tile)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.cast(exp_rounded_f32, exp_bf16, asc.RoundMode.CAST_NONE, count=attention_tile)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            if rounded_denominator:
                asc.reduce_sum(sum_local, exp_rounded_f32, reduce_tmp, count=attention_tile)
            else:
                asc.reduce_sum(sum_local, exp_f32, reduce_tmp, count=attention_tile)
            asc.set_flag(asc.HardEvent.V_S)
            asc.wait_flag(asc.HardEvent.V_S)
            page_sum = sum_local.get_value(0)
            next_max = page_max
            next_sum = page_sum
            alpha = row.cast(asc.float32) * 0.0
            beta = alpha + 1.0
            if not first_page:
                old_max = max_gm.get_value(row * STATE_STRIDE)
                old_sum = sum_gm.get_value(row * STATE_STRIDE)
                next_max = old_max
                if page_max > old_max:
                    next_max = page_max
                asc.set_flag(asc.HardEvent.S_V)
                asc.wait_flag(asc.HardEvent.S_V)
                asc.duplicate(alpha_vec, old_max - next_max, count=8)
                asc.duplicate(beta_vec, page_max - next_max, count=8)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.exp(alpha_vec, alpha_vec, count=8)
                asc.exp(beta_vec, beta_vec, count=8)
                asc.set_flag(asc.HardEvent.V_S)
                asc.wait_flag(asc.HardEvent.V_S)
                alpha = alpha_vec.get_value(0)
                beta = beta_vec.get_value(0)
                next_sum = alpha * old_sum + beta * page_sum
            max_gm.set_value(row * STATE_STRIDE, next_max)
            sum_gm.set_value(row * STATE_STRIDE, next_sum)
            alpha_gm.set_value(row * STATE_STRIDE, alpha)
            beta_gm.set_value(row * STATE_STRIDE, beta)
            asc.set_flag(asc.HardEvent.V_MTE3)
            asc.wait_flag(asc.HardEvent.V_MTE3)
            asc.data_copy(probability_gm[row * attention_tile:], exp_bf16, count=attention_tile)
        asc.pipe_barrier(asc.PipeID.PIPE_ALL)
        asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, max_gm)
        asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, sum_gm)
        asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, alpha_gm)
        asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, beta_gm)


@asc.jit
def online_row(page_output: asc.GlobalAddress, output_state: asc.GlobalAddress, alpha_state: asc.GlobalAddress,
               beta_state: asc.GlobalAddress, head_dim: asc.ConstExpr[int], first_page: bool, row: int):
    """Merge one FP32 PV page into the FP32 online output state."""
    page_gm, output_gm = (asc.GlobalTensor(), asc.GlobalTensor())
    alpha_gm, beta_gm = (asc.GlobalTensor(), asc.GlobalTensor())
    page_gm.set_global_buffer(page_output)
    output_gm.set_global_buffer(output_state)
    alpha_gm.set_global_buffer(alpha_state)
    beta_gm.set_global_buffer(beta_state)
    page_local = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 0, head_dim)
    old_local = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, head_dim * 4, head_dim)
    result_local = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, head_dim * 8, head_dim)
    asc.data_copy(page_local, page_gm[row * head_dim:], count=head_dim)
    if first_page:
        asc.set_flag(asc.HardEvent.MTE2_MTE3)
        asc.wait_flag(asc.HardEvent.MTE2_MTE3)
        asc.data_copy(output_gm[row * head_dim:], page_local, count=head_dim)
    else:
        asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, alpha_gm)
        asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, beta_gm)
        alpha = alpha_gm.get_value(row * STATE_STRIDE)
        beta = beta_gm.get_value(row * STATE_STRIDE)
        asc.data_copy(old_local, output_gm[row * head_dim:], count=head_dim)
        asc.set_flag(asc.HardEvent.MTE2_V)
        asc.wait_flag(asc.HardEvent.MTE2_V)
        asc.muls(old_local, old_local, alpha, count=head_dim)
        asc.muls(page_local, page_local, beta, count=head_dim)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.add(result_local, old_local, page_local, count=head_dim)
        asc.set_flag(asc.HardEvent.V_MTE3)
        asc.wait_flag(asc.HardEvent.V_MTE3)
        asc.data_copy(output_gm[row * head_dim:], result_local, count=head_dim)
    asc.set_flag(asc.HardEvent.MTE3_V)
    asc.wait_flag(asc.HardEvent.MTE3_V)
    asc.set_flag(asc.HardEvent.MTE3_MTE2)
    asc.wait_flag(asc.HardEvent.MTE3_MTE2)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit
def normalize_row(output_state: asc.GlobalAddress, sum_state: asc.GlobalAddress, result: asc.GlobalAddress,
                  head_dim: asc.ConstExpr[int], reciprocal: asc.ConstExpr[bool], row: int):
    """Divide accumulated FP32 PV by online denominator and round to BF16."""
    output_gm, sum_gm, result_gm = (asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor())
    output_gm.set_global_buffer(output_state)
    sum_gm.set_global_buffer(sum_state)
    result_gm.set_global_buffer(result)
    asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, sum_gm)
    denominator = sum_gm.get_value(row * STATE_STRIDE)
    accumulated = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 0, head_dim)
    normalized = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, head_dim * 4, head_dim)
    rounded = asc.LocalTensor(result.dtype, asc.TPosition.VECCALC, head_dim * 8, head_dim)
    asc.data_copy(accumulated, output_gm[row * head_dim:], count=head_dim)
    asc.set_flag(asc.HardEvent.MTE2_V)
    asc.wait_flag(asc.HardEvent.MTE2_V)
    asc.duplicate(normalized, denominator, count=head_dim)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    if reciprocal:
        asc.reciprocal(normalized, normalized, count=head_dim)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.mul(normalized, accumulated, normalized, count=head_dim)
    else:
        asc.div(normalized, accumulated, normalized, count=head_dim)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(rounded, normalized, asc.RoundMode.CAST_RINT, count=head_dim)
    asc.set_flag(asc.HardEvent.V_MTE3)
    asc.wait_flag(asc.HardEvent.V_MTE3)
    asc.data_copy(result_gm[row * head_dim:], rounded, count=head_dim)
    asc.set_flag(asc.HardEvent.MTE3_V)
    asc.wait_flag(asc.HardEvent.MTE3_V)
    asc.set_flag(asc.HardEvent.MTE3_MTE2)
    asc.wait_flag(asc.HardEvent.MTE3_MTE2)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)
