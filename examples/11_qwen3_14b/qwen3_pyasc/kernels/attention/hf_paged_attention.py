# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Paged head-parallel attention with the installed HF eager BF16 boundaries."""
from functools import lru_cache
import math
import torch
import asc
import asc.lib.host as host
import asc.lib.runtime as rt
import asc.runtime.config as config
from asc.lib.runtime.support import DeviceInfoType, DeviceModuleType
from qwen3_pyasc.runtime.qwen_launch_args import readonly_launch_argument
from qwen3_pyasc.kernels.attention.batched_decode_attention import _load_paged_tile
from qwen3_pyasc.runtime.decode_buffers import decode_empty
from qwen3_pyasc.runtime.launch import launch
from qwen3_pyasc.model.scheduling import HF_DECODE_BUCKET, HF_MAX_CONTEXT
from qwen3_pyasc.kernels.gemm.linear_bf16 import _workspace
from qwen3_pyasc.kernels.attention.paged_attention import _append_paged_cache_kernel, _check_inputs

_SCALE = 1.0 / math.sqrt(128)


@lru_cache(maxsize=64)
def _tiling(m, n, k, trans, device, soc):
    builder = host.MultiCoreMatmulTiling(host.get_ascendc_platform())
    builder.set_a_type(host.TPosition.GM, host.CubeFormat.ND, host.DataType.DT_BF16, False)
    builder.set_b_type(host.TPosition.GM, host.CubeFormat.ND, host.DataType.DT_BF16, trans)
    builder.set_c_type(host.TPosition.GM, host.CubeFormat.ND, host.DataType.DT_BF16)
    builder.set_bias_type(host.TPosition.GM, host.CubeFormat.ND, host.DataType.DT_FLOAT)
    builder.set_dim(1)
    builder.set_org_shape(m, n, k)
    builder.set_shape(m, n, k)
    builder.enable_bias(False)
    builder.set_buffer_space(-1, -1, -1)
    t = asc.adv.TCubeTiling()
    if builder.get_tiling(t) != 0 or t.used_core_num != 1:
        raise RuntimeError('HF attention single-core tiling failed')
    return t


@asc.jit
def _hf_probability_rows(scores: asc.GlobalAddress, probs: asc.GlobalAddress, first: int, start: int,
                         queries: asc.ConstExpr[int], width: asc.ConstExpr[int], group: asc.ConstExpr[int]):
    sg, pg = asc.GlobalTensor(), asc.GlobalTensor()
    sg.set_global_buffer(scores)
    pg.set_global_buffer(probs)
    # Each row retains its own HF max, 64-lane sum and BF16 rounding.
    total = group * width
    raw = asc.LocalTensor(asc.bfloat16, asc.TPosition.VECCALC, 0, total)
    fp = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 2 * total, total)
    exp = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 6 * total, total)
    tmp = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 10 * total, width)
    stat = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 10 * total + 4 * width, 8 * group)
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
    asc.set_flag(asc.HardEvent.V_S)
    asc.wait_flag(asc.HardEvent.V_S)
    for row in range(group):
        valid = start + (first + row) % queries + 1
        aligned = (valid + 7) // 8 * 8
        for col in asc.range(valid, aligned):
            fp.set_value(row * width + col, -3e38)
    asc.set_flag(asc.HardEvent.S_V)
    asc.wait_flag(asc.HardEvent.S_V)
    for row in range(group):
        valid = start + (first + row) % queries + 1
        aligned = (valid + 7) // 8 * 8
        if aligned < width:
            asc.duplicate(fp[row * width + aligned:], -3e38, count=width - aligned)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    for row in range(group):
        asc.reduce_max(stat[row * 8:], fp[row * width:], tmp, count=width)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.set_flag(asc.HardEvent.V_S)
    asc.wait_flag(asc.HardEvent.V_S)
    for row in range(group):
        maximum = stat.get_value(row * 8)
        asc.set_flag(asc.HardEvent.S_V)
        asc.wait_flag(asc.HardEvent.S_V)
        asc.adds(fp[row * width:], fp[row * width:], -maximum, count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.exp(exp, fp, count=total)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.duplicate(fp, 0.0, count=64 * group)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    for col in asc.range(0, width, 64):
        if group == 1:
            asc.add(fp, fp, exp[col:], count=64)
        elif width // 8 <= 255:
            params = asc.BinaryRepeatParams(1, 1, 1, 8, 8, width // 8)
            asc.add(fp, fp, exp[col:], 64, group, params)
        else:
            for row in range(group):
                asc.add(fp[row * 64:], fp[row * 64:], exp[row * width + col:], count=64)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    for row in range(group):
        asc.reduce_sum(stat[row * 8:], fp[row * 64:], tmp, count=64)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.set_flag(asc.HardEvent.V_S)
    asc.wait_flag(asc.HardEvent.V_S)
    for row in range(group):
        denominator = stat.get_value(row * 8)
        asc.set_flag(asc.HardEvent.S_V)
        asc.wait_flag(asc.HardEvent.S_V)
        asc.duplicate(fp[row * width:], denominator, count=width)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.div(exp, exp, fp, count=total)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.cast(raw, exp, asc.RoundMode.CAST_RINT, count=total)
    asc.set_flag(asc.HardEvent.V_MTE3)
    asc.wait_flag(asc.HardEvent.V_MTE3)
    asc.data_copy(pg[first * width:], raw, count=total)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit
def _hf_probability(scores: asc.GlobalAddress, probs: asc.GlobalAddress, row: int, valid: int,
                    width: asc.ConstExpr[int]):
    _hf_probability_rows(scores, probs, row, valid - 1, 1, width, 1)


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.MIX_AIC_1_2, insert_sync=False, auto_sync=False)
def _hf_attention_kernel(q: asc.GlobalAddress, k_cache: asc.GlobalAddress, v_cache: asc.GlobalAddress,
                         block_table: asc.GlobalAddress, request_positions: asc.GlobalAddress,
                         queries: asc.GlobalAddress, keys: asc.GlobalAddress, values: asc.GlobalAddress,
                         scores: asc.GlobalAddress, probs: asc.GlobalAddress, pv_output: asc.GlobalAddress,
                         output: asc.GlobalAddress, scratch: asc.GlobalAddress, tq: asc.adv.TCubeTiling,
                         tp: asc.adv.TCubeTiling, batch: asc.ConstExpr[int], count: asc.ConstExpr[int],
                         parts: asc.ConstExpr[int], padded: asc.ConstExpr[int], width: asc.ConstExpr[int],
                         table_stride: asc.ConstExpr[int], physical_pages: asc.ConstExpr[int],
                         batch_offset: asc.ConstExpr[int], device_lengths: asc.ConstExpr[bool],
                         shared_parts: asc.ConstExpr[int], start: int, history_end: int):
    core = asc.get_block_idx() // asc.get_task_ratio()
    kv_core = core // shared_parts
    cores = asc.get_block_num()
    qg, ag, kg, vg = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    sg, pg, cg, og = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    qg.set_global_buffer(q)
    ag.set_global_buffer(queries)
    kg.set_global_buffer(keys)
    vg.set_global_buffer(values)
    sg.set_global_buffer(scores)
    pg.set_global_buffer(probs)
    cg.set_global_buffer(pv_output)
    og.set_global_buffer(output)
    posg = asc.GlobalTensor()
    posg.set_global_buffer(request_positions)
    if device_lengths and asc.ascend_is_aiv():
        asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, posg)
    pipe = asc.TPipe()
    cfg = asc.adv.MatmulConfig(enable_get_tensor_c=False, enable_set_bias=False, enable_quant_vector=False,
                               enable_set_define_data=False, iterate_mode=asc.IterateMode.ITERATE_MODE_ALL,
                               enable_mix_dual_master=True)
    qk = asc.adv.Matmul(a=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, q.dtype, False),
                        b=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, q.dtype,
                                             True), c=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, q.dtype),
                        bias=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, asc.float32), matmul_config=cfg)
    pv = asc.adv.Matmul(a=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, q.dtype, False),
                        b=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, q.dtype,
                                             False), c=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, q.dtype),
                        bias=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, asc.float32), matmul_config=cfg)
    if asc.ascend_is_aic():
        asc.adv.register_matmul(pipe, scratch, qk, tq)
        asc.adv.register_matmul(pipe, scratch + 8 * 1024 * 1024, pv, tp)
    # One strided DMA covers all query positions for a head (at most 32 KiB).
    local = asc.LocalTensor(q.dtype, asc.TPosition.VECCALC, 0, 128 * 128)
    gather = asc.DataCopyParams(block_count=count, block_len=8, src_stride=39 * 8, dst_stride=0)
    scatter = asc.DataCopyParams(block_count=count, block_len=8, src_stride=0, dst_stride=39 * 8)
    for wave in asc.range((batch * 8 * parts + cores - 1) // cores):
        task = wave * cores + core
        active = task < batch * 8 * parts
        request_head = task // parts
        first_row = (task % parts) * count
        first_token = (request_head // 8) * count * parts + first_row
        request_start = start + first_row
        request_end = history_end
        if device_lengths and asc.ascend_is_aiv():
            if active:
                request_start = posg.get_value(request_head // 8).max(0).min(width - 1).min(table_stride * 128 - 1)
                request_end = request_start + 1
        if asc.ascend_is_aiv():
            if active and count != 1:
                for head in asc.range(asc.get_sub_block_idx(), 5, 2):
                    src = (first_token * 40 + request_head % 8 * 5 + head) * 128
                    dst = (core * padded + head * count) * 128
                    asc.data_copy(local, qg[src:], gather)
                    asc.set_flag(asc.HardEvent.MTE2_MTE3)
                    asc.wait_flag(asc.HardEvent.MTE2_MTE3)
                    asc.data_copy(ag[dst:], local, count=count * 128)
                    asc.set_flag(asc.HardEvent.MTE3_MTE2)
                    asc.wait_flag(asc.HardEvent.MTE3_MTE2)
                asc.pipe_barrier(asc.PipeID.PIPE_ALL)
            if asc.get_sub_block_idx() == 0 and active:
                if count != 1 and padded > 5 * count:
                    tail = (padded - 5 * count) * 128
                    asc.duplicate(local, 0.0, count=tail)
                    asc.set_flag(asc.HardEvent.V_MTE3)
                    asc.wait_flag(asc.HardEvent.V_MTE3)
                    asc.data_copy(ag[(core * padded + 5 * count) * 128:], local, count=tail)
                    asc.pipe_barrier(asc.PipeID.PIPE_ALL)
            if active:
                offset = kv_core * width * 128
                _load_paged_tile(k_cache, v_cache, block_table, keys + offset, values + offset,
                                 request_head + batch_offset * 8, 0, 0, request_end, table_stride, physical_pages,
                                 width, True, shared_parts, core % shared_parts)
        asc.sync_all(is_aiv_only=False)
        if asc.ascend_is_aic():
            if active:
                if count == 1:
                    # A single token has five adjacent Q rows per KV head.
                    qk.set_org_shape(5, width, 128, 128)
                    qk.set_tensor_a(qg[(first_token * 40 + request_head % 8 * 5) * 128:], False)
                else:
                    qk.set_org_shape(padded, width, 128, 128)
                    qk.set_tensor_a(ag[core * padded * 128:], False)
                qk.set_tensor_b(kg[kv_core * width * 128:], True)
                qk.set_tail(5 if count == 1 else padded, width, 128)
                qk.iterate_all(sg[core * padded * width:])
        asc.sync_all(is_aiv_only=False)
        if asc.ascend_is_aiv():
            if active:
                group = 1
                if (count == 64 or count == 128) and parts == 2:
                    # Stage as many complete query rows as fit in the 192 KiB UB.
                    if width <= 512:
                        group = 16
                    elif width <= 2048:
                        group = 8
                    elif width <= 4096:
                        group = 4
                    else:
                        group = 2
                if count == 1:
                    # The five-row PV product consumes exactly these probabilities.
                    if asc.get_sub_block_idx() == 0:
                        _hf_probability_rows(scores + core * padded * width, probs + core * padded * width, 0,
                                             request_start, 1, width, 3)
                    else:
                        _hf_probability_rows(scores + core * padded * width, probs + core * padded * width, 3,
                                             request_start, 1, width, 2)
                else:
                    for row_group in asc.range(asc.get_sub_block_idx(), 5 * count // group, 2):
                        _hf_probability_rows(scores + core * padded * width, probs + core * padded * width,
                                             row_group * group, request_start, count, width, group)
                    for row_pad in asc.range(5 * count + asc.get_sub_block_idx(), padded, 2):
                        zero = asc.LocalTensor(q.dtype, asc.TPosition.VECCALC, 0, width)
                        asc.duplicate(zero, 0.0, count=width)
                        asc.set_flag(asc.HardEvent.V_MTE3)
                        asc.wait_flag(asc.HardEvent.V_MTE3)
                        asc.data_copy(pg[(core * padded + row_pad) * width:], zero, count=width)
                        asc.set_flag(asc.HardEvent.MTE3_V)
                        asc.wait_flag(asc.HardEvent.MTE3_V)
        asc.sync_all(is_aiv_only=False)
        if asc.ascend_is_aic():
            if active:
                pv.set_org_shape(5 if count == 1 else padded, 128, width, width)
                pv.set_tensor_a(pg[core * padded * width:], False)
                pv.set_tensor_b(vg[kv_core * width * 128:], False)
                pv.set_tail(5 if count == 1 else padded, 128, width)
                if count == 1:
                    pv.iterate_all(og[(first_token * 40 + request_head % 8 * 5) * 128:])
                else:
                    pv.iterate_all(cg[core * padded * 128:])
        if count != 1:
            asc.sync_all(is_aiv_only=False)
        if asc.ascend_is_aiv():
            if active and count != 1:
                for head_out in asc.range(asc.get_sub_block_idx(), 5, 2):
                    src = (core * padded + head_out * count) * 128
                    dest = (first_token * 40 + request_head % 8 * 5 + head_out) * 128
                    asc.data_copy(local, cg[src:], count=count * 128)
                    asc.set_flag(asc.HardEvent.MTE2_MTE3)
                    asc.wait_flag(asc.HardEvent.MTE2_MTE3)
                    asc.data_copy(og[dest:], local, scatter)
                    asc.set_flag(asc.HardEvent.MTE3_MTE2)
                    asc.wait_flag(asc.HardEvent.MTE3_MTE2)
        asc.sync_all(is_aiv_only=False)
    if asc.ascend_is_aic():
        qk.end()
        pv.end()
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def query_partition_count(rows):
    return 2 if rows in (128, 256) else 1


def attention_core_groups(batch, parts):
    available = max(1, int(rt.device_info(DeviceModuleType.RT_MODULE_TYPE_AICORE, DeviceInfoType.INFO_TYPE_CORE_NUM)))
    cores = min(batch * 8 * parts, available)
    # A single wave places all query parts of a KV head on adjacent cores.
    return cores, parts if cores == batch * 8 * parts else 1


def hf_paged_attention(q, k, v, k_cache, v_cache, block_table, slot_mapping, sequences, indices=None, *, positions=None,
                       out=None):
    return _hf_paged_attention(q, k, v, k_cache, v_cache, block_table, slot_mapping, sequences, indices,
                               positions=positions, out=out, append=True)


def _hf_paged_attention(q, k, v, k_cache, v_cache, block_table, slot_mapping, sequences, indices, *, positions=None,
                        out=None, append):
    tokens, qheads, kvheads, dim, physical_pages = _check_inputs(q, k, v, k_cache, v_cache, block_table, slot_mapping,
                                                                 sequences, indices, 'BSND', cached_kv=not append)
    batch = len(sequences)
    count = sequences[0][2]
    start = sequences[0][3]
    offset = sequences[0][0]
    if ((qheads, kvheads, dim) != (40, 8, 128) or not (1 <= batch <= 16 or batch == 32)
            or not (1 <= count <= 128 or count == 256) or tokens != batch * count or (batch > 1 and count != 1) or any(
                (b, first, c) != (offset + i, i * count, count) for i, (b, first, c, _) in enumerate(sequences))):
        raise ValueError('HF paged attention requires B1 prefill or 1–16 or 32 single-token decode rows')
    starts = [s for _, _, _, s in sequences]
    ragged = any(s != start for s in starts)
    end = max(starts) + count
    if not 0 < end <= HF_MAX_CONTEXT:
        raise ValueError(f'HF paged context must fit {HF_MAX_CONTEXT}')
    alignment = 128 if count > 1 else HF_DECODE_BUCKET
    width = (end + alignment - 1) // alignment * alignment
    parts = query_partition_count(count)
    rows = count // parts
    padded = (5 * rows + 15) // 16 * 16
    cores, shared_parts = attention_core_groups(batch, parts)

    def alloc(name, shape):
        return decode_empty(('hf_attention', name), shape, dtype=torch.bfloat16, device=q.device)

    query = alloc('query', (cores, padded, 128))
    keys = alloc('keys', (cores // shared_parts, width, 128))
    values = alloc('values', (cores // shared_parts, width, 128))
    scores = alloc('scores', (cores, padded, width))
    probs = alloc('probs', (cores, padded, width))
    pv = alloc('pv', (cores, padded, 128))
    if out is None:
        out = alloc('output', (tokens, 5120))
    elif out.shape != (tokens, 5120) or out.dtype != q.dtype or out.device != q.device or not out.is_contiguous():
        raise ValueError('HF attention output must have contiguous [tokens,5120] query storage')
    cube_rows = 5 if count == 1 else padded
    tq = _tiling(cube_rows, width, 128, True, rt.current_device(), rt.get_soc_version())
    tp = _tiling(cube_rows, 128, width, False, rt.current_device(), rt.get_soc_version())
    readonly_launch_argument(tq)
    readonly_launch_argument(tp)
    indices_arg = slot_mapping if indices is None else indices
    request_positions = indices_arg
    device_lengths = ragged or (count == 1 and positions is not None)
    if device_lengths:
        request_positions = (torch.tensor(starts, dtype=torch.int32, device=q.device)
                             if positions is None else positions)
        if (request_positions.shape != (batch, ) or request_positions.dtype != torch.int32
                or request_positions.device != q.device or not request_positions.is_contiguous()):
            raise ValueError('Decode positions must be contiguous int32[B] on the query device')
    if append:
        launch(_append_paged_cache_kernel, 8, q.device, k, v, k_cache, v_cache, slot_mapping, indices_arg, tokens,
               slot_mapping.numel(), 8, 128, physical_pages * 128, indices is not None, False)
    launch(_hf_attention_kernel, cores, q.device, q,
           k_cache, v_cache, block_table, request_positions, query, keys, values, scores, probs, pv, out,
           _workspace(q.device), tq, tp, batch, rows, parts, padded, width, block_table.shape[1], physical_pages,
           offset, device_lengths, shared_parts, start, end)
    return out
