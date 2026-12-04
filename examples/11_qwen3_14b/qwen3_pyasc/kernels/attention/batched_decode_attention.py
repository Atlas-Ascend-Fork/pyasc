# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Head-parallel paged BF16 decode for uniform B1/B4 requests.

One mixed launch owns every (request, KV-head) task. Each core stages only the
current 512-token tile directly from the BSND paged cache; no complete history
tensor and no per-request history-gather launch are materialized. The staging
tiles are GM buffers, not claims of zero GM traffic or an asynchronous pipeline.

All cores execute identical wave/page/barrier counts, including inactive cores
in the final wave. QK and PV use independent one-core Matmul tilings. As in the
existing fused-attention example, their system workspaces occupy the first and
second 8 MiB halves of the original 16 MiB allocation; Matmul manages each
block's internal workspace within its half. User staging/state buffers are
separate, bounded arena allocations and are explicitly indexed by core.
"""

import math
from functools import lru_cache

import torch

import asc
import asc.lib.host as host
import asc.lib.runtime as rt
import asc.runtime.config as config
from asc.lib.runtime.support import DeviceInfoType, DeviceModuleType
from qwen3_pyasc.runtime.qwen_launch_args import readonly_launch_argument

from qwen3_pyasc.runtime.decode_buffers import decode_empty
from qwen3_pyasc.runtime.launch import launch
from qwen3_pyasc.kernels.gemm.linear_bf16 import _workspace
from qwen3_pyasc.kernels.attention.segment_attention import STATE_STRIDE, normalize_row, online_row, probability_row

_HEAD_DIM = 128
_KV_HEADS = 8
_Q_PER_KV = 5
_PADDED_Q = 16
_TILE = 512
_WORKSPACE_HALF = 8 * 1024 * 1024
_SCALE = 1.0 / math.sqrt(_HEAD_DIM)


@lru_cache(maxsize=16)
def _single_core_tiling(m, n, k, transpose_b, device, soc):
    builder = host.MultiCoreMatmulTiling(host.get_ascendc_platform())
    builder.set_a_type(host.TPosition.GM, host.CubeFormat.ND, host.DataType.DT_BF16, False)
    builder.set_b_type(host.TPosition.GM, host.CubeFormat.ND, host.DataType.DT_BF16, transpose_b)
    builder.set_c_type(host.TPosition.GM, host.CubeFormat.ND, host.DataType.DT_FLOAT)
    builder.set_bias_type(host.TPosition.GM, host.CubeFormat.ND, host.DataType.DT_FLOAT)
    builder.set_dim(1)
    builder.set_org_shape(m, n, k)
    builder.set_shape(m, n, k)
    builder.enable_bias(False)
    builder.set_buffer_space(-1, -1, -1)
    result = asc.adv.TCubeTiling()
    if builder.get_tiling(result) != 0 or result.used_core_num != 1:
        raise RuntimeError('Head-parallel decode requires a complete single-core Matmul tiling')
    return result


@asc.jit
def _load_paged_tile(k_cache: asc.GlobalAddress, v_cache: asc.GlobalAddress, block_table: asc.GlobalAddress,
                     keys: asc.GlobalAddress, values: asc.GlobalAddress, task: int, core: int, tile_index: int,
                     history_end: int, table_stride: asc.ConstExpr[int], physical_pages: asc.ConstExpr[int],
                     tile_rows: asc.ConstExpr[int] = 512, parallel_pages: asc.ConstExpr[bool] = False,
                     query_parts: asc.ConstExpr[int] = 1, query_part: int = 0):
    kgm, vgm = asc.GlobalTensor(), asc.GlobalTensor()
    table, key_tile, value_tile = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    kgm.set_global_buffer(k_cache)
    vgm.set_global_buffer(v_cache)
    table.set_global_buffer(block_table)
    key_tile.set_global_buffer(keys)
    value_tile.set_global_buffer(values)
    asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, table)
    batch, head = task // _KV_HEADS, task % _KV_HEADS
    # One strided DMA gathers each head from a page into a contiguous Cube
    # operand. Incomplete pages need zero padding because unused KV may contain NaNs.
    kl = asc.LocalTensor(k_cache.dtype, asc.TPosition.VECCALC, 0, 128 * _HEAD_DIM)
    vl = asc.LocalTensor(v_cache.dtype, asc.TPosition.VECCALC, 128 * _HEAD_DIM * 2, 128 * _HEAD_DIM)
    first_page = query_part * 2 + asc.get_sub_block_idx() if parallel_pages else 0
    page_stride = 2 * query_parts if parallel_pages else 1
    for subpage in asc.range(first_page, tile_rows // 128, page_stride):
        position = tile_index * tile_rows + subpage * 128
        page = position * 0 - 1
        valid_rows = (history_end - position).min(128)
        if valid_rows > 0:
            page = table.get_value(batch * table_stride + position // 128)
        output_offset = (core * tile_rows + subpage * 128) * _HEAD_DIM
        if valid_rows < 128 or (page < 0 or page >= physical_pages):
            asc.duplicate(kl, 0.0, count=128 * _HEAD_DIM)
            asc.duplicate(vl, 0.0, count=128 * _HEAD_DIM)
            asc.set_flag(asc.HardEvent.V_MTE2)
            asc.wait_flag(asc.HardEvent.V_MTE2)
        if (valid_rows > 0 and page >= 0) and page < physical_pages:
            source = (page * 128 * _KV_HEADS + head) * _HEAD_DIM
            params = asc.DataCopyParams(block_count=valid_rows, block_len=_HEAD_DIM * 2 // 32,
                                        src_stride=(_KV_HEADS - 1) * _HEAD_DIM * 2 // 32, dst_stride=0)
            asc.set_flag(asc.HardEvent.S_MTE2)
            asc.wait_flag(asc.HardEvent.S_MTE2)
            asc.data_copy(kl, kgm[source:], params)
            asc.data_copy(vl, vgm[source:], params)
            asc.set_flag(asc.HardEvent.MTE2_MTE3)
            asc.wait_flag(asc.HardEvent.MTE2_MTE3)
        else:
            asc.set_flag(asc.HardEvent.V_MTE3)
            asc.wait_flag(asc.HardEvent.V_MTE3)
        asc.data_copy(key_tile[output_offset:], kl, count=128 * _HEAD_DIM)
        asc.data_copy(value_tile[output_offset:], vl, count=128 * _HEAD_DIM)
        asc.set_flag(asc.HardEvent.MTE3_MTE2)
        asc.wait_flag(asc.HardEvent.MTE3_MTE2)
        asc.set_flag(asc.HardEvent.MTE3_V)
        asc.wait_flag(asc.HardEvent.MTE3_V)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.MIX_AIC_1_2, insert_sync=False, auto_sync=False)
def _batched_decode_attention_kernel(
        q: asc.GlobalAddress, k_cache: asc.GlobalAddress, v_cache: asc.GlobalAddress, block_table: asc.GlobalAddress,
        output: asc.GlobalAddress, queries: asc.GlobalAddress, key_tiles: asc.GlobalAddress,
        value_tiles: asc.GlobalAddress, scores: asc.GlobalAddress, probabilities: asc.GlobalAddress,
        page_output: asc.GlobalAddress, max_state: asc.GlobalAddress, sum_state: asc.GlobalAddress,
        alpha: asc.GlobalAddress, beta: asc.GlobalAddress, accumulated: asc.GlobalAddress, attended: asc.GlobalAddress,
        scratch: asc.GlobalAddress, tq: asc.adv.TCubeTiling, tp: asc.adv.TCubeTiling, batch: asc.ConstExpr[int],
        table_stride: asc.ConstExpr[int], physical_pages: asc.ConstExpr[int], start: int, pages: int, history_end: int,
        history: int):
    core = asc.get_block_idx() // asc.get_task_ratio()
    cores = asc.get_block_num()
    qgm, query_gm, kgm, vgm = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    score_gm, probability_gm, pv_gm = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    out_gm, attended_gm = asc.GlobalTensor(), asc.GlobalTensor()
    qgm.set_global_buffer(q)
    query_gm.set_global_buffer(queries)
    kgm.set_global_buffer(key_tiles)
    vgm.set_global_buffer(value_tiles)
    score_gm.set_global_buffer(scores)
    probability_gm.set_global_buffer(probabilities)
    pv_gm.set_global_buffer(page_output)
    out_gm.set_global_buffer(output)
    attended_gm.set_global_buffer(attended)
    pipe = asc.TPipe()
    mm_config = asc.adv.MatmulConfig(enable_get_tensor_c=False, enable_set_bias=False, enable_quant_vector=False,
                                     enable_set_define_data=False, iterate_mode=asc.IterateMode.ITERATE_MODE_ALL,
                                     enable_mix_dual_master=True)
    qk = asc.adv.Matmul(a=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, q.dtype, False),
                        b=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, k_cache.dtype,
                                             True), c=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND,
                                                                         asc.float32),
                        bias=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND,
                                                asc.float32), matmul_config=mm_config)
    pv = asc.adv.Matmul(a=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, q.dtype, False),
                        b=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, v_cache.dtype,
                                             False), c=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND,
                                                                          asc.float32),
                        bias=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND,
                                                asc.float32), matmul_config=mm_config)
    if asc.ascend_is_aic():
        asc.adv.register_matmul(pipe, scratch, qk, tq)
        asc.adv.register_matmul(pipe, scratch + _WORKSPACE_HALF, pv, tp)
    local = asc.LocalTensor(q.dtype, asc.TPosition.VECCALC, 0, _HEAD_DIM)
    for wave in asc.range((batch * _KV_HEADS + cores - 1) // cores):
        task = wave * cores + core
        active = task < batch * _KV_HEADS
        if asc.ascend_is_aiv():
            if asc.get_sub_block_idx() == 0 and active:
                for row in asc.range(_PADDED_Q):
                    if row < _Q_PER_KV:
                        source = (task * _Q_PER_KV + row) * _HEAD_DIM
                        asc.data_copy(local, qgm[source:], count=_HEAD_DIM)
                        asc.set_flag(asc.HardEvent.MTE2_MTE3)
                        asc.wait_flag(asc.HardEvent.MTE2_MTE3)
                    else:
                        asc.duplicate(local, 0.0, count=_HEAD_DIM)
                        asc.set_flag(asc.HardEvent.V_MTE3)
                        asc.wait_flag(asc.HardEvent.V_MTE3)
                    asc.data_copy(query_gm[(core * _PADDED_Q + row) * _HEAD_DIM:], local, count=_HEAD_DIM)
                    asc.set_flag(asc.HardEvent.MTE3_MTE2)
                    asc.wait_flag(asc.HardEvent.MTE3_MTE2)
                    asc.set_flag(asc.HardEvent.MTE3_V)
                    asc.wait_flag(asc.HardEvent.MTE3_V)
        asc.sync_all(is_aiv_only=False)
        for page in asc.range(pages):
            if asc.ascend_is_aiv():
                if asc.get_sub_block_idx() == 0 and active:
                    _load_paged_tile(k_cache, v_cache, block_table, key_tiles, value_tiles, task, core, page,
                                     history_end, table_stride, physical_pages)
            asc.sync_all(is_aiv_only=False)
            if asc.ascend_is_aic():
                if active:
                    qk.set_org_shape(_PADDED_Q, _TILE, _HEAD_DIM, _HEAD_DIM)
                    qk.set_tensor_a(query_gm[core * _PADDED_Q * _HEAD_DIM:], False)
                    qk.set_tensor_b(kgm[core * _TILE * _HEAD_DIM:], True)
                    qk.set_tail(_PADDED_Q, _TILE, _HEAD_DIM)
                    qk.iterate_all(score_gm[core * _PADDED_Q * _TILE:])
            asc.sync_all(is_aiv_only=False)
            if asc.ascend_is_aiv():
                if asc.get_sub_block_idx() == 0 and active:
                    for row in asc.range(_PADDED_Q):
                        probability_row(scores + core * _PADDED_Q * _TILE, probabilities + core * _PADDED_Q * _TILE,
                                        max_state + core * _Q_PER_KV * STATE_STRIDE,
                                        sum_state + core * _Q_PER_KV * STATE_STRIDE,
                                        alpha + core * _Q_PER_KV * STATE_STRIDE, beta + core * _Q_PER_KV * STATE_STRIDE,
                                        start, 1, page * _TILE, page == 0, _SCALE, True, False, _Q_PER_KV, _TILE, row)
            asc.sync_all(is_aiv_only=False)
            if asc.ascend_is_aic():
                if active:
                    pv.set_org_shape(_PADDED_Q, _HEAD_DIM, _TILE, _TILE)
                    pv.set_tensor_a(probability_gm[core * _PADDED_Q * _TILE:], False)
                    pv.set_tensor_b(vgm[core * _TILE * _HEAD_DIM:], False)
                    pv.set_tail(_PADDED_Q, _HEAD_DIM, _TILE)
                    pv.iterate_all(pv_gm[core * _PADDED_Q * _HEAD_DIM:])
            asc.sync_all(is_aiv_only=False)
            if asc.ascend_is_aiv():
                if asc.get_sub_block_idx() == 0 and active:
                    for row in asc.range(_Q_PER_KV):
                        online_row(page_output + core * _PADDED_Q * _HEAD_DIM,
                                   accumulated + core * _Q_PER_KV * _HEAD_DIM, alpha + core * _Q_PER_KV * STATE_STRIDE,
                                   beta + core * _Q_PER_KV * STATE_STRIDE, _HEAD_DIM, page == 0, row)
            asc.sync_all(is_aiv_only=False)
        if asc.ascend_is_aiv():
            if asc.get_sub_block_idx() == 0 and active:
                for row in asc.range(_Q_PER_KV):
                    normalize_row(accumulated + core * _Q_PER_KV * _HEAD_DIM,
                                  sum_state + core * _Q_PER_KV * STATE_STRIDE, attended + core * _Q_PER_KV * _HEAD_DIM,
                                  _HEAD_DIM, True, row)
        asc.sync_all(is_aiv_only=False)
        if asc.ascend_is_aiv():
            if asc.get_sub_block_idx() == 0 and active:
                for row in asc.range(_Q_PER_KV):
                    asc.data_copy(local, attended_gm[(core * _Q_PER_KV + row) * _HEAD_DIM:], count=_HEAD_DIM)
                    asc.set_flag(asc.HardEvent.MTE2_MTE3)
                    asc.wait_flag(asc.HardEvent.MTE2_MTE3)
                    asc.data_copy(out_gm[(task * _Q_PER_KV + row) * _HEAD_DIM:], local, count=_HEAD_DIM)
                    asc.set_flag(asc.HardEvent.MTE3_MTE2)
                    asc.wait_flag(asc.HardEvent.MTE3_MTE2)
        asc.sync_all(is_aiv_only=False)
    if asc.ascend_is_aic():
        qk.end()
        pv.end()
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def supports_batched_decode_attention(q, sequences):
    """Only uniform, ordered B1/B4 decode windows use this specialized kernel."""
    return (q.ndim == 3 and q.shape[0] in (1, 4) and tuple(q.shape[1:]) == (40, 128) and len(sequences) == q.shape[0]
            and all((b, first, count) == (index, index, 1) and start == sequences[0][3]
                    for index, (b, first, count, start) in enumerate(sequences)))


def batched_decode_attention(q, k_cache, v_cache, block_table, sequences, *, out=None):
    """Read already-appended BSND cache and return BF16 context [B, 5120]."""
    if not supports_batched_decode_attention(q, sequences):
        raise ValueError('Head-parallel attention supports ordered uniform B1/B4 decode only')
    if q.device.type != 'npu' or q.dtype != torch.bfloat16:
        raise TypeError('Head-parallel attention requires resident BF16 NPU tensors')
    if (k_cache.ndim != 4 or tuple(k_cache.shape[1:]) != (128, 8, 128) or v_cache.shape != k_cache.shape
            or block_table.numel() % q.shape[0]):
        raise ValueError('Invalid BSND paged cache or block table shape')
    for value in (q, k_cache, v_cache, block_table):
        if value.device != q.device or not value.is_contiguous():
            raise ValueError('Attention tensors must be contiguous on the same NPU')
    if k_cache.dtype != q.dtype or v_cache.dtype != q.dtype or block_table.dtype != torch.int32:
        raise TypeError('Cache must be BF16 and block table must be int32')
    batch, start = q.shape[0], sequences[0][3]
    table_stride = block_table.numel() // batch
    if not 0 <= start < 4096 or start >= table_stride * 128:
        raise ValueError('Decode position exceeds the configured paged context')
    cores = min(batch * _KV_HEADS,
                max(1, int(rt.device_info(DeviceModuleType.RT_MODULE_TYPE_AICORE, DeviceInfoType.INFO_TYPE_CORE_NUM))))

    def alloc(name, shape, dtype=torch.float32):
        return decode_empty('batched_attn_' + name, shape, dtype=dtype, device=q.device)

    query = alloc('query', (cores, _PADDED_Q, _HEAD_DIM), q.dtype)
    keys = alloc('keys', (cores, _TILE, _HEAD_DIM), q.dtype)
    values = alloc('values', (cores, _TILE, _HEAD_DIM), q.dtype)
    scores = alloc('scores', (cores, _PADDED_Q, _TILE))
    probabilities = alloc('probabilities', (cores, _PADDED_Q, _TILE), q.dtype)
    pv = alloc('pv', (cores, _PADDED_Q, _HEAD_DIM))
    maximum, denominator, alpha, beta = [
        alloc(name, (cores, _Q_PER_KV, STATE_STRIDE)) for name in ('max', 'sum', 'alpha', 'beta')
    ]
    accumulated = alloc('accumulated', (cores, _Q_PER_KV, _HEAD_DIM))
    attended = alloc('attended', (cores, _Q_PER_KV, _HEAD_DIM), q.dtype)
    if out is None:
        out = alloc('output', (batch, 40 * _HEAD_DIM), q.dtype)
    if out.shape != (batch,
                     40 * _HEAD_DIM) or out.dtype != q.dtype or out.device != q.device or not out.is_contiguous():
        raise ValueError('Output must be contiguous BF16 [B,5120] on the input device')
    tq = _single_core_tiling(_PADDED_Q, _TILE, _HEAD_DIM, True, rt.current_device(), rt.get_soc_version())
    tp = _single_core_tiling(_PADDED_Q, _HEAD_DIM, _TILE, False, rt.current_device(), rt.get_soc_version())
    readonly_launch_argument(tq)
    readonly_launch_argument(tp)
    pages = (start + 1 + _TILE - 1) // _TILE
    launch(_batched_decode_attention_kernel, cores, q.device, q, k_cache, v_cache, block_table, out, query, keys,
           values, scores, probabilities, pv, maximum, denominator, alpha, beta, accumulated, attended,
           _workspace(q.device), tq, tp, batch, table_stride, k_cache.shape[0], start, pages, start + 1, pages * _TILE)
    return out
