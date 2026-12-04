# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Three per-layer groups; preserve existing GM boundaries and 16 MiB scratch."""
import torch
import asc
import asc.runtime.config as config
from qwen3_pyasc.runtime.qwen_launch_args import readonly_launch_argument
from qwen3_pyasc.runtime.launch import launch
from qwen3_pyasc.kernels.gemm.linear_bf16 import _workspace
from qwen3_pyasc.kernels.gemm.grouped_linear import cube_phase
from qwen3_pyasc.kernels.norm_rope.norm_pairs import _zero_tail
from qwen3_pyasc.kernels.norm_rope.fused_elementwise import norm_rope_head, scale_v_head
from qwen3_pyasc.kernels.mlp.prefill_mlp import _prefill_activate, _prefill_pack_band, _prefill_accumulate
from qwen3_pyasc.kernels.gemm.linear_nz_bf16 import cube_nz_phase, projection_tiling

PAGE_SIZE = 128
_TILE = 256
_WORKSPACE_HALF = 8 * 1024 * 1024


@asc.jit
def _group_rmsnorm(x: asc.GlobalAddress, gamma: asc.GlobalAddress, output: asc.GlobalAddress,
                   inverse: asc.GlobalAddress, rows: int, hidden: asc.ConstExpr[int],
                   reduction_chunk: asc.ConstExpr[int], eps: asc.ConstExpr[float], deferred: asc.ConstExpr[bool],
                   raw_rsqrt: asc.ConstExpr[bool], gamma_first: asc.ConstExpr[bool], owner: int, owners: int):
    x_gm, gamma_gm, output_gm, inverse_gm = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(
    ), asc.GlobalTensor()
    x_gm.set_global_buffer(x)
    gamma_gm.set_global_buffer(gamma)
    output_gm.set_global_buffer(output)
    inverse_gm.set_global_buffer(inverse)

    source = asc.LocalTensor(asc.float32, asc.TPosition.VECIN, 0, hidden)
    gamma_local = asc.LocalTensor(asc.float32, asc.TPosition.VECIN, 4 * hidden, hidden)
    weighted = asc.LocalTensor(asc.float32, asc.TPosition.VECOUT, 8 * hidden, hidden)
    squares = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 12 * hidden, reduction_chunk)
    scratch = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 12 * hidden + 4 * reduction_chunk, reduction_chunk)
    variance = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 12 * hidden + 8 * reduction_chunk, 8)
    inv_local = asc.LocalTensor(asc.float32, asc.TPosition.VECOUT, 12 * hidden + 8 * reduction_chunk + 32, 8)
    ones = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 12 * hidden + 8 * reduction_chunk + 64, 8)
    rounded = asc.LocalTensor(asc.bfloat16, asc.TPosition.VECOUT, 12 * hidden + 8 * reduction_chunk + 96, hidden)

    asc.data_copy(gamma_local, gamma_gm, count=hidden)
    asc.set_flag(asc.HardEvent.MTE2_V)
    asc.wait_flag(asc.HardEvent.MTE2_V)
    for row in asc.range(owner, rows, owners):
        asc.data_copy(source, x_gm[row * hidden:], count=hidden)
        asc.set_flag(asc.HardEvent.MTE2_V)
        asc.wait_flag(asc.HardEvent.MTE2_V)
        # Keep a runtime FP32 scalar throughout the loop, including its zero.
        total = row.cast(asc.float32) * 0.0
        for column in asc.range(0, hidden, reduction_chunk):
            asc.mul(squares, source[column:], source[column:], count=reduction_chunk)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            # PTO TRowSum folds corresponding 64-lane segments before
            # vcadd. ReduceSum(count) instead sums each segment first and
            # accumulates its scalars, a different FP32 association.
            if reduction_chunk == 256:
                asc.add(scratch, squares, squares[64:], count=64)
                asc.add(scratch[64:], squares[128:], squares[192:], count=64)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.add(scratch, scratch, scratch[64:], count=64)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.whole_reduce_sum(variance, scratch, mask=64, repeat_time=1, dst_rep_stride=1, src_blk_stride=1,
                                     src_rep_stride=8)
            elif reduction_chunk == 128:
                asc.add(scratch, squares, squares[64:], count=64)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.whole_reduce_sum(variance, scratch, mask=64, repeat_time=1, dst_rep_stride=1, src_blk_stride=1,
                                     src_rep_stride=8)
            else:
                asc.whole_reduce_sum(variance, squares, mask=reduction_chunk, repeat_time=1, dst_rep_stride=1,
                                     src_blk_stride=1, src_rep_stride=8)
            asc.set_flag(asc.HardEvent.V_S)
            asc.wait_flag(asc.HardEvent.V_S)
            total = total + variance.get_value(0)
            asc.set_flag(asc.HardEvent.S_V)
            asc.wait_flag(asc.HardEvent.S_V)

        asc.duplicate(variance, total, count=8)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.muls(variance, variance, 1.0 / hidden, count=8)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.adds(variance, variance, eps, count=8)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        if raw_rsqrt:
            asc.rsqrt(inv_local, variance, count=8)
        else:
            asc.sqrt(variance, variance, count=8)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.duplicate(ones, 1.0, count=8)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.div(inv_local, ones, variance, count=8)
        asc.pipe_barrier(asc.PipeID.PIPE_V)

        if deferred:
            asc.mul(weighted, source, gamma_local, count=hidden)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.cast(rounded, weighted, asc.RoundMode.CAST_RINT, count=hidden)
            asc.set_flag(asc.HardEvent.V_MTE3)
            asc.wait_flag(asc.HardEvent.V_MTE3)
            asc.data_copy(output_gm[row * hidden:], rounded, count=hidden)
            asc.data_copy(inverse_gm[row * 8:], inv_local, count=8)
        else:
            asc.set_flag(asc.HardEvent.V_S)
            asc.wait_flag(asc.HardEvent.V_S)
            factor = inv_local.get_value(0)
            asc.set_flag(asc.HardEvent.S_V)
            asc.wait_flag(asc.HardEvent.S_V)
            if gamma_first:
                asc.mul(weighted, source, gamma_local, count=hidden)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.muls(weighted, weighted, factor, count=hidden)
            else:
                asc.muls(weighted, source, factor, count=hidden)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.mul(weighted, weighted, gamma_local, count=hidden)
            asc.set_flag(asc.HardEvent.V_MTE3)
            asc.wait_flag(asc.HardEvent.V_MTE3)
            asc.data_copy(output_gm[row * hidden:], weighted, count=hidden)
        asc.set_flag(asc.HardEvent.MTE3_V)
        asc.wait_flag(asc.HardEvent.MTE3_V)
        asc.set_flag(asc.HardEvent.MTE3_MTE2)
        asc.wait_flag(asc.HardEvent.MTE3_MTE2)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit
def _append_paged_cache_owned(k: asc.GlobalAddress, v: asc.GlobalAddress, k_cache: asc.GlobalAddress,
                              v_cache: asc.GlobalAddress, slot_mapping: asc.GlobalAddress,
                              token_indices: asc.GlobalAddress, tokens: int, original_tokens: int,
                              kv_heads: asc.ConstExpr[int], head_dim: asc.ConstExpr[int],
                              physical_slots: asc.ConstExpr[int], use_indices: asc.ConstExpr[bool],
                              bnsd: asc.ConstExpr[bool], head: int):
    """Write all current K/V tokens to their physical slots before attention."""
    k_gm, v_gm = asc.GlobalTensor(), asc.GlobalTensor()
    k_cache_gm, v_cache_gm = asc.GlobalTensor(), asc.GlobalTensor()
    slots_gm, indices_gm = asc.GlobalTensor(), asc.GlobalTensor()
    k_gm.set_global_buffer(k)
    v_gm.set_global_buffer(v)
    k_cache_gm.set_global_buffer(k_cache)
    v_cache_gm.set_global_buffer(v_cache)
    slots_gm.set_global_buffer(slot_mapping)
    indices_gm.set_global_buffer(token_indices)
    asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, slots_gm)
    if use_indices:
        asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, indices_gm)

    k_local = asc.LocalTensor(k.dtype, asc.TPosition.VECCALC, 0, head_dim)
    v_local = asc.LocalTensor(v.dtype, asc.TPosition.VECCALC, head_dim * 2, head_dim)
    for row in asc.range(tokens):
        original_row = row
        if use_indices:
            original_row = indices_gm.get_value(row)
        if original_row >= 0 and original_row < original_tokens:
            slot = slots_gm.get_value(original_row).max(0)
            if slot < physical_slots:
                source = (row * kv_heads + head) * head_dim
                target = (slot * kv_heads + head) * head_dim
                if bnsd:
                    target = ((slot // PAGE_SIZE * kv_heads + head) * PAGE_SIZE + slot % PAGE_SIZE) * head_dim
                asc.data_copy(k_local, k_gm[source:], count=head_dim)
                asc.data_copy(v_local, v_gm[source:], count=head_dim)
                asc.set_flag(asc.HardEvent.MTE2_MTE3)
                asc.wait_flag(asc.HardEvent.MTE2_MTE3)
                asc.data_copy(k_cache_gm[target:], k_local, count=head_dim)
                asc.data_copy(v_cache_gm[target:], v_local, count=head_dim)
                asc.set_flag(asc.HardEvent.MTE3_MTE2)
                asc.wait_flag(asc.HardEvent.MTE3_MTE2)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit
def _gather_paged_history_owned(k_cache: asc.GlobalAddress, v_cache: asc.GlobalAddress, block_table: asc.GlobalAddress,
                                keys: asc.GlobalAddress, values: asc.GlobalAddress, batch: int, end: int,
                                aligned_end: int, table_stride: asc.ConstExpr[int], physical_pages: asc.ConstExpr[int],
                                kv_heads: asc.ConstExpr[int], head_dim: asc.ConstExpr[int], bnsd: asc.ConstExpr[bool],
                                head: int):
    """Resolve logical pages and gather one KV head's history into ND rows."""
    k_cache_gm, v_cache_gm = asc.GlobalTensor(), asc.GlobalTensor()
    table_gm, keys_gm, values_gm = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    k_cache_gm.set_global_buffer(k_cache)
    v_cache_gm.set_global_buffer(v_cache)
    table_gm.set_global_buffer(block_table)
    keys_gm.set_global_buffer(keys)
    values_gm.set_global_buffer(values)
    asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, table_gm)

    k_local = asc.LocalTensor(k_cache.dtype, asc.TPosition.VECCALC, 0, head_dim)
    v_local = asc.LocalTensor(v_cache.dtype, asc.TPosition.VECCALC, head_dim * 2, head_dim)
    for position in asc.range(aligned_end):
        output_offset = (head * aligned_end + position) * head_dim
        # PAGE_SIZE is a multiple of the 16-token GEMM alignment, so an
        # aligned tail never crosses into an extra logical page.
        logical_page = position // PAGE_SIZE
        page = position * 0 - 1
        if position < end:
            page = table_gm.get_value(batch * table_stride + logical_page)
        if position < end and (page >= 0 and page < physical_pages):
            slot = page * PAGE_SIZE + position % PAGE_SIZE
            source = (slot * kv_heads + head) * head_dim
            if bnsd:
                source = ((page * kv_heads + head) * PAGE_SIZE + position % PAGE_SIZE) * head_dim
            asc.data_copy(k_local, k_cache_gm[source:], count=head_dim)
            asc.data_copy(v_local, v_cache_gm[source:], count=head_dim)
            asc.set_flag(asc.HardEvent.MTE2_MTE3)
            asc.wait_flag(asc.HardEvent.MTE2_MTE3)
            asc.data_copy(keys_gm[output_offset:], k_local, count=head_dim)
            asc.data_copy(values_gm[output_offset:], v_local, count=head_dim)
            asc.set_flag(asc.HardEvent.MTE3_MTE2)
            asc.wait_flag(asc.HardEvent.MTE3_MTE2)
            # Tail zeroing uses V on the same UB. Prevent it from overtaking
            # valid-row MTE2/MTE3 copies at the branch transition.
            asc.set_flag(asc.HardEvent.MTE3_V)
            asc.wait_flag(asc.HardEvent.MTE3_V)
        else:
            # The aligned tail must be zero: softmax masks its scores, while
            # the following PV matmul still reads the corresponding V rows.
            asc.duplicate(k_local, 0.0, count=head_dim)
            asc.duplicate(v_local, 0.0, count=head_dim)
            asc.set_flag(asc.HardEvent.V_MTE3)
            asc.wait_flag(asc.HardEvent.V_MTE3)
            asc.data_copy(keys_gm[output_offset:], k_local, count=head_dim)
            asc.data_copy(values_gm[output_offset:], v_local, count=head_dim)
            asc.set_flag(asc.HardEvent.MTE3_V)
            asc.wait_flag(asc.HardEvent.MTE3_V)
            asc.set_flag(asc.HardEvent.MTE3_MTE2)
            asc.wait_flag(asc.HardEvent.MTE3_MTE2)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.MIX_AIC_1_2, insert_sync=False, auto_sync=False)
def _front_group_kernel(
        x: asc.GlobalAddress, gamma: asc.GlobalAddress, normed: asc.GlobalAddress, inverse: asc.GlobalAddress,
        wq: asc.GlobalAddress, wk: asc.GlobalAddress, wv: asc.GlobalAddress, q: asc.GlobalAddress, k: asc.GlobalAddress,
        v: asc.GlobalAddress, scratch: asc.GlobalAddress, tq: asc.adv.TCubeTiling, tk: asc.adv.TCubeTiling,
        tv: asc.adv.TCubeTiling, rows: int, padded: int, hidden: asc.ConstExpr[int], chunk: asc.ConstExpr[int],
        eps: asc.ConstExpr[float], qo: asc.GlobalAddress, ko: asc.GlobalAddress, vo: asc.GlobalAddress,
        qgamma: asc.GlobalAddress, kgamma: asc.GlobalAddress, cos: asc.GlobalAddress, sin: asc.GlobalAddress,
        positions: asc.GlobalAddress, kc: asc.GlobalAddress, vc: asc.GlobalAddress, slots: asc.GlobalAddress,
        indices: asc.GlobalAddress, qheads: asc.ConstExpr[int], kvheads: asc.ConstExpr[int],
        physical_slots: asc.ConstExpr[int], original_tokens: int, decode: asc.ConstExpr[bool], nz: asc.ConstExpr[bool]):
    core = asc.get_block_idx() // asc.get_task_ratio()
    cores = asc.get_block_num()
    pipe = asc.TPipe()
    if asc.ascend_is_aiv():
        if asc.get_sub_block_idx() == 0:
            _group_rmsnorm(x, gamma, normed, inverse, rows, hidden, chunk, eps, True, False, False, core, cores)
            _zero_tail(normed, rows, padded, hidden, core, cores)
    asc.sync_all(is_aiv_only=False)
    for group in asc.range(3):
        if asc.ascend_is_aic():
            if group == 0:
                if core < tq.used_core_num:
                    if nz:
                        cube_nz_phase(pipe, normed, wq, q, scratch, tq, core)
                    else:
                        cube_phase(pipe, normed, wq, q, scratch, tq, core, 0, 0, 0, False)
            elif group == 1:
                if core < tk.used_core_num:
                    if nz:
                        cube_nz_phase(pipe, normed, wk, k, scratch, tk, core)
                    else:
                        cube_phase(pipe, normed, wk, k, scratch, tk, core, 0, 0, 0, False)
            else:
                if core < tv.used_core_num:
                    if nz:
                        cube_nz_phase(pipe, normed, wv, v, scratch, tv, core)
                    else:
                        cube_phase(pipe, normed, wv, v, scratch, tv, core, 0, 0, 0, False)
        asc.sync_all(is_aiv_only=False)
    if asc.ascend_is_aiv():
        if asc.get_sub_block_idx() == 0:
            for row_post in asc.range(core, rows * (qheads + 2 * kvheads), cores):
                token = row_post // (qheads + 2 * kvheads)
                head_post = row_post % (qheads + 2 * kvheads)
                if head_post < qheads:
                    norm_rope_head(q, qgamma, inverse, cos, sin, positions, qo, token,
                                   (token * qheads + head_post) * 128, eps, decode)
                elif head_post < qheads + kvheads:
                    norm_rope_head(k, kgamma, inverse, cos, sin, positions, ko, token,
                                   (token * kvheads + head_post - qheads) * 128, eps, decode)
                else:
                    scale_v_head(v, inverse, vo, token, (token * kvheads + head_post - qheads - kvheads) * 128)
    asc.sync_all(is_aiv_only=False)
    if asc.ascend_is_aiv():
        if asc.get_sub_block_idx() == 0:
            for cache_head in asc.range(core, kvheads, cores):
                _append_paged_cache_owned(ko, vo, kc, vc, slots, indices, rows, original_tokens, kvheads, 128,
                                          physical_slots, True, False, cache_head)
    asc.sync_all(is_aiv_only=False)


@asc.jit
def _mlp_prepare(hidden_in: asc.GlobalAddress, delta: asc.GlobalAddress, residual: asc.GlobalAddress,
                 gamma: asc.GlobalAddress, normed: asc.GlobalAddress, inverse: asc.GlobalAddress, rows: int,
                 padded: int, hidden: asc.ConstExpr[int], chunk: asc.ConstExpr[int], eps: asc.ConstExpr[float],
                 deferred: asc.ConstExpr[bool], owner: int, owners: int):
    x, d, r = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    x.set_global_buffer(hidden_in)
    d.set_global_buffer(delta)
    r.set_global_buffer(residual)
    a = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 0, 256)
    b = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 1024, 256)
    c = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 2048, 256)
    # Exactly the same owner later normalizes every element of this row.
    for row in asc.range(owner, rows, owners):
        for col in asc.range(0, hidden, 256):
            count = (hidden - col).min(256)
            asc.data_copy(a, x[row * hidden + col:], count=count)
            asc.data_copy(b, d[row * hidden + col:], count=count)
            asc.set_flag(asc.HardEvent.MTE2_V)
            asc.wait_flag(asc.HardEvent.MTE2_V)
            asc.add(c, a, b, count=count)
            asc.set_flag(asc.HardEvent.V_MTE3)
            asc.wait_flag(asc.HardEvent.V_MTE3)
            asc.data_copy(r[row * hidden + col:], c, count=count)
            asc.set_flag(asc.HardEvent.MTE3_V)
            asc.wait_flag(asc.HardEvent.MTE3_V)
            asc.set_flag(asc.HardEvent.MTE3_MTE2)
            asc.wait_flag(asc.HardEvent.MTE3_MTE2)
    _group_rmsnorm(residual, gamma, normed, inverse, rows, hidden, chunk, eps, deferred, False, False, owner, owners)
    if deferred:
        _zero_tail(normed, rows, padded, hidden, owner, owners)


@asc.jit
def _round_norm(source: asc.GlobalAddress, dest: asc.GlobalAddress, rows: int, hidden: asc.ConstExpr[int], owner: int,
                owners: int):
    a, b = asc.GlobalTensor(), asc.GlobalTensor()
    a.set_global_buffer(source)
    b.set_global_buffer(dest)
    x = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 0, 256)
    y = asc.LocalTensor(asc.bfloat16, asc.TPosition.VECCALC, 1024, 256)
    for norm_row in asc.range(owner, rows, owners):
        for norm_column in asc.range(0, hidden, 256):
            offset = norm_row * hidden + norm_column
            asc.data_copy(x, a[offset:], count=256)
            asc.set_flag(asc.HardEvent.MTE2_V)
            asc.wait_flag(asc.HardEvent.MTE2_V)
            asc.cast(y, x, asc.RoundMode.CAST_RINT, count=256)
            asc.set_flag(asc.HardEvent.V_MTE3)
            asc.wait_flag(asc.HardEvent.V_MTE3)
            asc.data_copy(b[offset:], y, count=256)
            asc.set_flag(asc.HardEvent.MTE3_V)
            asc.wait_flag(asc.HardEvent.MTE3_V)
            asc.set_flag(asc.HardEvent.MTE3_MTE2)
            asc.wait_flag(asc.HardEvent.MTE3_MTE2)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.MIX_AIC_1_2, insert_sync=False, auto_sync=False)
def _mlp_group_prefill_kernel(x: asc.GlobalAddress, wg: asc.GlobalAddress, wu: asc.GlobalAddress, wd: asc.GlobalAddress,
                              residual: asc.GlobalAddress, gate: asc.GlobalAddress, up: asc.GlobalAddress,
                              activated: asc.GlobalAddress, packed: asc.GlobalAddress, partial: asc.GlobalAddress,
                              output: asc.GlobalAddress, workspace: asc.GlobalAddress, tg: asc.adv.TCubeTiling,
                              td: asc.adv.TCubeTiling, rows: asc.ConstExpr[int], padded: asc.ConstExpr[int],
                              hidden: asc.ConstExpr[int], intermediate: asc.ConstExpr[int], width: asc.ConstExpr[int],
                              hidden_in: asc.GlobalAddress, delta: asc.GlobalAddress, gamma: asc.GlobalAddress,
                              norm_float: asc.GlobalAddress, inv_norm: asc.GlobalAddress, eps: asc.ConstExpr[float],
                              nz: asc.ConstExpr[bool]):
    core = asc.get_block_idx() // asc.get_task_ratio()
    cores = asc.get_block_num()
    owners = asc.get_block_num()
    if asc.ascend_is_aiv():
        if asc.get_sub_block_idx() == 0:
            _mlp_prepare(hidden_in, delta, residual, gamma, norm_float, inv_norm, rows, padded, hidden, 256, eps, False,
                         core, owners)
            _round_norm(norm_float, x, rows, hidden, core, owners)
            _zero_tail(x, rows, padded, hidden, core, owners)
    asc.sync_all(is_aiv_only=False)
    pipe = asc.TPipe()
    a, g, u, d = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    gg, ug, ag, bg, pg = (asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(),
                          asc.GlobalTensor())
    a.set_global_buffer(x)
    g.set_global_buffer(wg)
    u.set_global_buffer(wu)
    d.set_global_buffer(wd)
    gg.set_global_buffer(gate)
    ug.set_global_buffer(up)
    ag.set_global_buffer(activated)
    bg.set_global_buffer(packed)
    pg.set_global_buffer(partial)
    mm_config = asc.adv.MatmulConfig(enable_get_tensor_c=False, enable_set_bias=False, enable_quant_vector=False,
                                     enable_set_define_data=False, iterate_mode=asc.IterateMode.ITERATE_MODE_ALL,
                                     enable_mix_dual_master=True)
    weight_format = asc.CubeFormat.NZ if nz else asc.CubeFormat.ND
    n_stride = 16 if nz else 1
    gate_mm = asc.adv.Matmul(a=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, a.dtype, False),
                             b=asc.adv.MatmulType(asc.TPosition.GM, weight_format, g.dtype,
                                                  nz), c=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND,
                                                                            gg.dtype),
                             bias=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND,
                                                     asc.float32), matmul_config=mm_config)
    down_mm = asc.adv.Matmul(a=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, bg.dtype, False),
                             b=asc.adv.MatmulType(asc.TPosition.GM, weight_format, d.dtype,
                                                  nz), c=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND,
                                                                            pg.dtype),
                             bias=asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND,
                                                     asc.float32), matmul_config=mm_config)
    if asc.ascend_is_aic():
        asc.adv.register_matmul(pipe, workspace, gate_mm, tg)
        if core < tg.used_core_num:
            mb = tg.m.ceildiv(tg.single_core_m)
            for projection in asc.range(2):
                for tile in asc.range(core, mb * tg.n.ceildiv(tg.single_core_n), tg.used_core_num):
                    mi, ni = tile % mb, tile // mb
                    gate_mm.set_org_shape(tg.m, tg.n, tg.k_a, tg.k_b)
                    gate_mm.set_tensor_a(a[mi * tg.k_a * tg.single_core_m:], False)
                    gate_mm.set_tail((tg.m - mi * tg.single_core_m).min(tg.single_core_m),
                                     (tg.n - ni * tg.single_core_n).min(tg.single_core_n))
                    if projection == 0:
                        gate_mm.set_tensor_b(g[ni * tg.single_core_n * n_stride:], nz)
                        gate_mm.iterate_all(gg[mi * tg.n * tg.single_core_m + ni * tg.single_core_n:])
                    else:
                        gate_mm.set_tensor_b(u[ni * tg.single_core_n * n_stride:], nz)
                        gate_mm.iterate_all(ug[mi * tg.n * tg.single_core_m + ni * tg.single_core_n:])
        gate_mm.end()
    asc.sync_all(is_aiv_only=False)
    if asc.ascend_is_aiv():
        if asc.get_sub_block_idx() == 0:
            _prefill_activate(gate, up, activated, padded * intermediate, core, cores)
    asc.sync_all(is_aiv_only=False)
    # The current compiler may merge identical Matmul constructors. Do not
    # initialize the down tiling until gate/up have finished and released it.
    if asc.ascend_is_aic():
        asc.adv.register_matmul(pipe, workspace + _WORKSPACE_HALF, down_mm, td)
    for band in asc.range(4):
        if asc.ascend_is_aiv():
            if asc.get_sub_block_idx() == 0:
                _prefill_pack_band(activated, packed, band, rows, padded, intermediate, width, core, cores)
        asc.sync_all(is_aiv_only=False)
        if asc.ascend_is_aic():
            if core < td.used_core_num:
                mb_down = td.m.ceildiv(td.single_core_m)
                for tile_down in asc.range(core, mb_down * td.n.ceildiv(td.single_core_n), td.used_core_num):
                    mi_down, ni_down = tile_down % mb_down, tile_down // mb_down
                    down_mm.set_org_shape(td.m, td.n, td.k_a, td.k_b)
                    down_mm.set_tensor_a(bg[mi_down * td.k_a * td.single_core_m:], False)
                    down_mm.set_tensor_b(d[band * width * hidden + ni_down * td.single_core_n * n_stride:], nz)
                    down_mm.set_tail((td.m - mi_down * td.single_core_m).min(td.single_core_m),
                                     (td.n - ni_down * td.single_core_n).min(td.single_core_n))
                    down_mm.iterate_all(pg[mi_down * td.n * td.single_core_m + ni_down * td.single_core_n:])
        asc.sync_all(is_aiv_only=False)
        if asc.ascend_is_aiv():
            if asc.get_sub_block_idx() == 0:
                _prefill_accumulate(partial, residual, output, band, rows * hidden, core, cores)
        asc.sync_all(is_aiv_only=False)
    if asc.ascend_is_aic():
        down_mm.end()
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def front_group(hidden, layer, cos, sin, positions, kc, vc, slots, indices, cfg, mode, *, nz=False):
    from qwen3_pyasc.runtime.decode_buffers import decode_empty
    rows, h = hidden.shape
    padded = (rows + 15) // 16 * 16
    norm = decode_empty('front.norm', (padded, h), dtype=torch.bfloat16, device=hidden.device)
    inv = decode_empty('front.inverse', (rows, 8), dtype=torch.float32, device=hidden.device)
    weights = (layer.q, layer.k, layer.v)
    outputs = [
        decode_empty(('front.projected', i), (padded, w.shape[0] if nz else w.shape[1]), dtype=torch.float32,
                     device=hidden.device) for i, w in enumerate(weights)
    ]
    q = decode_empty('front.q', (rows, cfg.num_attention_heads, 128), dtype=torch.bfloat16, device=hidden.device)
    k = decode_empty('front.k', (rows, cfg.num_key_value_heads, 128), dtype=torch.bfloat16, device=hidden.device)
    v = decode_empty('front.v', k.shape, dtype=k.dtype, device=k.device)
    ts = [projection_tiling(padded, w.shape[0] if nz else w.shape[1], h, torch.float32, nz) for w in weights]
    for t in ts:
        readonly_launch_argument(t)
    launch(_front_group_kernel,
           max(t.used_core_num for t in ts), hidden.device, hidden, layer.input_norm, norm, inv, *weights, *outputs,
           _workspace(hidden.device), *ts, rows, padded, h, 256, cfg.rms_norm_eps, q, k, v, layer.q_norm, layer.k_norm,
           cos, sin, positions, kc, vc, slots, indices, cfg.num_attention_heads, cfg.num_key_value_heads,
           kc.shape[0] * 128, slots.numel(), mode == 'decode', nz)
    return q, k, v


def _decode_mlp(hidden, delta, layer, cfg, nz):
    # Keep the native FP32 residual and deferred inverse RMS boundaries.
    from qwen3_pyasc.kernels.gemm.linear_bf16 import linear_bf16_io
    from qwen3_pyasc.kernels.gemm.linear_nz_bf16 import linear_nz_bf16
    from qwen3_pyasc.kernels.mlp.native_mlp_ops import swiglu_native
    from qwen3_pyasc.kernels.norm_rope.norm_pairs import residual_norm
    from qwen3_pyasc.kernels.norm_rope.precision_ops import add_fp32, scale_rows
    from qwen3_pyasc.kernels.vector_ops import cast_bf16

    def project(value, weight, name):
        if nz:
            return linear_nz_bf16(value, weight, output_dtype=torch.float32, name=name)
        return linear_bf16_io(value, weight, output_dtype=torch.float32)

    residual, weighted, inverse = residual_norm(hidden, delta, layer.post_norm, cfg.rms_norm_eps, 'decode')
    gate = scale_rows(project(weighted, layer.gate, 'native.gate'), inverse)
    up = scale_rows(project(weighted, layer.up, 'native.up'), inverse)
    activated = cast_bf16(swiglu_native(gate, up))
    return add_fp32(residual, project(activated, layer.down, 'native.down'))


def mlp_group(hidden, delta, layer, cfg, mode, *, nz=False):
    if mode == 'decode':
        return _decode_mlp(hidden, delta, layer, cfg, nz)
    if mode != 'prefill':
        raise ValueError('mode must be prefill or decode')
    from qwen3_pyasc.runtime.decode_buffers import decode_empty
    rows, h = hidden.shape
    i = cfg.intermediate_size
    padded = (rows + 15) // 16 * 16
    dev = hidden.device

    def alloc(name, shape, dtype=torch.float32, carry=False):
        return decode_empty(('mlp', name), shape, dtype=dtype, device=dev, carry=carry)

    x = alloc('input', (padded, h), torch.bfloat16)
    residual = alloc('residual', (rows, h))
    norm_float = alloc('norm', (rows, h))
    inv = alloc('inverse', (rows, 8))
    gate, up = alloc('gate', (padded, i)), alloc('up', (padded, i))
    activated = alloc('activated', (padded, i), torch.bfloat16)
    partial, out = alloc('partial', (padded, h)), alloc('carry', (rows, h), carry=True)
    tg = projection_tiling(padded, i, h, torch.float32, nz)
    width = i // 4
    td = projection_tiling(padded, h, width, torch.float32, nz)
    readonly_launch_argument(tg)
    readonly_launch_argument(td)
    extra = (hidden, delta, layer.post_norm, norm_float, inv, cfg.rms_norm_eps, nz)
    packed = alloc('packed', (padded, width), torch.bfloat16)
    launch(_mlp_group_prefill_kernel, max(tg.used_core_num,
                                          td.used_core_num), dev, x, layer.gate, layer.up, layer.down, residual, gate,
           up, activated, packed, partial, out, _workspace(dev), tg, td, rows, padded, h, i, width, *extra)
    return out
