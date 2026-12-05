# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Paged GQA with Cube QK/PV and online softmax on the paired Vector cores."""

import ctypes
from functools import lru_cache

import asc
import asc.lib.host as host
import asc.runtime.config as config
import torch
from kernels.gemm.prefill_matmul import device_plan
from .decode_paged_attn import merge_kernel


@asc.jit
def fence(kind: asc.ConstExpr):
    asc.set_flag(kind, 0)
    asc.wait_flag(kind, 0)


@asc.jit
def cube_pages(pipe, q, keys, vals, table, owners, ends, scores, probs, products, scratch, qk_plan, pv_plan, jobs,
               splits, stride):
    core = asc.get_block_idx() // asc.get_task_ratio()
    query, key, value = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    sc, pr, pv = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    pages, owner, end = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    query.set_global_buffer(q)
    key.set_global_buffer(keys)
    value.set_global_buffer(vals)
    sc.set_global_buffer(scores + core * 512)
    pr.set_global_buffer(probs + core * 512)
    pv.set_global_buffer(products + core * 512)
    pages.set_global_buffer(table)
    owner.set_global_buffer(owners)
    end.set_global_buffer(ends)
    cfg = asc.adv.MatmulConfig(enable_get_tensor_c=False, enable_set_bias=False, enable_quant_vector=False,
                               enable_set_define_data=False, iterate_mode=asc.IterateMode.ITERATE_MODE_ALL,
                               enable_mix_dual_master=True)
    bf = asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, asc.bfloat16, False)
    bt = asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, asc.bfloat16, True)
    fp = asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, asc.float32, False)
    qk = asc.adv.Matmul(a=bf, b=bt, c=fp, bias=fp, matmul_config=cfg)
    av = asc.adv.Matmul(a=bf, b=bf, c=fp, bias=fp, matmul_config=cfg)
    asc.adv.register_matmul(pipe, scratch, qk, qk_plan)
    asc.adv.register_matmul(pipe, scratch + (8 << 20), av, pv_plan)
    for job in asc.range(core, jobs, 20):
        row = job // (8 * splits)
        head = job // splits % 8
        split = job % splits
        length = end.get_value(row).cast(asc.int32)
        count = (length + 127) // 128
        base = owner.get_value(row) * stride
        for page in asc.range(count * split // splits, count * (split + 1) // splits):
            offset = (pages.get_value(base + page) * 128 * 8 + head) * 128
            valid = length - page * 128
            if valid > 128:
                valid = page - page + 128
            qk.set_org_shape(4, 128, 128, 1024, 128)
            qk.set_tensor_a(query[(row * 8 + head) * 512:], False)
            qk.set_tensor_b(key[offset:], True)
            qk.set_tail(4, 128, 128)
            qk.iterate_all(sc, en_atomic=0, sync=True, en_sequential_write=False, wait_iterate_all=False,
                           fake_msg=False)
            asc.pipe_barrier(asc.PipeID.PIPE_ALL)
            asc.cross_core_set_flag(0, mode_id=2, pipe=asc.PipeID.PIPE_FIX)
            asc.cross_core_wait_flag(1, mode_id=0, pipe=asc.PipeID.PIPE_S)
            av.set_org_shape(4, 1024, 128, 128, 128)
            av.set_tensor_a(pr, False)
            av.set_tensor_b(value[offset:], False)
            av.set_tail(4, 128, valid)
            av.iterate_all(pv, en_atomic=0, sync=True, en_sequential_write=False, wait_iterate_all=False,
                           fake_msg=False)
            asc.pipe_barrier(asc.PipeID.PIPE_ALL)
            asc.cross_core_set_flag(2, mode_id=2, pipe=asc.PipeID.PIPE_FIX)
            asc.cross_core_wait_flag(3, mode_id=0, pipe=asc.PipeID.PIPE_S)
    qk.end()
    av.end()


@asc.jit
def vector_pages(pipe, ends, scores, probs, products, partial, jobs, splits):
    core = asc.get_block_idx() // asc.get_task_ratio()
    sub = asc.get_sub_block_idx()
    sc, pr, pv, end, dst = (asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(),
                            asc.GlobalTensor())
    offset = core * 512 + sub * 256
    sc.set_global_buffer(scores + offset)
    pr.set_global_buffer(probs + offset)
    pv.set_global_buffer(products + offset)
    end.set_global_buffer(ends)
    dst.set_global_buffer(partial)
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 4096)
    x = buf.get(asc.float32)
    acc = x[256:]
    maxima = x[512:]
    den = x[520:]
    tmp = x[528:]
    scratch = x[560:]
    raw = buf.get(asc.bfloat16)[1536:]
    for job in asc.range(core, jobs, 20):
        row = job // (8 * splits)
        split = job % splits
        length = end.get_value(row).cast(asc.int32)
        count = (length + 127) // 128
        asc.duplicate(acc, 0.0, count=256)
        asc.duplicate(maxima, -1e30, count=8)
        asc.duplicate(den, 0.0, count=8)
        fence(asc.HardEvent.V_S)
        for page in asc.range(count * split // splits, count * (split + 1) // splits):
            asc.cross_core_wait_flag(0, mode_id=0, pipe=asc.PipeID.PIPE_S)
            asc.data_copy(x, sc, count=256)
            fence(asc.HardEvent.MTE2_V)
            asc.muls(x, x, 0.08838834764831845, count=256)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            valid = length - page * 128
            for h in asc.static_range(2):
                vals = x[h * 128:]
                if valid < 128:
                    aligned = (valid + 7) // 8 * 8
                    fence(asc.HardEvent.V_S)
                    for tail in asc.range(valid, aligned):
                        vals.set_value(tail, -1e30)
                    fence(asc.HardEvent.S_V)
                    if aligned < 128:
                        asc.duplicate(vals[aligned:], -1e30, count=128 - aligned)
                    asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.reduce_max(tmp, vals, shared_tmp_buffer=scratch, count=128)
                fence(asc.HardEvent.V_S)
                high = tmp.get_value(0)
                old = maxima.get_value(h)
                if old > high:
                    high = old
                tmp.set_value(0, old - high)
                fence(asc.HardEvent.S_V)
                asc.exp(tmp, tmp, count=8)
                asc.adds(vals, vals, 0.0 - high, count=128)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.exp(vals, vals, count=128)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.reduce_sum(tmp[8:], vals, shared_tmp_buffer=scratch, count=128)
                asc.cast(raw[h * 128:], vals, asc.RoundMode.CAST_RINT, count=128)
                fence(asc.HardEvent.V_S)
                alpha = tmp.get_value(0)
                maxima.set_value(h, high)
                den.set_value(h, den.get_value(h) * alpha + tmp.get_value(8))
                asc.muls(acc[h * 128:], acc[h * 128:], alpha, count=128)
            fence(asc.HardEvent.V_MTE3)
            asc.data_copy(pr, raw, count=256)
            asc.cross_core_set_flag(1, mode_id=2, pipe=asc.PipeID.PIPE_MTE3)
            asc.cross_core_wait_flag(2, mode_id=0, pipe=asc.PipeID.PIPE_S)
            asc.data_copy(x, pv, count=256)
            fence(asc.HardEvent.MTE2_V)
            asc.add(acc, acc, x, count=256)
            fence(asc.HardEvent.V_MTE2)
            asc.cross_core_set_flag(3, mode_id=2, pipe=asc.PipeID.PIPE_MTE2)
        for h in asc.static_range(2):
            dest = (job * 4 + sub * 2 + h) * 136
            fence(asc.HardEvent.V_MTE3)
            asc.data_copy(dst[dest:], acc[h * 128:], count=128)
            tmp.set_value(0, maxima.get_value(h))
            tmp.set_value(1, den.get_value(h))
            fence(asc.HardEvent.S_MTE3)
            asc.data_copy(dst[dest + 128:], tmp, count=8)
            fence(asc.HardEvent.MTE3_S)
        fence(asc.HardEvent.MTE3_V)


@asc.jit(kernel_type=config.KernelType.MIX_AIC_1_2, matmul_cube_only=True)
def cube_decode_kernel(q: asc.GlobalAddress, keys: asc.GlobalAddress, vals: asc.GlobalAddress, table: asc.GlobalAddress,
                       owners: asc.GlobalAddress, ends: asc.GlobalAddress, scores: asc.GlobalAddress,
                       probs: asc.GlobalAddress, products: asc.GlobalAddress, partial: asc.GlobalAddress,
                       scratch: asc.GlobalAddress, qk: asc.adv.TCubeTiling, pv: asc.adv.TCubeTiling, jobs: int,
                       splits: asc.ConstExpr[int], stride: int):
    pipe = asc.TPipe()
    if asc.ascend_is_aic():
        cube_pages(pipe, q, keys, vals, table, owners, ends, scores, probs, products, scratch, qk, pv, jobs, splits,
                   stride)
    if asc.ascend_is_aiv():
        vector_pages(pipe, ends, scores, probs, products, partial, jobs, splits)


@lru_cache(maxsize=4)
def _plan(trans, device):
    t = host.MultiCoreMatmulTiling(host.get_ascendc_platform())
    t.set_a_type(host.TPosition.GM, host.CubeFormat.ND, host.DataType.DT_BF16, False)
    t.set_b_type(host.TPosition.GM, host.CubeFormat.ND, host.DataType.DT_BF16, trans)
    t.set_c_type(host.TPosition.GM, host.CubeFormat.ND, host.DataType.DT_FLOAT)
    t.set_dim(1)
    t.set_org_shape(4, 128, 128)
    t.set_shape(4, 128, 128)
    t.enable_bias(False)
    t.set_buffer_space(-1, -1, -1)
    result = asc.adv.TCubeTiling()
    if t.get_tiling(result) < 0:
        raise RuntimeError("Cannot tile decode page matmul")
    return device_plan(result, device)


def cube_decode(q, keys, vals, table, owners, ends, splits=4):
    batch = q.shape[0]
    if (keys.shape[1:] != (128, 8, 128) or not batch or q.shape[1:] != (32, 128) or table.ndim != 2
            or table.stride(1) != 1 or splits not in (1, 2, 4, 8, 16)):
        raise ValueError("Expected a Qwen3 decode batch, a page table and 128-token KV pages")
    jobs = batch * 8 * splits
    scores = q.new_empty((20, 512), dtype=torch.float32)
    probs = q.new_empty((20, 512))
    products = torch.empty_like(scores)
    partial = q.new_empty((jobs, 4, 136), dtype=torch.float32)
    scratch = q.new_empty(16 << 20, dtype=torch.uint8)
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    cube_decode_kernel[20, stream](q, keys, vals, table, owners, ends, scores, probs, products, partial, scratch,
                                   _plan(True, q.device), _plan(False, q.device), jobs, splits, table.stride(0))
    out = torch.empty_like(q)
    merge_kernel[batch * 32, stream](partial, out, splits)
    return out
