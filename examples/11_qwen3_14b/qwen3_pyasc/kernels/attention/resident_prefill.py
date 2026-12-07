# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Evaluate 128-row prompt tiles with two query heads per Cube and its paired Vector cores."""
import asc
import asc.lib.runtime as rt
from asc.runtime.config import KernelType

from qwen3_pyasc.kernels.attention.hf_paged_attention import _tiling
from qwen3_pyasc.kernels.attention.pipelined_prefill import _diagonal, _masked_rows, _move_heads, probability_layout
from qwen3_pyasc.kernels.gemm.linear_bf16 import _workspace
from qwen3_pyasc.runtime.launch import launch
from qwen3_pyasc.runtime.qwen_launch_args import readonly_launch_argument


@asc.jit(matmul_cube_only=True, kernel_type=KernelType.MIX_AIC_1_2, insert_sync=False, auto_sync=False)
def _resident(q: asc.GlobalAddress, mask: asc.GlobalAddress, keys: asc.GlobalAddress, values: asc.GlobalAddress,
              scores: asc.GlobalAddress, probs: asc.GlobalAddress, out: asc.GlobalAddress, scratch: asc.GlobalAddress,
              qk_tiling: asc.adv.TCubeTiling, pv_tiling: asc.adv.TCubeTiling, width: asc.ConstExpr[int],
              fragments: asc.ConstExpr[int], group: asc.ConstExpr[int], stripe: asc.ConstExpr[int], start: int,
              span: int):
    query, key, value = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    score, prob, output = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    query.set_global_buffer(q)
    key.set_global_buffer(keys)
    value.set_global_buffer(values)
    score.set_global_buffer(scores)
    prob.set_global_buffer(probs)
    output.set_global_buffer(out)
    core = asc.get_block_idx() // asc.get_task_ratio()
    pipe = asc.TPipe()
    if asc.ascend_is_aic():
        config = asc.adv.MatmulConfig(enable_get_tensor_c=False, enable_set_bias=False, enable_quant_vector=False,
                                      enable_set_define_data=False, iterate_mode=asc.IterateMode.ITERATE_MODE_ALL,
                                      enable_mix_dual_master=True)
        nd = asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, asc.bfloat16, False)
        transposed = asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, asc.bfloat16, True)
        result_type = asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, asc.bfloat16)
        bias = asc.adv.MatmulType(asc.TPosition.GM, asc.CubeFormat.ND, asc.float32)
        qk = asc.adv.Matmul(a=nd, b=transposed, c=result_type, bias=bias, matmul_config=config)
        pv = asc.adv.Matmul(a=nd, b=nd, c=result_type, bias=bias, matmul_config=config)
        asc.adv.register_matmul(pipe, scratch, qk, qk_tiling)
        asc.adv.register_matmul(pipe, scratch + 8 * 1024 * 1024, pv, pv_tiling)
        # Reuse each head workspace after its preceding PV has finished.
        for fragment in asc.range(fragments):
            visible = start + (fragment + 1) * 128
            for slot in asc.static_range(2):
                head = slot * 20 + core
                qk.set_org_shape(128, width, 128, 128)
                qk.set_tensor_a(query[(fragment * 40 + head) * 128 * 128:], False)
                # Five query heads share each paged KV head in the 14B checkpoint.
                qk.set_tensor_b(key[(head // 5) * span * 128:], True)
                qk.set_tail(128, visible, 128)
                qk.iterate_all(score[head * 128 * width:])
                asc.pipe_barrier(asc.PipeID.PIPE_ALL)
                asc.cross_core_set_flag(2 * slot, mode_id=2, pipe=asc.PipeID.PIPE_FIX)
            for slot in asc.static_range(2):
                head = slot * 20 + core
                asc.cross_core_wait_flag(2 * slot + 1, mode_id=0, pipe=asc.PipeID.PIPE_S)
                pv.set_org_shape(128, 128, width, width)
                pv.set_tensor_a(prob[head * 128 * width:], False)
                pv.set_tensor_b(value[(head // 5) * span * 128:], False)
                pv.set_tail(128, 128, visible)
                pv.iterate_all(output[(fragment * 40 + head) * 128 * 128:])
            asc.pipe_barrier(asc.PipeID.PIPE_ALL)
        qk.end()
        pv.end()
    if asc.ascend_is_aiv():
        for fragment in asc.range(fragments):
            for slot in asc.static_range(2):
                head = slot * 20 + core
                asc.cross_core_wait_flag(2 * slot, mode_id=0, pipe=asc.PipeID.PIPE_S)
                base = head * 128 * width
                for row in asc.range(asc.get_sub_block_idx(), 128 // group, 2):
                    _masked_rows(mask, fragments * 128, scores + base, probs + base, row * group,
                                 start + fragment * 128, 128, width, group, stripe)
                asc.cross_core_set_flag(2 * slot + 1, mode_id=2, pipe=asc.PipeID.PIPE_MTE3)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def resident_prefill(q, keys, values, query, packed, scores, probs, out, start, span):
    rows = len(q)
    device = q.device
    launch(_move_heads, rows // 128 * 40, device, q, query, 128, True, True)
    for first in range(0, rows, 256):
        count = min(256, rows - first)
        width = start + first + count
        group, stripe = probability_layout(width)
        qk = readonly_launch_argument(_tiling(128, width, 128, True, rt.current_device(), rt.get_soc_version()))
        pv = readonly_launch_argument(_tiling(128, 128, width, False, rt.current_device(), rt.get_soc_version()))
        launch(_resident, 20, device, query[first:], _diagonal(count, device), keys, values, scores, probs,
               packed[first:], _workspace(device), qk, pv, width, count // 128, group, stripe, start + first, span)
    launch(_move_heads, rows // 128 * 40, device, packed, out, 128, False, True)
    return out
