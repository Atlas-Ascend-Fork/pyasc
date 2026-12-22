# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""PyAsc top-32 and greedy selection with device-side sampling controls.

Sort32 and four-way merge sort reduce every 512-token group to 32 pairs.
One Vector core per batch row then merges those candidates on device.
Torch is used only for allocation, tensor metadata, and views.
"""

import asc
import asc.runtime.config as config
import torch


def launch(kernel, blocks, device, *args):
    if device.type == "npu":
        from .launch import launch as launch_on_torch_stream
        launch_on_torch_stream(kernel, blocks, device, *args)
    else:
        import asc.lib.runtime as rt
        kernel[blocks, rt.current_stream()](*args)
        rt.synchronize()


TOPK = 32
GROUP_WIDTH = 512
FP32_NEG_INF = -3.402823e38
_PAD_SCORE = -3.4028234663852886e38


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, insert_sync=False, auto_sync=False)
def _group_top32_kernel(logits: asc.GlobalAddress, sampling_control: asc.GlobalAddress, candidates: asc.GlobalAddress,
                        batch: asc.ConstExpr[int], padded_vocab: asc.ConstExpr[int], real_vocab: asc.ConstExpr[int],
                        groups: asc.ConstExpr[int]):
    logits_gm, control_gm, candidates_gm = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    logits_gm.set_global_buffer(logits)
    control_gm.set_global_buffer(sampling_control)
    candidates_gm.set_global_buffer(candidates)
    asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, control_gm)

    scores = asc.LocalTensor(asc.float32, asc.TPosition.VECIN, 0, GROUP_WIDTH)
    indices = asc.LocalTensor(asc.uint32, asc.TPosition.VECCALC, 2048, GROUP_WIDTH)
    pairs32 = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 4096, 2 * GROUP_WIDTH)
    pairs128 = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 8192, 2 * GROUP_WIDTH)
    pairs512 = asc.LocalTensor(asc.float32, asc.TPosition.VECOUT, 12288, 2 * GROUP_WIDTH)

    active_batch = control_gm.get_value(0)
    for task in asc.range(asc.get_block_idx(), batch * groups, asc.get_block_num()):
        row, group = task // groups, task % groups
        if row < active_batch:
            start = group * GROUP_WIDTH
            count = (real_vocab - start).min(GROUP_WIDTH)
            load_count = ((count + 7) // 8) * 8
            asc.data_copy(scores, logits_gm[row * padded_vocab + start:], count=load_count)
            asc.set_flag(asc.HardEvent.MTE2_S)
            asc.wait_flag(asc.HardEvent.MTE2_S)
            for lane in asc.range(GROUP_WIDTH):
                indices.set_value(lane, (start + lane).cast(asc.uint32))
                if lane >= count:
                    scores.set_value(lane, _PAD_SCORE)
            asc.set_flag(asc.HardEvent.S_V)
            asc.wait_flag(asc.HardEvent.S_V)
            asc.sort32(pairs32, scores, indices, repeat_time=GROUP_WIDTH // 32)
            asc.pipe_barrier(asc.PipeID.PIPE_V)

            src32 = asc.MrgSortSrcList(asc.float32, pairs32, pairs32[64:], pairs32[128:], pairs32[192:])
            info32 = asc.MrgSort4Info([32, 32, 32, 32], if_exhausted_suspension=False, valid_bit=15, repeat_times=4)
            asc.mrg_sort(pairs128, src32, info32)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            src128 = asc.MrgSortSrcList(asc.float32, pairs128, pairs128[256:], pairs128[512:], pairs128[768:])
            info128 = asc.MrgSort4Info([128, 128, 128, 128], if_exhausted_suspension=False, valid_bit=15,
                                       repeat_times=1)
            asc.mrg_sort(pairs512, src128, info128)

            asc.set_flag(asc.HardEvent.V_MTE3)
            asc.wait_flag(asc.HardEvent.V_MTE3)
            asc.data_copy(candidates_gm[task * 2 * TOPK:], pairs512, count=2 * TOPK)
            # All buffers are reused in the next strided task.
            asc.set_flag(asc.HardEvent.MTE3_MTE2)
            asc.wait_flag(asc.HardEvent.MTE3_MTE2)
            asc.set_flag(asc.HardEvent.MTE3_S)
            asc.wait_flag(asc.HardEvent.MTE3_S)
            asc.set_flag(asc.HardEvent.MTE3_V)
            asc.wait_flag(asc.HardEvent.MTE3_V)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, insert_sync=False, auto_sync=False)
def _merge_top32_kernel(candidates: asc.GlobalAddress, sampling_control: asc.GlobalAddress,
                        topk_values: asc.GlobalAddress, topk_indices: asc.GlobalAddress, groups: asc.ConstExpr[int]):
    candidates_gm, control_gm = asc.GlobalTensor(), asc.GlobalTensor()
    values_gm, indices_gm = asc.GlobalTensor(), asc.GlobalTensor()
    candidates_gm.set_global_buffer(candidates)
    control_gm.set_global_buffer(sampling_control)
    values_gm.set_global_buffer(topk_values)
    indices_gm.set_global_buffer(topk_indices)
    asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, control_gm)

    row = asc.get_block_idx()
    active_batch, selection_k = control_gm.get_value(0), control_gm.get_value(1)
    # Each state reserves room for a complete 64-pair two-way merge, although
    # only the best 32 pairs feed the next merge.
    state_a = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 0, 4 * TOPK)
    state_b = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 512, 4 * TOPK)
    source = asc.LocalTensor(asc.float32, asc.TPosition.VECIN, 1024, 2 * TOPK)
    values = asc.LocalTensor(asc.float32, asc.TPosition.VECOUT, 1280, TOPK)
    indices = asc.LocalTensor(asc.uint32, asc.TPosition.VECOUT, 1408, TOPK)
    source_bits = source.reinterpret_cast(asc.uint32)

    asc.duplicate(values, FP32_NEG_INF, count=TOPK)
    asc.duplicate(indices, 0, count=TOPK)
    asc.set_flag(asc.HardEvent.V_S)
    asc.wait_flag(asc.HardEvent.V_S)

    if row < active_batch:
        if selection_k == 1:
            asc.data_copy(source, candidates_gm[row * groups * 2 * TOPK:], count=2 * TOPK)
            asc.set_flag(asc.HardEvent.MTE2_S)
            asc.wait_flag(asc.HardEvent.MTE2_S)
            best_value = source.get_value(0)
            best_index = source_bits.get_value(1).cast(asc.int32)
            asc.set_flag(asc.HardEvent.S_MTE2)
            asc.wait_flag(asc.HardEvent.S_MTE2)
            for group in asc.range(1, groups):
                asc.data_copy(source, candidates_gm[(row * groups + group) * 2 * TOPK:], count=2 * TOPK)
                asc.set_flag(asc.HardEvent.MTE2_S)
                asc.wait_flag(asc.HardEvent.MTE2_S)
                value, index = source.get_value(0), source_bits.get_value(1).cast(asc.int32)
                if (value > best_value) or ((value == best_value) and (index < best_index)):
                    best_value, best_index = value, index
                asc.set_flag(asc.HardEvent.S_MTE2)
                asc.wait_flag(asc.HardEvent.S_MTE2)
            values.set_value(0, best_value)
            indices.reinterpret_cast(asc.int32).set_value(0, best_index)
        else:
            asc.data_copy(state_a, candidates_gm[row * groups * 2 * TOPK:], count=2 * TOPK)
            asc.set_flag(asc.HardEvent.MTE2_V)
            asc.wait_flag(asc.HardEvent.MTE2_V)
            merge_info = asc.MrgSort4Info([TOPK, TOPK, 0, 0], if_exhausted_suspension=False, valid_bit=3,
                                          repeat_times=1)
            for group in asc.range(1, groups):
                asc.data_copy(source, candidates_gm[(row * groups + group) * 2 * TOPK:], count=2 * TOPK)
                asc.set_flag(asc.HardEvent.MTE2_V)
                asc.wait_flag(asc.HardEvent.MTE2_V)
                if group % 2 == 1:
                    asc.mrg_sort(state_b, asc.MrgSortSrcList(asc.float32, state_a, source, source, source), merge_info)
                else:
                    asc.mrg_sort(state_a, asc.MrgSortSrcList(asc.float32, state_b, source, source, source), merge_info)
                asc.set_flag(asc.HardEvent.V_MTE2)
                asc.wait_flag(asc.HardEvent.V_MTE2)
            asc.set_flag(asc.HardEvent.V_S)
            asc.wait_flag(asc.HardEvent.V_S)
            asc.set_flag(asc.HardEvent.MTE2_S)
            asc.wait_flag(asc.HardEvent.MTE2_S)
            for rank in asc.range(TOPK):
                if groups % 2 == 1:
                    values.set_value(rank, state_a.get_value(2 * rank))
                    indices.set_value(rank, state_a.reinterpret_cast(asc.uint32).get_value(2 * rank + 1))
                else:
                    values.set_value(rank, state_b.get_value(2 * rank))
                    indices.set_value(rank, state_b.reinterpret_cast(asc.uint32).get_value(2 * rank + 1))

    asc.set_flag(asc.HardEvent.S_MTE3)
    asc.wait_flag(asc.HardEvent.S_MTE3)
    asc.set_flag(asc.HardEvent.V_MTE3)
    asc.wait_flag(asc.HardEvent.V_MTE3)
    asc.data_copy(values_gm[row * TOPK:], values, count=TOPK)
    asc.data_copy(indices_gm[row * TOPK:], indices.reinterpret_cast(asc.int32), count=TOPK)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def _check_tensor(value, dtype, name, device):
    if not isinstance(value, torch.Tensor) or value.dtype != dtype:
        raise TypeError(f'{name} must be a {dtype} tensor')
    if value.device != device or not value.is_contiguous():
        raise ValueError(f'{name} must be contiguous on {device}')
    if value.data_ptr() % 32:
        raise ValueError(f'{name} must have a 32-byte-aligned base address')


def topk_select_fwd(logits, sampling_control, topk_values=None, topk_indices=None, *, real_vocab=151936):
    """Return FP32 values and INT32 token IDs, each with shape ``[B,32]``.

    ``sampling_control`` is INT32[2] containing [active_batch, selection_k].
    Selection 1 emits the first maximum and fills the remaining 31 lanes;
    every other selection value requests top-32. Inactive rows are filled
    with ``FP32_NEG_INF`` and zero IDs. Invalid control values have the same
    comparison-based behavior as the original kernel; controls stay on device.
    """
    if not isinstance(logits, torch.Tensor):
        raise TypeError('logits must be a torch tensor')
    if logits.device.type not in ('cpu', 'npu'):
        raise ValueError('logits must be on CPU (Model) or NPU')
    device = logits.device
    _check_tensor(logits, torch.float32, 'logits', device)
    _check_tensor(sampling_control, torch.int32, 'sampling_control', device)
    if logits.ndim != 2 or min(logits.shape) < 1 or logits.shape[1] % 8:
        raise ValueError('logits must be [B,Vpad] with positive B and 8-aligned Vpad')
    if sampling_control.shape != (2, ):
        raise ValueError('sampling_control must have shape [2]')
    if type(real_vocab) is not int or not TOPK <= real_vocab <= logits.shape[1]:
        raise ValueError('real_vocab must be an integer in [32,Vpad]')
    batch, padded_vocab = logits.shape
    if topk_values is None:
        topk_values = torch.empty((batch, TOPK), dtype=torch.float32, device=device)
    if topk_indices is None:
        topk_indices = torch.empty((batch, TOPK), dtype=torch.int32, device=device)
    for name, value, dtype in [('topk_values', topk_values, torch.float32),
                               ('topk_indices', topk_indices, torch.int32)]:
        _check_tensor(value, dtype, name, device)
        if value.shape != (batch, TOPK):
            raise ValueError(f'{name} must have shape [B,32]')
    if topk_values.data_ptr() == logits.data_ptr():
        raise ValueError('topk_values must not alias logits')
    groups = (real_vocab + GROUP_WIDTH - 1) // GROUP_WIDTH
    candidates = torch.empty((batch, groups, 2 * TOPK), dtype=torch.float32, device=device)
    launch(_group_top32_kernel, min(32, batch * groups), device, logits, sampling_control, candidates, batch,
           padded_vocab, real_vocab, groups)
    launch(_merge_top32_kernel, batch, device, candidates, sampling_control, topk_values, topk_indices, groups)
    return topk_values, topk_indices
