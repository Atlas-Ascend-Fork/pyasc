# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Transfer verified BF16 KV rows between vLLM pages and request-local storage."""

import asc
import torch
from asc.runtime.config import KernelType

from qwen3_14b.config import KV_PAGE_STRIDES


@asc.jit
def _copy_pair(k: asc.GlobalAddress, v: asc.GlobalAddress, bank: asc.GlobalAddress, slot: int, saved: int, layer: int,
               capacity: int, save: asc.ConstExpr[bool], head_major: asc.ConstExpr[bool]):
    kt, vt, buf = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    offset = slot * 1024
    if head_major:
        offset = (slot // 128 * 1024 + slot % 128) * 128
    kt.set_global_buffer(k + offset)
    vt.set_global_buffer(v + offset)
    buf.set_global_buffer(bank + ((2 * layer) * capacity + saved) * 1024)
    key = asc.LocalTensor(asc.bfloat16, asc.TPosition.VECCALC, 0, 1024)
    value = asc.LocalTensor(asc.bfloat16, asc.TPosition.VECCALC, 2048, 1024)
    if save:
        if head_major:
            asc.data_copy(key, kt, asc.DataCopyParams(8, 8, 1016, 0))
            asc.data_copy(value, vt, asc.DataCopyParams(8, 8, 1016, 0))
        else:
            asc.data_copy(key, kt, count=1024)
            asc.data_copy(value, vt, count=1024)
    else:
        asc.data_copy(key, buf, count=1024)
        asc.data_copy(value, buf[capacity * 1024:], count=1024)
    asc.set_flag(asc.HardEvent.MTE2_MTE3, 0)
    asc.wait_flag(asc.HardEvent.MTE2_MTE3, 0)
    if save:
        asc.data_copy(buf, key, count=1024)
        asc.data_copy(buf[capacity * 1024:], value, count=1024)
    else:
        if head_major:
            asc.data_copy(kt, key, asc.DataCopyParams(8, 8, 0, 1016))
            asc.data_copy(vt, value, asc.DataCopyParams(8, 8, 0, 1016))
        else:
            asc.data_copy(kt, key, count=1024)
            asc.data_copy(vt, value, count=1024)


@asc.jit(kernel_type=KernelType.AIV_ONLY, omit_ffts_address=True)
def transfer_kernel(pointers: asc.GlobalAddress, bank: asc.GlobalAddress, first_slot: int, first_saved: int, count: int,
                    capacity: int, save: asc.ConstExpr[bool], head_major: asc.ConstExpr[bool] = False):
    layers = asc.ListTensorDesc(data=pointers, length=664, shape_size=80)
    for job in asc.range(asc.get_block_idx(), 40 * count, asc.get_block_num()):
        layer = job // count
        row = job % count
        key = layers.get_data_ptr(index=2 * layer, dtype=asc.bfloat16)
        value = layers.get_data_ptr(index=2 * layer + 1, dtype=asc.bfloat16)
        _copy_pair(key, value, bank, first_slot + row, first_saved + row, layer, capacity, save, head_major)
        asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def bind_cache(caches):
    tensors = tuple(t for pair in caches for t in pair)
    if len(tensors) != 80:
        raise ValueError("Expected all 40 layer KV pairs")
    first = tensors[0]
    if first.stride() not in KV_PAGE_STRIDES or first.ndim != 4 or tuple(
            first.shape[1:]) != (128, 8, 128) or any(t.shape != first.shape or t.stride() != first.stride()
                                                     or t.dtype != torch.bfloat16 or t.device != first.device
                                                     for t in tensors):
        raise ValueError("Expected matching BF16 BSND or BNSD page pools")
    # CANN pointer-only TensorList header: pointer offset, count/dim, shape sentinel.
    desc = torch.tensor([24, len(tensors) << 32, 0xffffffff, *(t.data_ptr() for t in tensors)], dtype=torch.int64,
                        device=first.device)
    return desc, first.shape[0] * 128, tensors
