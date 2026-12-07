# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Transfer verified BF16 KV rows between vLLM pages and request-local storage."""
import ctypes

import asc
from asc.runtime.config import KernelType
from asc.runtime.launcher import torch_npu_launch_batch
import torch


@asc.jit
def _copy_pair(k: asc.GlobalAddress, v: asc.GlobalAddress, bank: asc.GlobalAddress, slot: int, saved: int, layer: int,
               capacity: int, save: asc.ConstExpr[bool]):
    kt, vt, buf = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    kt.set_global_buffer(k + slot * 1024)
    vt.set_global_buffer(v + slot * 1024)
    buf.set_global_buffer(bank + ((2 * layer) * capacity + saved) * 1024)
    key = asc.LocalTensor(asc.bfloat16, asc.TPosition.VECCALC, 0, 1024)
    value = asc.LocalTensor(asc.bfloat16, asc.TPosition.VECCALC, 2048, 1024)
    if save:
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
        asc.data_copy(kt, key, count=1024)
        asc.data_copy(vt, value, count=1024)


@asc.jit(kernel_type=KernelType.AIV_ONLY, omit_ffts_address=True)
def transfer_kernel(k0: asc.GlobalAddress, v0: asc.GlobalAddress, k1: asc.GlobalAddress, v1: asc.GlobalAddress,
                    k2: asc.GlobalAddress, v2: asc.GlobalAddress, k3: asc.GlobalAddress, v3: asc.GlobalAddress,
                    bank: asc.GlobalAddress, slots: asc.GlobalAddress, indices: asc.GlobalAddress, count: int,
                    first: int, physical: int, capacity: int, save: asc.ConstExpr[bool]):
    st, it = asc.GlobalTensor(), asc.GlobalTensor()
    st.set_global_buffer(slots)
    it.set_global_buffer(indices)
    asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, st)
    asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, it)
    job = asc.get_block_idx()
    group = job // count
    slot = st.get_value(job % count).cast(asc.int32)
    saved = it.get_value(job % count).cast(asc.int32)
    if (slot >= 0 and slot < physical) and (saved >= 0 and saved < capacity):
        if group == 0:
            _copy_pair(k0, v0, bank, slot, saved, first, capacity, save)
        elif group == 1:
            _copy_pair(k1, v1, bank, slot, saved, first + 1, capacity, save)
        elif group == 2:
            _copy_pair(k2, v2, bank, slot, saved, first + 2, capacity, save)
        else:
            _copy_pair(k3, v3, bank, slot, saved, first + 3, capacity, save)


def transfer_rows(caches, bank, slots, indices, *, save):
    layers = len(caches)
    count = slots.numel()
    if not count:
        return
    if (layers != 40 or bank.shape[:2] != (40, 2) or bank.shape[3:] != (8, 128) or bank.dtype != torch.bfloat16
            or indices.shape != slots.shape or slots.ndim != 1 or not bank.is_contiguous()):
        raise ValueError('Invalid Qwen3-14B verification KV storage')
    physical = caches[0][0].size(0) * 128
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    with torch_npu_launch_batch(synchronize=False):
        for layer in range(0, layers, 4):
            a, b, c, d = caches[layer:layer + 4]
            transfer_kernel[4 * count, stream](*a, *b, *c, *d, bank, slots, indices, count, layer, physical,
                                               bank.size(2), save)
