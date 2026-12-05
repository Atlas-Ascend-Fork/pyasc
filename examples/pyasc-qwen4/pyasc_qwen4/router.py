# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Qwen4 top-eight routing adapted from Qwen3's PyAsc top-k sampling tile."""
import ctypes

import asc
import asc.runtime.config as config
import torch

from pyasc_qwen4.projection import projection
from pyasc_qwen4.qsa_softmax import probabilities


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def route_top8(scores: asc.GlobalAddress, selected: asc.GlobalAddress, indices: asc.GlobalAddress, start: int):
    row = asc.get_block_idx() + start
    src, dst, out = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(scores + row * 256)
    dst.set_global_buffer(selected + row * 16)
    out.set_global_buffer(indices + row * 8)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 8192)
    x = buf.get(asc.float32)
    order = buf.get(asc.uint32)[256:]
    sorted_pairs = x[512:]
    scratch = x[1024:]
    asc.data_copy(x, src, count=256)
    for i in asc.range(256):
        order.reinterpret_cast(asc.int32).set_value(i, i)
    asc.set_flag(asc.HardEvent.S_V, 0)
    asc.wait_flag(asc.HardEvent.S_V, 0)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.sort(sorted_pairs, x, order, scratch, 8, is_full_sort=True)
    asc.pipe_barrier(asc.PipeID.PIPE_V)
    asc.adv.extract(x, order, sorted_pairs, 1)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(dst, x, count=16)
    asc.data_copy(out, order.reinterpret_cast(asc.int32), count=8)


def route(hidden, weight, normalize):
    logits = projection(hidden.reshape(-1, weight.size(1)), weight)
    probs = probabilities(logits, fp32=True)
    # Sixteen FP32 lanes keep each DMA write aligned and include the ninth score.
    ranked = probs.new_empty((len(probs), 16))
    indices = torch.empty((len(probs), 8), device=probs.device, dtype=torch.int32)
    stream = ctypes.c_void_p(torch.npu.current_stream(hidden.device).npu_stream)
    for start in range(0, len(probs), 65535):
        route_top8[min(len(probs) - start, 65535), stream](probs, ranked, indices, start)
    values = ranked[:, :8]
    for start in range(0, len(probs), 65535):
        finalize_top8[min(len(probs) - start, 65535), stream](ranked, indices, start)
        if normalize:
            normalize_top8[min(len(probs) - start, 65535), stream](ranked, start)
    return logits, values.to(logits.dtype), indices.long()


def router_forward(self, hidden):
    return route(hidden, self.weight, self.norm_topk_prob)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def normalize_top8(weights: asc.GlobalAddress, start: int):
    row = asc.get_block_idx() + start
    src = asc.GlobalTensor()
    src.set_global_buffer(weights + row * 16)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 384)
    x = buf.get(asc.float32)
    scratch, total = x[8:], x[80:]
    asc.data_copy(x, src, count=8)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    asc.reduce_sum(total, x, shared_tmp_buffer=scratch, count=8)
    asc.set_flag(asc.HardEvent.V_S, 0)
    asc.wait_flag(asc.HardEvent.V_S, 0)
    denom = total.get_value(0)
    for i in asc.range(8):
        x.set_value(i, x.get_value(i) / denom)
    asc.set_flag(asc.HardEvent.S_MTE3, 0)
    asc.wait_flag(asc.HardEvent.S_MTE3, 0)
    asc.data_copy(src, x, count=8)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def finalize_top8(scores: asc.GlobalAddress, indices: asc.GlobalAddress, start: int):
    row = start + asc.get_block_idx()
    src, ids = asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(scores + row * 16)
    ids.set_global_buffer(indices + row * 8)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 128)
    values = buf.get(asc.float32)
    ix = buf.get(asc.int32)[16:]
    slots = ix[8:]
    asc.data_copy(values, src, count=16)
    asc.data_copy(ix, ids, count=8)
    asc.set_flag(asc.HardEvent.MTE2_S, 0)
    asc.wait_flag(asc.HardEvent.MTE2_S, 0)
    # 950PR TopKV2 first gathers strict winners by expert ID, then cutoff ties by ID.
    cutoff = values.get_value(7)
    for i in asc.range(8):
        rank = i - i
        for j in asc.range(8):
            if values.get_value(j) > cutoff and values.get_value(i) == cutoff:
                rank += 1
            elif (values.get_value(j) == cutoff) == (values.get_value(i) == cutoff):
                if ix.get_value(j) < ix.get_value(i):
                    rank += 1
        slots.set_value(rank, i)
    # Three bitonic stages followed by the two descending merge passes for
    # eight valid lanes in the 32-lane TopKV2 finalizer. Ties exchange on a descending comparator.
    for stage in asc.range(1, 6):
        level = stage
        if stage > 3:
            level = stage - stage + 3
        size = 1 << level
        for step in asc.range(level):
            stride = 1 << (level - step - 1)
            for pair in asc.range(4):
                low = (pair // stride) * (2 * stride) + pair % stride
                high = low + stride
                a, b = slots.get_value(low), slots.get_value(high)
                if (values.get_value(a) > values.get_value(b)) == ((low & size) != 0):
                    slots.set_value(low, b)
                    slots.set_value(high, a)
    for i in asc.range(8):
        slots.set_value(i, ix.get_value(slots.get_value(i)))
    asc.set_flag(asc.HardEvent.S_MTE3, 0)
    asc.wait_flag(asc.HardEvent.S_MTE3, 0)
    asc.data_copy(ids, slots, count=8)
