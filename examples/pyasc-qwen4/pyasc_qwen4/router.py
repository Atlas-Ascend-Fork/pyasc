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


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def route_top8(scores: asc.GlobalAddress, ids: asc.GlobalAddress, selected: asc.GlobalAddress,
               indices: asc.GlobalAddress, start: int):
    row = asc.get_block_idx() + start
    src, idx, dst, out = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(scores + row * 256)
    idx.set_global_buffer(ids)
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
    asc.data_copy(order.reinterpret_cast(asc.int32), idx, count=256)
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
    probs = logits.softmax(-1, dtype=torch.float32)
    ids = torch.arange(256, dtype=torch.int32, device=probs.device)
    # Sixteen FP32 lanes keep each DMA write aligned and include the ninth score.
    ranked = probs.new_empty((len(probs), 16))
    indices = torch.empty((len(probs), 8), device=probs.device, dtype=torch.int32)
    stream = ctypes.c_void_p(torch.npu.current_stream(hidden.device).npu_stream)
    for start in range(0, len(probs), 65535):
        route_top8[min(len(probs) - start, 65535), stream](probs, ids, ranked, indices, start)
    # The vendor topk uses an unstable tie order. Reconcile just the ambiguous
    # rows, including a tie straddling the eighth position.
    values = ranked[:, :8]
    ties = (values == ranked[:, 1:9]).any(dim=-1)
    rows = ties.nonzero().flatten()
    if rows.numel():
        tied_indices = probs.index_select(0, rows).topk(8, dim=-1).indices
        indices.index_copy_(0, rows, tied_indices.int())
    if normalize:
        values = values / values.sum(-1, keepdim=True)
    return logits, values.to(logits.dtype), indices.long()


def router_forward(self, hidden):
    return route(hidden, self.weight, self.norm_topk_prob)
