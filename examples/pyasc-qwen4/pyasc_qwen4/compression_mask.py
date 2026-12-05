# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Packed prefix token counts for QSA and padding masks for DeltaNet."""
import asc
import asc.runtime.config as config
import torch
from transformers.cache_utils import DynamicCache
from .vision_kernels import launch_rows


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def prefix_counts(source: asc.GlobalAddress, output: asc.GlobalAddress, valid: asc.GlobalAddress, mask_len: int,
                  length: int, end: int, stride: int, masked: asc.ConstExpr[bool], start: int):
    batch = asc.get_block_idx() + start
    src, dst, flag = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(source + batch * mask_len)
    dst.set_global_buffer(output + batch * stride)
    flag.set_global_buffer(valid + batch * 64)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 32)
    state = buf.get(asc.int64)
    state.set_value(0, 0)
    state.set_value(1, 1)
    begin = end - length
    if masked:
        for j in asc.range(begin if begin > 0 else 0):
            entry = src.get_value(j)
            state.set_value(0, state.get_value(0) + entry)
            if entry != 1:
                state.set_value(1, 0)
    for i in asc.range(length + 1):
        index = begin + i
        if masked and index >= 0:
            if index > 0 and i > 0:
                entry = src.get_value(index - 1)
                state.set_value(0, state.get_value(0) + entry)
                if entry != 1:
                    state.set_value(1, 0)
            dst.set_value(i, state.get_value(0))
        else:
            dst.set_value(i, index)
    flag.set_value(0, state.get_value(1))


def prepare_text_masks(module, args, kwargs):
    if len(args) > 1:
        return
    mask = kwargs.get("attention_mask")
    cache = kwargs.get("cache")
    if "cu_seq_lens_q" in kwargs or isinstance(mask, dict) or (mask is not None and mask.ndim != 2):
        return
    if cache is not None and not isinstance(cache, DynamicCache):
        return
    x = kwargs.get("inputs_embeds")
    if x is None:
        x = kwargs.get("input_ids")
    if x is None:
        if not args:
            return
        x = args[0]
    batch, query = x.shape[:2]
    kv, past = query, 0
    if cache is not None:
        idx = module.pyasc_compressed_layer
        past = int(cache.get_query_offset(idx))
        kv, offset = cache.get_mask_sizes(query, idx)
        kv = int(kv) + int(offset)
        if idx < len(cache.layers):
            kv = getattr(cache.layers[idx], "max_compression_len", kv)
    stride = (kv + 64) // 64 * 64
    out = x.new_empty((batch, stride), dtype=torch.long)
    flags = x.new_empty((batch, 64), dtype=torch.long)
    src = out if mask is None else mask.long().contiguous()
    if mask is not None and (mask.size(0) != batch or past + query > mask.size(1)):
        return
    launch_rows(prefix_counts, batch, src, out, flags, src.size(1), kv, past + query, stride, mask is not None)
    recurrent = None
    if mask is not None and query > 1 and not all(flags[:, 0].tolist()):
        recurrent = mask[:, -query:].contiguous()
    kwargs["attention_mask"] = {"indexed_attention": out[:, :kv + 1], "linear_attention": recurrent}
    return args, kwargs
