# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Append strided QSA keys and values directly to a request's fixed-capacity cache."""

import asc
from asc.runtime import config

from ..runtime.launch import launch


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _append(keys: asc.GlobalAddress, values: asc.GlobalAddress, key_buffer: asc.GlobalAddress,
            value_buffer: asc.GlobalAddress, length: int, start: int, capacity: int, first: int, key_batch: int,
            key_head: int, key_token: int, value_batch: int, value_head: int, value_token: int):
    job = first + asc.get_block_idx()
    tiles = length.ceildiv(16)
    group = job // tiles
    batch, head = group // 2, group % 2
    pos = job % tiles * 16
    rows = (length - pos).min(16)
    k, v, ck, cv = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    k.set_global_buffer(keys + batch * key_batch + head * key_head + pos * key_token)
    v.set_global_buffer(values + batch * value_batch + head * value_head + pos * value_token)
    dest = (group * capacity + start + pos) * 256
    ck.set_global_buffer(key_buffer + dest)
    cv.set_global_buffer(value_buffer + dest)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (16384 B): 16-token x 256-dim K [0..4096) + V [4096..8192) in BF16 (2 KV heads/req).
    pipe.init_buffer(buf, 16384)
    raw = buf.get(asc.bfloat16)
    asc.data_copy(raw, k, asc.DataCopyParams(rows.cast(asc.uint16), 16, ((key_token - 256) // 16).cast(asc.uint16), 0))
    asc.data_copy(raw[4096:], v,
                  asc.DataCopyParams(rows.cast(asc.uint16), 16, ((value_token - 256) // 16).cast(asc.uint16), 0))
    asc.set_flag(asc.HardEvent.MTE2_MTE3, 0)
    asc.wait_flag(asc.HardEvent.MTE2_MTE3, 0)
    asc.data_copy(ck, raw, count=rows * 256)
    asc.data_copy(cv, raw[4096:], count=rows * 256)


def append_kv(keys, values, key_buffer, value_buffer, start):
    batch, _, length, _ = keys.shape
    capacity = key_buffer.size(2)
    strides = []
    for tensor in (keys, values):
        strides.extend((tensor.stride(0), tensor.stride(1), tensor.stride(2) if length > 1 else 256))
    jobs = batch * 2 * ((length + 15) // 16)
    for first in range(0, jobs, 65535):
        launch(_append, min(jobs - first, 65535), (keys, values, key_buffer, value_buffer), (),
               dimensions=(length, start, capacity, first, *strides))
    return key_buffer[:, :, :start + length], value_buffer[:, :, :start + length]
