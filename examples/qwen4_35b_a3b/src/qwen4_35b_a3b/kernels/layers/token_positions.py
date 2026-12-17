# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Build the exclusive attention prefix and rotary positions for a left-padded batch."""

import asc
from asc.runtime import config

from ..runtime.launch import launch


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _positions(left: asc.GlobalAddress, delta: asc.GlobalAddress, counts: asc.GlobalAddress,
               positions: asc.GlobalAddress, width: int, tiles: int, first: int, padded: asc.ConstExpr[bool],
               multimodal: asc.ConstExpr[bool]):
    job = first + asc.get_block_idx()
    row, start = job // tiles, job % tiles * 128
    n = (width - start).min(128)
    c, p = asc.GlobalTensor(), asc.GlobalTensor()
    c.set_global_buffer(counts + row * width + start)
    p.set_global_buffer(positions + row * width + start)
    pad, shift = row * 0, row * 0
    if padded:
        offsets = asc.GlobalTensor()
        offsets.set_global_buffer(left)
        pad = offsets.get_value(row).cast(asc.int32)
    if multimodal:
        offsets = asc.GlobalTensor()
        offsets.set_global_buffer(delta)
        shift = offsets.get_value(row).cast(asc.int32)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (2048 B): 128 i64 prefix counts [0..1024 B) + 128 i64 shifted positions [1024..2048 B).
    pipe.init_buffer(buf, 2048)
    prefix = buf.get(asc.int64)
    pos = prefix[128:]
    for i in asc.range(n):
        offset = (start + i - pad).max(0)
        prefix.set_value(i, offset.cast(asc.int64))
        pos.set_value(i, (offset + shift).cast(asc.int64))
    asc.set_flag(asc.HardEvent.S_MTE3, 0)
    asc.wait_flag(asc.HardEvent.S_MTE3, 0)
    asc.data_copy_pad(c, prefix, asc.DataCopyExtParams(1, n * 8, 0, 0, 0))
    asc.data_copy_pad(p, pos, asc.DataCopyExtParams(1, n * 8, 0, 0, 0))


def token_positions(tokens, length, left_padding=None, delta=None):
    batch = tokens.size(0)
    width = length + 1
    counts = tokens.new_empty((batch, width))
    positions = tokens.new_empty((batch, width))
    tiles = (width + 127) // 128
    for first in range(0, batch * tiles, 65535):
        launch(
            _positions, min(65535, batch * tiles - first),
            (tokens if left_padding is None else left_padding, tokens if delta is None else delta, counts, positions),
            (left_padding is not None, delta is not None), dimensions=(width, tiles, first))
    return counts, positions[:, :length]
