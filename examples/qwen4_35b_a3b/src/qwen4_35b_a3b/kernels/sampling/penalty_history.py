# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Initialize penalty statistics for new and resumed request slots."""

import asc
from asc.runtime import config

from ..runtime.launch import launch


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _penalty_history(slots: asc.GlobalAddress, tokens: asc.GlobalAddress, prompt_len: asc.GlobalAddress,
                     prefill_len: asc.GlobalAddress, prompt_bits: asc.GlobalAddress, output_counts: asc.GlobalAddress,
                     width: int, tiles: int, token_pitch: int, mask_pitch: int, count_pitch: int):
    job = asc.get_block_idx()
    row, start = job // tiles, job % tiles * 4096
    n = (width - start).min(4096)
    mapping, source, prompt, prefill, bits, counts = (asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(),
                                                      asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor())
    mapping.set_global_buffer(slots)
    slot = mapping.get_value(row).cast(asc.int32)
    source.set_global_buffer(tokens + slot * token_pitch)
    prompt.set_global_buffer(prompt_len + slot)
    prefill.set_global_buffer(prefill_len + slot)
    bits.set_global_buffer(prompt_bits + slot * mask_pitch + start // 32)
    counts.set_global_buffer(output_counts + slot * count_pitch + start)
    prompt_size = prompt.get_value(0).cast(asc.int32)
    total = prefill.get_value(0).cast(asc.int32)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (20480 B = 5120 i32): hist(4096 vocab slice counts) + bitmap(128 u32 = 4096b) + ids(512 token chunk).
    pipe.init_buffer(buf, 20480)
    hist = buf.get(asc.int32)
    bitmap, ids = hist[4096:], hist[4224:]
    asc.duplicate(hist, 0, count=4224)
    asc.set_flag(asc.HardEvent.V_S, 0)
    asc.wait_flag(asc.HardEvent.V_S, 0)
    # Each core owns a disjoint vocabulary slice, including all copies of each token.
    for chunk in asc.range(total.ceildiv(512)):
        first = chunk * 512
        size = (total - first).min(512)
        asc.set_flag(asc.HardEvent.S_MTE2, 0)
        asc.wait_flag(asc.HardEvent.S_MTE2, 0)
        asc.data_copy_pad(ids, source[first:], asc.DataCopyExtParams(1, size * 4, 0, 0, 0),
                          asc.DataCopyPadExtParams(dtype=asc.int32))
        asc.set_flag(asc.HardEvent.MTE2_S, 0)
        asc.wait_flag(asc.HardEvent.MTE2_S, 0)
        for j in asc.range(size):
            token = ids.get_value(j) - start
            if token >= 0 and token < n:
                if first + j < prompt_size:
                    word = token // 32
                    bitmap.set_value(word, bitmap.get_value(word) | (1 << (token % 32)))
                else:
                    hist.set_value(token, hist.get_value(token) + 1)
    asc.set_flag(asc.HardEvent.S_MTE3, 0)
    asc.wait_flag(asc.HardEvent.S_MTE3, 0)
    asc.data_copy_pad(bits, bitmap, asc.DataCopyExtParams(1, n.ceildiv(32) * 4, 0, 0, 0))
    asc.data_copy_pad(counts, hist, asc.DataCopyExtParams(1, n * 4, 0, 0, 0))


def initialize_penalty_history(slots, tokens, prompt_len, prefill_len, prompt_bits, output_counts):
    width = output_counts.size(1)
    tiles = (width + 4095) // 4096
    chunk = 65535 // tiles
    for first in range(0, len(slots), chunk):
        mapping = slots[first:first + chunk]
        launch(_penalty_history,
               len(mapping) * tiles, (mapping, tokens, prompt_len, prefill_len, prompt_bits, output_counts), (),
               dimensions=(width, tiles, tokens.stride(0), prompt_bits.stride(0), output_counts.stride(0)))
