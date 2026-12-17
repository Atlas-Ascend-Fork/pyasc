# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Causal verification on shared physical pages. No prefix-sized KV staging."""

import asc
from asc.runtime import config

from ..runtime.launch import launch
from .long_selection import _offsets
from .paged_decode import paged_qsa_decode
from .qsa_mask import causal_mask, select_mask
from .selection_merge import merge_groups
from .sparse_cube import compact_qsa


def paged_qsa_verify(q, keys, values, pages, start, scores=None, *, groups=None, reuse=False):
    """One packed request. Optional group rows are compacted between MTP iterations."""
    n = q.size(2)
    total = start + n
    if (q.shape != (1, 16, n, 256) or not n or start < 0 or pages.ndim != 1 or pages.stride(0) != 1
            or keys.shape != values.shape or keys.shape[2:] != (2, 256) or keys.size(1) % 16
            or keys.stride() != values.stride() or keys.stride()[2:] != (256, 1) or total > len(pages) * keys.size(1)):
        raise ValueError("Invalid QSA verification geometry")
    # The softmax reduction tree changes at each power of two. Zero-weight
    # future keys must not move a committed query into the next tree.
    if groups is None and not reuse and 1 < n <= 4 and 64 < total <= 16384:
        boundary = 1 << ((total - 1).bit_length() - 1)
        if start < boundary:
            cut = boundary - start
            left = right = None
            if scores is not None and boundary > 2048:
                left = scores[:, :cut, :boundary // 4].contiguous()
                right = scores[:, cut:]
            before = paged_qsa_verify(q[:, :, :cut], keys, values, pages, start, left)
            after = paged_qsa_verify(q[:, :, cut:], keys, values, pages, boundary, right)
            out = q.new_empty((1, n, 16, 256))
            out[:, :cut].copy_(before)
            out[:, cut:].copy_(after)
            return out
    # Up through 2051 there are at most 512 complete groups plus the live tail.
    # Crossing 2048 still attends to every causal key. Avoid a second QK/PV pair.
    prefix = n if total < 2052 else min(n, max(0, 2048 - start))
    if prefix:
        # Treat query rows as a batch sharing a zero-stride block table.
        rows = q[0, :, :prefix].transpose(0, 1).unsqueeze(2)
        mask = None
        if prefix > 1:
            mask = causal_mask(q[:, 0, :prefix, 0], start + prefix).transpose(0, 2)
        dense = paged_qsa_decode(rows, keys, values, pages.expand(prefix, -1), mask, start + prefix).transpose(0, 1)
        if groups is not None and not reuse and start + prefix >= 2046:
            # A subsequent K<=3 iteration may be the first sparse row. All 512 groups still fit.
            groups[:prefix, :512].copy_(_offsets(q.device)[:512].view(groups.dtype).expand(prefix, -1))
        if prefix == n:
            return dense
    if reuse:
        if groups is None:
            raise ValueError("Missing MTP group buffer")
        selected = groups[None, prefix:n]
    else:
        if scores is None or scores.shape != (1, n - prefix, total // 4):
            raise ValueError("Expected one index-score row per sparse query")
        # Match the target's one-row decode accumulation order. Compacting groups
        # changes BF16 PV rounding, enough to move a close greedy decision. Drafts
        # still need the compact indices for reuse on subsequent MTP iterations.
        if groups is None and not prefix and total <= 16384:
            mask = select_mask(scores, total, query_start=start).reshape(n, 1, 1, total)
            rows = q[0].transpose(0, 1).unsqueeze(2)
            return paged_qsa_decode(rows, keys, values, pages.expand(n, -1), mask, total).transpose(0, 1)
        tiles = max(2, (total // 4 + 511) // 512)
        selected = merge_groups(scores.contiguous(), _offsets(q.device), start + prefix, tiles)
        if groups is not None:
            groups[prefix:n].copy_(selected[0])
    sparse = compact_qsa(q[:, :, prefix:], keys, values, None, start + prefix, pages, selected=selected)
    if not prefix:
        return sparse
    out = q.new_empty((1, n, 16, 256))
    out[:, :prefix].copy_(dense)
    out[:, prefix:].copy_(sparse)
    return out


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def _verify_lengths(ends: asc.GlobalAddress, offsets: asc.GlobalAddress, valid: asc.GlobalAddress,
                    begins: asc.GlobalAddress, groups: asc.GlobalAddress, width: asc.ConstExpr[int]):
    row = asc.get_block_idx()
    seq, pos, lens, start, comp = (asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(),
                                   asc.GlobalTensor())
    seq.set_global_buffer(ends)
    pos.set_global_buffer(offsets + row * width)
    lens.set_global_buffer(valid + row * width)
    start.set_global_buffer(begins + row)
    comp.set_global_buffer(groups + row)
    end = seq.get_value(row).cast(asc.int32)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    # UB layout (128 B = 4 x 32B-aligned int32 slots): [0..8) pos, [8..16) lens, [16] start, [24] groups (end // 4).
    pipe.init_buffer(buf, 128)
    data = buf.get(asc.int32)
    for t in asc.static_range(width):
        # A zero end marks a private capture dummy. Suppress all cache writes
        # and issue a single valid read against the reserved null page.
        first = end - width + t if end >= width else row * 0 - 1
        data.set_value(t, first)
        data.set_value(8 + t, (first + 1).max(1))
    data.set_value(16, (end - width).max(0))
    data.set_value(24, end // 4)
    asc.set_flag(asc.HardEvent.S_MTE3, 0)
    asc.wait_flag(asc.HardEvent.S_MTE3, 0)
    asc.data_copy_pad(pos, data, asc.DataCopyExtParams(1, width * 4, 0, 0, 0))
    asc.data_copy_pad(lens, data[8:], asc.DataCopyExtParams(1, width * 4, 0, 0, 0))
    asc.data_copy_pad(start, data[16:], asc.DataCopyExtParams(1, 4, 0, 0, 0))
    asc.data_copy_pad(comp, data[24:], asc.DataCopyExtParams(1, 4, 0, 0, 0))


def verify_lengths(ends, width):
    """Per-query positions and inclusive lengths, plus per-request index bounds."""
    if ends.ndim != 1 or not ends.is_contiguous() or not 1 <= width <= 4 or not 0 < len(ends) * width <= 64:
        raise ValueError("Invalid uniform QSA verification shape")
    positions, lengths = ends.new_empty(len(ends) * width), ends.new_empty(len(ends) * width)
    starts, groups = ends.new_empty(len(ends)), ends.new_empty(len(ends))
    launch(_verify_lengths, len(ends), (ends, positions, lengths, starts, groups), (width, ))
    return positions, lengths, starts, groups
