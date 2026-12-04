# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Per-request reduction shapes for the single-worker eager PyAsc forward."""

from contextvars import ContextVar
from typing import NamedTuple

import torch


class RequestRows(NamedTuple):
    start: int
    stop: int
    offset: int
    total: int


current_rows = ContextVar("pyasc_qwen4_request_rows", default=())


def request_rows(batch, max_rows):
    # Use scheduler-owned CPU metadata in the current batch order.
    starts = batch.query_start_loc_np
    spans = []
    for i in range(batch.num_reqs):
        start, stop = int(starts[i]), int(starts[i + 1])
        size = stop - start
        if not size:
            continue
        offset = int(batch.num_computed_tokens_np[i])
        prompt = int(batch.prefill_len_np[i])
        if 0 <= offset and offset + size <= prompt <= max_rows:
            spans.append(RequestRows(start, stop, offset, prompt))
        else:
            # Decode, speculative suffixes, or prompts beyond the single-forward
            # budget use their live request rows. Never allocate the full context.
            spans.append(RequestRows(start, stop, 0, size))
    live = int(starts[batch.num_reqs])
    padded = int(batch.num_tokens_after_padding)
    if padded > live:
        spans.append(RequestRows(live, padded, 0, padded - live))
    return tuple(spans)


def by_request(operation, x, *args):
    spans = current_rows.get()
    if not spans:
        return operation(x, *args)
    if x.ndim != 2 or x.size(0) != spans[-1].stop:
        raise ValueError("Packed Qwen4 activation does not match the scheduler token rows")
    if len(spans) == 1 and spans[0].total == len(x):
        return operation(x, *args)
    results = [operation(x[s.start:s.stop], *args, row_offset=s.offset, logical_rows=s.total) for s in spans]
    return results[0] if len(results) == 1 else torch.cat(results)


def logical_input(x, offset, rows):
    """Materialize missing independent rows only for a shape-sensitive native reduction."""
    if offset < 0 or offset + x.size(0) > rows:
        raise ValueError("Request fragment lies outside its reference row range")
    if rows == x.size(0):
        return x
    padded = x.new_zeros((rows, *x.shape[1:]))
    padded.narrow(0, offset, x.size(0)).copy_(x)
    return padded
