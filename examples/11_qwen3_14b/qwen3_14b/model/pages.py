# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host-side layout for 128-token KV pages, shared by standalone and vLLM."""
from contextlib import contextmanager
from dataclasses import dataclass
from threading import Lock

from qwen3_14b.config import PAGE, PREFILL_ROWS


class KVPagePool:
    """Lease physical pages of an existing KV cache to active requests."""

    def __init__(self, pages):
        if type(pages) is not int or pages < 1:
            raise ValueError("Expected a positive page count")
        self._free = list(reversed(range(pages)))
        self._lock = Lock()

    @contextmanager
    def reserve(self, token_capacities):
        counts = []
        for capacity in token_capacities:
            if type(capacity) is not int or capacity < 1:
                raise ValueError("Expected a positive request capacity")
            counts.append((capacity + PAGE - 1) // PAGE)
        if not counts:
            raise ValueError("Provide at least one request")
        required = sum(counts)
        with self._lock:
            if required > len(self._free):
                raise MemoryError(f"KV requests need {required} pages, {len(self._free)} available")
            tables = tuple(tuple(self._free.pop() for _ in range(count)) for count in counts)
        try:
            yield tables
        finally:
            with self._lock:
                for row in reversed(tables):
                    self._free.extend(reversed(row))


@dataclass
class Window:
    offset: int
    sequences: list
    table: list
    positions: list
    slots: list
    logical_rows: int = 1
    row_offset: int = 0
    decode_layout: str = ""


def windows(starts, counts, tables, physical_pages, context, *, prompt_lengths=None):
    """Validate the complete scheduler update before allowing any device write."""
    if not counts or len(starts) != len(counts) or len(counts) != len(tables):
        raise ValueError("Invalid request counts or page tables")
    if prompt_lengths is not None and (len(prompt_lengths) != len(counts) or any(not 1 <= n <= context
                                                                                 for n in prompt_lengths)):
        raise ValueError("Expected a positive original prompt length for each scheduled request")
    # A singleton at the end of a chunked prompt still uses the original prompt's BF16 tiling.
    decode = [
        count == 1 and (prompt_lengths is None or start >= prompt_lengths[i] or prompt_lengths[i] == 1)
        for i, (start, count) in enumerate(zip(starts, counts))
    ]
    rows = []
    used = set()
    for start, count, table in zip(starts, counts, tables):
        if start < 0 or count < 1 or start + count > context:
            raise ValueError("Request exceeds the configured context")
        span = (start + count + PAGE - 1) // PAGE
        row = list(table[:span])
        if len(row) != span or len(set(row)) != span or used.intersection(row):
            raise ValueError("Missing or overlapping active KV pages")
        if min(row) < 0 or max(row) >= physical_pages:
            raise ValueError("Physical KV page outside the cache")
        rows.append(row)
        used.update(row)
    result = []
    packed = 0
    owner = 0
    while owner < len(rows):
        if decode[owner]:
            end = owner + 1
            limit = 32 if (owner + 32 <= len(rows) and all(decode[owner:owner + 32])
                           and len(set(starts[owner:owner + 32])) == 1) else 16
            while end < len(rows) and decode[end] and end - owner < limit:
                end += 1
            group = rows[owner:end]
            pos = list(starts[owner:end])
            width = max(map(len, group))
            table = [row + [0] * (width - len(row)) for row in group]
            slots = [row[t // PAGE] * PAGE + t % PAGE for row, t in zip(group, pos)]
            result.append(Window(packed, [(i, i, 1, t) for i, t in enumerate(pos)], table, pos, slots))
            packed += end - owner
            owner = end
        else:
            row = rows[owner]
            total = counts[owner]
            size = total if prompt_lengths is None else prompt_lengths[owner]
            base = 0 if prompt_lengths is None else starts[owner]
            offset = 0
            while offset < total:
                absolute = starts[owner] + offset
                prompt_offset = base + offset
                if prompt_offset < size:
                    # Align the next window with native 16-row Cube stripes after a partial admission.
                    room = 16 - prompt_offset % 16 if prompt_offset % 16 else PREFILL_ROWS
                    n = min(total - offset, size - prompt_offset, room)
                    logical_rows, row_offset = size, prompt_offset
                else:
                    # A preempted request can replay already sampled tokens after its prompt.
                    n, logical_rows, row_offset = 1, 1, 0
                pos = list(range(absolute, absolute + n))
                slots = [row[j // PAGE] * PAGE + j % PAGE for j in pos]
                result.append(Window(packed, [(0, 0, n, absolute)], [row], pos, slots, logical_rows, row_offset))
                packed += n
                offset += n
            owner += 1
    return result


def decode_runs(plan):
    """Join independent validated request windows for one device replay."""
    offset = 0
    while offset < len(plan):
        first = plan[offset]
        offset += 1
        if first.logical_rows != 1 or offset == len(plan):
            yield first
            continue
        tables, positions, slots = list(first.table), list(first.positions), list(first.slots)
        active = {page for table, pos in zip(tables, positions) for page in table[:pos // PAGE + 1]}
        while offset < len(plan):
            other = plan[offset]
            if (other.logical_rows != 1 or first.offset + len(slots) != other.offset
                    or len(slots) + len(other.slots) > 32):
                break
            pages = {page for table, pos in zip(other.table, other.positions) for page in table[:pos // PAGE + 1]}
            if active.intersection(pages):
                break
            tables.extend(other.table)
            positions.extend(other.positions)
            slots.extend(other.slots)
            active.update(pages)
            offset += 1
        if len(slots) == len(first.slots):
            yield first
        else:
            yield Window(first.offset, [(i, i, 1, p) for i, p in enumerate(positions)], tables, positions, slots)
