# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Pure-Python token scheduling for packed Qwen3 prefill and decode."""

from contextlib import contextmanager
from dataclasses import dataclass, field
from itertools import groupby
from threading import Lock

HF_MAX_CONTEXT = 4224
HF_DECODE_BUCKET = 256


def contiguous_pages(row, length):
    """Check the active part of an already validated logical-to-physical table."""
    return all(row[i] == row[0] + i for i in range(1, (length + 127) // 128))


class KVPagePool:
    """Lease physical pages of an existing KV cache to active requests."""

    def __init__(self, pages):
        _positive(pages, "physical pages")
        self._free = list(reversed(range(pages)))
        self._lock = Lock()

    @contextmanager
    def reserve(self, token_capacities):
        counts = []
        for capacity in token_capacities:
            _positive(capacity, "request token capacity")
            counts.append((capacity + 127) // 128)
        if not counts:
            raise ValueError("provide at least one request")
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


@dataclass(slots=True)
class TokenWindow:
    """One device window, with local query rows mapped to request batches.

    ``sequences`` entries are ``(batch, q_row_start, count, abs_start)``.
    ``final_rows`` entries are ``(local_row, batch)`` and identify the rows
    whose hidden state/logits should be retained for each request.
    ``token_indices`` address packed token/slot metadata; ``input_indices``
    address input IDs (for decode, the first lane of each ``[B,8]`` row).
    """

    token_indices: list[int]
    positions: list[int]
    sequences: list[tuple[int, int, int, int]]
    final_rows: list[tuple[int, int]]
    input_indices: list[int] = field(default_factory=list)


def _positive(value: int, name: str) -> None:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _lengths(values: list[int], name: str) -> None:
    for index, value in enumerate(values):
        if type(value) is not int:
            raise ValueError(f"{name}[{index}] must be an integer")


def make_prefill_plan(
    seq_lens: list[int],
    chunk_lens: list[int],
    chunk_offsets: list[int],
    total_tokens: int,
    max_context: int,
    window: int = 128,
) -> list[TokenWindow]:
    """Split each packed prefill chunk into at most 128-token query windows.

    Batch ``b`` owns ``input_ids[chunk_offsets[b]:chunk_offsets[b]+chunk_lens[b]]``.
    Its first absolute position is ``seq_lens[b]-chunk_lens[b]``. The packed
    ranges must partition ``[0,total_tokens)`` exactly, in any batch order.
    """
    if type(total_tokens) is not int or total_tokens < 0:
        raise ValueError('total_tokens must be a nonnegative integer')
    _positive(max_context, "max_context")
    _positive(window, "window")
    if window > 128:
        raise ValueError("prefill window must not exceed 128 tokens")
    if not 1 <= len(seq_lens) <= 16:
        raise ValueError("prefill batch size must be between 1 and 16")
    if len(chunk_lens) != len(seq_lens) or len(chunk_offsets) != len(seq_lens):
        raise ValueError("seq_lens, chunk_lens, and chunk_offsets must have the same length")
    _lengths(seq_lens, "seq_lens")
    _lengths(chunk_lens, "chunk_lens")
    _lengths(chunk_offsets, "chunk_offsets")

    intervals: list[tuple[int, int]] = []
    for batch, (length, chunk, offset) in enumerate(zip(seq_lens, chunk_lens, chunk_offsets)):
        if chunk < 0:
            raise ValueError(f"chunk_lens[{batch}] must be nonnegative")
        if length < chunk or length > max_context:
            raise ValueError(f"seq_lens[{batch}] must contain its chunk and fit max_context")
        if offset < 0 or offset + chunk > total_tokens:
            raise ValueError(f"chunk_offsets[{batch}] lies outside packed tokens")
        if chunk:
            intervals.append((offset, offset + chunk))

    cursor = 0
    for start, end in sorted(intervals):
        if start < cursor:
            raise ValueError("packed chunk offsets overlap")
        if start > cursor:
            raise ValueError("packed chunk offsets leave a hole")
        cursor = end
    if cursor != total_tokens:
        raise ValueError("packed chunk offsets leave a hole")

    plan: list[TokenWindow] = []
    for batch, (length, chunk, offset) in enumerate(zip(seq_lens, chunk_lens, chunk_offsets)):
        absolute_start = length - chunk
        for consumed in range(0, chunk, window):
            count = min(window, chunk - consumed)
            token_indices = list(range(offset + consumed, offset + consumed + count))
            positions = list(range(absolute_start + consumed, absolute_start + consumed + count))
            final_rows = [(count - 1, batch)] if consumed + count == chunk else []
            plan.append(
                TokenWindow(
                    token_indices=token_indices,
                    positions=positions,
                    sequences=[(batch, 0, count, absolute_start + consumed)],
                    final_rows=final_rows,
                    input_indices=token_indices.copy(),
                ))
    return plan


def group_prefill_windows(windows, max_rows, *, across_requests=False):
    """Share token-local projections while retaining each causal attention window."""
    _positive(max_rows, 'prefill projection rows')
    grouped = []
    for window in windows:
        batch, first, count, start = window.sequences[0]
        if len(window.sequences) != 1 or first != 0 or count > max_rows:
            raise ValueError('Expected one bounded causal window per prefill entry')
        if (not grouped or (not across_requests and grouped[-1].sequences[0][0] != batch)
                or len(grouped[-1].positions) + count > max_rows):
            grouped.append(TokenWindow([], [], [], [], []))
        group = grouped[-1]
        offset = len(group.positions)
        group.token_indices.extend(window.token_indices)
        group.input_indices.extend(window.input_indices)
        group.positions.extend(window.positions)
        group.sequences.append((batch, offset, count, start))
        group.final_rows.extend((offset + row, owner) for row, owner in window.final_rows)
    return grouped


def group_hf_prefill_windows(windows, max_projection_rows=2048):
    """Use measured full projection sizes and retain every causal attention boundary."""
    grouped = []
    for _, request in groupby(windows, key=lambda window: window.sequences[0][0]):
        request = list(request)
        full = next((i for i, w in enumerate(request) if len(w.positions) != 128), len(request))
        # Keep partial groups on the existing 2048/1024-row geometries.
        end = full // 16 * 16
        grouped.extend(group_prefill_windows(request[:end], max_projection_rows))
        grouped.extend(group_prefill_windows(request[end:], 1024))
    return grouped


def hf_attention_segments(sequences):
    """Combine adjacent full windows of one long prompt for paged attention."""
    if len(sequences) != 32:
        return sequences
    result = []
    for i in range(0, len(sequences), 2):
        batch, first, count, start = sequences[i]
        if count != 128 or sequences[i + 1] != (batch, first + 128, 128, start + 128):
            return sequences
        result.append((batch, first, 256, start))
    return result


def make_decode_plan(
    seq_lens: list[int],
    max_context: int,
    window: int = 16,
) -> list[TokenWindow]:
    """Partition a decode batch, optionally using the HF 32-row replay geometry.

    ``token_indices`` address ``slot_mapping[b]``; ``input_indices`` address
    ``sampled_ids_in[b,0]`` in flattened ``[B,8]`` storage.
    """
    _positive(max_context, "max_context")
    _positive(window, "window")
    if window > 16 and window != 32:
        raise ValueError("decode window must be at most 16 rows or exactly 32")
    if not seq_lens:
        raise ValueError("decode batch must be nonempty")
    _lengths(seq_lens, "seq_lens")
    for batch, length in enumerate(seq_lens):
        if not 1 <= length <= max_context:
            raise ValueError(f"seq_lens[{batch}] must be in [1,max_context]")

    plan: list[TokenWindow] = []
    for batch_start in range(0, len(seq_lens), window):
        batches = list(range(batch_start, min(batch_start + window, len(seq_lens))))
        positions = [seq_lens[batch] - 1 for batch in batches]
        plan.append(
            TokenWindow(
                token_indices=batches,
                positions=positions,
                sequences=[(batch, local_row, 1, positions[local_row]) for local_row, batch in enumerate(batches)],
                final_rows=[(local_row, batch) for local_row, batch in enumerate(batches)],
                input_indices=[batch * 8 for batch in batches],
            ))
    return plan
