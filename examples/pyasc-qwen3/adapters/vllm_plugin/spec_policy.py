# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host-only speculative proposals shared by the synchronous worker and CPU replay."""

import os

import numpy as np
from numba import njit

from . import VERIFY_BUCKETS
from .suffix_index import continuation, match_suffix

# Keep the 64/128/192 measurements on the same scale. Interpolate 160
# until the combined stack has a serving profile for all three buckets.
VERIFY_MS = {
    1: 24., 2: 25., 4: 26., 8: 28., 16: 30., 24: 30.5, 32: 31., 48: 32., 64: 33.175, 96: 36., 128: 38.747, 192: 40.413,
    256: 44.
}
if 160 in VERIFY_BUCKETS:
    VERIFY_MS[160] = (VERIFY_MS[128] + VERIFY_MS[192]) / 2
for _size in VERIFY_BUCKETS:
    # Extrapolate linearly above 256 using the 64-row (192 -> 256) measured slope in ms.
    if _size > 256:
        VERIFY_MS[_size] = round(44. + (_size - 256) * (44. - 40.413) / 64, 3)


def policy_name(options):
    """Prefer explicit vLLM config, then PYASC_SPEC_POLICY, then opt-in flags."""
    name = options.get("pyasc_spec_policy", os.getenv("PYASC_SPEC_POLICY"))
    if name is None:
        if os.getenv("PYASC_SPEC_ADAPTIVE") == "1":
            return "adaptive"
        if os.getenv("PYASC_SPEC_BUCKET_PACK") == "1":
            return "bucket_pack"
        return "baseline"
    if name not in ("baseline", "bucket_pack", "adaptive"):
        raise ValueError("Expected pyasc_spec_policy or PYASC_SPEC_POLICY = baseline, bucket_pack or adaptive")
    return name


def baseline_drafts(proposer, num_requests, valid_ngram_requests, num_tokens_no_spec, token_ids_cpu,
                    num_speculative_tokens=None, *, indices=None):
    result = [[] for _ in range(num_requests)]
    small_batch = num_requests <= proposer.wide_draft_max_reqs
    limit = proposer.k if num_speculative_tokens is None else min(proposer.k, num_speculative_tokens)
    # Multi-req wide drafts cap at 31 (+1 bonus = 32); large non-wide batches start at 12 drafts/req.
    wide_window = proposer.k > 31
    if wide_window and num_requests != 1:
        limit = min(limit, 31)
    if not small_batch and not wide_window:
        limit = min(limit, 12)
    long_drafts = {}
    for row in valid_ngram_requests:
        size = num_tokens_no_spec[row]
        room = min(limit, proposer.max_model_len - size)
        if room > 0:
            history = token_ids_cpu[row, :size]
            if indices and row in indices:
                index, appended = indices[row]
                draft = index.lookup(history, proposer.min_n, proposer.max_n, room, small_batch,
                                     appended=appended).tolist()
            else:
                draft = continuation(history, proposer.min_n, proposer.max_n, room, small_batch).tolist()
            if not small_batch and len(draft) > 12:
                long_drafts[row] = draft
                draft = draft[:12]
            result[row] = draft
    if not long_drafts:
        return result

    base = num_requests + sum(map(len, result))
    # Target ceil(1.25 * base) = (5 * base + 3) // 4 rows, rounded up to the next verifier bucket.
    desired = min(VERIFY_BUCKETS[-1], (5 * base + 3) // 4)
    capacity = next(size for size in VERIFY_BUCKETS if size >= desired)
    remaining = capacity - base
    # Give each strongly matched request its next position before any
    # receives another one. Every proposed row still goes to the verifier.
    for offset in range(12, limit):
        for row, draft in long_drafts.items():
            if remaining <= 0:
                return result
            if offset < len(draft):
                result[row].append(draft[offset])
                remaining -= 1
    return result


@njit(cache=True)
def _survival(match):
    # Smooth, decreasing priors for P(accept at least j tokens). A short
    # accidental overlap rarely survives several positions. A long exact
    # repeat often survives a whole group. No target lookahead at runtime.
    if match == 1:
        return .34, 1.2
    if match <= 3:
        return .45, .65
    if match <= 6:
        return .70, .36
    if match <= 9:
        return .83, .20
    if match <= 24:
        return .90, .10
    return .98, .005


_COSTS = tuple((size, VERIFY_MS[size]) for size in VERIFY_BUCKETS)


def allocate(matches, limits, max_rows):
    # Pass the tuple explicitly. Numba caches globals across launches, while
    # the 160-row bucket depends on the worker's startup configuration.
    return _allocate(matches, limits, max_rows, _COSTS)


@njit(cache=True)
def _allocate(matches, limits, max_rows, costs):
    """Merge decreasing marginal gains and retain the best tokens/ms prefix."""
    count = len(matches)
    lengths = np.zeros(count, dtype=np.int32)
    best = lengths.copy()
    first = np.zeros(count)
    decay = np.zeros(count)
    gains = np.zeros(count)
    for i in range(count):
        if matches[i] and limits[i] > 0:
            first[i], decay[i] = _survival(matches[i])
            gains[i] = first[i]
    rows = count
    expected = float(count)  # One target correction or bonus per request.
    rate = 0.
    for bucket, ms in costs:
        if bucket < count:
            continue
        # Each next position requires all earlier proposals for that request.
        # Equal gains prefer the shorter prefix, then the lower input row.
        while rows < min(bucket, max_rows):
            winner = -1
            for i in range(count):
                if gains[i] > 0 and (winner < 0 or gains[i] > gains[winner] or
                                     (gains[i] == gains[winner] and lengths[i] < lengths[winner])):
                    winner = i
            if winner < 0:
                break
            expected += gains[winner]
            lengths[winner] += 1
            rows += 1
            depth = lengths[winner]
            gains[winner] = first[winner] / (1 + decay[winner] * depth) if depth < limits[winner] else 0.
        if expected > rate * ms:
            rate = expected / ms
            best[:] = lengths
        if rows < bucket or rows >= max_rows:
            break
    return best


def packed_drafts(proposer, num_requests, eligible, sizes, histories, num_speculative_tokens=None, *, rooms=None,
                  indices=None):
    """Only read committed history. Each nonempty result is one contiguous draft."""
    limit = proposer.k if num_speculative_tokens is None else min(proposer.k, num_speculative_tokens)
    # Max 63 drafts (+1 bonus = 64) for a single request; 31 (+1 = 32) when batching multiple requests.
    limit = min(limit, 63 if num_requests == 1 else 31)
    matches = np.zeros(num_requests, dtype=np.int32)
    limits = np.zeros(num_requests, dtype=np.int32)
    starts = [0] * num_requests
    strongest = 0
    for row in eligible:
        size = int(sizes[row])
        room = min(limit, proposer.max_model_len - size - 1)
        if rooms is not None:
            room = min(room, rooms[row])
        if room <= 0:
            continue
        history = histories[row, :size]
        if indices and row in indices:
            index, appended = indices[row]
            start, match = index.match(history, proposer.min_n, proposer.max_n, appended=appended)
        else:
            start, match = match_suffix(history, proposer.min_n, proposer.max_n)
        if match:
            starts[row], matches[row] = start, match
            strongest = max(strongest, match)
            limits[row] = room
    result = [[] for _ in range(num_requests)]
    if not strongest:
        return result
    for row, match in enumerate(matches.tolist()):
        if not match:
            continue
        # Single-token coincidences in large batches get one row. Widen
        # short copies only when there is evidence of a repeating batch.
        if match == 1 and num_requests > proposer.wide_draft_max_reqs:
            limits[row] = 1
        elif match <= 3:
            short = 2 * match if num_requests == 1 or strongest < 3 else min(8, 4 * match)
            limits[row] = min(limits[row], short)
        elif num_requests == 1 and match < 7:
            limits[row] = min(limits[row], 15)
    lengths = allocate(matches, limits, proposer.max_rows)
    for row, length in enumerate(lengths.tolist()):
        if length:
            span = histories[row, starts[row]:min(int(sizes[row]), starts[row] + length)].tolist()
            result[row] = (span * ((length + len(span) - 1) // len(span)))[:length]
    return result


class CausalGate:
    """Track only the single private draft cache owner. Never use a batch row as identity."""

    def __init__(self):
        self.owner = None
        self.pending = None
        self.misses = self.skip = 0

    def observe(self, state, size, emitted):
        if state is not self.owner:
            self.owner = state
            self.misses = self.skip = 0
        elif self.pending is not None and size == self.pending + emitted and emitted:
            # A one-token commit after a small-model proposal means zero accepted.
            self.misses = self.misses + 1 if emitted == 1 else 0
            # After 4+ consecutive zero-accept drafts, back off by 1..4 steps.
            if self.misses >= 4:
                self.skip = min(4, self.misses - 3)
        self.pending = None

    def allow(self, size):
        if self.skip:
            self.skip -= 1
            return False
        self.pending = size
        return True
