# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""CPU-only suffix lookup over committed request tokens."""

import numpy as np
from numba import njit


@njit(cache=True)
def match_suffix(history, min_match, max_match):
    length = len(history)
    best = 0
    start = 0
    for end in range(length - 1, 0, -1):
        matched = 0
        while matched < min(end, max_match) and history[end - matched - 1] == history[length - matched - 1]:
            matched += 1
        if matched > best:
            best = matched
            start = end
            if best == max_match:
                break
    return _extend(history, min_match, start, best)


@njit(cache=True)
def _extend(history, min_match, start, best):
    length = len(history)
    if best < min_match:
        return 0, 0

    # Count additional confirmed tokens before the winning suffix. Short matches
    # only justify a few verifier rows, while a repeating span can use all rows.
    # Cap lookback extension at 40 tokens (exceeds the 24-token top bucket in spec_policy._survival).
    while best < min(start, 40) and history[start - best - 1] == history[length - best - 1]:
        best += 1
    return start, best


@njit(cache=True)
def continuation(history, min_match, max_match, limit, small_batch=False):
    start, best = match_suffix(history, min_match, max_match)
    return _continuation(history, start, best, limit, small_batch)


@njit(cache=True)
def _continuation(history, start, best, limit, small_batch):
    if not best:
        return np.empty(0, dtype=np.int32)
    if small_batch:
        if best < 7:
            limit = min(limit, max(2, best * 2))
    elif best < 10:
        limit = min(limit, max(1, best - 1))
    period = len(history) - start
    draft = np.empty(limit, dtype=np.int32)
    for i in range(limit):
        draft[i] = history[start + i % period]
    return draft


@njit(cache=True)
def _slots(history, end, table, insert):
    """Probe reversed suffixes, using the full token sequence to resolve hash collisions."""
    mask = table.shape[1] - 1
    key = 0
    best = 0
    start = 0
    for level in range(min(table.shape[0], end)):
        # 32-bit rolling hash (prime 1000003) + Knuth golden-ratio multiplicative hash prime (2654435761).
        key = (key * 1000003 + int(history[end - level - 1])) & 0xffffffff
        slot = ((key ^ (key >> 16)) * 2654435761) & mask
        while True:
            other = table[level, slot]
            if not other:
                break
            same = True
            for i in range(level + 1):
                if history[end - i - 1] != history[other - i - 1]:
                    same = False
                    break
            if same:
                break
            slot = (slot + 1) & mask
        if insert:
            table[level, slot] = end
        elif other:
            best, start = level + 1, other
        else:
            # Every longer suffix contains this missing one.
            break
    return best, start


@njit(cache=True)
def _lookup(history, table, first, min_match):
    length = len(history)
    # Each candidate end is exclusive. Never insert the current suffix itself.
    for end in range(first, length):
        _slots(history, end, table, True)
    best, start = _slots(history, length, table, False)
    return _extend(history, min_match, start, best)


class SuffixIndex:
    """Latest exclusive end per suffix length. Doubling bounds amortized rebuild cost.

    Pass appended only for a known append to the same immutable committed prefix.
    A fresh snapshot, rollback or length mismatch invalidates all cached positions.
    """

    def __init__(self):
        self.length = 0
        self.table = None

    def match(self, history, min_match, max_match, *, appended=None):
        """Return the winning start and match strength before applying any policy limits."""
        length = len(history)
        # Table stores signed int32 exclusive end indices (<= 0x7fffffff) for suffix depths up to 16.
        if not 1 <= min_match <= max_match <= 16 or length > 0x7fffffff:
            self.table = None
            return match_suffix(history, min_match, max_match)
        first = max(1, self.length)
        if (self.table is None or self.table.shape[0] != max_match or appended is None or appended < 0
                or self.length + appended != length or length * 2 > self.table.shape[1]):
            # Power-of-two capacity >= max(32, 2 * length) to keep open-addressing load factor <= 0.5.
            capacity = 1 << max(5, (2 * length - 1).bit_length())
            self.table = np.zeros((max_match, capacity), dtype=np.int32)
            first = 1
        self.length = length
        return _lookup(history, self.table, first, min_match)

    def lookup(self, history, min_match, max_match, limit, small_batch=False, *, appended=None):
        start, best = self.match(history, min_match, max_match, appended=appended)
        return _continuation(history, start, best, limit, small_batch)
