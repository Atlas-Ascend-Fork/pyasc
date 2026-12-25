# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""CPU-only differential tests against the original Numba scan."""

import numpy as np

from adapters.vllm_plugin.suffix_index import SuffixIndex, continuation, match_suffix


def test_incremental_suffix_fuzz_10000():
    rng = np.random.default_rng(1717)
    cases = 0
    for request in range(100):
        index = SuffixIndex()
        # Small alphabets exercise overlaps, ties, periods and long runs.
        scale = (1, 2, 3, 7, 151936)[request % 5]
        upper = int(rng.choice([1, 2, 3, 4, 4, 8, 16]))
        data = rng.integers(0, scale, size=4096, dtype=np.int32)
        length = 0
        for step in range(100):
            added = int(rng.integers(0, 25))
            if step in (33, 77):
                length //= 2  # Roll back, then append a different slice.
                data[length:] = rng.integers(0, scale, size=len(data) - length, dtype=np.int32)
            if length and step % 4 == 1:
                period = int(rng.integers(1, min(length, 47) + 1))
                data[length:length + added] = np.resize(data[length - period:length], added)
            length += added
            history = data[:length]
            params = int(rng.integers(1, upper + 1)), upper, int(rng.integers(0, 65)), bool(rng.integers(2))
            actual = index.lookup(history, *params, appended=added)
            # P9 uses the raw winning match before imposing a row budget.
            assert index.match(history, *params[:2], appended=0) == match_suffix(history, *params[:2])
            expected = continuation(history, *params)
            assert actual.dtype == expected.dtype == np.int32
            assert actual.tobytes() == expected.tobytes(), (request, step, length, params)
            cases += 1
    assert cases == 10000


def test_ties_collision_replacement_and_empty():
    index = SuffixIndex()
    for tokens in ([], [42], [0, 32, 64, 96, 32], [-1, 0, -1], [2, 7, 1, 2, 9, 8,
                                                                2], [9, 1, 2, 3, 4, 99, 1, 2, 3, 4, 77, 9, 1, 2, 3,
                                                                     4], [1, 2] * 100, [2, 2] * 100):
        history = np.asarray(tokens, dtype=np.int32)
        for width in (1, 2, 4, 17):
            for small in (False, True):
                args = history, 1, width, 63, small
                np.testing.assert_array_equal(index.lookup(*args), continuation(*args))
    # Confirm that the most recent 4-gram wins even with a longer earlier match.
    h = np.array([9, 1, 2, 3, 4, 99, 1, 2, 3, 4, 77, 9, 1, 2, 3, 4], dtype=np.int32)
    assert index.lookup(h, 1, 4, 63).tolist() == [77, 9, 1]
