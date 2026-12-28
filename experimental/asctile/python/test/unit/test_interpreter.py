# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

from asc.experimental.asctile.interpreter import operations as ops
from asc.experimental.asctile.interpreter.types import LocalTensor
import numpy as np
import pytest


def test_insert_slice_preserves_old_values():
    x = LocalTensor(np.arange(8, dtype=np.int32))
    updated = x.insert_slice(LocalTensor(np.array([-1, -2], dtype=np.int32)), [3])
    result = updated.insert_slice(x, [2])
    np.testing.assert_array_equal(x.data, np.arange(8))
    np.testing.assert_array_equal(updated.data, [0, 1, 2, -1, -2, 5, 6, 7])
    np.testing.assert_array_equal(result.data, [0, 1, 0, 1, 2, 3, 4, 5])


@pytest.mark.parametrize("offset", [-1, np.int32(6), 7])
def test_insert_slice_noop(offset):
    x = LocalTensor(np.arange(6, dtype=np.int32))
    src = LocalTensor(np.full(3, -1, dtype=np.int32))
    result = ops.insert_slice(x, src, [offset])
    np.testing.assert_array_equal(result.data, x.data)


def test_insert_slice_clips_both_dimensions():
    x = LocalTensor(np.zeros((3, 4), dtype=np.int32))
    src = LocalTensor(np.arange(1, 7, dtype=np.int32).reshape(2, 3))
    result = x.insert_slice(src, [2, 2])
    np.testing.assert_array_equal(result.data, [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 1, 2]])


@pytest.mark.parametrize("src, offsets, error, message", [
    (np.zeros(2, dtype=np.float32), [0], RuntimeError, "same dtype"),
    (np.zeros(5, dtype=np.int32), [0], RuntimeError, "exceeds"),
    (np.zeros((1, 2), dtype=np.int32), [0], RuntimeError, "rank"),
    (np.zeros(2, dtype=np.int32), [1.5], TypeError, "offsets"),
    (np.zeros(2, dtype=np.int32), [-1, 0], ValueError, "offsets"),
])
def test_insert_slice_rejects_invalid_arguments(src, offsets, error, message):
    dst = LocalTensor(np.arange(4, dtype=np.int32))
    with pytest.raises(error, match=message):
        dst.insert_slice(LocalTensor(src), offsets)
