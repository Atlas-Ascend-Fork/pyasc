# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

from asc.experimental import asctile
from asc.runtime.jit import MockValue
import pytest

from .helpers import all_dtypes

valid_dtypes = (asctile.int8, asctile.int16, asctile.int32, asctile.int64, asctile.float16, asctile.bfloat16,
                asctile.float32)
invalid_dtypes = tuple(d for d in all_dtypes if d not in valid_dtypes)
arange_valid_dtypes = (asctile.int16, asctile.int32, asctile.int64, asctile.float16, asctile.float32)
arange_invalid_dtypes = tuple(d for d in all_dtypes if d not in arange_valid_dtypes)


@pytest.mark.parametrize("dtype", valid_dtypes)
def test_full(jit_test, mock_launch, dtype):

    @jit_test
    def kernel():
        value = 2.0 if dtype.is_float() else 2
        asctile.full([32, 32], value, dtype)

    kernel[1]()
    assert mock_launch.call_count == 1


def test_full_infer_int_dtype(jit_test, mock_launch):

    @jit_test
    def kernel():
        asctile.full([32], 42)

    kernel[1]()
    assert mock_launch.call_count == 1


def test_full_infer_float_dtype(jit_test, mock_launch):

    @jit_test
    def kernel():
        asctile.full([32], 3.14)

    kernel[1]()
    assert mock_launch.call_count == 1


def test_full_with_runtime_value_dtype_inference(jit_test, mock_launch):

    @jit_test
    def kernel(value):
        asctile.full([32], value)

    kernel[1](MockValue(asctile.int32))
    assert mock_launch.call_count == 1


@pytest.mark.parametrize("dtype", valid_dtypes)
def test_zeros(jit_test, mock_launch, dtype):

    @jit_test
    def kernel():
        asctile.zeros([32, 32], dtype)

    kernel[1]()
    assert mock_launch.call_count == 1


@pytest.mark.parametrize("dtype", valid_dtypes)
def test_full_like(jit_test, mock_launch, zero_tile, dtype):

    @jit_test
    def kernel():
        x = zero_tile([32, 32], dtype)
        value = 2.0 if dtype.is_float() else 2
        asctile.full_like(x, value)

    kernel[1]()
    assert mock_launch.call_count == 1


@pytest.mark.parametrize("dtype", valid_dtypes)
def test_zeros_like(jit_test, mock_launch, zero_tile, dtype):

    @jit_test
    def kernel():
        x = zero_tile([32, 32], dtype)
        asctile.zeros_like(x)

    kernel[1]()
    assert mock_launch.call_count == 1


def test_zeros_acc(jit_test, mock_launch):

    @jit_test
    def kernel():
        asctile.zeros_acc([64, 256], asctile.float32)

    kernel[1]()
    assert mock_launch.call_count == 1


def test_zeros_acc_with_bias(jit_test, mock_launch, zero_tile):

    @jit_test
    def kernel():
        bias = zero_tile([256], asctile.float16, asctile.TensorLocation.BT)
        asctile.zeros_acc([64, 256], asctile.float32, bias=bias)

    kernel[1]()
    assert mock_launch.call_count == 1


@pytest.mark.parametrize("src_dtype", valid_dtypes)
@pytest.mark.parametrize("dst_dtype", valid_dtypes)
def test_cast(jit_test, mock_launch, zero_tile, src_dtype, dst_dtype):

    @jit_test
    def kernel():
        x = zero_tile([32, 32], src_dtype)
        asctile.cast(x, dst_dtype)

    kernel[1]()
    assert mock_launch.call_count == 1


def test_cast_scalar(jit_test, mock_launch):

    @jit_test
    def kernel():
        asctile.cast(2.0, asctile.float16)

    kernel[1]()
    assert mock_launch.call_count == 1


def test_cast_scalar_with_round_mode(jit_test):

    @jit_test
    def kernel():
        asctile.cast(2.0, asctile.float16, round_mode=asctile.RoundMode.Floor)

    with pytest.raises(RuntimeError, match="round_mode"):
        kernel[1]()


@pytest.mark.parametrize("dtype", valid_dtypes)
def test_concat(jit_test, mock_launch, zero_tile, dtype):

    @jit_test
    def kernel():
        x = zero_tile([32, 32], dtype)
        y = zero_tile([64, 32], dtype)
        asctile.concat(x, y, dim=0)

    kernel[1]()
    assert mock_launch.call_count == 1


@pytest.mark.parametrize("dim, loc", [(0, asctile.TensorLocation.UB), (1, asctile.TensorLocation.L0C)])
def test_concat_dim(jit_test, mock_launch, zero_tile, dim, loc):

    @jit_test
    def kernel():
        x = zero_tile([32, 64] if dim == 0 else [32, 32], asctile.float32, loc)
        y = zero_tile([64, 64] if dim == 0 else [32, 48], asctile.float32, loc)
        asctile.concat(x, y, dim=dim)

    kernel[1]()
    assert mock_launch.call_count == 1


def test_full_invalid_value(jit_test):

    @jit_test
    def kernel():
        asctile.full([32, 32], "invalid", asctile.float32)

    with pytest.raises(TypeError, match="value"):
        kernel[1]()


@pytest.mark.parametrize("dtype", invalid_dtypes)
def test_full_invalid_dtype(jit_test, dtype):

    @jit_test
    def kernel():
        asctile.full([32, 32], 2.0, dtype)

    with pytest.raises(RuntimeError, match="dtype"):
        kernel[1]()


def test_zeros_acc_invalid_dtype(jit_test):

    @jit_test
    def kernel():
        asctile.zeros_acc([64, 256], asctile.float16)

    with pytest.raises(RuntimeError, match="dtype"):
        kernel[1]()


def test_cast_invalid_input(jit_test):

    @jit_test
    def kernel():
        asctile.cast("invalid", asctile.float32)

    with pytest.raises(TypeError, match="input"):
        kernel[1]()


def test_cast_invalid_dtype_arg(jit_test, zero_tile):

    @jit_test
    def kernel():
        x = zero_tile([32, 32], asctile.float32)
        asctile.cast(x, "invalid")

    with pytest.raises(TypeError, match="dtype"):
        kernel[1]()


def test_concat_invalid_input(jit_test):

    @jit_test
    def kernel():
        asctile.concat("invalid", dim=0)

    with pytest.raises(TypeError, match="tensors"):
        kernel[1]()


def test_concat_dtype_mismatch(jit_test, zero_tile):

    @jit_test
    def kernel():
        x = zero_tile([32, 32], asctile.float32)
        y = zero_tile([64, 32], asctile.float16)
        asctile.concat(x, y, dim=0)

    with pytest.raises(RuntimeError, match="dtype"):
        kernel[1]()


def test_concat_shape_mismatch(jit_test, zero_tile):

    @jit_test
    def kernel():
        x = zero_tile([32, 32], asctile.float32)
        y = zero_tile([64, 64], asctile.float32)
        asctile.concat(x, y, dim=0)

    with pytest.raises(RuntimeError, match="shape"):
        kernel[1]()


def test_concat_invalid_dim(jit_test, zero_tile):

    @jit_test
    def kernel():
        x = zero_tile([32, 32], asctile.float32)
        y = zero_tile([64, 32], asctile.float32)
        asctile.concat(x, y, dim=2)

    with pytest.raises(ValueError, match="dim"):
        kernel[1]()


def test_concat_dim_out_of_rank(jit_test, zero_tile):

    @jit_test
    def kernel():
        x = zero_tile([32], asctile.float32, asctile.TensorLocation.L0C)
        y = zero_tile([64], asctile.float32, asctile.TensorLocation.L0C)
        asctile.concat(x, y, dim=1)

    with pytest.raises(RuntimeError, match="rank"):
        kernel[1]()


@pytest.mark.parametrize("dtype", arange_valid_dtypes)
def test_arange_dtype(require_c310, jit_test, mock_launch, dtype):
    require_c310()

    @jit_test
    def kernel():
        asctile.arange(64, 0, 1, dtype)

    kernel[1]()
    assert mock_launch.call_count == 1


@pytest.mark.parametrize("size", [64, True])
def test_arange_size_form(require_c310, jit_test, mock_launch, size):
    require_c310()

    @jit_test
    def kernel():
        asctile.arange(size, 0, 2, asctile.int32)

    kernel[1]()
    assert mock_launch.call_count == 1


def test_arange_defaults(require_c310, jit_test, mock_launch):
    require_c310()

    @jit_test
    def kernel():
        asctile.arange(32)

    kernel[1]()
    assert mock_launch.call_count == 1


def test_arange_infer_float(require_c310, jit_test, mock_launch):
    require_c310()

    @jit_test
    def kernel():
        asctile.arange(32, 0.5)

    kernel[1]()
    assert mock_launch.call_count == 1


def test_arange_negative_step(require_c310, jit_test, mock_launch):
    require_c310()

    @jit_test
    def kernel():
        asctile.arange(8, 5, -2, asctile.int32)

    kernel[1]()
    assert mock_launch.call_count == 1


@pytest.mark.parametrize("bad_size", [0, -1])
def test_arange_invalid_size(require_c310, jit_test, bad_size):
    require_c310()

    @jit_test
    def kernel():
        asctile.arange(bad_size, 0, 1, asctile.int32)

    with pytest.raises(RuntimeError):
        kernel[1]()


@pytest.mark.parametrize("bad_size", [[64], (64, ), "64", 64.0, None])
def test_arange_invalid_size_type(require_c310, jit_test, bad_size):
    require_c310()

    @jit_test
    def kernel():
        asctile.arange(bad_size, 0, 1, asctile.int32)

    with pytest.raises(TypeError):
        kernel[1]()


@pytest.mark.parametrize("dtype", arange_invalid_dtypes)
def test_arange_unsupported_dtype(require_c310, jit_test, dtype):
    require_c310()

    @jit_test
    def kernel():
        asctile.arange(16, 0, 1, dtype)

    with pytest.raises(RuntimeError):
        kernel[1]()


def test_arange_promotion_runtime_dtypes(require_c310, jit_test, mock_launch):
    require_c310()

    @jit_test
    def kernel(start, step):
        asctile.arange(16, start, step)

    kernel[1](MockValue(asctile.int16), MockValue(asctile.int32))
    assert mock_launch.call_count == 1


def test_arange_promotion_runtime_start_host_float_step(require_c310, jit_test, mock_launch):
    require_c310()

    @jit_test
    def kernel(start):
        asctile.arange(16, start, 0.5)

    kernel[1](MockValue(asctile.int32))
    assert mock_launch.call_count == 1


def test_arange_promotion_host_float_start_runtime_step(require_c310, jit_test, mock_launch):
    require_c310()

    @jit_test
    def kernel(step):
        asctile.arange(16, 0.5, step)

    kernel[1](MockValue(asctile.int32))
    assert mock_launch.call_count == 1


@pytest.mark.parametrize("dtype", arange_invalid_dtypes)
def test_arange_promotion_unsupported_result(require_c310, jit_test, dtype):
    require_c310()

    @jit_test
    def kernel(start, step):
        asctile.arange(16, start, step)

    with pytest.raises(RuntimeError, match="dtype"):
        kernel[1](MockValue(dtype), MockValue(dtype))
