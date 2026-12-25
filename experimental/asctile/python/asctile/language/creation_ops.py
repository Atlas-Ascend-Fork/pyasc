# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

from numbers import Real
from typing import Iterable, Optional, Union, overload

from asc._C import ir
from asc._C.libpyasc import asctile
from asc.language.core.dtype import DataType, KnownTypes as KT
from asc.language.core.ir_value import PlainValue, RuntimeNumeric, materialize_ir_value
from asc.language.core.utils import global_builder, require_jit

from .local_tensor import LocalTensor, RoundMode
from .tensor_location import TensorLocation
from .utils import cast_tensor_location as cast_loc, check_bias, constant_tile, infer_common_dtype, splat_tile
from .validation import check_dtype, check_type, verify_shape


@require_jit
def full(shape: Iterable[int], value: RuntimeNumeric, dtype: Optional[DataType] = None) -> LocalTensor:
    """
    Create a tensor filled with a scalar value.

    The supported data types are: ``int8``, ``int16``, ``int32``, ``int64``, ``float16``, ``bfloat16``, ``float32``.

    Args:
        shape: The shape of the tensor to create.
        value: The scalar value to fill the tensor with.
        dtype: The data type of the tensor. If None, inferred from the value type.

    Returns:
        LocalTensor: A new tensor filled with the specified value

    Raises:
        TypeError: If value is not a numeric type or dtype is not a DataType
        RuntimeError: If shape is invalid or dtype is not supported

    Examples:
        Create a tensor filled with a constant integer value: ::

            result = asctile.full([128], 42, dtype=asctile.int32)

        Create a tensor filled with a floating-point value: ::

            result = asctile.full([32, 16], 3.14, dtype=asctile.float16)

        Create a tensor with dtype inferred from the value: ::

            result = asctile.full([64], 0)       # inferred as int32
            result = asctile.full([64], 1.5)     # inferred as float32
    """
    check_type("value", value, RuntimeNumeric)
    check_type("dtype", dtype, Optional[DataType])
    support_dtypes = (KT.int8, KT.int16, KT.int32, KT.int64, KT.float16, KT.bfloat16, KT.float32, KT.float8_e4m3fn,
                      KT.float8_e5m2)
    check_dtype("dtype", dtype, support_dtypes, optional=True)
    shape = verify_shape(shape)
    if isinstance(value, Real):
        if dtype is None:
            dtype = KT.int32 if isinstance(value, int) else KT.float32
        return cast_loc(constant_tile(value, shape, dtype, TensorLocation.UB))
    if dtype is None:
        check_dtype("value", value, support_dtypes)
        dtype = value.dtype
    return cast_loc(splat_tile(value, shape, dtype, TensorLocation.UB))


@require_jit
def full_like(input: LocalTensor, value: RuntimeNumeric) -> LocalTensor:
    """
    Create a tensor filled with a scalar value, with the same shape and dtype as the input tensor.

    The supported data types are: ``int8``, ``int16``, ``int32``, ``int64``, ``float16``, ``bfloat16``, ``float32``.

    Args:
        input: The input tensor to match shape and dtype.
        value: The scalar value to fill the tensor with.

    Returns:
        LocalTensor: A new tensor filled with the specified value

    Raises:
        TypeError: If input is not a LocalTensor

    Examples:
        Create a tensor filled with a value, matching another tensor's shape and dtype: ::

            src = asctile.copy_in(x_gm, [0], [128])
            result = asctile.full_like(src, 255)
    """
    check_type("input", input, LocalTensor)
    return full(input.shape, value, input.dtype)


@require_jit
def zeros(shape: Iterable[int], dtype: DataType = KT.int32) -> LocalTensor:
    """
    Create a tensor filled with zeros.

    The supported data types are: ``int8``, ``int16``, ``int32``, ``int64``, ``float16``, ``bfloat16``, ``float32``.

    Args:
        shape: The shape of the tensor to create.
        dtype: The data type of the tensor. Default is ``int32``.

    Returns:
        LocalTensor: A new tensor filled with zeros

    Raises:
        TypeError: If dtype is not a DataType
        RuntimeError: If shape is invalid or dtype is not supported

    Examples:
        Create a zero-filled tensor with default dtype (int32): ::

            result = asctile.zeros([128])

        Create a zero-filled tensor with a specific dtype: ::

            result = asctile.zeros([32, 16], dtype=asctile.float16)
    """
    return full(shape, 0, dtype)


@require_jit
def arange(size: int, start: RuntimeNumeric = 0, step: RuntimeNumeric = 1,
           dtype: Optional[DataType] = None) -> LocalTensor:
    """
    Create a 1D tensor containing an arithmetic sequence.

    ``result[i] = start + i * step`` for ``0 <= i < size``.

    The supported data types are: ``int16``, ``int32``, ``int64`` (C310 only), ``float16``, ``float32``.

    Args:
        size: The length of the sequence. A positive int known at compile-time.
        start: The first value of the sequence.
        step: The difference between consecutive values.
        dtype: The data type of the tensor. If None, inferred from ``start``/``step``.

    Returns:
        LocalTensor: A new rank-1 tensor in UB containing ``start + i * step``.

    Raises:
        TypeError: If arguments have invalid types.
        RuntimeError: If ``size`` is not positive or ``dtype`` is not supported.

    Examples:
        Create a sequence ``[0, 1, 2, ...]`` with the default int32 dtype: ::

            idx = asctile.arange(64)

        Create a float sequence with an explicit step and dtype: ::

            values = asctile.arange(128, start=1.0, step=0.5, dtype=asctile.float32)
    """
    check_type("start", start, RuntimeNumeric)
    check_type("step", step, RuntimeNumeric)
    check_type("dtype", dtype, Optional[DataType])
    check_type("size", size, int)
    if size <= 0:
        raise RuntimeError(f"'size' must be positive, got {size}")

    support_dtypes = (KT.int16, KT.int32, KT.int64, KT.float16, KT.float32)
    resolved = dtype if dtype is not None else infer_common_dtype(start, step)
    check_dtype("dtype", resolved, support_dtypes)

    ir_type = asctile.ir.get_asctile_LocalTensorType([size], resolved.to_ir(), TensorLocation.UB)
    builder = global_builder.get_ir_builder()
    handle = builder.create_asctile_ArangeOp(ir_type,
                                             materialize_ir_value(start, resolved).to_ir(),
                                             materialize_ir_value(step, resolved).to_ir())
    return cast_loc(LocalTensor.from_ir(handle))


@require_jit
def zeros_like(input: LocalTensor) -> LocalTensor:
    """
    Create a tensor filled with zeros, with the same shape and dtype as the input tensor.

    The supported data types are: ``int8``, ``int16``, ``int32``, ``int64``, ``float16``, ``bfloat16``, ``float32``.

    Args:
        input: The input tensor to match shape and dtype.

    Returns:
        LocalTensor: A new tensor filled with zeros

    Raises:
        TypeError: If input is not a LocalTensor

    Examples:
        Create a zero-filled tensor matching another tensor's shape and dtype: ::

            src = asctile.copy_in(x_gm, [0], [128])
            result = asctile.zeros_like(src)
    """
    check_type("input", input, LocalTensor)
    return zeros(input.shape, input.dtype)


@require_jit
def zeros_acc(shape: Iterable[int], dtype: DataType, *, bias: Optional[LocalTensor] = None) -> LocalTensor:
    """
    Create a zero-initialized accumulator tensor in L0C memory for matrix multiplication.

    This tensor is specifically designed for use with :py:func:`matmul_acc` operations and is always located in
    ``TensorLocation.L0C``.

    The supported data type is: ``float32``.

    Args:
        shape: The shape of the accumulator tensor
        dtype: The data type of the accumulator
        bias: Optional initialization tensor (1D tensor in ``BT``). If provided, the accumulator will be initialized
              with this value instead of zeros. This is typically used for bias initialization in matrix multiplication.
              Supported dtypes: ``float16``, ``bfloat16``, or ``float32``. Tensors with ``float16`` or ``bfloat16`` are
              automatically promoted to ``float32``.

    Returns:
        LocalTensor: A new accumulator tensor in L0C memory (zero-initialized or initialized with the provided value)

    Raises:
        TypeError: If shape contains non-integer values
        RuntimeError: If shape contains non-positive values or bias has wrong shape/dtype


    Examples:
        Create a zero-initialized accumulator: ::

            acc = asctile.zeros_acc([64, 256], dtype=asctile.float32)
            for k in range(k_tiles):
                a_k = asctile.copy_in(a_gm, [0, k * 32], [64, 32], asctile.TensorLocation.L0A)
                b_k = asctile.copy_in(b_gm, [k * 32, 0], [32, 256], asctile.TensorLocation.L0B)
                asctile.matmul_acc(acc, a_k, b_k)
            asctile.copy_out(acc, c_gm, [0, 0])

        Create a bias-initialized accumulator: ::

            bias = asctile.copy_in(bias_gm, [0], [256], asctile.TensorLocation.BT)
            acc = asctile.zeros_acc([64, 256], dtype=asctile.float32, bias=bias)
            for k in range(k_tiles):
                a_k = asctile.copy_in(a_gm, [0, k * 32], [64, 32], asctile.TensorLocation.L0A)
                b_k = asctile.copy_in(b_gm, [k * 32, 0], [32, 256], asctile.TensorLocation.L0B)
                asctile.matmul_acc(acc, a_k, b_k)
            asctile.copy_out(acc, c_gm, [0, 0])
    """
    check_type("dtype", dtype, DataType)
    check_dtype("dtype", dtype, KT.float32)
    check_bias(bias, shape[1])
    shape = verify_shape(shape)
    if bias is not None:
        bias = cast_loc(bias, TensorLocation.BT).to_ir()
    ir_type = asctile.ir.get_asctile_LocalTensorType(list(shape), dtype.to_ir(), TensorLocation.L0C)
    handle = global_builder.get_ir_builder().create_asctile_AccumulatorOp(ir_type, bias)
    return cast_loc(LocalTensor(handle))


@overload
def cast(input: LocalTensor, dtype: DataType, round_mode: RoundMode = RoundMode.Default) -> LocalTensor:
    ...


@overload
def cast(input: RuntimeNumeric, dtype: DataType) -> PlainValue:
    ...


@require_jit
def cast(input: Union[LocalTensor, RuntimeNumeric], dtype: DataType,
         round_mode: RoundMode = RoundMode.Default) -> Union[LocalTensor, PlainValue]:
    """
    Cast a tensor or scalar value to a different data type.

    Creates a new tensor (or scalar) with the same shape but converted to the specified data type. If the input already
    has the target dtype, returns the input unchanged.

    The supported data types are: ``int8``, ``int16``, ``int32``, ``int64``, ``float16``, ``bfloat16``, ``float32``.

    Args:
        input: The input tensor or scalar value to cast
        dtype: The target data type
        round_mode: The rounding mode for precision conversion (if ``input`` is a tensor). Supported values:
            ``RoundMode.Default`` (automatically infer rounding mode based on source and target types),
            ``RoundMode.NoRound`` (no rounding, truncate toward zero),
            ``RoundMode.Rint`` (round to nearest, ties to even),
            ``RoundMode.Floor`` (round toward negative infinity),
            ``RoundMode.Ceil`` (round toward positive infinity),
            ``RoundMode.Round`` (round half away from zero),
            ``RoundMode.Trunc`` (truncate toward zero),
            ``RoundMode.Odd`` (round to nearest odd).

    Returns:
        LocalTensor: A new tensor with the specified dtype (if input is a LocalTensor)
        PlainValue: A scalar value with the specified dtype (if input is a scalar)

    Raises:
        TypeError: If input is not a LocalTensor or numeric value, or dtype is not a DataType

    Note:
        This function is also available as the ``.to()`` method on tensors: ``result.to(dtype)``.

    Examples:
        Cast a tensor from float32 to float16: ::

            input = asctile.copy_in(x_gm, [0], [128])
            result_fp16 = asctile.cast(input, asctile.float16)

        Cast with explicit rounding mode: ::

            input = asctile.copy_in(x_gm, [0], [128])
            result_int32 = asctile.cast(input, asctile.int32, round_mode=asctile.RoundMode.Floor)

        Cast using the .to() method (equivalent): ::

            input = asctile.copy_in(x_gm, [0], [128])
            result_fp16 = input.to(asctile.float16)

        Cast a scalar value: ::

            scalar_fp16 = asctile.cast(3.14, asctile.float16)

        Chain multiple casts for quantization: ::

            acc = asctile.zeros_acc([64, 128], dtype=asctile.float32)
            # ... accumulate matmul results ...
            result_fp16 = acc.to(asctile.float16)
            asctile.copy_out(result_fp16, out_gm, [0, 0])
    """
    check_type("input", input, (LocalTensor, RuntimeNumeric))
    check_type("dtype", dtype, DataType)
    if not isinstance(input, LocalTensor):
        if round_mode != RoundMode.Default:
            raise RuntimeError("'round_mode' argument cannot be used with scalar input")
        return materialize_ir_value(input, dtype)
    if input.dtype == dtype:
        return input
    ir_type = ir.clone_shaped_type(input.to_ir().get_type(), dtype.to_ir())
    handle = global_builder.get_ir_builder().create_asctile_CastOp(ir_type, input.to_ir(), round_mode)
    return cast_loc(LocalTensor(handle))


@require_jit
def concat(*inputs: LocalTensor, dim: int) -> LocalTensor:
    """
    Concatenate tensors along the specified dimension.

    All input tensors must have the same shape except for dimension ``dim``, and must have the same data type.

    Concatenation is supported along ``dim=0`` for tensors that are expected to be located in ``UB`` and along ``dim=1``
    for ``L0C`` tensors.

    The supported data types are: ``int8``, ``int16``, ``int32``, ``int64``, ``float16``, ``bfloat16``, ``float32``.

    Args:
        inputs: Two or more tensors to concatenate
        dim: Dimension along which to concatenate the tensors

    Returns:
        LocalTensor: A new tensor that is the concatenation of all input tensors along dimension ``dim``

    Raises:
        TypeError: If any input is not a LocalTensor
        ValueError: If ``dim`` is neither 0 nor 1
        RuntimeError: If no inputs are provided, tensors do not have sufficient rank, shapes are incompatible, dtypes
            don't match, or tensor dtype size does not fit an integer number of bytes

    Examples:
        Concatenate two ``UB`` tensors along the first dimension: ::

            input_a = asctile.copy_in(x_gm, [0, 0], [64, 32])
            input_b = asctile.copy_in(y_gm, [64, 0], [64, 32])
            result = asctile.concat(input_a, input_b, dim=0)  # shape: [128, 32]

        Concatenate two ``L0C`` tensors along the second dimension after the matrix multiplication: ::

            matmul_a = input_a1 @ input_a2          # example shape: [32, 64]
            matmul_b = input_b1 @ input_b2          # example shape: [32, 128]
            result = asctile.concat(c1, c2, dim=1)  # result shape:  [32, 192]

        Concatenate multiple tensors: ::

            tensors = [asctile.copy_in(x_gm, [0, 0], [32, 16]), asctile.copy_in(x_gm, [32, 0], [16, 16]),
                       asctile.copy_in(x_gm, [64, 0], [8, 16]), asctile.maximum(input_a, input_b)]
            result = asctile.concat(*tensors, dim=0)  # shape: [120, 16]
    """
    inputs = tuple(inputs[0]) if len(inputs) == 1 and isinstance(inputs[0], Iterable) else inputs
    if dim not in (0, 1):
        raise ValueError("'dim' argument is only allowed to be 0, 1")
    if not inputs or not all(isinstance(inp, LocalTensor) for inp in inputs):
        raise TypeError("All input arguments must be tensors")
    if any(inp.rank <= dim for inp in inputs):
        raise RuntimeError(f"All tensors must have at least rank {dim + 1}")
    pre_shape = inputs[0].shape[:dim]
    post_shape = inputs[0].shape[dim + 1:]
    if not all(inp.shape[:dim] == pre_shape and inp.shape[dim + 1:] == post_shape for inp in inputs):
        raise RuntimeError(f"All tensors must have the same shape except their dimension {dim}")
    dtype = inputs[0].dtype
    if not all(inp.dtype == dtype for inp in inputs):
        raise RuntimeError("All tensors must have the same dtype")
    try:
        dtype.sizeof()
    except ValueError:
        raise RuntimeError("LocalTensor dtype size must fit an integer number of bytes")
    result_shape = [*pre_shape, sum(inp.shape[dim] for inp in inputs), *post_shape]
    inputs = [cast_loc(tensor) for tensor in inputs]
    ir_type = asctile.ir.get_asctile_LocalTensorType(result_shape, dtype.to_ir(), TensorLocation.Auto)
    handle = global_builder.get_ir_builder().create_tensor_ConcatOp(ir_type, dim, [inp.to_ir() for inp in inputs])
    return LocalTensor(handle)
