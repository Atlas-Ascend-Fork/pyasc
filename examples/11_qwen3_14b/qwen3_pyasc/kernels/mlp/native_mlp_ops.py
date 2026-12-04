# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Standalone PyASC operations with the native fused MLP's arithmetic order.

Torch provides output allocation, views and metadata only. In particular,
SwiGLU uses exp(-gate), then adds one, divides one by that denominator,
multiplies gate by the reciprocal, and finally multiplies by up. The FP32
result is returned without an intermediate BF16 conversion.
"""

import torch

import asc
import asc.runtime.config as config

from qwen3_pyasc.runtime.launch import launch
from qwen3_pyasc.kernels.tensor_ops import copy_rows, copy_tensor, zeros

_TILE = 256
_MAX_BLOCKS = 32


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, insert_sync=False, auto_sync=False)
def _swiglu_native_kernel(gate: asc.GlobalAddress, up: asc.GlobalAddress, output: asc.GlobalAddress, elements: int):
    gate_gm, up_gm, output_gm = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    gate_gm.set_global_buffer(gate)
    up_gm.set_global_buffer(up)
    output_gm.set_global_buffer(output)
    a = asc.LocalTensor(asc.float32, asc.TPosition.VECIN, 0, _TILE)
    b = asc.LocalTensor(asc.float32, asc.TPosition.VECIN, 1024, _TILE)
    denominator = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 2048, _TILE)
    result = asc.LocalTensor(asc.float32, asc.TPosition.VECOUT, 3072, _TILE)
    for offset in asc.range(asc.get_block_idx() * _TILE, elements, asc.get_block_num() * _TILE):
        count = (elements - offset).min(_TILE)
        asc.data_copy(a, gate_gm[offset:], count=count)
        asc.data_copy(b, up_gm[offset:], count=count)
        asc.set_flag(asc.HardEvent.MTE2_V)
        asc.wait_flag(asc.HardEvent.MTE2_V)
        asc.muls(denominator, a, -1.0, count=count)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.exp(denominator, denominator, count=count)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.adds(denominator, denominator, 1.0, count=count)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.duplicate(result, 1.0, count=count)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.div(denominator, result, denominator, count=count)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.mul(result, a, denominator, count=count)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.mul(result, result, b, count=count)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.set_flag(asc.HardEvent.V_MTE3)
        asc.wait_flag(asc.HardEvent.V_MTE3)
        asc.data_copy(output_gm[offset:], result, count=count)
        asc.set_flag(asc.HardEvent.MTE3_V)
        asc.wait_flag(asc.HardEvent.MTE3_V)
        asc.set_flag(asc.HardEvent.MTE3_MTE2)
        asc.wait_flag(asc.HardEvent.MTE3_MTE2)
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def _check_tensor(value, name):
    if not isinstance(value, torch.Tensor) or value.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError(f'{name} must be a BF16 or FP32 tensor')
    if value.device.type not in ('cpu', 'npu') or not value.is_contiguous():
        raise ValueError(f'{name} must be contiguous on CPU or NPU')


def swiglu_native(gate, up):
    """Return FP32 SwiGLU using exactly the native MLP activation order.

    Equally shaped contiguous FP32 tensors are accepted. If their length is
    not 32-byte aligned, PyASC prepares aligned launch buffers and returns a
    view limited to the original number of elements.
    """
    _check_tensor(gate, 'gate')
    _check_tensor(up, 'up')
    if gate.dtype != torch.float32 or up.dtype != torch.float32:
        raise TypeError('native SwiGLU inputs must be FP32')
    if gate.shape != up.shape or gate.numel() == 0 or gate.device != up.device:
        raise ValueError('gate and up must have the same nonempty shape and device')
    elements = gate.numel()
    padded_elements = (elements + 7) // 8 * 8
    if padded_elements == elements:
        gate_launch, up_launch = gate, up
    else:
        gate_launch = zeros((padded_elements, ), torch.float32, gate.device)
        up_launch = zeros((padded_elements, ), torch.float32, gate.device)
        copy_tensor(gate.view(-1), gate_launch[:elements])
        copy_tensor(up.view(-1), up_launch[:elements])
    output = torch.empty((padded_elements, ), dtype=torch.float32, device=gate.device)
    blocks = min(_MAX_BLOCKS, (padded_elements + _TILE - 1) // _TILE)
    launch(_swiglu_native_kernel, blocks, gate.device, gate_launch, up_launch, output, padded_elements)
    return output[:elements].view(gate.shape)


def columns(x, start, width):
    """Copy x[:,start:start+width] into a contiguous tensor using PyASC.

    The source is a row-major BF16 or FP32 matrix; width must be positive
    and 16-aligned. Start and the source row width need no extra alignment:
    tensor_ops.copy_rows provides a scalar fallback for unaligned addresses.
    """
    _check_tensor(x, 'x')
    if x.ndim != 2:
        raise ValueError('columns requires x[M,N]')
    if type(start) is not int or type(width) is not int or start < 0 or width <= 0 or width % 16:
        raise ValueError('start must be nonnegative and width must be positive and 16-aligned')
    if start + width > x.shape[1]:
        raise ValueError('the requested columns exceed the source row width')
    output = torch.empty((x.shape[0], width), dtype=x.dtype, device=x.device)
    copy_rows(x, output, rows=x.shape[0], cols=width, src_stride=x.shape[1], dst_stride=width, src_offset=start,
              dst_offset=0)
    return output
