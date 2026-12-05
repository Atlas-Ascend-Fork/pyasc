# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""FP32 row operations between DeltaNet Cube products."""
import ctypes

import asc
import asc.runtime.config as config
import torch


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def row_arithmetic(left: asc.GlobalAddress, right: asc.GlobalAddress, result: asc.GlobalAddress, start: int,
                   factor: float, repeat: int, width: asc.ConstExpr[int], operation: asc.ConstExpr[int]):
    row = asc.get_block_idx() + start
    a, b, out = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    a.set_global_buffer(left + row * width)
    b.set_global_buffer(right)
    out.set_global_buffer(result + row * width)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, width * 8)
    x = buf.get(asc.float32)
    y = x[width:]
    asc.data_copy(x, a, count=width)
    if operation < 3:
        asc.data_copy(y, b[row * width:], count=width)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    if operation == 0:
        asc.add(x, x, y, count=width)
    elif operation == 1:
        asc.sub(x, x, y, count=width)
    elif operation == 2:
        asc.mul(x, x, y, count=width)
    elif operation == 3:
        asc.muls(x, x, b.get_value(row // repeat), count=width)
    elif operation == 4:
        asc.muls(x, x, factor, count=width)
    else:
        asc.exp(x, x, count=width)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(out, x, count=width)


def row_op(a, op, b=None, *, repeat=1, factor=1.0):
    width = a.size(-1)
    if a.dtype != torch.float32 or width % 8 or repeat < 1:
        raise ValueError("Expected aligned FP32 DeltaNet rows")
    a = a.contiguous()
    rows = a.numel() // width
    code = {"add": 0, "sub": 1, "mul": 2, "scale": 3, "constant": 4, "exp": 5}[op]
    if code < 4:
        elements = rows // repeat if code == 3 else a.numel()
        if b.dtype != a.dtype or b.device != a.device or b.numel() != elements:
            raise ValueError(f"Invalid right operand for {op}")
        b = b.contiguous()
    else:
        b = a
    out = torch.empty_like(a)
    stream = ctypes.c_void_p(torch.npu.current_stream(a.device).npu_stream)
    for start in range(0, rows, 65535):
        row_arithmetic[min(rows - start, 65535), stream](a, b, out, start, factor, repeat, width, code)
    return out
