# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Plan the 950PR FP32 AR reduction using CANN host tiling and execute it in PyAsc."""
import struct
from functools import lru_cache

import asc
import asc.runtime.config as config
import torch

from .vision_kernels import launch_rows


def reduction_steps(width, per_core, tiles, tile_width, groups):
    """Return in-place UB adds and register reductions in device addition order."""
    steps = []

    def add(left, right, count):
        steps.append((0, left, right, count))

    def reduce_slice(base, count):
        main = 1 << (count.bit_length() - 1)
        if count > 64:
            if count > main:
                add(base, base + main, count - main)
            if main >= 1024:
                for first in range(base, base + main, 1024):
                    for length in (512, 256, 128, 64):
                        add(first, first + length, length)
                for first in range(base + 1024, base + main, 1024):
                    add(base, first, 64)
            else:
                length = main // 2
                while length >= 64:
                    add(base, base + length, length)
                    length //= 2
        steps.append((1, base, 0, min(count, 64)))
        return base

    if tiles == 1:
        reduce_slice(0, width)
        return steps
    roots = []
    for group in range(groups):
        first = group * per_core
        n = min(per_core, tiles - first)
        if n <= 0:
            break
        # A core first folds its tail tiles into the corresponding main tiles.
        cut = 1 << ((n - 1).bit_length() - 1) if n > 1 else 1
        partial = []
        for i in range(min(n, cut)):
            base = (first + i) * tile_width
            if i + cut < n:
                right = base + cut * tile_width
                add(base, right, min(tile_width, width - right))
            partial.append(reduce_slice(base, min(tile_width, width - base)))
        while len(partial) > 1:
            for left, right in zip(partial[::2], partial[1::2]):
                steps.append((2, left, right, 1))
            partial = partial[::2]
        roots.append(partial[0])
    while len(roots) > 1:
        half = 1 << ((len(roots) - 1).bit_length() - 1)
        for left, right in zip(roots, roots[half:]):
            steps.append((2, left, right, 1))
        roots = roots[:half]
    return steps


@lru_cache(maxsize=128)
def mean_plan(rows, width, device, square=True):
    # The host tiler takes tensor descriptors only. No reference input or device
    # operator is used to select splits or compute partial sums.
    from tbe.common.platform import platform_info
    from tbe.common.utils.op_tiling import do_op_tiling
    platform_info.set_current_compile_soc_info(torch.npu.get_device_name(device))

    def desc(name, shape, dtype):
        return dict(name=name, shape=shape, ori_shape=shape, format="ND", ori_format="ND", dtype=dtype)

    axes = dict(desc("axes", [1], "int64"), const_value=[1])
    op, dtype = ("ReduceMean", "float32") if square else ("ReduceSum", "bfloat16")
    result = do_op_tiling(op, {}, [desc("x", [rows, width], dtype), axes], [desc("y", [rows], dtype)],
                          attrs=[dict(name="keep_dims", dtype="bool", value=False)])
    per_core, tiles, tile_width, groups = struct.unpack_from("<4Q", result["tiling_data"], 24)
    program = reduction_steps(width, per_core, tiles, tile_width, groups)
    return torch.tensor(program, dtype=torch.int32, device=device)


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def moment_tiles(source: asc.GlobalAddress, program: asc.GlobalAddress, output: asc.GlobalAddress, nsteps: int,
                 width: asc.ConstExpr[int], bf16: asc.ConstExpr[bool], square: asc.ConstExpr[bool], start: int):
    row = asc.get_block_idx() + start
    src, actions, dst = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    src.set_global_buffer(source + row * width)
    actions.set_global_buffer(program)
    dst.set_global_buffer(output + row * 8)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, width * 10 + 64)
    x = buf.get(asc.float32)
    tmp = x[width:]
    value = x[2 * width:]
    raw = buf.get(asc.bfloat16)[4 * width + 16:]
    if bf16:
        asc.data_copy(raw, src, count=width)
    else:
        asc.data_copy(x, src, count=width)
    asc.set_flag(asc.HardEvent.MTE2_V, 0)
    asc.wait_flag(asc.HardEvent.MTE2_V, 0)
    if bf16:
        asc.cast(x, raw, asc.RoundMode.CAST_NONE, count=width)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    if square:
        asc.mul(x, x, x, count=width)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
    for i in asc.range(nsteps):
        code, a = actions.get_value(4 * i), actions.get_value(4 * i + 1)
        b, size = actions.get_value(4 * i + 2), actions.get_value(4 * i + 3)
        if code == 0:
            asc.add(x[a:], x[a:], x[b:], count=size)
        elif code == 1:
            asc.reduce_sum(value, x[a:], shared_tmp_buffer=tmp, count=size)
            asc.set_flag(asc.HardEvent.V_S, 0)
            asc.wait_flag(asc.HardEvent.V_S, 0)
            x.set_value(a, value.get_value(0))
        else:
            x.set_value(a, x.get_value(a) + x.get_value(b))
        asc.pipe_barrier(asc.PipeID.PIPE_ALL)
    asc.duplicate(value, x.get_value(0), count=8)
    asc.set_flag(asc.HardEvent.V_MTE3, 0)
    asc.wait_flag(asc.HardEvent.V_MTE3, 0)
    asc.data_copy(dst, value, count=8)


def row_sums(hidden, logical_rows=None, *, square=True):
    width = hidden.size(-1)
    rows = hidden.numel() // width
    out = hidden.new_empty((rows, 8), dtype=torch.float32)
    if rows:
        steps = mean_plan(logical_rows or rows, width, hidden.device, square)
        launch_rows(moment_tiles, rows, hidden.contiguous(), steps, out, len(steps), width,
                    hidden.dtype == torch.bfloat16, square)
    return out
