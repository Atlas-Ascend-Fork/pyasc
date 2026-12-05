# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Block-major patch coordinates and bilinear weights for Qwen4 vision grids."""
import asc
import asc.runtime.config as config
import torch

from .vision_kernels import launch_rows


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def grid_tiles(grid: asc.GlobalAddress, coords: asc.GlobalAddress, indices: asc.GlobalAddress,
               weights: asc.GlobalAddress, rows: int, images: int, side: int, merge: int, start: int):
    g, xy, ix, wt = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    g.set_global_buffer(grid)
    xy.set_global_buffer(coords)
    ix.set_global_buffer(indices)
    wt.set_global_buffer(weights)
    first = (asc.get_block_idx() + start) * 16
    begin = first - first
    for image in asc.range(images):
        t, h, w = g.get_value(image * 3), g.get_value(image * 3 + 1), g.get_value(image * 3 + 2)
        end = begin + t * h * w
        for i in asc.range(16):
            row = first + i
            if (row >= begin and row < end) and row < rows:
                within = (row - begin) % (h * w)
                block = within // (merge * merge)
                y = block // (w // merge) * merge + within // merge % merge
                x = block % (w // merge) * merge + within % merge
                xy.set_value(row * 2, y)
                xy.set_value(row * 2 + 1, x)
                fy = ((y * (side - 1)).cast(asc.float32)) / (h - 1 if h > 1 else h * 0 + 1).cast(asc.float32)
                fx = ((x * (side - 1)).cast(asc.float32)) / (w - 1 if w > 1 else w * 0 + 1).cast(asc.float32)
                y0, x0 = fy.cast(asc.int32), fx.cast(asc.int32)
                for tap in asc.range(4):
                    ty, tx = y0 + tap // 2, x0 + tap % 2
                    iy, jx = (ty if ty < side else side - 1), (tx if tx < side else side - 1)
                    ix.set_value(row * 4 + tap, iy * side + jx)
                    dy = fy - y0.cast(asc.float32) - (tap // 2).cast(asc.float32)
                    dx = fx - x0.cast(asc.float32) - (tap % 2).cast(asc.float32)
                    wy = 1.0 + dy if dy < 0 else 1.0 - dy
                    wx = 1.0 + dx if dx < 0 else 1.0 - dx
                    wt.set_value(row * 4 + tap, wy * wx)
        begin = end


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, omit_ffts_address=True)
def frame_boundaries(grid: asc.GlobalAddress, result: asc.GlobalAddress, images: int, rows: int, merge: int,
                     start: int):
    g, out = asc.GlobalTensor(), asc.GlobalTensor()
    g.set_global_buffer(grid)
    out.set_global_buffer(result)
    pipe = asc.TPipe()
    buf = asc.TBuf(asc.TPosition.VECCALC)
    pipe.init_buffer(buf, 32)
    state = buf.get(asc.int32)
    for j in asc.range(5):
        state.set_value(j, 0)
    out.set_value(3, 0)
    for image in asc.range(images):
        t, h, w = g.get_value(image * 3), g.get_value(image * 3 + 1), g.get_value(image * 3 + 2)
        area = h * w
        if (t <= 0 or h <= 0) or (w <= 0 or h % merge != 0):
            state.set_value(4, 1)
        if w % merge != 0 or t > rows - state.get_value(0):
            state.set_value(4, 1)
        if area > state.get_value(3):
            state.set_value(3, area)
        if h > state.get_value(2):
            state.set_value(2, h)
        if w > state.get_value(2):
            state.set_value(2, w)
        if state.get_value(4) == 0:
            for i in asc.range(t):
                state.set_value(0, state.get_value(0) + 1)
                state.set_value(1, state.get_value(1) + area)
                out.set_value(3 + state.get_value(0), state.get_value(1))
    out.set_value(0, state.get_value(0))
    if state.get_value(1) != rows or state.get_value(4) != 0:
        out.set_value(0, -1)
    out.set_value(1, state.get_value(2))
    out.set_value(2, state.get_value(3))


def frame_layout(grid, rows, merge=2):
    state = grid.new_empty(rows + 4, dtype=torch.int32)
    launch_rows(frame_boundaries, 1, grid.to(torch.int32).contiguous(), state, len(grid), rows, merge)
    frames, extent, maximum = state[:3].tolist()
    if frames < 0:
        raise ValueError("Vision grid does not match patch count or spatial merge geometry")
    boundaries = state[3:4 + frames]
    return boundaries, extent, maximum


def grid_features(grid, rows, side, merge):
    grid = grid.to(torch.int32).contiguous()
    indices = grid.new_empty((rows, 4))
    positions = grid.new_empty((rows, 2))
    weights = grid.new_empty((rows, 4), dtype=torch.float32)
    launch_rows(grid_tiles, (rows + 15) // 16, grid, positions, indices, weights, rows, len(grid), side, merge)
    return indices, weights, positions
