# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""BF16 NZ and panel projections for Ascend 910B."""
import math
from functools import lru_cache

import asc
import asc.runtime.config as config
import torch

from qwen3_14b.kernels.gemm.panel_projection import panel_columns
from qwen3_14b.kernels.gemm.tiling import reduction_order
from qwen3_14b.kernels.launch import launch


@asc.jit(matmul_cube_only=True, kernel_type=config.KernelType.AIC_ONLY)
def ordered_kernel(a: asc.GlobalAddress, weights: asc.GlobalAddress, y: asc.GlobalAddress, schedule: asc.GlobalAddress,
                   m: int, n: int, k: int, tile_m: asc.ConstExpr[int], width: asc.ConstExpr[int],
                   step: asc.ConstExpr[int], panel: asc.ConstExpr[int], pieces: asc.ConstExpr[int] = 1,
                   packed_input: asc.ConstExpr[bool] = False, output_stride: int = 0,
                   output_nz: asc.ConstExpr[bool] = False, ragged_k: asc.ConstExpr[bool] = False,
                   shared_column_order: asc.ConstExpr[bool] = False, row_bands: asc.ConstExpr[bool] = False):
    block = asc.get_block_idx()
    tiles_n = n // width
    row_tiles = (m + tile_m - 1) // tile_m
    if row_bands:
        row_tiles = asc.get_block_num() // tiles_n
    tile = block // row_tiles
    row_tile = block % row_tiles
    row0 = row_tile * tile_m
    # Neighboring cores read the same weight panel for different activation rows.
    schedule_offset = tile * 2 if shared_column_order else (row_tile * tiles_n + tile) * 2
    live = (m - row0).min(tile_m)
    sg = asc.GlobalTensor()
    sg.set_global_buffer(schedule)
    asc.data_cache_clean_and_invalid(asc.CacheLine.ENTIRE_DATA_CACHE, sg)
    if row_bands:
        schedule_offset = row_tile * 4
        row0 = sg.get_value(schedule_offset + 2)
        live = sg.get_value(schedule_offset + 3)
    first = sg.get_value(schedule_offset)
    signed_unit = sg.get_value(schedule_offset + 1)
    unit = signed_unit
    direction = block * 0 + 1
    if signed_unit < 0:
        unit = -signed_unit
        direction = block * 0 - 1
    src, w, dst = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    if packed_input:
        if row_bands:
            # Always fetch a complete L0A tile, including at a stripe boundary.
            # At the end of the source, shift the read back and trim the prefix in Fixpipe.
            read_row = (m - tile_m).min(row0)
            src.set_global_buffer(a + read_row * 16)
        else:
            src.set_global_buffer(a + row0 * 16)
    else:
        src.set_global_buffer(a + row0 * k)
    w.set_global_buffer(weights)
    stride = n
    if output_stride > 0:
        stride = output_stride
    if output_nz:
        dst.set_global_buffer(y + row0 * 16 + tile * width * m)
    else:
        dst.set_global_buffer(y + row0 * stride + tile * width)

    # Keep several consecutive K tiles in L1. Each L0 slot holds one MMAD input.
    slab = pieces * step
    a1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A1, 0, 2 * tile_m * slab)
    b1 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B1, 4 * tile_m * slab, 2 * width * slab)
    # Keep the two LoadData destinations in different 32 KiB banks even
    # for narrow column stripes in mixed-prompt K/V projections.
    a_slot = 16384 if pieces > 1 or width < 64 else tile_m * step
    a2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.A2, 0, 2 * a_slot)
    b2 = asc.LocalTensor(asc.bfloat16, asc.TPosition.B2, 0, 2 * width * step)
    co = asc.LocalTensor(asc.float32, asc.TPosition.CO1, 0, tile_m * width)
    groups = k // slab
    for group in asc.range(groups):
        l1 = group % 2
        if group >= 2:
            asc.wait_flag(asc.HardEvent.MTE1_MTE2, l1)
        subgroups = unit // slab
        if ragged_k:
            total_units = (groups + subgroups - 1) // subgroups
            last_size = groups - (total_units - 1) * subgroups
            start = first // unit
            index = group
            if direction < 0:
                before_last = ((start + 1) % total_units) * subgroups
                if group >= before_last + last_size:
                    index += subgroups - last_size
            target = ((start + direction *
                       (index // subgroups) + total_units) % total_units) * subgroups + index % subgroups
        else:
            total_units = k // unit
            target = ((first // unit + direction *
                       (group // subgroups) + total_units) % total_units) * subgroups + group % subgroups
        ao, bo = l1 * tile_m * slab, l1 * width * slab
        if packed_input:
            asc.data_copy(a1[ao:], src[target * slab * m:], asc.DataCopyParams(slab // 16, tile_m, m - tile_m, 0))
        else:
            asc.data_copy(a1[ao:], src[target * slab:], asc.Nd2NzParams(1, live, slab, 0, k, tile_m, 1, 0))
        if panel == width:
            asc.data_copy(b1[bo:], w[(tile * k + target * slab) * width:], count=width * slab)
        elif panel:
            col = tile * width
            offset = col // panel * panel * k + target * slab * panel + col % panel * 16
            asc.data_copy(b1[bo:], w[offset:], asc.DataCopyParams(slab // 16, width, panel - width, 0))
        else:
            asc.data_copy(b1[bo:], w[target * slab * n + tile * width * 16:],
                          asc.DataCopyParams(slab // 16, width, n - width, 0))
        asc.set_flag(asc.HardEvent.MTE2_MTE1, l1)
        asc.wait_flag(asc.HardEvent.MTE2_MTE1, l1)
        for piece in asc.static_range(pieces):
            chunk = group * pieces + piece
            # The two- and four-piece transfers always start at bank zero.
            l0 = piece % 2 if pieces > 1 else chunk % 2
            # Full wide panels follow packed_tile's MMAD dependency.
            if tile_m == 128 and pieces == 4:
                if chunk >= 1:
                    asc.wait_flag(asc.HardEvent.M_MTE1, 0)
            else:
                if chunk >= 2:
                    asc.wait_flag(asc.HardEvent.M_MTE1, l0)
            for row in asc.static_range(tile_m // 16):
                asc.load_data(a2[l0 * a_slot + row * step * 16:], a1[ao + piece * tile_m * step + row * 256:],
                              asc.LoadData2DParams(0, step // 16, tile_m // 16, 0, 0, False, 0))
            asc.load_data(b2[l0 * width * step:], b1[bo + piece * width * step:],
                          asc.LoadData2DParams(0, step * width // 256, 1, 0, 0, False, 0))
            if piece == pieces - 1:
                if group + 2 < groups:
                    asc.set_flag(asc.HardEvent.MTE1_MTE2, l1)
            asc.set_flag(asc.HardEvent.MTE1_M, l0)
            asc.wait_flag(asc.HardEvent.MTE1_M, l0)
            asc.mmad(
                co, a2[l0 * a_slot:], b2[l0 * width * step:],
                asc.MmadParams(m=tile_m, n=width, k=step, unit_flag=0, cmatrix_source=False,
                               cmatrix_init_val=(chunk == 0)))
            if tile_m == 128 and pieces == 4:
                if chunk + 1 < groups * pieces:
                    asc.set_flag(asc.HardEvent.M_MTE1, 0)
            else:
                asc.pipe_barrier(asc.PipeID.PIPE_M)
                if chunk + 2 < groups * pieces:
                    asc.set_flag(asc.HardEvent.M_MTE1, l0)
    asc.set_flag(asc.HardEvent.M_FIX, 0)
    asc.wait_flag(asc.HardEvent.M_FIX, 0)
    if output_nz:
        asc.fixpipe(
            dst, co,
            asc.FixpipeParamsV220(n_size=width, m_size=live, src_stride=tile_m, dst_stride=m,
                                  quant_pre=asc.QuantModes.F322BF16), asc.FixpipeConfig.cfg_nz())
    elif row_bands and packed_input:
        asc.fixpipe(
            dst, co[(row0 - read_row) * 16:],
            asc.FixpipeParamsV220(n_size=width, m_size=live, src_stride=tile_m, dst_stride=stride,
                                  quant_pre=asc.QuantModes.F322BF16), asc.FixpipeConfig.cfg_row_major())
    else:
        asc.fixpipe(
            dst, co,
            asc.FixpipeParamsV220(n_size=width, m_size=live, src_stride=tile_m, dst_stride=stride,
                                  quant_pre=asc.QuantModes.F322BF16), asc.FixpipeConfig.cfg_row_major())
    asc.pipe_barrier(asc.PipeID.PIPE_ALL)


# Shape-specific blocking measured on the 910B3; keep the logical K traversal.
_TILES = {
    (1, "o"): (16, 256, 64, 4),
    (1, "gate_up"): (16, 256, 64, 1),
    (1, "down"): (16, 128, 128, 1),
    (1, "qkv"): (16, 64, 256, 1),
    (1024, "gate_up"): (128, 128, 128, 1),
    (1024, "down"): (128, 128, 128, 1),
    (1024, "qkv"): (32, 256, 64, 1),
    (1024, "q"): (128, 128, 128, 1),
    (1024, "kv"): (32, 256, 64, 1),
    (4096, "kv"): (32, 128, 128, 1),
    (1024, "o"): (128, 128, 128, 1),
    (4096, "qkv"): (32, 128, 128, 1),
}


def natural_panels(m, logical_rows):
    """Complete M panels with a native increasing K order for every projection."""
    if m < 256 or m % 256:
        return False
    layout = logical_rows if isinstance(logical_rows, tuple) else ((m, logical_rows, 0), )
    shapes = ((5120, 5120), (1024, 5120), (17408, 5120), (5120, 17408))
    return all(chunk % 256 == 0 and all(reduction_order(size, n, k) is None
                                        for n, k in shapes)
               for chunk, size, _ in layout)


@lru_cache(maxsize=128)
def schedule(m, role, k, n, full_rows, row_offset, device, *, wide=False):
    parts = (5120, 1024, 1024) if role == "qkv" else (1024,
                                                      1024) if role == "kv" else (17408,
                                                                                  17408) if role == "gate_up" else (n, )
    grouped = isinstance(full_rows, tuple)
    layout = full_rows if grouped else ((m, full_rows, row_offset), )
    specs = [reduction_order(logical, size, k) for _, logical, _ in layout for size in parts]
    shape = 1 if full_rows == 1 and m <= 32 else 0
    if m == 1024 and full_rows in (1024, 4096) and row_offset % 1024 == 0:
        shape = full_rows if (full_rows, role) in _TILES else 1024
    if grouped:
        shape = 1024
    tile_m, width, step, pieces = _TILES.get((shape, role), (16, 128, 64, 1))
    if not shape and not grouped and full_rows > 1 and m >= 128 and row_offset % 16 == 0:
        # Reuse each weight panel over a full M tile, including padded DMA tails.
        # Row and column stripes below still bound the native reduction order.
        tile_m, width, step, pieces = 128, 128, 128, 1
    if full_rows == 1 and 2 <= m <= 32:
        if role == "gate_up":
            width = 128 if m <= 16 else 256
            step, pieces = 16384 // width, 2
        elif role == "down":
            width, step, pieces = 256, 64, 4
    # Keep one weight tile per output stripe across the whole decode batch.
    if full_rows == 1 and 16 < m <= 32:
        tile_m = 32
    if full_rows == 1 and m > 32:
        # All verified rows share the ordinary decode column-wise K order.
        # Reuse each NZ weight tile across a larger block of causal rows.
        tile_m = 64 if m <= 64 else 128
        width, step, pieces = 128, 128, 1
    # Reuse the wide panel's fixed L0 handoff for grouped Q. Adjacent
    # columns may share A only within a common native reduction stripe.
    # Keep 128 complete rows and two 256-deep L1 prefetch slots.
    wide_q = (grouped and role == "q" and k % 256 == 0 and n % 256 == 0
              and all(chunk % 128 == offset % 128 == 0 for chunk, _, offset in layout)
              and all(spec is None or (spec[2] % 256 == 0 and spec[1] % (256 if spec[0] == "column" else 128) == 0)
                      for spec in specs))
    if wide or wide_q:
        tile_m, width, step, pieces = 128, 256, 64, 4
    slab = step * pieces
    for (size, spec) in zip(parts * len(layout), specs):
        width = math.gcd(width, size)
        if spec and spec[0] == "column":
            width = math.gcd(width, spec[1])
    for row_spec in specs:
        if row_spec and row_spec[0] == "row":
            tile_m = math.gcd(tile_m, row_spec[1])
            for _, _, offset in layout:
                if offset:
                    tile_m = max(16, math.gcd(tile_m, offset))
    if (role == "kv" and all(chunk % 128 == offset % 128 == 0 for chunk, _, offset in layout)
            and any(spec and spec[0] == "row" for spec in specs)
            and all(spec is None or (spec[0] == "row" and spec[1] % 16 == 0 and k % spec[2] == 0) for spec in specs)):
        # K and V have the same row stripes. Cut only at reduction boundaries,
        # so a 224-row stripe can use a 128-row tile followed by a 96-row tile.
        bands = []
        base = 0
        for chunk, logical, offset in layout:
            spec = reduction_order(logical, 1024, k)
            row = 0
            while row < chunk:
                live = min(128, chunk - row)
                first, signed = 0, 128
                if spec:
                    _, span, unit, shift, stripes = spec
                    stripe, inside = divmod(row + offset, span)
                    if stripe < stripes:
                        live = min(live, span - inside)
                        first = (stripe // 2 * shift - stripe % 2 * unit) % k
                        signed = -unit if stripe % 2 else 128
                bands.append((first, signed, base + row, live))
                row += live
            base += chunk
        return torch.tensor(bands, dtype=torch.int32, device=device), 128, 128, 128, 1
    metadata = []
    job = 0
    begin = 0
    for row in range(0, m, tile_m):
        if row >= begin + layout[job][0]:
            begin += layout[job][0]
            job += 1
        local_offset = layout[job][2] + row - begin
        for i, size in enumerate(parts):
            spec = specs[job * len(parts) + i]
            for col in range(0, size, width):
                first, signed_unit = 0, slab
                if spec:
                    axis, span, unit, shift, stripes = spec
                    stripe = (local_offset if axis == "row" else col) // span
                    if stripe < stripes:
                        first = ((stripe // 2 * (shift // unit) - stripe % 2) % ((k + unit - 1) // unit)) * unit
                        signed_unit = -unit if stripe % 2 else slab
                metadata.extend((first, signed_unit))
    return torch.tensor(metadata, dtype=torch.int32, device=device), tile_m, width, step, pieces


@lru_cache(maxsize=16)
def short_order_schedule(m, role, device):
    k, n, first, end = (5120, 34816, 3584, 10752) if role == "gate_up" else (17408, 5120, 1024, 4096)
    full, tm, width, step, pieces = schedule(1024, role, k, n, 1024, 0, device, wide=True)
    subset = full.view(1024 // tm, n // width, 2)[:, first // width:end // width].repeat(m // 1024, 1, 1).contiguous()
    return subset, tm, width, step, pieces


def short_gate_bands(x, weight, result, output_nz):
    m, k = x.shape
    n = weight.shape[0]
    md, tm, width, step, pieces = short_order_schedule(m, "gate_up", x.device)
    for offset in (3584, 20992):
        launch(ordered_kernel,
               md.numel() // 2, x.device, x, weight[offset:offset + 7168],
               result.view(-1)[offset * m if output_nz else offset:], md, m, 7168, k, tm, width, step, 512, pieces,
               True, n, output_nz)


def project(x, weight, panel, role, full_rows, row_offset, *, packed_input=False, output_nz=False):
    m, k = x.shape
    n = weight.shape[0]
    if x.dtype != torch.bfloat16 or weight.dtype != x.dtype or weight.shape[1] != k:
        raise ValueError("Invalid BF16 projection inputs")
    regular = (all(chunk == 1024 and length in (1024, 4096) for chunk, length, _ in full_rows) if isinstance(
        full_rows, tuple) else m == 1024 and full_rows in (1024, 4096) and row_offset % 1024 == 0)
    if (regular and role == "o") or (role in ("qkv", "o") and natural_panels(m, full_rows)):
        result = x.new_empty((m, n))
        panel_columns(x, weight, result, panel, n // 512, input_nz=packed_input)
        return result
    if (regular and role == "gate_up" and packed_input
            and (all(length == 1024
                     for _, length, _ in full_rows) if isinstance(full_rows, tuple) else full_rows == 1024)):
        result = x.new_empty((m, n))
        panel_columns(x, weight, result, panel, 40, input_nz=True, output_nz=output_nz, column_map=1)
        short_gate_bands(x, weight, result, output_nz)
        return result
    if regular and role == "down" and packed_input:
        result = x.new_empty((m, n))
        panel_columns(x, weight, result, panel, 4, input_nz=True, column_map=2)
        md, tm, width, step, pieces = short_order_schedule(m, "down", x.device)
        launch(ordered_kernel,
               md.numel() // 2, x.device, x, weight[1024:4096],
               result.view(-1)[1024:], md, m, 3072, k, tm, width, step, 512, pieces, True, n)
        return result
    if role == "qkv" and (isinstance(full_rows, tuple)
                          or full_rows in (1024, 4096) and m == 1024 and row_offset % 1024 == 0):
        result = x.new_empty((m, n))
        for kind, offset, columns in (("q", 0, 5120), ("kv", 5120, 2048)):
            if kind == "q" and (regular or
                                (m % 256 == 0 and isinstance(full_rows, tuple)
                                 and all(reduction_order(length, 5120, k) is None for _, length, _ in full_rows))):
                panel_columns(x, weight, result, 512, 10, input_nz=packed_input)
                continue
            sizes = (length for _, length, _ in full_rows) if isinstance(full_rows, tuple) else (full_rows, )
            # The K and V projections each have 1024 outputs in the joined weight panel.
            logical_columns = 1024 if kind == "kv" else columns
            ragged = any(k % spec[2] for length in sizes if (spec := reduction_order(length, logical_columns, k)))
            meta, tm, width, step, pieces = schedule(m, kind, k, columns, full_rows, row_offset, x.device)
            bands = meta.ndim == 2
            blocks = meta.shape[0] * (columns // width) if bands else meta.numel() // 2
            launch(ordered_kernel, blocks, x.device, x, weight[offset:offset + columns],
                   result.view(-1)[offset:], meta, m, columns, k, tm, width, step, panel, pieces, packed_input, n,
                   False, ragged, False, bands)
        return result
    metadata, tile_m, width, step, pieces = schedule(m, role, k, n, full_rows, row_offset, x.device)
    parts = (5120, 1024) if role == "qkv" else (17408, ) if role == "gate_up" else (n, )
    sizes = [length for _, length, _ in full_rows] if isinstance(full_rows, tuple) else [full_rows]
    ragged = any(k % spec[2] for length in sizes for size in parts if (spec := reduction_order(length, size, k)))
    issued = m
    if m % tile_m and (m >= 128 or full_rows == 1 and m > 32):
        # Complete the final M tile in the source. Only logical rows go on to attention and KV writes.
        issued = (m + tile_m - 1) // tile_m * tile_m
        padded = x.new_empty((issued, k))
        source = x.view(k // 16, m, 16) if packed_input else x.view(1, m, k)
        target = padded.view(source.shape[0], issued, source.shape[2])
        target[:, :m].copy_(source)
        target[:, m:].zero_()
        x = padded
    result = x.new_empty((issued, n))
    launch(ordered_kernel,
           metadata.numel() // 2, x.device, x, weight, result, metadata, issued, n, k, tile_m, width, step, panel,
           pieces, packed_input, 0, False, ragged)
    return result[:m] if issued != m else result
