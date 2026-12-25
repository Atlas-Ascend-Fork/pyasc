# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Qwen3-8B projections with explicit Cube instructions."""

import os

from kernels import p6
from kernels.attention import PREFILL_ATTN

from .decode_gemv import decode_matmul
from .direct_prefill import O_NZ_DEPTH, PANEL_SHAPES, PREFILL_GEMM, o_prefill, optimized_rows
from .macro import macro
from .pack_cube import pack_zz
from .raw_decode import direct
from .raw_prefill_mm import prefill_projection
from .tile_plans import MACRO_RULES, PLANS
from .verify_plan import SHAPES, verify_rows

_subtile = os.environ.get("PYASC_FFN_L0_SUBTILE_PIPE", "0")
if _subtile not in ("0", "1"):
    raise ValueError("PYASC_FFN_L0_SUBTILE_PIPE must be 0 or 1")
FFN_L0_SUBTILE_PIPE = int(_subtile)


def weight_panel(outputs, inputs):
    if not FFN_L0_SUBTILE_PIPE and (outputs, inputs) in PANEL_SHAPES:
        return 256
    return PLANS[outputs, inputs][0]


def uses_direct_prefill(rows):
    if rows in (64, 96) and verify_rows.get() == rows:
        # Explicit P8 "all" control uses K128 and ND for these buckets.
        return False
    return not FFN_L0_SUBTILE_PIPE and optimized_rows(rows) and (rows >= 128 or PREFILL_GEMM != "baseline")


def uses_nz_attention(rows):
    # Only the original dense epilogue can publish full NZ. Paged KV and
    # the layout of the attention output are independent.
    return (PREFILL_ATTN == "baseline" and PREFILL_GEMM == "opt" and not FFN_L0_SUBTILE_PIPE and rows in O_NZ_DEPTH)


def serving_linear(x, weight, *, panel_input=False, packed_input=False, packed_output=False):
    """Select the verifier only for its exact producers and panel-256 checkpoint."""
    rows = len(x)
    if (rows and verify_rows.get() == rows and not FFN_L0_SUBTILE_PIPE and tuple(weight.shape) in SHAPES.values()
            and not packed_input):
        from .verify_hbm_opt import verify_hbm

        if not panel_input and rows >= 128 and tuple(weight.shape) == SHAPES["o"]:
            # P5 always publishes token-major ND. The K64 panel format is
            # private to the projection, just as for P0's 192/256 buckets.
            from .pack_activation_panels import pack_activation_panels

            x = pack_activation_panels(x.contiguous())
            panel_input = True
        return verify_hbm(x, weight, panel_input=panel_input, packed_output=packed_output)
    if panel_input:
        from .direct_prefill import direct_prefill

        return direct_prefill(x, weight, packed_output=packed_output)
    return projection(x, weight, packed_input=packed_input, packed_output=packed_output)


def projection(x, weight, *, packed_input=False, packed_output=False, one_row_partitions=False):
    rows, inputs = x.shape
    outputs, weight_inputs = weight.shape
    if inputs != weight_inputs:
        raise ValueError("The input width must match the packed checkpoint weight")
    if not rows:
        return x.new_empty((0, outputs))
    if (packed_input or packed_output) and rows % 16:
        raise ValueError("NZ activations require a multiple of 16 rows")
    # Qwen3-8B lm_head (151936x4096): lm_head_opt handles >= 64 rows.
    if p6.HEAD and rows >= 64 and (outputs, inputs) == (151936, 4096) and not (packed_input or packed_output):
        from .lm_head_opt import lm_head_opt

        return lm_head_opt(x, weight)
    _, narrow, batched, prefill = PLANS[outputs, inputs]
    panel = weight_panel(outputs, inputs)
    if packed_input and not packed_output and (outputs, inputs) == (4096, 4096) and uses_nz_attention(rows):
        from .prefill_opt import l1_nd_pingpong

        return l1_nd_pingpong(x, weight, input_layout="nz", k_l1=O_NZ_DEPTH[rows])
    if panel == 256 and uses_direct_prefill(rows) and packed_input and PREFILL_GEMM in ("a", "c_panel"):
        # packed_input here means full NZ, never the K64 panels of direct_prefill.
        from .prefill_opt import a2_prefill, l1_nd_pingpong

        kernel = a2_prefill if PREFILL_GEMM == "a" else l1_nd_pingpong
        return kernel(x, weight, input_layout="nz", packed_output=packed_output)
    if (outputs, inputs) == (4096, 4096) and uses_direct_prefill(rows) and not (packed_input or packed_output):
        return o_prefill(x, weight)
    # Small-batch decode (<= 32 rows): narrow plan for <= 4 rows, batched for 5..32.
    if rows <= 32 and not (packed_input or packed_output):
        kernel, width, step = narrow if one_row_partitions or rows <= 4 else batched
        if panel and kernel == "nz_decode":
            # MLP down (K=12288) keeps 4-way split-K partials for < 8 rows; else 256x64 (32 KiB L0B).
            if inputs == 12288 and rows < 8:
                from .decode_gemv import panel_down_partitions
                return panel_down_partitions(x, weight)
            return direct(x.contiguous(), weight, outputs, 256, 64, True, panel)
        if kernel == "nz_decode":
            # The O and down shapes select small_nz_matmul for all 1..32 rows.
            return decode_matmul(x, weight, nz=True)
        return direct(x.contiguous(), weight, outputs, width, step, bool(panel), panel)
    # Opt-in K128 FFN subtile path for 16-aligned rows in [1552, 4640] (gate+up and down).
    if FFN_L0_SUBTILE_PIPE and 1552 <= rows <= 4640 and rows % 16 == 0:
        if (outputs, inputs) in ((24576, 4096), (4096, 12288)):
            from .ffn_subtile import subtile_projection

            gate = outputs == 24576
            activation = pack_zz(x, packed_input) if gate else x
            return subtile_projection(activation, weight, gate=gate, packed_input=packed_input,
                                      packed_output=packed_output)
    if rows >= 128 and rows % 16 == 0:
        # Map row count to the 1024 (<= 1536) or 4096 (> 1536) MACRO_RULES bucket.
        shape = outputs, inputs, 1024 if rows <= 1536 else 4096
        rule = MACRO_RULES.get(shape)
        if rule is not None:
            tm, width, step, group, zz = rule
            activation = pack_zz(x, packed_input) if zz else x
            return macro(activation, weight, panel, tm, width, step, packed_input, packed_output, group, zz)
    tm, width, step = prefill
    if 32 < rows <= 128:
        tm = min(tm, (rows + 15) // 16 * 16)
    # 65535 is the uint16 grid block limit; split M on whole tm tiles when exceeded.
    row_limit = 65535 // (outputs // width) * tm
    if rows > row_limit:
        if packed_input or packed_output:
            raise ValueError("Packed projection exceeds the supported serving token budget")
        import torch

        return torch.cat([projection(chunk, weight) for chunk in x.split(row_limit)], dim=0)
    return prefill_projection(x, weight, panel, tm, width, step, packed_input, packed_output)
