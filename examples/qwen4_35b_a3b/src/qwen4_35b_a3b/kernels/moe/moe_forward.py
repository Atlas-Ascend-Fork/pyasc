# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Single-card Qwen4 expert forward shared by offline and scheduled token batches."""

import torch

from .decode_experts import grouped_decode
from .expert_gemv import expert_routes
from .expert_router import select_experts
from .routed_combine import combine_assignments
from .routed_dispatch import dispatch
from ..linear.routed_projection import project_grouped, project_shared
from .swiglu import swiglu


def run_routed(hidden_states, ids, weights, gate_up, down, shared=None, gate_logits=None, *, out=None):
    tokens = hidden_states.size(0)
    if tokens <= 8:
        packed = expert_routes(hidden_states.contiguous(), gate_up, ids, 8)
        gate, up = packed.chunk(2, dim=-1)
        result = expert_routes(swiglu(gate, up), down, ids, 1)
        return combine_assignments(result, weights, ids, shared=shared, gate=gate_logits, out=out)

    rows, inverse, ends = dispatch(hidden_states.contiguous(), ids)
    packed = project_grouped(rows, gate_up, ends, 2)
    gate, up = packed.chunk(2, dim=-1)
    result = project_grouped(swiglu(gate, up), down, ends, 1 if tokens >= 4096 else 4)
    return combine_assignments(result, weights, ids, inverse, shared, gate_logits, out=out)


def _moe_rows(x, packed_input, shared_down, expert_gate_up, expert_down, normalize, out=None, *, group_small=False):
    projected = project_shared(x, packed_input)
    weights, ids = select_experts(projected[:, 1024:1280], normalize)
    if (2 if group_small else 4) <= len(x) <= 64:
        return grouped_decode(x, ids, weights, expert_gate_up, expert_down, shared_down, projected, out)
    if len(x) <= 8:
        gate, up = expert_routes(x, expert_gate_up, ids, 8).chunk(2, dim=-1)
        active = swiglu(gate, up, shared=projected)
        rows = expert_routes(active, expert_down, ids, 1, shared=shared_down)
        return combine_assignments(rows[:ids.numel()], weights, ids, shared=rows[ids.numel():],
                                   gate=projected[:, 1280:], out=out)
    shared = project_shared(swiglu(projected[:, :512], projected[:, 512:1024]), shared_down)
    return run_routed(x, ids, weights, expert_gate_up, expert_down, shared, projected[:, 1280:], out=out)


def moe_forward(hidden_states, packed_input, shared_down, expert_gate_up, expert_down, normalize, *, group_small=False):
    x = hidden_states.reshape(-1, 2048).contiguous()
    if not x.size(0):
        return torch.empty_like(hidden_states)
    if len(x) <= 8192:
        result = _moe_rows(x, packed_input, shared_down, expert_gate_up, expert_down, normalize,
                           group_small=group_small)
    else:
        result = torch.empty_like(x)
        for start in range(0, len(x), 8192):
            rows = slice(start, start + 8192)
            _moe_rows(x[rows], packed_input, shared_down, expert_gate_up, expert_down, normalize, out=result[rows])
    return result.reshape_as(hidden_states)
