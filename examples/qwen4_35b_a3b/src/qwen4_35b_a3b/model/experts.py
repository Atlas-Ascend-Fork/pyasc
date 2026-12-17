# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Qwen4 MoE inference with direct and expert-grouped PyAsc Cube projections."""

from types import MethodType

import torch
import torch_npu

from qwen4_35b_a3b.kernels.moe.moe_forward import moe_forward, run_routed
from qwen4_35b_a3b.kernels.moe.routed_combine import combine_routed
from qwen4_35b_a3b.kernels.moe.swiglu import swiglu


def _grouped_linear(x, weights, counts):
    return torch_npu.npu_grouped_matmul(
        [x],
        [weights.transpose(1, 2)],
        group_list=counts,
        split_item=3,
        group_type=0,
        group_list_type=1,
    )[0]


def routed_forward(self, hidden_states, top_k_index, top_k_weights):
    tokens, width = hidden_states.shape
    if (not tokens or self.num_experts != 256 or width != 2048 or top_k_index.shape != (tokens, 8)
            or top_k_index.dtype != torch.int64 or hidden_states.dtype != torch.bfloat16
            or top_k_weights.dtype != torch.bfloat16):
        return _packed_forward(self, hidden_states, top_k_index, top_k_weights)

    # Bound temporary packed activations and grid size. Tokens have independent expert assignments.
    if tokens > 8192:
        return torch.cat([
            routed_forward(self, x, ids, p) for x, ids, p in zip(hidden_states.split(8192), top_k_index.split(8192),
                                                                 top_k_weights.split(8192), strict=True)
        ])

    return run_routed(hidden_states, top_k_index.contiguous(), top_k_weights.contiguous(), self.gate_up_proj,
                      self.down_proj)


def _packed_forward(self, hidden_states, top_k_index, top_k_weights):
    # The routing op packs all token/slot assignments in expert order. Its
    # index maps packed rows to slots for one token, and slots to packed rows otherwise.
    rows, order, counts, _ = torch_npu.npu_moe_init_routing_v2(
        hidden_states,
        top_k_index.int(),
        active_num=top_k_index.numel(),
        expert_num=self.num_experts,
        active_expert_range=[0, self.num_experts],
        expert_tokens_num_type=1,
        expert_tokens_num_flag=True,
        row_idx_type=int(hidden_states.size(0) == 1),
    )
    packed = _grouped_linear(rows, self.gate_up_proj, counts)
    gate, up = packed.chunk(2, dim=-1)
    result = _grouped_linear(swiglu(gate, up), self.down_proj, counts)
    return combine_routed(result, top_k_weights, order, top_k_index)


def shared_forward(self, x):
    gate, up = torch.nn.functional.linear(x, self.pyasc_gate_up).chunk(2, dim=-1)
    return self.down_proj(swiglu(gate, up))


def block_forward(self, hidden_states):
    return moe_forward(hidden_states, self.pyasc_input_weight, self.shared_expert.down_proj.weight,
                       self.experts.gate_up_proj, self.experts.down_proj, self.gate.norm_topk_prob)


def install_experts(block):
    shared = block.shared_expert
    # Pack [shared_gate(512), shared_up(512), router_gate(256), shared_expert_gate(1)] = 1281 rows,
    # zero-padded to 1296 (next multiple of 16 for Cube alignment).
    packed = shared.gate_proj.weight.new_zeros((1296, 2048))
    params = (shared.gate_proj.weight, shared.up_proj.weight, block.gate.weight, block.shared_expert_gate.weight)
    with torch.no_grad():
        start = 0
        for param in params:
            view = packed[start:start + len(param)]
            view.copy_(param)
            param.data = view
            start += len(param)
    block.register_buffer("pyasc_input_weight", packed, persistent=False)
    shared.register_buffer("pyasc_gate_up", packed[:1024], persistent=False)
    block.experts.forward = MethodType(routed_forward, block.experts)
    shared.forward = MethodType(shared_forward, shared)
    block.forward = MethodType(block_forward, block)
