# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Single-card BF16 expert dispatch shared by standalone and paged inference."""

import torch

from .projection import projection
from .router import route
from .swiglu import swiglu


def _grouped_linear(x, weights, groups):
    # Input rows are sorted by expert. Empty experts have no projection to launch.
    parts = []
    start = 0
    for expert, count in groups:
        parts.append(projection(x.narrow(0, start, count), weights[expert]))
        start += count
    return torch.cat(parts, dim=0) if parts else x.new_empty((0, weights.size(1)))


def routed_experts(hidden_states, top_k_index, top_k_weights, gate_up_weight, down_weight):
    # Sort the flattened (token, route) assignments once for both projections.
    indices = top_k_index.reshape(-1)
    sorted_ids, order = indices.sort(stable=True)
    ids, counts = torch.unique_consecutive(sorted_ids, return_counts=True)
    groups = torch.stack((ids, counts), dim=1).tolist()
    tokens = torch.div(order, top_k_index.size(1), rounding_mode="floor")
    packed = _grouped_linear(hidden_states.index_select(0, tokens), gate_up_weight, groups)
    gate, up = packed.chunk(2, dim=-1)
    result = _grouped_linear(swiglu(gate, up), down_weight, groups)
    weighted = result * top_k_weights.reshape(-1).index_select(0, order).unsqueeze(1)
    # The eager model accumulates BF16 contributions in ascending expert order.
    # A single FP32 sum changes later routing decisions at near-tied logits.
    restored = torch.empty_like(weighted)
    restored.index_copy_(0, order, weighted)
    restored = restored.view(*top_k_index.shape, hidden_states.size(-1))
    expert_order = top_k_index.argsort(dim=1).unsqueeze(-1).expand_as(restored)
    contributions = restored.gather(1, expert_order)
    output = contributions[:, 0]
    for slot in range(1, contributions.size(1)):
        output = output + contributions[:, slot]
    return output


def paged_moe(self, hidden_states):
    _, scores, indices = route(hidden_states, self.gate.weight, self.pyasc_normalize_routes)
    # The unquantized Ascend loader stores the two matrices as [expert,K,N].
    weights = self.experts.routed_experts
    output = routed_experts(hidden_states, indices, scores, weights.w13_weight.transpose(1, 2),
                            weights.w2_weight.transpose(1, 2))
    shared = self.shared_expert
    gate, up = projection(hidden_states, shared.gate_up_proj.weight).chunk(2, -1)
    shared_output = projection(swiglu(gate, up), shared.down_proj.weight)
    return output + shared_output * projection(hidden_states, self.shared_expert_gate.weight).sigmoid()
