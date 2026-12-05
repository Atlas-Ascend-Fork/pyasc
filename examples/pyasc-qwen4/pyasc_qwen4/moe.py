# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Single-card BF16 expert dispatch shared by standalone and paged inference."""

import torch

from .projection import projection
from .expert_dispatch import packed_routes, reduce_routes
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
    packed, groups, offsets = packed_routes(hidden_states, top_k_index, len(gate_up_weight))
    gate, up = _grouped_linear(packed, gate_up_weight, groups).chunk(2, dim=-1)
    result = _grouped_linear(swiglu(gate, up), down_weight, groups)
    return reduce_routes(result, offsets, top_k_index, top_k_weights)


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
