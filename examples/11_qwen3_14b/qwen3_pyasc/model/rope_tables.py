# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Prepare input-independent FP32 RoPE constants before model execution."""
import torch


def prepare_rope_tables(config, max_context, device, *, numerics='native'):
    if numerics not in ('native', 'hf'):
        raise ValueError('RoPE numerical mode must be native or hf')
    powers = torch.arange(0, config.head_dim, 2, dtype=torch.float32) / config.head_dim
    if numerics == 'hf':
        # Match Qwen3RotaryEmbedding.compute_default_rope_parameters exactly.
        # Negative exponentiation is not FP32-equivalent to this reciprocal.
        inverse = 1.0 / (config.rope_theta**powers)
    else:
        inverse = config.rope_theta**(-powers)
    if numerics == 'hf' and torch.device(device).type == 'npu':
        from qwen3_pyasc.kernels.norm_rope.rope_tables_npu import prepare_hf_tables_npu
        return prepare_hf_tables_npu(inverse, max_context, device)
    angles = torch.outer(torch.arange(max_context, dtype=torch.float32), inverse)
    cos = torch.cat((angles.cos(), angles.cos()), -1).to(device)
    sin = torch.cat((angles.sin(), angles.sin()), -1).to(device)
    return cos, sin
