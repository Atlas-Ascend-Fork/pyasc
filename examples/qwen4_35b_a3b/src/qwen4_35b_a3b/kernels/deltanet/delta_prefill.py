# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Qwen4 DeltaNet chunk scan with a shared triangular solve for values and keys."""

import torch
from .chunk_qk import pack_qk
from .chunk_layout import pack_gates, unpack_scan
from .chunk_operands import chunk_rates, scale_operands
from .chunk_scan import gram_products, scan
from .relative_decay import scale_pair
from .triangular import chunk_forward as reference_chunk
from .triangular import solve


def chunk_forward(self, query, key, value, g, beta, chunk_size=64, initial_state=None, output_final_state=False,
                  use_qk_l2norm_in_kernel=False, pyasc_out=None, **kwargs):
    batch, length = query.shape[:2]
    # Cube offsets are signed int32 element offsets. Each vector grid uses four blocks per value head.
    systems = batch * 32 * ((length + 63) // 64)
    if (chunk_size != 64 or not 0 < batch <= 511 or systems > (1 << 31) // 8192 or not length
            or query.device.type != "npu" or query.dtype != torch.bfloat16 or key.device != query.device
            or key.dtype != query.dtype or value.dtype != torch.bfloat16 or beta.dtype != torch.bfloat16
            or g.dtype != torch.float32 or query.shape != key.shape or query.shape[2:] != (16, 128)
            or value.shape != (batch, length, 32, 128) or g.shape != beta.shape or g.shape != value.shape[:-1]
            or kwargs.get("cu_seqlens") is not None):
        y, state = reference_chunk(self, query, key, value, g, beta, chunk_size=chunk_size, initial_state=initial_state,
                                   output_final_state=output_final_state,
                                   use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, **kwargs)
        if pyasc_out is not None:
            y = pyasc_out.copy_(y)
        return y, state

    q, k = pack_qk(query, key, use_qk_l2norm_in_kernel, pad_to_chunk=True)
    q, k = (t.view(batch, 32, -1, 64, 128) for t in (q, k))
    beta, decay = pack_gates(beta, g)
    cumulative, token_decay, tail_decay, chunk_decay = chunk_rates(decay)
    k_beta, v_beta, decayed_input, q_scan, k_scan = scale_operands(q, k, value, beta, token_decay, tail_decay)
    system, attention = gram_products(q, k, k_beta)
    system, attention = scale_pair(system, attention, cumulative, transpose_system=True)
    values, decayed_keys = solve(system, v_beta, decayed_input)

    # Scan in time order. The two solved tensors share a coefficient matrix,
    # while the incoming state for each chunk depends on the preceding chunk.
    output, state = scan(q_scan, k_scan, attention, decayed_keys, values, chunk_decay, initial_state,
                         inplace=kwargs.get("pyasc_inplace_state", False))
    return unpack_scan(output, length, pyasc_out), state if output_final_state else None
