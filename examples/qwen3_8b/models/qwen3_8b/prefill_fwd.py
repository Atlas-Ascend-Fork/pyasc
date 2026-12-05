# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Independent packed Qwen3 forward using persistent page-major caches."""

import torch
from asc.runtime.launcher import torch_npu_launch_batch

from kernels.activation.fused_swiglu import fused_swiglu
from kernels.attention.cube_prefill import attend_packed_heads, cube_prefill
from kernels.attention.decode_paged_attn import paged_attention
from kernels.embedding import embedding
from kernels.gemm.decode_gemv import decode_matmul
from kernels.gemm.prefill_matmul import prefill_matmul
from kernels.norm_rope.fused_add_rmsnorm import fused_add_rmsnorm, supports_packed_norm
from kernels.norm_rope.fused_qknorm_rope_kv import prepare_qkv
from .decode_fwd import decode_attention


def prefill_chunk(packed, qw, kw, rope, positions, slots, key, value, block_table, count, prefix, output=None):
    """Forward equal-length chunks for adjacent requests, with their actual page tables."""
    if prefix >= 0 and prefix % 64 == 0 and count % 64 == 0 and count <= 8192:
        heads = prepare_qkv(packed, qw, kw, rope, positions, slots, key, value, dense_rows=count, query_only=prefix > 0)
        if prefix == 0:
            return attend_packed_heads(*heads, count, output=output)
        return cube_prefill(heads, key, value, block_table, prefix, output=output, packed_query=True)
    query = prepare_qkv(packed, qw, kw, rope, positions, slots, key, value)
    return cube_prefill(query, key, value, block_table, prefix, output=output)


def feed_forward(x, gate_up, down, *, nz, packed_input=False, panel_gate=False):
    from kernels.gemm.panel_projection import serving_projection
    rows = x.size(0)
    if rows < 128 or not nz:
        multiply = decode_matmul if 0 < rows <= 64 else prefill_matmul
        gates = serving_projection(x, gate_up) if panel_gate else multiply(x, gate_up, nz=nz)
        return multiply(fused_swiglu(gates), down, nz=nz)
    padding = -rows % 16
    if padding:
        x = torch.nn.functional.pad(x, (0, 0, 0, padding))
    if panel_gate:
        gates = serving_projection(x, gate_up, packed_input=packed_input, packed_output=True)
    else:
        gates = prefill_matmul(x, gate_up, nz=True, packed_input=packed_input, packed_output=True)
    activation = fused_swiglu(gates, packed=True)
    return prefill_matmul(activation, down, nz=True, packed_input=True)[:rows]


class Qwen3Forward:

    def __init__(self, weights, pages, page_size, context):
        self.weights = weights
        device = weights.embedding.device
        self.table = weights.config.rotary_table(context, device)
        layout = (8, 8, 128, 16) if page_size == 128 else (page_size, 8, 128)
        self.caches = [torch.empty((2, pages, *layout), device=device, dtype=torch.bfloat16) for _ in weights.layers]

    @torch.inference_mode()
    def forward(self, tokens, positions, slots, block_table, owners, *, splits, logit_rows=None, chunks=None):
        """Metadata is packed in token order. Slots refer to unique physical cache positions."""
        with torch_npu_launch_batch(synchronize=False):
            return self._forward(tokens, positions, slots, block_table, owners, splits, logit_rows, chunks)

    def _forward(self, tokens, positions, slots, block_table, owners, splits, logit_rows, chunks):
        x = embedding(self.weights.embedding, tokens)
        project = decode_matmul if splits > 1 and 0 < len(tokens) <= 64 else prefill_matmul
        nz = self.weights.nz
        packed_norm = nz and supports_packed_norm(len(tokens))
        residual = torch.zeros_like(x)
        ends = positions + 1
        for w, (key, value) in zip(self.weights.layers, self.caches):
            x, residual = fused_add_rmsnorm(x, residual, w.input_norm, packed_output=packed_norm)
            qkv = prefill_matmul(x, w.qkv, nz=True, packed_input=True) if packed_norm else project(x, w.qkv, nz=nz)
            if chunks:
                attn = torch.empty_like(x)
                for rows, pages, count, prefix in chunks:
                    prefill_chunk(qkv[rows], w.q_norm, w.k_norm, self.table, positions[rows], slots[rows], key, value,
                                  pages, count, prefix, output=attn[rows])
            else:
                q = prepare_qkv(qkv, w.q_norm, w.k_norm, self.table, positions, slots, key, value)
                if splits > 1 or key.ndim == 5:
                    attn = decode_attention(q, key, value, block_table, owners, ends)
                else:
                    attn = paged_attention(q, key, value, block_table, owners, ends, splits)
            x = project(attn.flatten(1), w.output, nz=nz)
            x, residual = fused_add_rmsnorm(x, residual, w.post_norm, packed_output=packed_norm)
            x = feed_forward(x, w.gate_up, w.down, nz=nz, packed_input=packed_norm)
        x, _ = fused_add_rmsnorm(x, residual, self.weights.norm)
        if logit_rows is not None:
            x = x.index_select(0, logit_rows)
        return project(x.contiguous(), self.weights.lm_head, nz=nz)

    def prefill(self, tokens, positions, slots, block_table, owners, logit_rows=None, *, request_lengths=None):
        """Pass scheduled contiguous request lengths in page-table order to use Cube prefill."""
        chunks = []
        if request_lengths is None and len(block_table) == 1 and len(tokens) >= 32:
            request_lengths = (len(tokens), )
        if request_lengths is not None:
            lengths = tuple(request_lengths)
            if (len(lengths) != len(block_table) or any(n <= 0 for n in lengths) or sum(lengths) != len(tokens)):
                raise ValueError("Expected one positive query length per request covering all packed tokens")
            # Read scheduler metadata once for all layers. Arbitrarily packed
            # positions and non-writing slots continue through paged attention.
            cache = self.caches[0]
            if min(lengths) >= 32 and (cache.ndim == 6 or cache.shape[2] % 16 == 0):
                pos, ids, physical = positions.tolist(), owners.tolist(), slots.tolist()
                start = 0
                for row, count in enumerate(lengths):
                    end = start + count
                    prefix = pos[start]
                    if (prefix < 0 or ids[start:end] != [row] * count or min(physical[start:end]) < 0
                            or pos[start:end] != list(range(prefix, prefix + count))):
                        chunks.clear()
                        break
                    chunks.append((slice(start, end), block_table[row:row + 1], count, prefix))
                    start = end
        return self.forward(tokens, positions, slots, block_table, owners, splits=1, logit_rows=logit_rows,
                            chunks=chunks)

    def decode(self, tokens, positions, slots, block_table, owners):
        return self.forward(tokens, positions, slots, block_table, owners, splits=4)
