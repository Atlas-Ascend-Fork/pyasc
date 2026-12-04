# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Explicit CPU numeric reference for the paged ABI; never a device fallback."""

import math

import torch

from qwen3_pyasc.adapters.ops import TorchOps


class TorchPagedOps:
    norm = staticmethod(TorchOps.rmsnorm)

    @staticmethod
    def head_norm(x, gamma, eps):
        inverse = torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
        return (x * gamma) * inverse

    @staticmethod
    def final_norm(x, gamma, eps, mode):
        return TorchOps.rmsnorm(x, gamma, eps)

    @staticmethod
    def swiglu(gate, up):
        return (gate * (torch.ones_like(gate) / (1 + (-gate).exp()))) * up

    @staticmethod
    def columns(x, start, width):
        return x[:, start:start + width].contiguous()

    @staticmethod
    def zeros(shape, dtype, device):
        return torch.zeros(shape, dtype=dtype, device=device)

    @staticmethod
    def cast_fp32(x):
        return x.float()

    @staticmethod
    def cast_bf16(x):
        return x.to(torch.bfloat16)

    @staticmethod
    def deferred(x, gamma, eps):
        inv = torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
        return (x * gamma).to(torch.bfloat16), inv.expand(-1, 8).contiguous()

    @staticmethod
    def scale(x, inv):
        return x * inv[:, :1]

    @staticmethod
    def add(a, b):
        return a + b

    @staticmethod
    def linear(x, weight, *, io=True):
        return x.float() @ (weight.float() if io else weight.float().T)

    @staticmethod
    def embedding(ids, weight, indices):
        return weight[ids[indices.long()].long()]

    @staticmethod
    def scatter(src, dst, src_indices, dst_indices):
        dst[dst_indices.long()] = src[src_indices.long()]
        return dst

    @staticmethod
    def copy(src, dst):
        dst.copy_(src)
        return dst

    @staticmethod
    def rope(x, cos, sin, positions):
        c, s = cos[positions.long(), None], sin[positions.long(), None]
        half = x.shape[-1] // 2
        rotate = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
        return (x * c + rotate * s).to(torch.bfloat16)

    @staticmethod
    def greedy(logits, real_vocab, output=None):
        if output is None:
            output = torch.empty((logits.shape[0], 8), dtype=torch.int32, device=logits.device)
        output.zero_()
        output[:, 0] = logits[:, :real_vocab].argmax(-1)
        return output

    @staticmethod
    def attention(q, k, v, k_cache, v_cache, table, slots, sequences, token_indices, *, precision_mode='prefill',
                  attention_tile=None):
        """Reference online attention with FP32 QK/PV and BF16 exponentials."""
        if attention_tile is None:
            attention_tile = 512 if precision_mode == 'decode' else 128
        t, qh, d = q.shape
        kvh, group = k.shape[1], qh // k.shape[1]
        flat_k = k_cache.view(-1, kvh, d)
        flat_v = v_cache.view(-1, kvh, d)
        for row, index in enumerate(token_indices.tolist()):
            slot = max(0, int(slots[index]))
            flat_k[slot], flat_v[slot] = k[row], v[row]
        out = torch.empty((t, qh, d), dtype=torch.bfloat16, device=q.device)
        for batch, start_row, count, absolute_start in sequences:
            end = absolute_start + count
            pos = torch.arange(absolute_start, end)
            for head in range(kvh):
                queries = q[start_row:start_row + count, head * group:(head + 1) * group]
                queries = queries.transpose(0, 1).reshape(group * count, d).float()
                m = torch.full((group * count, 1), -1e30)
                denominator = torch.zeros_like(m)
                o = torch.zeros((group * count, d))
                for page_start in range(0, end, attention_tile):
                    keys = torch.zeros(attention_tile, d)
                    values = torch.zeros_like(keys)
                    tile_end = min(end, page_start + attention_tile)
                    for logical in range(page_start // 128, (tile_end + 127) // 128):
                        physical = int(table[batch, logical])
                        lo, hi = max(page_start, logical * 128), min(tile_end, (logical + 1) * 128)
                        offset, copied_rows = lo % 128, hi - lo
                        keys[lo - page_start:hi - page_start] = k_cache[physical, offset:offset + copied_rows,
                                                                        head].float()
                        values[lo - page_start:hi - page_start] = v_cache[physical, offset:offset + copied_rows,
                                                                          head].float()
                    scores = queries @ keys.T
                    if precision_mode == 'prefill_golden':
                        scores = scores.to(torch.bfloat16).float()
                    scores = scores / math.sqrt(d)
                    allowed = torch.arange(page_start, page_start + attention_tile)[None] <= pos.repeat(group)[:, None]
                    scores = scores.masked_fill(~allowed, -1e30)
                    cur_m = scores.max(-1, keepdim=True).values
                    exp_fp32 = (scores - cur_m).exp().masked_fill(~allowed, 0)
                    probabilities = exp_fp32.to(torch.bfloat16).float()
                    cur_l = (probabilities if precision_mode != 'decode' else exp_fp32).sum(-1, keepdim=True)
                    cur_o = probabilities @ values
                    if precision_mode == 'prefill_golden':
                        cur_o = cur_o.to(torch.bfloat16).float()
                    next_m = torch.maximum(m, cur_m)
                    alpha, beta = (m - next_m).exp(), (cur_m - next_m).exp()
                    o = o * alpha + cur_o * beta
                    denominator = denominator * alpha + cur_l * beta
                    m = next_m
                normalized = o * denominator.reciprocal() if precision_mode == 'decode' else o / denominator
                result = normalized.to(torch.bfloat16).view(group, count, d).transpose(0, 1)
                out[start_row:start_row + count, head * group:(head + 1) * group] = result
        return out.view(t, qh * d)
