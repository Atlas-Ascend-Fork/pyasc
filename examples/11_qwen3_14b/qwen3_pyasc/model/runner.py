# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Single-request PyAsc runner and Torch reference."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

from qwen3_pyasc.adapters.ops import PyAscOps
from qwen3_pyasc.model.config import Qwen3Config
from qwen3_pyasc.model.scheduling import HF_MAX_CONTEXT
from qwen3_pyasc.model.weights import LayerWeights, ModelWeights


class Qwen3Runner:

    def __init__(self, config: Qwen3Config, weights: ModelWeights, ops: Any, max_context: int = 4096,
                 prefill_chunk: int = 128):
        config.validate()
        if not 1 <= max_context <= min(config.max_position_embeddings, 4096):
            raise ValueError("max_context must fit both max_position_embeddings and 4096")
        if prefill_chunk < 1:
            raise ValueError("prefill_chunk must be positive")
        if len(weights.layers) != config.num_hidden_layers:
            raise ValueError("layer count does not match config")
        self.config, self.weights, self.ops = config, weights, ops
        self.max_context, self.prefill_chunk = max_context, prefill_chunk
        self.device = weights.embedding.device
        self.length = 0
        self.group_size = config.num_attention_heads // config.num_key_value_heads
        # Build RoPE tables on the host.
        frequencies = torch.arange(0, config.head_dim, 2, dtype=torch.float32)
        inverse = config.rope_theta**(-frequencies / config.head_dim)
        angles = torch.outer(torch.arange(max_context, dtype=torch.float32), inverse)
        self.rope_cos = torch.cat((angles.cos(), angles.cos()), dim=-1).to(self.device)
        self.rope_sin = torch.cat((angles.sin(), angles.sin()), dim=-1).to(self.device)
        cache_shape = (1, config.num_key_value_heads, max_context, config.head_dim)
        self.k_cache = [torch.empty(cache_shape, dtype=torch.bfloat16, device=self.device) for _ in weights.layers]
        self.v_cache = [torch.empty_like(cache) for cache in self.k_cache]

    def _norm(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return self.ops.rmsnorm(x.float().contiguous(), weight, self.config.rms_norm_eps).to(torch.bfloat16)

    def _rope(self, x: torch.Tensor, start: int) -> torch.Tensor:
        count = x.shape[1]
        cos = self.rope_cos[start:start + count].view(1, count, 1, -1)
        sin = self.rope_sin[start:start + count].view(1, count, 1, -1)
        half = self.config.head_dim // 2
        rotated = torch.cat((-x.float()[..., half:], x.float()[..., :half]), dim=-1)
        return (x.float() * cos + rotated * sin).to(torch.bfloat16)

    def _attention(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, layer_index: int,
                   start: int) -> torch.Tensor:
        end = start + q.shape[1]
        self.k_cache[layer_index][:, :, start:end, :] = k.transpose(1, 2)
        self.v_cache[layer_index][:, :, start:end, :] = v.transpose(1, 2)
        keys = self.k_cache[layer_index][:, :, :end, :].repeat_interleave(self.group_size, dim=1)
        values = self.v_cache[layer_index][:, :, :end, :].repeat_interleave(self.group_size, dim=1)
        scores = torch.matmul(q.transpose(1, 2), keys.transpose(-2, -1)).float()
        scores *= 1.0 / math.sqrt(self.config.head_dim)
        if q.shape[1] > 1:
            query_positions = torch.arange(start, end, device=self.device)
            key_positions = torch.arange(end, device=self.device)
            scores.masked_fill_(key_positions[None, None, None, :] > query_positions[None, None, :, None],
                                torch.finfo(scores.dtype).min)
        probabilities = torch.softmax(scores, dim=-1).to(torch.bfloat16)
        attended = torch.matmul(probabilities, values)
        return attended.transpose(1, 2).reshape(1, q.shape[1], self.config.hidden_size)

    def _layer(self, x: torch.Tensor, layer: LayerWeights, layer_index: int, start: int) -> torch.Tensor:
        batch, tokens, _ = x.shape
        normalized = self._norm(x, layer.input_norm)
        q = F.linear(normalized, layer.q, layer.q_bias).view(batch, tokens, self.config.num_attention_heads,
                                                             self.config.head_dim)
        k = F.linear(normalized, layer.k, layer.k_bias).view(batch, tokens, self.config.num_key_value_heads,
                                                             self.config.head_dim)
        v = F.linear(normalized, layer.v, layer.v_bias).view(batch, tokens, self.config.num_key_value_heads,
                                                             self.config.head_dim)
        q = self._rope(self._norm(q, layer.q_norm), start)
        k = self._rope(self._norm(k, layer.k_norm), start)
        attended = self._attention(q, k, v, layer_index, start)
        residual = x + F.linear(attended, layer.o).float()
        mlp_input = self._norm(residual, layer.post_norm)
        gate = F.linear(mlp_input, layer.gate)
        up = F.linear(mlp_input, layer.up)
        activated = self.ops.swiglu(gate.float().contiguous(), up.float().contiguous()).to(torch.bfloat16)
        return residual + F.linear(activated, layer.down).float()

    def _embed(self, ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(ids.long(), self.weights.embedding).float()

    def _lm_head(self, hidden: torch.Tensor) -> torch.Tensor:
        normalized = self._norm(hidden[:, -1:, :], self.weights.final_norm)
        return F.linear(normalized, self.weights.lm_head).float()[:, -1, :]

    def _next_token(self, logits: torch.Tensor) -> int:
        return int(torch.argmax(logits, dim=-1).item())

    def _concat(self, pieces: list[torch.Tensor]) -> torch.Tensor:
        return torch.cat(pieces, dim=1)

    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor, start: int) -> torch.Tensor:
        """Append prompt/decode tokens and return logits for the last token."""
        if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] < 1:
            raise ValueError("input_ids must have shape [1, positive token count]")
        if input_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("input_ids must be integer token IDs")
        if input_ids.device != self.device:
            raise ValueError("input_ids and weights must be on the same device")
        if start != self.length or start + input_ids.shape[1] > self.max_context:
            raise ValueError("token positions must append contiguously within max_context")
        if any(token < 0 or token >= self.config.vocab_size for token in input_ids.cpu().reshape(-1).tolist()):
            raise ValueError("input_ids contain an out-of-vocabulary ID")
        hidden = self._embed(input_ids)
        for layer_index, layer in enumerate(self.weights.layers):
            pieces = []
            for offset in range(0, input_ids.shape[1], self.prefill_chunk):
                chunk = hidden[:, offset:offset + self.prefill_chunk]
                pieces.append(self._layer(chunk, layer, layer_index, start + offset))
            hidden = self._concat(pieces)
        logits = self._lm_head(hidden)
        self.length += input_ids.shape[1]
        return logits

    def _decode_generated(self, token):
        next_id = torch.tensor([[token]], dtype=torch.int32, device=self.device)
        return self._next_token(self.forward(next_id, self.length))

    @torch.no_grad()
    def generate(self, prompt_ids: list[int], max_new_tokens: int) -> list[int]:
        if not prompt_ids or max_new_tokens < 1:
            raise ValueError("prompt_ids and max_new_tokens must be positive")
        if self.length or len(prompt_ids) + max_new_tokens > self.max_context:
            raise ValueError("generation exceeds an unused context cache")
        ids = torch.tensor([prompt_ids], dtype=torch.int32, device=self.device)
        generated = [self._next_token(self.forward(ids, 0))]
        for _ in range(1, max_new_tokens):
            generated.append(self._decode_generated(generated[-1]))
        return generated


class PyAscQwen3Runner:
    """B=1 generation facade over the sole paged production implementation.

    ModelWeights are owned by this runner: OI projections are converted in
    place, one matrix at a time, and their resulting layout is recorded.
    The historical continuous arithmetic remains available in the frozen
    62d10e7 source archive; Qwen3Runner is the explicit CPU numeric oracle.
    """

    def __init__(self, config: Qwen3Config, weights: ModelWeights, ops: PyAscOps, max_context: int = 4096,
                 prefill_chunk: int = 128, *, numerics=None, kv_capacity=None):
        from qwen3_pyasc.model.paged_model import ContractWeights, PagedQwen3Runner
        config.validate()
        import os
        full_width_npu = (weights.embedding.device.type == 'npu'
                          and (config.hidden_size, config.num_attention_heads, config.num_key_value_heads,
                               config.head_dim) == (5120, 40, 8, 128))
        default_numerics = 'hf' if full_width_npu else 'native'
        numerical_mode = numerics or os.environ.get('PYASC_NUMERICS', default_numerics)
        limit = HF_MAX_CONTEXT if numerical_mode == 'hf' and full_width_npu else 4096
        if not 1 <= max_context <= min(limit, config.max_position_embeddings):
            raise ValueError(f'max_context must fit the model and execution limit {limit}')
        if not 1 <= prefill_chunk <= 128:
            raise ValueError('prefill_chunk must be in [1,128]')
        if any(getattr(layer, name) is not None for layer in weights.layers for name in ('q_bias', 'k_bias', 'v_bias')):
            raise ValueError('the paged Qwen3 contract has no projection biases')
        if weights.projection_layout == 'oi':
            for layer in weights.layers:
                for name in ('q', 'k', 'v', 'o', 'gate', 'up', 'down'):
                    setattr(layer, name, getattr(layer, name).T.contiguous())
            weights.projection_layout = 'io'
        self.config, self.weights, self.ops = config, weights, ops
        self.device = weights.embedding.device
        self.max_context, self.prefill_chunk, self.length = max_context, prefill_chunk, 0
        self.kv_capacity = max_context if kv_capacity is None else kv_capacity
        if type(self.kv_capacity) is not int or not 1 <= self.kv_capacity <= max_context:
            raise ValueError('KV token capacity must fit max_context')
        pages = (self.kv_capacity + 127) // 128
        shape = (config.num_hidden_layers, pages, 128, config.num_key_value_heads, config.head_dim)
        k = torch.empty(shape, dtype=torch.bfloat16, device=self.device)
        v = torch.empty_like(k)
        from qwen3_pyasc.model.rope_tables import prepare_rope_tables
        self.rope_cos, self.rope_sin = prepare_rope_tables(config, max_context, self.device, numerics=numerical_mode)
        contract = ContractWeights(weights.embedding, weights.layers, weights.final_norm, weights.lm_head,
                                   projection_layout=weights.projection_layout)
        self.paged = PagedQwen3Runner(config, contract, self.rope_cos, self.rope_sin, k, v, ops=ops,
                                      prefill_window=prefill_chunk, numerics=numerical_mode)
        self.table = torch.arange(pages, dtype=torch.int32, device=self.device)

    @torch.no_grad()
    def forward(self, input_ids, start):
        if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] < 1:
            raise ValueError('input_ids must be [1,positive token count]')
        if input_ids.dtype not in (torch.int32, torch.int64) or input_ids.device != self.device:
            raise ValueError('input_ids must be integer IDs on the model device')
        count = input_ids.shape[1]
        if start != self.length or start + count > self.max_context:
            raise ValueError('input must append within max_context')
        if start + count > self.kv_capacity:
            raise ValueError('request exceeds its reserved KV token capacity')
        if any(i < 0 or i >= self.config.vocab_size for i in input_ids.cpu().reshape(-1).tolist()):
            raise ValueError('input_ids contain an out-of-vocabulary ID')
        ids = input_ids.to(torch.int32).contiguous()
        lengths = torch.tensor([start + count], dtype=torch.int32, device=self.device)
        slots = torch.arange(start, start + count, dtype=torch.int32, device=self.device)
        if start and count == 1:
            padded = torch.zeros((1, 8), dtype=torch.int32, device=self.device)
            padded[:, :1].copy_(ids)
            logits, _, _ = self.paged.decode(padded, lengths, self.table, slots)
        else:
            chunks = torch.tensor([count], dtype=torch.int32, device=self.device)
            offsets = torch.zeros(1, dtype=torch.int32, device=self.device)
            logits = self.paged.prefill(ids.view(-1), lengths, chunks, offsets, self.table, slots)
        self.length += count
        return logits

    def _next_token(self, logits):
        return int(self.paged.compute.greedy(logits, self.config.vocab_size)[0, 0].item())

    def _decode_generated(self, token):
        if self.length >= self.kv_capacity:
            raise ValueError('request exceeds its reserved KV token capacity')
        table = self.table.cpu()
        position = self.length
        slot = int(table[position // 128]) * 128 + position % 128
        _, selected, _ = self.paged.decode(torch.tensor([[token, 0, 0, 0, 0, 0, 0, 0]], dtype=torch.int32),
                                           torch.tensor([position + 1], dtype=torch.int32), table,
                                           torch.tensor([slot], dtype=torch.int32), host_inputs=True)
        self.length += 1
        return int(selected[0, 0].item())

    def close(self):
        self.paged.close()

    generate = Qwen3Runner.generate
