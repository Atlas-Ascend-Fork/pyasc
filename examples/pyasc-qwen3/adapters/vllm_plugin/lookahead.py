# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Verify predicted tokens from one greedy request with single-row decode arithmetic."""
import logging
from types import SimpleNamespace

import torch
from asc.runtime.launcher import torch_npu_graph_capture, torch_npu_launch_batch
from vllm.forward_context import get_forward_context

from kernels.activation.fused_swiglu import fused_swiglu
from kernels.embedding import embedding
from kernels.gemm.serving_tiles import projection
from kernels.gemm.group_head import head
from kernels.norm_rope.fused_add_rmsnorm import fused_add_rmsnorm
from models.qwen3_8b.decode_step import prepare_decode_workspace
from .attention_backend import PyAscAttentionBackend


def single_row_hidden(model, ids, positions, metadata):
    """Run causal verification rows using the reduction order of one-token decode."""
    x = embedding(model.embed_tokens.weight, ids)
    residual = torch.zeros_like(x)
    for layer in model.layers:
        attn, mlp = layer.self_attn, layer.mlp
        x, residual = fused_add_rmsnorm(x, residual, layer.input_layernorm.weight)
        qkv = projection(x, attn.qkv_proj.weight, one_row_partitions=True)
        output = torch.empty_like(x)
        PyAscAttentionBackend.forward_packed(qkv, positions, attn.q_norm.weight, attn.k_norm.weight,
                                             attn.rotary_emb.cos_sin_cache, attn.attn.kv_cache, metadata, output,
                                             one_row_partitions=True)
        x = projection(output, attn.o_proj.weight, one_row_partitions=True)
        x, residual = fused_add_rmsnorm(x, residual, layer.post_attention_layernorm.weight)
        gates = projection(x, mlp.gate_up_proj.weight, one_row_partitions=True)
        x = projection(fused_swiglu(gates), mlp.down_proj.weight, one_row_partitions=True)
    return fused_add_rmsnorm(x, residual, model.norm.weight)[0]


class VerificationGraph:
    """Causal rows within one private KV page, with single-row reduction order."""

    def __init__(self, model, ids, positions, meta, rows):
        self.model = model.model
        # Capture lm_head inside the graph starting at the 6-draft + 1-current = 7-row bucket.
        self.head = model.lm_head if rows >= 7 else None
        self.ids = ids.new_empty(rows)
        self.positions = positions.new_empty(rows)
        self.slots = meta.slot_mapping.new_empty(rows)
        self.table = meta.block_tables.new_empty((rows, meta.block_tables.size(1)))
        self.offsets = torch.arange(rows, dtype=positions.dtype, device=positions.device)
        self.metadata = SimpleNamespace(num_actual_tokens=rows, max_query_len=1, num_prefills=0,
                                        block_tables=self.table, slot_mapping=self.slots,
                                        pyasc_verify_workspace=prepare_decode_workspace(rows, self.table))
        self.graph = None

    def forward(self):
        hidden = single_row_hidden(self.model, self.ids, self.positions, self.metadata)
        return hidden, head(hidden, self.head.weight) if self.head is not None else None

    def run(self, ids, positions, meta, drafts):
        self.ids[:1].copy_(ids)
        if len(drafts) <= 2:
            for row, token in enumerate(drafts, 1):
                self.ids[row:row + 1].fill_(token)
        else:
            self.ids[1:].copy_(torch.tensor(drafts, dtype=self.ids.dtype), non_blocking=True)
        torch.add(positions, self.offsets, out=self.positions)
        torch.add(meta.slot_mapping[:1], self.offsets, out=self.slots)
        self.table.copy_(meta.block_tables[:1].expand_as(self.table))
        if self.graph is None:
            with torch_npu_launch_batch(synchronize=False):
                self.forward()
            self.graph = torch.npu.NPUGraph()
            with torch.npu.graph(self.graph), torch_npu_graph_capture():
                self.output, self.logits = self.forward()
            logging.getLogger("vllm").info("Captured single-request Qwen lookahead")
        self.graph.replay()
        if self.head is not None:
            self.head.quant_method.verified = (self.output, self.logits, 0)
        return self.output


class Lookahead:

    def __init__(self, runner):
        self.runner = runner
        self.original = runner._model_forward
        self.graphs = {}
        self.reset()

    def reset(self):
        self.request = None
        self.position = -1
        self.history = []
        self.transitions = {}
        self.pending = []
        self.accepted = 0

    def observe(self, token):
        for n in range(1, len(self.history) + 1):
            self.transitions[tuple(self.history[-n:])] = token
        # Retain at most the last 4 tokens (up to 4-gram transition keys).
        self.history = (self.history + [token])[-4:]

    def predict(self, history):
        for n in range(len(history), 0, -1):
            draft = self.transitions.get(tuple(history[-n:]))
            if draft is not None:
                return draft
        return None

    def __call__(self, num_tokens_padded, input_ids=None, positions=None, intermediate_tensors=None, inputs_embeds=None,
                 **kwargs):
        runner = self.runner
        batch = runner.input_batch
        if (num_tokens_padded == 1 and batch.num_reqs == 1 and input_ids is not None and positions is not None
                and positions.shape == (1, ) and input_ids.shape == (1, ) and intermediate_tensors is None
                and inputs_embeds is None and not kwargs and not torch.npu.is_current_stream_capturing()):
            request = runner.requests.get(batch.req_ids[0])
            metas = get_forward_context().attn_metadata
            if (request is not None and request.sampling_params is not None and request.sampling_params.temperature == 0
                    and request.sampling_params.n == 1 and isinstance(metas, dict) and metas):
                meta = next(iter(metas.values()))
                if (meta.num_prefills == 0 and meta.max_query_len == 1 and meta.num_actual_tokens == 1
                        and all(m is meta for m in metas.values())):
                    result = self.decode(request, input_ids, positions, meta)
                    if result is not None:
                        return result
                    return self.original(num_tokens_padded, input_ids, positions, intermediate_tensors, inputs_embeds,
                                         **kwargs)
        if self.request is not None:
            self.reset()
        return self.original(num_tokens_padded, input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs)

    def decode(self, request, ids, positions, meta):
        token, position, slot = torch.stack((ids[0].long(), positions[0].long(), meta.slot_mapping[0].long())).tolist()
        if self.request is not request or position != self.position + 1:
            self.reset()
        self.request, self.position = request, position
        self.observe(token)
        if self.pending and self.pending[0][:3] == (token, position, slot):
            self.accepted = min(32, self.accepted + 1)
            return self.pending.pop(0)[3].clone()
        if self.pending:
            self.accepted = 0
        # A rejected earlier draft invalidates every hidden row that depended on it.
        self.pending.clear()
        # 128-token KV pages; cap deeper buckets (6/15/31 -> 7/16/32 rows) to <= 64 pages (8192 tokens).
        if slot < 0 or slot % 128 != position % 128:
            return None
        depth = 2
        if meta.block_tables.size(1) <= 64:
            if self.accepted >= 16:
                depth = 31
            elif self.accepted >= 8:
                depth = 15
            elif self.accepted >= 4:
                depth = 6
        room = min(depth, 127 - slot % 128, self.runner.model_config.max_model_len - position - 1)
        drafts = []
        history = self.history
        for _ in range(room):
            draft = self.predict(history)
            if draft is None:
                break
            drafts.append(draft)
            history = (history + [draft])[-4:]
        if not drafts:
            self.accepted = 0
            return None
        # Limit the number of graph shapes near page boundaries or partial matches.
        count = next(size for size in (31, 15, 6, 2, 1) if size <= len(drafts))
        drafts = drafts[:count]
        rows = 1 + len(drafts)
        key = (rows, meta.block_tables.size(1))
        if key not in self.graphs:
            self.graphs[key] = VerificationGraph(self.runner.get_model(), ids, positions, meta, rows)
        output = self.graphs[key].run(ids, positions, meta, drafts)
        self.pending = [(draft, position + i, slot + i, output[i:i + 1]) for i, draft in enumerate(drafts, start=1)]
        return output[:1].clone()
