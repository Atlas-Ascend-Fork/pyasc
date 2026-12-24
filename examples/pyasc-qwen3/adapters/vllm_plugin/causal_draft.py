# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Two-pass Qwen3-0.6B proposals using the target's Cube and Vector kernels."""

from contextlib import ExitStack
import json
import os
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from asc.runtime.launcher import torch_npu_graph_capture, torch_npu_launch_batch

from kernels.activation.fused_swiglu import fused_swiglu
from kernels.attention.flash_verify import flash_verify
from kernels.embedding import embedding
from kernels.gemm.pack_weight_dsl import pack_weight
from kernels.gemm.prefill_matmul import tiled_projection
from kernels.gemm.raw_decode import direct
from kernels.norm_rope.fused_add_rmsnorm import fused_add_rmsnorm
from kernels.norm_rope.fused_qknorm_rope_kv import prepare_qkv
from kernels.sampling import greedy
from models.qwen3_8b.config import Qwen3Config
from models.qwen3_8b.prefill_fwd import prefill_chunk


def draft_projection(x, weight, panel=256, *, rocket=False):
    if len(x) <= 32:
        # The physical panel stays at 256 for prefill. The smaller N tiles
        # read strided subpanels and retain the original K=64 MMAD order.
        if rocket and panel == 256:
            n, k = weight.shape
            # Qwen3-0.6B o_proj (1024x2048), down_proj (1024x3072), gate_up (6144x1024):
            # width * step = 64*256 = 128*128 = 16384 bf16 (one 32 KiB ping-pong L0B bank).
            if n == 1024 and k in (2048, 3072):
                return direct(x.contiguous(), weight, n, 64, 256, True, panel, mma_k=64)
            if (n, k) == (6144, 1024):
                return direct(x.contiguous(), weight, n, 128, 128, True, panel, mma_k=64)
        # step = 16384 // panel keeps panel * step <= 16384 bf16 (32 KiB L0B bank) for m <= 32.
        return direct(x.contiguous(), weight, weight.size(0), panel, 16384 // panel, True, panel)
    return tiled_projection(x, weight, panel)


def _draft_groups(rows, split):
    # Flash-Verify descriptor [owner, start, count, 0] and header [num_groups, rows, commit_stride=1, num_reqs=0].
    first = rows // 2 if split else rows
    groups = [[0, 0, first, 0]]
    if split:
        groups.append([0, first, rows - first, 0])
    return (torch.tensor(groups, device="npu",
                         dtype=torch.int32), torch.tensor([len(groups), rows, 1, 0], device="npu", dtype=torch.int32))


class _DraftInputs:
    """One pinned copy for [tokens..., start]. Reuse rows only after proposal readback."""

    def __init__(self, width, slots):
        self.device = torch.zeros(width + 1, device="npu", dtype=torch.long)
        self.tokens = self.device[:width].view(1, width)
        self.start = self.device[width:]
        self.host = torch.empty((slots, width + 1), dtype=torch.long, pin_memory=True)
        self.array = self.host.numpy()
        self.slot = 0

    def stage(self, tokens, start):
        row = self.slot
        self.array[row, :-1] = tokens
        self.array[row, -1] = start
        self.device.copy_(self.host[row], non_blocking=True)
        self.slot += 1


class QwenCausalDraft:
    depth = 6
    capacity = 2048
    anchors = 3
    rocket = False
    split_rows = False

    @torch.inference_mode()
    def __init__(self, checkpoint, *, gqa_ratio=None, rocket=None, split_rows=None):
        self._configure_draft(gqa_ratio, rocket, split_rows)
        path = Path(checkpoint)
        cfg = json.loads((path / "config.json").read_text())
        expected = dict(model_type="qwen3", hidden_size=1024, intermediate_size=3072, num_hidden_layers=28,
                        num_attention_heads=16, num_key_value_heads=8, head_dim=128, vocab_size=151936,
                        rms_norm_eps=1e-6, hidden_act="silu", attention_bias=False)
        if any(cfg.get(key) != value
               for key, value in expected.items()) or cfg.get("rope_scaling") or cfg.get("use_sliding_window"):
            raise ValueError("Expected the BF16 Qwen3-0.6B causal draft configuration")
        self.weights = []
        with ExitStack() as stack:
            index = path / "model.safetensors.index.json"
            names = set(json.loads(
                index.read_text())["weight_map"].values()) if index.exists() else {"model.safetensors"}
            tensors = {}
            for name in sorted(names):
                shard = stack.enter_context(safe_open(path / name, framework="pt"))
                tensors.update(dict.fromkeys(shard.keys(), shard))

            def read(name):
                weight = tensors[name].get_tensor(name)
                return weight.to(dtype=torch.bfloat16, device="npu")

            self.embeddings = read("model.embed_tokens.weight")
            head = self.embeddings if cfg.get("tie_word_embeddings") else read("lm_head.weight")
            self.head = pack_weight(head, 128)
            self.norm = read("model.norm.weight")
            # Qwen3-0.6B has 28 layers; 128-wide lm_head panel, 256-wide body panels.
            for i in range(28):
                prefix = f"model.layers.{i}."
                att = prefix + "self_attn."
                mlp = prefix + "mlp."
                q = read(att + "q_proj.weight")
                if self.gqa_ratio == 4:
                    # Duplicate 16 native Q heads (16x128) -> 32 heads (4096) for legacy 4:1 GQA layout.
                    q = q.view(16, 128, 1024).repeat_interleave(2, dim=0).view(4096, 1024)
                qkv = torch.cat((q, read(att + "k_proj.weight"), read(att + "v_proj.weight")))
                gate_up = torch.cat((read(mlp + "gate_proj.weight"), read(mlp + "up_proj.weight")))
                self.weights.append(
                    (read(prefix + "input_layernorm.weight"), pack_weight(qkv, 256), read(att + "q_norm.weight"),
                     read(att + "k_norm.weight"), pack_weight(read(att + "o_proj.weight"),
                                                              256), read(prefix + "post_attention_layernorm.weight"),
                     pack_weight(gate_up, 256), pack_weight(read(mlp + "down_proj.weight"), 256)))
        self._init_runtime(cfg["max_position_embeddings"], cfg["rope_theta"])

    def _configure_draft(self, gqa_ratio, rocket, split_rows):
        # The 4:1 specialization is retained solely for A/B against the original draft.
        if rocket is None:
            rocket = os.getenv("PYASC_DRAFT_ROCKET", "0") == "1"
        if gqa_ratio is None:
            gqa_ratio = int(os.getenv("PYASC_DRAFT_GQA_RATIO", "2" if rocket else "4"))
        self.gqa_ratio = gqa_ratio
        if self.gqa_ratio not in (2, 4):
            raise ValueError("Expected draft GQA ratio 2 (native) or 4 (duplicated)")
        if split_rows is None:
            split_rows = rocket and os.getenv("PYASC_DRAFT_SPLIT_ROWS", "1") == "1"
        self.rocket, self.split_rows = rocket, split_rows
        if (self.rocket and self.gqa_ratio != 2) or (self.split_rows and not self.rocket):
            raise ValueError("Draft Rocket requires native GQA and row splitting requires Rocket")

    def _init_runtime(self, max_positions, rope_theta):
        self.rope = Qwen3Config(max_positions, rope_theta).rotary_table(self.capacity, "npu")
        # 128-token NZ KV pages: [layers=28, pages, kv_heads=8, head_dim/16=8, page_size=128, C0=16].
        pages = self.capacity // 128
        self.table = torch.arange(pages, device="npu", dtype=torch.int32).view(1, -1)
        shape = (28, pages, 8, 8, 128, 16)
        self.keys = torch.zeros(shape, device="npu", dtype=torch.bfloat16)
        self.values = torch.zeros_like(self.keys)
        self.width = self.anchors + self.depth - 1
        self.offsets = torch.arange(self.width, device="npu")
        # Below chunk_width a restore needs at most four short blocks plus the proposal.
        self._inputs = _DraftInputs(self.width, 6)
        self.tokens, self.start = self._inputs.tokens, self._inputs.start
        self._group_desc, self._group_meta = _draft_groups(self.width, self.split_rows)
        if self.rocket:
            self._refine_groups = _draft_groups(self.depth - 1, self.split_rows)
            self._host_result = torch.empty(self.width + self.depth, dtype=torch.long, pin_memory=True)
            self._history = np.empty(self.capacity, dtype=np.int64)
            self._equal = np.empty(self.capacity, dtype=np.bool_)
        self.request = None
        self.cached_ids = []
        self.previous_draft = []
        self.previous_start = 0
        with torch_npu_launch_batch(synchronize=False):
            expected_ids, _, _ = self._block()
        torch.npu.synchronize()
        self.pool = torch.npu.graph_pool_handle()
        self.graph = torch.npu.NPUGraph()
        with torch.npu.graph(self.graph, pool=self.pool), torch_npu_graph_capture():
            self.output, self.used_tokens, self.packed_result = self._block()
        self.graph.replay()
        if not torch.equal(expected_ids, self.output):
            raise RuntimeError("Draft graph and eager execution produced different greedy IDs")
        self.update_graph = torch.npu.NPUGraph()
        with torch.npu.graph(self.update_graph, pool=self.pool), torch_npu_graph_capture():
            self.update_output = self._forward(self.tokens, self.start + self.offsets, project_logits=False)
        self.chunk_width = 32
        self.chunk_offsets = torch.arange(self.chunk_width, device="npu")
        # At most ceil(capacity / chunk_width) chunk launches per restore.
        self._chunks = _DraftInputs(self.chunk_width, self.capacity // self.chunk_width + 1)
        self.chunk_tokens, self.chunk_start = self._chunks.tokens, self._chunks.start
        # Two 16-row Flash-Verify descriptors covering chunk_width=32, plus 4-int32 header [2, 32, 1, 0].
        self._chunk_group_desc = torch.tensor([[0, 0, 16, 0], [0, 16, 16, 0]], device="npu", dtype=torch.int32)
        self._chunk_group_meta = torch.tensor([2, self.chunk_width, 1, 0], device="npu", dtype=torch.int32)
        with torch_npu_launch_batch(synchronize=False):
            self._forward(self.chunk_tokens, self.chunk_start + self.chunk_offsets, project_logits=False,
                          groups=(self._chunk_group_desc, self._chunk_group_meta))
        torch.npu.synchronize()
        self.chunk_graph = torch.npu.NPUGraph()
        with torch.npu.graph(self.chunk_graph, pool=self.pool), torch_npu_graph_capture():
            self.chunk_output = self._forward(self.chunk_tokens, self.chunk_start + self.chunk_offsets,
                                              project_logits=False,
                                              groups=(self._chunk_group_desc, self._chunk_group_meta))
        self.prefill_len = 1024
        self.prefill_tokens = torch.zeros(self.prefill_len, device="npu", dtype=torch.long)
        self._host_prefill = torch.zeros(self.prefill_len, dtype=torch.long, pin_memory=True)
        self._host_prefill_np = self._host_prefill.numpy()
        self.prefill_positions = torch.arange(self.prefill_len, device="npu", dtype=torch.long)
        with torch_npu_launch_batch(synchronize=False):
            self._forward(self.prefill_tokens, self.prefill_positions, project_logits=False, prefix=0)
        torch.npu.synchronize()
        self.prefill_graph = torch.npu.NPUGraph()
        with torch.npu.graph(self.prefill_graph, pool=self.pool), torch_npu_graph_capture():
            self.prefill_output = self._forward(self.prefill_tokens, self.prefill_positions, project_logits=False,
                                                prefix=0)

    def _forward(self, tokens, positions, *, project_logits=True, prefix=None, groups=None, logit_rows=None):
        rows = positions.numel()
        x = embedding(self.embeddings, tokens.view(-1))
        residual = None
        for i, (pre, qkv, qw, kw, out, post, gate, down) in enumerate(self.weights):
            x, residual = fused_add_rmsnorm(x, residual, pre)
            packed = draft_projection(x, qkv, rocket=self.rocket)
            key, value = self.keys[i], self.values[i]
            if prefix is None:
                query = prepare_qkv(packed, qw, kw, self.rope, positions, positions, key, value,
                                    gqa_ratio=self.gqa_ratio)
                desc, meta = groups if groups is not None else (self._group_desc, self._group_meta)
                att = flash_verify(query, key, value, self.table, positions, positions, desc, meta, scheduled=True,
                                   gqa_ratio=self.gqa_ratio, use_env=False,
                                   draft_window=self.width if self.rocket and rows <= self.width else 0)
            else:
                att = prefill_chunk(packed, qw, kw, self.rope, positions, positions, key, value, self.table, rows,
                                    prefix, attention="baseline", gqa_ratio=self.gqa_ratio)
            if self.gqa_ratio == 4:
                att = att[:, ::2].contiguous()
            # 16 native Q heads * 128 head_dim = 2048.
            heads = att.view(rows, 2048)
            x, residual = fused_add_rmsnorm(draft_projection(heads, out, rocket=self.rocket), residual, post)
            activated = fused_swiglu(draft_projection(x, gate, rocket=self.rocket))
            x = draft_projection(activated, down, rocket=self.rocket)
        if project_logits:
            if logit_rows is not None:
                x, residual = x[logit_rows], residual[logit_rows]
            x, _ = fused_add_rmsnorm(x, residual, self.norm)
            return greedy(draft_projection(x, self.head, 128), output_dtype=torch.int64).view(1, -1)
        return x

    def _block(self):
        positions = self.start + self.offsets
        if self.rocket:
            # Causality fixes all three anchor KVs and the first output ID.
            # Only five first-pass choices feed the changed suffix. Consume
            # them directly on device, with no intermediate concatenation.
            first = self._forward(self.tokens, positions, logit_rows=slice(self.anchors - 1, -1))
            tail = self._forward(first, positions[self.anchors:], groups=self._refine_groups)
            packed = torch.cat([self.tokens[0, :self.anchors], first[0], first[0, :1], tail[0]])
            return packed[self.width:].view(1, -1), packed[:self.width].view(1, -1), packed
        first = self._forward(self.tokens, positions)[:, self.anchors - 1:]
        refined = torch.cat([self.tokens[:, :self.anchors], first[:, :-1]], dim=1)
        out = self._forward(refined, positions)[:, self.anchors - 1:]
        return out, refined, torch.cat([refined[0], out[0]])

    def _restore_prefix(self, history, start, common):
        if common >= start:
            return
        if common == 0 and start >= self.prefill_len:
            self._host_prefill_np[:] = history[:self.prefill_len]
            self.prefill_tokens.copy_(self._host_prefill, non_blocking=True)
            self.prefill_graph.replay()
            common = self.prefill_len
        if common and start >= self.width:
            if start >= self.chunk_width and start - common > self.width:
                while start - common > self.width:
                    end = min(common + self.chunk_width, start)
                    begin = end - self.chunk_width
                    if begin < 0:
                        break
                    self._chunks.stage(history[begin:end], begin)
                    self.chunk_graph.replay()
                    common = end
            while common < start:
                end = min(common + self.width, start)
                begin = end - self.width
                self._inputs.stage(history[begin:end], begin)
                self.update_graph.replay()
                common = end
            return
        # Cold prefix shorter than prefill_len, or a partial first anchor.
        # This branch never follows a full prefill transfer in the same proposal.
        length = start - common
        self._host_prefill_np[:length] = history[common:start]
        tokens = self.prefill_tokens[:length]
        tokens.copy_(self._host_prefill[:length], non_blocking=True)
        positions = self.prefill_positions[common:start]
        with torch_npu_launch_batch(synchronize=False):
            self._forward(tokens, positions, project_logits=False, prefix=common)

    @torch.inference_mode()
    def propose(self, token_ids, request, ngram):
        history = np.asarray(token_ids) if self.rocket else token_ids.tolist()
        start = len(history) - self.anchors
        if start < 0 or len(history) + self.depth > self.capacity:
            return ngram
        common = 0
        if self.rocket and self.request is request:
            count = min(len(history), len(self.cached_ids))
            if count:
                matches = self._equal[:count]
                np.equal(history[:count], self.cached_ids[:count], out=matches)
                first = int(matches.argmin())
                common = count if matches[first] else first
        elif self.request is request:
            common = next((i for i, (a, b) in enumerate(zip(history, self.cached_ids)) if a != b),
                          min(len(history), len(self.cached_ids)))
        self._inputs.slot = self._chunks.slot = 0
        self._restore_prefix(history, start, common)
        guesses = []
        for i in range(self.depth - 1):
            previous = len(history) + i - self.previous_start
            if self.request is request and 0 <= previous < len(self.previous_draft):
                guesses.append(self.previous_draft[previous])
            else:
                guesses.append(ngram[i] if i < len(ngram) else history[-1])
        anchors = history[start:].tolist() if self.rocket else history[start:]
        self._inputs.stage(anchors + guesses, start)
        self.graph.replay()
        # The two passes left KV for these inputs. Only their common prefix
        # with the next committed history is reusable after target verification.
        if self.rocket:
            # One blocking D2H is still required by the synchronous scheduler.
            # It also fences reuse of every staged input ring slot.
            self._host_result.copy_(self.packed_result)
            packed = self._host_result.tolist()
            self._history[common:start] = history[common:start]
            self._history[start:start + self.width] = packed[:self.width]
            self.cached_ids = self._history[:start + self.width]
        else:
            packed = self.packed_result.tolist()
            self.cached_ids = history[:start] + packed[:self.width]
        self.previous_draft = packed[self.width:]
        self.previous_start = len(history)
        self.request = request
        return self.previous_draft
