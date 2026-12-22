# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""vLLM 0.18 eager adapter. The engine owns request scheduling and physical KV pages."""
import logging

import torch
from asc.runtime.launcher import torch_npu_launch_batch
from torch import nn
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention import Attention

from qwen3_14b.config import HF_MAX_CONTEXT, PAGE, Qwen3Config
from qwen3_14b.model.decode_graph import DecodeGraphs
from qwen3_14b.model.forward import Model
from qwen3_14b.model.lookahead import VerifiedDecode
from qwen3_14b.model.pages import windows
from qwen3_14b.vllm_plugin.attention_backend import HeadMajorPages


class PyAscQwen3ForCausalLM(nn.Module):

    def __init__(self, *, vllm_config, prefix=""):
        super().__init__()
        model, cache = vllm_config.model_config, vllm_config.cache_config
        parallel = vllm_config.parallel_config
        if (model.dtype != torch.bfloat16 or not model.enforce_eager or model.quantization
                or parallel.tensor_parallel_size != 1 or parallel.pipeline_parallel_size != 1):
            raise ValueError("Use single-card BF16 with --enforce-eager")
        if (cache.block_size != PAGE or cache.enable_prefix_caching or not 1 <= model.max_model_len <= HF_MAX_CONTEXT
                or vllm_config.speculative_config or vllm_config.lora_config):
            raise ValueError("Use 128-token pages, exclusive KV pages and base-model generation")
        from pathlib import Path
        self.checkpoint = Path(model.model)
        self.config = Qwen3Config.from_checkpoint(self.checkpoint)
        self.context = model.max_model_len
        self.device = torch.device("npu", torch.npu.current_device())
        base = f"{prefix}." if prefix else ""
        self.names = [f"{base}model.layers.{i}.self_attn.attn" for i in range(self.config.num_hidden_layers)]
        self.attention = nn.ModuleList(
            Attention(40, 128, 128**-0.5, num_kv_heads=8, cache_config=cache, prefix=name, attn_backend=HeadMajorPages)
            for name in self.names)
        self.cache_binding = None
        self.seen = set()
        self.graphs = DecodeGraphs()
        self.request_metadata = None
        self.request_id = None
        self.consumes_only_ends = None
        self.verifier = VerifiedDecode()

    def load_weights(self, weights):
        # The shared indexed checkpoint loader packs one layer at a time. Leave vLLM's lazy iterator unopened.
        self.core = Model(self.checkpoint, self.context, self.device)
        return set()

    def embed_input_ids(self, input_ids):
        return self.core.embed(self.core.integer(input_ids).reshape(-1))

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        ctx = get_forward_context()
        meta = ctx.attn_metadata
        if isinstance(meta, dict) and meta:
            meta = meta[self.names[0]]
        if not meta:
            return torch.zeros((positions.numel(), 5120), dtype=torch.bfloat16, device=self.device)
        if input_ids is None or inputs_embeds is not None or intermediate_tensors is not None:
            raise ValueError("Expected packed token IDs")
        lengths = list(meta.seq_lens_list)
        ends = list(meta.actual_seq_lengths_q)
        counts = [b - a for a, b in zip([0] + ends[:-1], ends)]
        if not ends or len(ends) != len(lengths) or ends[-1] != meta.num_actual_tokens:
            raise ValueError("Inconsistent scheduler boundaries")
        rows = ends[-1]
        if rows > input_ids.numel() or rows > positions.numel():
            raise ValueError("Scheduler row count exceeds input size")
        physical = [attn.kv_cache[ctx.virtual_engine] for attn in self.attention]
        if self.cache_binding is None or any(a is not b for a, b in zip(physical, self.cache_binding[0])):
            if any(t.shape[1:] != (8, PAGE, 128) or not t.is_contiguous() for pair in physical for t in pair):
                raise ValueError("Expected dense BNSD pages from the attention backend")
            self.cache_binding = physical, [tuple(t.transpose(1, 2) for t in pair) for pair in physical]
        caches = self.cache_binding[1]
        start = [n - c for n, c in zip(lengths, counts)]
        if self.request_metadata is None:
            raise RuntimeError("Start vLLM with --worker-cls qwen3_14b.vllm_plugin.worker.PromptLengthWorker")
        prompts, tables, slots, pos = self.request_metadata(meta, positions, len(ends), rows)
        plan = windows(start, counts, tables, caches[0][0].shape[0], self.context, prompt_lengths=prompts)
        if slots != [s for w in plan for s in w.slots] or pos != [p for w in plan for p in w.positions]:
            raise ValueError("Scheduler slots or positions disagree with the active page tables")
        owner = self.request_id() if self.request_id is not None and counts == [1] else None
        if (counts[0] >= 256 and rows == positions.numel() and len(plan) == len(ends)
                and self.core.can_sample_ends(plan) and self.consumes_only_ends is not None
                and self.consumes_only_ends(ends)):
            self.verifier.reset()
            selected = self.core.forward(input_ids[:rows], plan, caches, graphs=self.graphs, sample_ends=True)
            # vLLM gathers the original row numbers after the model returns.
            output = selected.new_zeros((rows, selected.shape[1]))
            output[counts[0] - 1::counts[0]].copy_(selected)
        else:
            output = self.verifier.forward(self.core, input_ids[:rows], plan, caches, self.graphs, owner)
        mode = "decode" if max(counts) == 1 else "prefill"
        if mode not in self.seen:
            logging.getLogger("vllm").info("PyAsc Qwen3-14B BF16 %s: %d layers, %d rows", mode, len(caches), rows)
            self.seen.add(mode)
        if rows < positions.numel():
            output = torch.nn.functional.pad(output, (0, 0, 0, positions.numel() - rows))
        return output

    def compute_logits(self, hidden_states):
        with torch_npu_launch_batch(synchronize=False):
            return self.core.logits(hidden_states.contiguous()).float()
