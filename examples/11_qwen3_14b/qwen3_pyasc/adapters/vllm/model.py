# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""vLLM-Ascend 0.18 model using the sample's BF16 decoder and vLLM-owned KV pages."""
from collections import OrderedDict
from itertools import groupby
from pathlib import Path

import torch
from torch import nn
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.attention import Attention

from qwen3_pyasc.adapters.ops import PyAscOps
from qwen3_pyasc.model.config import Qwen3Config
from qwen3_pyasc.model.scheduling import HF_MAX_CONTEXT, HF_DECODE_BUCKET, group_hf_prefill_windows, make_prefill_plan
from qwen3_pyasc.model.weights import load_weights

logger = init_logger('vllm.qwen3_pyasc')


class PyAscQwen3ForCausalLM(nn.Module):

    def __init__(self, *, vllm_config, prefix=''):
        super().__init__()
        model = vllm_config.model_config
        self.checkpoint = Path(model.model)
        self.config = Qwen3Config.from_checkpoint(self.checkpoint)
        self.numerics = 'hf'
        self.max_context = model.max_model_len
        parallel = vllm_config.parallel_config
        if (model.dtype != torch.bfloat16 or model.quantization or parallel.tensor_parallel_size != 1
                or parallel.pipeline_parallel_size != 1 or not model.enforce_eager):
            raise ValueError('PyAsc Qwen3-14B requires eager BF16 inference on one NPU')
        cache = vllm_config.cache_config
        if cache.block_size != 128 or cache.enable_prefix_caching or self.max_context > HF_MAX_CONTEXT:
            raise ValueError(
                f'Use 128-token KV pages, disable prefix caching and set max-model-len <= {HF_MAX_CONTEXT}')
        if vllm_config.speculative_config or vllm_config.lora_config:
            raise ValueError('Select the base Qwen3-14B decoder with standard token generation')
        self.device = torch.device('npu', torch.npu.current_device())
        PyAscOps('NPU', device_id=self.device.index)
        cfg = self.config
        base = f'{prefix}.' if prefix else ''
        self.names = [f'{base}model.layers.{i}.self_attn.attn' for i in range(cfg.num_hidden_layers)]
        self.attention = nn.ModuleList(
            Attention(cfg.num_attention_heads, cfg.head_dim, cfg.head_dim**-0.5, num_kv_heads=cfg.num_key_value_heads,
                      cache_config=cache, prefix=name) for name in self.names)
        self.plans = {'decode': OrderedDict(), 'prefill': OrderedDict(), 'long_prefill': OrderedDict()}
        self.prefill_group_rows = None
        self.reported_modes = set()

    def load_weights(self, weights):
        from qwen3_pyasc.model.rope_tables import prepare_rope_tables
        self.weights = load_weights(self.checkpoint, self.config, self.device, projection_layout='nz',
                                    join_gate_up=True, tensors=weights)
        self.cos, self.sin = prepare_rope_tables(self.config, self.max_context, self.device, numerics='hf')
        return set()

    def embed_input_ids(self, input_ids):
        from qwen3_pyasc.kernels.packed_ops import embedding_packed
        ids = input_ids.to(torch.int32).contiguous()
        rows = torch.arange(ids.numel(), dtype=torch.int32, device=ids.device)
        return embedding_packed(ids.reshape(-1), self.weights.embedding, rows)

    def _window(self, ids, positions, table, slots, sequences, mode, caches):
        from qwen3_pyasc.model.hf_bf16 import canonical_layer, canonical_rmsnorm
        from qwen3_pyasc.runtime.decode_buffers import decode_layer
        from qwen3_pyasc.runtime.qwen_launch_args import cached_launch_arguments
        indices = torch.arange(ids.numel(), dtype=torch.int32, device=ids.device)
        hidden = self.embed_input_ids(ids)
        normalized = None
        with cached_launch_arguments():
            for i, layer in enumerate(self.weights.layers):
                key, value = caches[i]
                next_norm = None
                if mode == 'decode':
                    next_norm = (self.weights.layers[i + 1].input_norm if i +
                                 1 < len(caches) else self.weights.final_norm)
                with decode_layer(i):
                    result = canonical_layer(hidden, layer, self.config, mode=mode, cos=self.cos, sin=self.sin,
                                             positions=positions, k_cache=key, v_cache=value, table=table, slots=slots,
                                             sequences=sequences, indices=indices, weights_layout='nz',
                                             exclusive_slots=True, normalized_input=normalized,
                                             next_norm_weight=next_norm)
                if next_norm is None:
                    hidden = result
                else:
                    hidden, normalized = result
            if normalized is None:
                normalized = canonical_rmsnorm(hidden, self.weights.final_norm, self.config.rms_norm_eps)
        return normalized

    def _prepared_window(self, inputs, sequences, caches, *, window=None):
        from qwen3_pyasc.runtime.decode_buffers import DecodeBufferArena, create_prefill_arena
        from qwen3_pyasc.runtime.qwen_replay import capture_prepared_launches
        # Prefill masks depend on absolute query ranges. Decode reads each request's position on device.
        mode = 'prefill' if window is not None else 'decode'
        geometry = tuple(sequences) if window is not None else max(start
                                                                   for _, _, _, start in sequences) // HF_DECODE_BUCKET
        key = (geometry, tuple(inputs[2].shape), tuple((k.data_ptr(), v.data_ptr()) for k, v in caches))
        long_prompt = window is not None and inputs[0].numel() > 1024
        plans = self.plans['long_prefill' if long_prompt else mode]
        if key in plans:
            sequence, stable, output = plans[key]
            plans.move_to_end(key)
            for dest, src in zip(stable, inputs):
                dest.copy_(src)
            torch.npu.synchronize(self.device)
            sequence.run()
        else:
            capacity = 1 if long_prompt else (8 if window is not None else 4)
            if len(plans) >= capacity:
                _, (old, _, _) = plans.popitem(last=False)
                old.close()
            stable = tuple(t.clone() for t in inputs)
            arena = (create_prefill_arena(self, inputs[0].numel(), [window])
                     if window is not None else DecodeBufferArena(max_bytes=128 * 1024**2))
            with arena.activate(), capture_prepared_launches() as sequence:
                output = self._window(*stable, sequences, mode, caches)
            plans[key] = sequence, stable, output
        return output.clone()

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        ctx = get_forward_context()
        metadata = ctx.attn_metadata
        if isinstance(metadata, dict) and metadata:
            metadata = metadata[self.names[0]]
        if not metadata:
            # vLLM profiles before allocating the KV pool.
            return torch.zeros((positions.numel(), self.config.hidden_size), dtype=torch.bfloat16, device=self.device)
        if input_ids is None or inputs_embeds is not None or intermediate_tensors is not None:
            raise ValueError('PyAsc Qwen3-14B expects packed token IDs')
        caches = [attn.kv_cache[ctx.virtual_engine] for attn in self.attention]
        lengths = metadata.seq_lens_list
        ends = metadata.actual_seq_lengths_q
        chunks = [end - start for start, end in zip([0] + ends[:-1], ends)]
        if len(chunks) != len(lengths) or min(chunks) < 1 or ends[-1] != metadata.num_actual_tokens:
            raise ValueError('Inconsistent scheduler query boundaries')
        rows = ends[-1]
        ids = input_ids[:rows].to(torch.int32).contiguous()
        pos = positions[:rows].to(torch.int32).contiguous()
        table = metadata.block_tables[:len(lengths)].to(torch.int32).contiguous()
        slots = metadata.slot_mapping[:rows].to(torch.int32).contiguous()
        self._check_pages(caches, lengths, chunks, table, slots, pos)
        if self.prefill_group_rows is None:
            free, total = torch.npu.mem_get_info(self.device)
            self.prefill_group_rows = 4096 if total >= 48 * 1024**3 and free >= 4 * 1024**3 else 1024
        parts = []
        for single, group in groupby(range(len(chunks)), key=lambda b: chunks[b] == 1):
            requests = list(group)
            if single:
                # The scheduler can append prompt chunks to a batch of running decode requests.
                width = 32 if len(requests) == 32 else 16
                for offset in range(0, len(requests), width):
                    batch = requests[offset:offset + width]
                    first, last = batch[0], batch[-1]
                    section = slice(ends[first] - 1, ends[last])
                    inputs = ids[section], pos[section], table[first:last + 1], slots[section]
                    seqs = [(j, j, 1, lengths[b] - 1) for j, b in enumerate(batch)]
                    parts.append(self._prepared_window(inputs, seqs, caches))
                continue
            for b in requests:
                count = chunks[b]
                windows = make_prefill_plan([lengths[b]], [count], [0], count, self.max_context)
                for w in group_hf_prefill_windows(windows, self.prefill_group_rows):
                    start = ends[b] - count + w.token_indices[0]
                    stop = start + len(w.positions)
                    inputs = ids[start:stop], pos[start:stop], table[b:b + 1], slots[start:stop]
                    parts.append(self._prepared_window(inputs, w.sequences, caches, window=w))
        output = parts[0] if len(parts) == 1 else torch.cat(parts)
        mode = 'decode' if max(chunks) == 1 else 'prefill'
        if mode not in self.reported_modes:
            logger.info('PyAsc Qwen3-14B executed %s, %d decoder layers, %d scheduled tokens', mode, len(caches), rows)
            if mode == 'decode':
                trace = next(iter(self.plans['decode'].values()))[0]
                logger.info('PyAsc decode recorded %d launches: %s', trace.command_count,
                            ', '.join(sorted(set(trace.command_names))))
            self.reported_modes.add(mode)
        if rows < positions.numel():
            output = torch.nn.functional.pad(output, (0, 0, 0, positions.numel() - rows))
        return output

    def _check_pages(self, caches, lengths, chunks, table, slots, positions):
        # Check the host scheduler's ownership contract before the fused kernel writes K/V.
        expected = []
        expected_positions = []
        pages = caches[0][0].shape[0]
        used = set()
        for length, count, row in zip(lengths, chunks, table.tolist()):
            if not count <= length <= self.max_context or length > 128 * len(row):
                raise ValueError('Scheduled sequence exceeds its KV page table or context')
            active = row[:(length + 127) // 128]
            if min(active) < 0 or max(active) >= pages or len(set(active)) != len(active) or used.intersection(active):
                raise ValueError('Expected distinct vLLM-owned KV pages with prefix caching disabled')
            used.update(active)
            for pos in range(length - count, length):
                expected_positions.append(pos)
                expected.append(row[pos // 128] * 128 + pos % 128)
        if slots.tolist() != expected or positions.tolist() != expected_positions:
            raise ValueError('vLLM token positions or write slots disagree with the KV page table')

    def compute_logits(self, hidden_states):
        from qwen3_pyasc.kernels.gemm.linear_nz_bf16 import linear_nz_bf16
        from qwen3_pyasc.kernels.vector_ops import cast_fp32
        return cast_fp32(linear_nz_bf16(hidden_states.contiguous(), self.weights.lm_head, name='lm_head'))
