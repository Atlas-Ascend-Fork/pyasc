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
from qwen3_pyasc.model.scheduling import HF_MAX_CONTEXT, HF_DECODE_BUCKET, TokenWindow, group_hf_prefill_windows, make_prefill_plan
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
        self.engine_decode = None
        if (model.dtype != torch.bfloat16 or model.quantization or parallel.tensor_parallel_size != 1
                or parallel.pipeline_parallel_size != 1 or
            (not model.enforce_eager and vllm_config.compilation_config.cudagraph_mode.name != 'FULL_DECODE_ONLY')):
            raise ValueError('Use single-device BF16 with eager orchestration or FULL_DECODE_ONLY and the PyAsc worker')
        cache = vllm_config.cache_config
        if cache.block_size != 128 or cache.enable_prefix_caching or self.max_context > HF_MAX_CONTEXT:
            raise ValueError(
                f'Use 128-token KV pages, disable prefix caching and set max-model-len <= {HF_MAX_CONTEXT}')
        spec = vllm_config.speculative_config
        self.ngram = spec is not None and spec.method == 'ngram' and 0 < spec.num_speculative_tokens <= 31
        if (spec and not self.ngram) or vllm_config.lora_config:
            raise ValueError('Select the base Qwen3-14B decoder with standard token generation')
        self.device = torch.device('npu', torch.npu.current_device())
        PyAscOps('NPU', device_id=self.device.index)
        cfg = self.config
        base = f'{prefix}.' if prefix else ''
        self.names = [f'{base}model.layers.{i}.self_attn.attn' for i in range(cfg.num_hidden_layers)]
        backend = None
        if self.ngram and spec.num_speculative_tokens > 15:
            from .attention_backend import PyAscVerificationBackend
            backend = PyAscVerificationBackend
            logger.info('Using PyAsc causal verification metadata for up to %d target rows per request',
                        spec.num_speculative_tokens + 1)
        self.attention = nn.ModuleList(
            Attention(cfg.num_attention_heads, cfg.head_dim, cfg.head_dim**-0.5, num_kv_heads=cfg.num_key_value_heads,
                      cache_config=cache, prefix=name, attn_backend=backend) for name in self.names)
        self.plans = {'decode': OrderedDict(), 'prefill': OrderedDict(), 'long_prefill': OrderedDict()}
        self.prefill_group_rows = None
        self.plan_limits = {'decode': 4, 'prefill': 8, 'long_prefill': 1}
        self.reported_modes = set()

    def load_weights(self, weights):
        from qwen3_pyasc.kernels.gemm.panel_mlp import repack_nz_weight
        from qwen3_pyasc.model.rope_tables import prepare_rope_tables
        self.weights = load_weights(self.checkpoint, self.config, self.device, projection_layout='nz',
                                    join_gate_up=True, tensors=weights)
        for layer in self.weights.layers:
            # Retain the separate NZ panels for one- to four-row kernels.
            layer.qkv_panel_weight = torch.cat([repack_nz_weight(w, 512) for w in (layer.q, layer.k, layer.v)])
        self.vocab_panel = repack_nz_weight(self.weights.lm_head, 128)
        self.cos, self.sin = prepare_rope_tables(self.config, self.max_context, self.device, numerics='hf')
        return set()

    def embed_input_ids(self, input_ids):
        from qwen3_pyasc.kernels.packed_ops import embedding_packed
        ids = input_ids.to(torch.int32).contiguous()
        rows = torch.arange(ids.numel(), dtype=torch.int32, device=ids.device)
        return embedding_packed(ids.reshape(-1), self.weights.embedding, rows)

    def _window(self, ids, positions, table, slots, sequences, mode, caches, *, contiguous_kv=False, decode_rows=0,
                prefill_spans=None, sample_last=False):
        from qwen3_pyasc.model.hf_bf16 import canonical_layer, canonical_rmsnorm
        from qwen3_pyasc.runtime.decode_buffers import decode_layer
        from qwen3_pyasc.runtime.qwen_launch_args import cached_launch_arguments
        indices = torch.arange(ids.numel(), dtype=torch.int32, device=ids.device)
        hidden = self.embed_input_ids(ids)
        normalized = None
        # Only replace the existing ND-to-NZ copy. Retain the original
        # matmul input format and tiling for small and partially filled windows.
        fused_packing = ids.numel() >= 1024 and ids.numel() % 64 == 0
        with cached_launch_arguments():
            for i, layer in enumerate(self.weights.layers):
                key, value = caches[i]
                final_sample = sample_last and i == len(caches) - 1
                next_norm = None
                if mode == 'decode':
                    next_norm = (self.weights.layers[i + 1].input_norm if i +
                                 1 < len(caches) else self.weights.final_norm)
                with decode_layer(i):
                    result = canonical_layer(
                        hidden, layer, self.config, mode=mode, cos=self.cos, sin=self.sin, positions=positions,
                        k_cache=key, v_cache=value, table=table, slots=slots, sequences=sequences, indices=indices,
                        weights_layout='nz', exclusive_slots=True, normalized_input=normalized,
                        final_rows=[(ids.numel() - 1, sequences[-1][0])] if final_sample else None,
                        next_norm_weight=next_norm, contiguous_kv=contiguous_kv, decode_rows=decode_rows,
                        prefill_spans=None if final_sample else prefill_spans,
                        joined_qkv=getattr(layer, 'qkv_panel_weight', None) if ids.numel() >= 8 else None,
                        packed_mlp_input=fused_packing and bool(getattr(layer, 'mlp_panel', 0)))
                if next_norm is None:
                    hidden = result
                else:
                    hidden, normalized = result
            if normalized is None:
                normalized = canonical_rmsnorm(hidden, self.weights.final_norm, self.config.rms_norm_eps)
        return normalized[-1:] if sample_last else normalized

    def _prepared_window(self, inputs, sequences, caches, *, window=None, contiguous_kv=False, decode_rows=0):
        from qwen3_pyasc.adapters.vllm.graphs import WindowGraph
        from qwen3_pyasc.runtime.decode_buffers import DecodeBufferArena, create_prefill_arena
        # Prefill masks depend on absolute query ranges. Decode reads each request's position on device.
        mode = 'prefill' if window is not None else 'decode'
        geometry = tuple(sequences) if window is not None else max(start
                                                                   for _, _, _, start in sequences) // HF_DECODE_BUCKET
        if decode_rows:
            geometry = (decode_rows, max(s[3] for s in sequences[:decode_rows]) // HF_DECODE_BUCKET,
                        tuple(sequences[decode_rows:]))
        sample_last = (window is not None and not decode_rows
                       and getattr(self, 'worker_sample_only_rows', 0) == inputs[0].numel()
                       and sequences[0][0] == sequences[-1][0])
        key = (geometry, contiguous_kv, sample_last, tuple(inputs[2].shape),
               tuple((k.data_ptr(), v.data_ptr()) for k, v in caches))

        def sampling_output(output):
            if sample_last:
                # Preserve the row number used by the engine's logits gather.
                return torch.nn.functional.pad(output, (0, 0, inputs[0].numel() - 1, 0))
            return output

        long_prompt = window is not None and inputs[0].numel() > 1024
        kind = 'long_prefill' if long_prompt else mode
        plans = self.plans[kind]
        if key in plans:
            graph = plans[key]
            plans.move_to_end(key)
            output = graph.replay(inputs)
            if graph.hits == 1:
                logger.info('PyAsc NPU graph replay %s rows=%d', kind, inputs[0].numel())
            return sampling_output(output)
        if len(plans) >= self.plan_limits[kind]:
            _, old = plans.popitem(last=False)
            old.close()
        arena = (create_prefill_arena(self, inputs[0].numel(), [window], decode_rows=decode_rows) if window is not None
                 else DecodeBufferArena(max_bytes=(512 if inputs[0].numel() > 32 else 128) * 1024**2))
        spans = None
        if window is not None and inputs[0].numel() - decode_rows >= 512:
            from qwen3_pyasc.kernels.attention.pipelined_prefill import prepare_prompt_spans
            spans = prepare_prompt_spans(sequences[decode_rows:], arena)

        def forward(*stable):
            return self._window(*stable, sequences, mode, caches, contiguous_kv=contiguous_kv, decode_rows=decode_rows,
                                prefill_spans=spans, sample_last=sample_last)

        graph = WindowGraph(inputs, arena, forward)
        plans[key] = graph
        logger.info('Captured PyAsc %s graph rows=%d with %d launches', kind, inputs[0].numel(),
                    graph.launch_count // 2)
        if sample_last:
            logger.info('Last layer retained the sampled row after all %d paged KV writes', inputs[0].numel())
        return sampling_output(graph.first_output())

    def _mixed_window(self, ids, positions, table, slots, lengths, chunks, contiguous, caches):
        # Ascend orders active one-token decodes before new prompt chunks.
        d = next((i for i, n in enumerate(chunks) if n != 1), len(chunks))
        prompts = chunks[d:]
        if not d or not 1 <= len(prompts) <= 4 or len(set(prompts)) != 1 or prompts[0] % 128:
            return None
        if sum(prompts) > self.prefill_group_rows or len(set(lengths[d:])) != 1:
            return None
        bucket = (d + 15) // 16 * 16
        pad = bucket - d

        def insert(tensor, padding):
            return torch.cat((tensor[:d], padding, tensor[d:])) if pad else tensor

        stable = (insert(ids, ids.new_zeros(pad)), insert(positions, positions.new_zeros(pad)),
                  insert(table, table[:1].expand(pad, -1)), insert(slots, slots.new_full((pad, ), -1)))
        starts = [length - 1 for length in lengths[:d]] + [0] * pad
        sequences = [(i, i, 1, start) for i, start in enumerate(starts)]
        host_positions = starts.copy()
        for owner, count in enumerate(prompts, bucket):
            offset = len(host_positions)
            prefix = lengths[d] - count
            sequences.extend((owner, offset + i, 128, prefix + i) for i in range(0, count, 128))
            host_positions.extend(range(prefix, prefix + count))
        window = TokenWindow([], host_positions, sequences, [])
        out = self._prepared_window(stable, sequences, caches, window=window, contiguous_kv=all(contiguous[:d]),
                                    decode_rows=bucket)
        return torch.cat((out[:d], out[bucket:])) if pad else out

    def _decode_window(self, inputs, lengths, contiguous, caches):
        count = len(lengths)
        bucket = next(n for n in (1, 2, 4, 8, 16, 32, 64, 128, 256) if n >= count)
        starts = [length - 1 for length in lengths]
        pad = bucket - count
        if pad:
            ids, pos, table, slots = inputs
            inputs = (torch.cat((ids, ids.new_zeros(pad))), torch.cat(
                (pos, pos.new_zeros(pad))), torch.cat(
                    (table, table[:1].expand(pad, -1))), torch.cat((slots, slots.new_full((pad, ), -1))))
            starts.extend([0] * pad)
        if bucket > 32:
            # All 32-row attention partitions must use the recorded width.
            # Each actual position is supplied independently on the device.
            starts = [max(starts)] * bucket
        sequences = [(i, i, 1, start) for i, start in enumerate(starts)]
        return self._prepared_window(inputs, sequences, caches, contiguous_kv=all(contiguous))[:count]

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        if self.engine_decode is not None:
            return self.engine_decode.capture()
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
        contiguous = self._check_pages(caches, lengths, chunks, table, slots, pos,
                                       host=getattr(self, 'worker_host_metadata', None))
        if getattr(self, 'ngram', False) and 1 < max(chunks) <= 32 and rows <= 256:
            # Each target-model input owns its own position. Append the
            # entire draft once per layer; causal reads stop at that row.
            owners = [b for b, n in enumerate(chunks) for _ in range(n)]
            expanded = table.index_select(0, table.new_tensor(owners, dtype=torch.long))
            q_lengths = [p + 1 for n, count in zip(lengths, chunks) for p in range(n - count, n)]
            output = self._decode_window((ids, pos, expanded, slots), q_lengths, [contiguous[b] for b in owners],
                                         caches)
            return torch.nn.functional.pad(output,
                                           (0, 0, 0, positions.numel() - rows)) if rows < positions.numel() else output
        if self.prefill_group_rows is None:
            free, total = torch.npu.mem_get_info(self.device)
            self.prefill_group_rows = 4096 if total >= 48 * 1024**3 and free >= 4 * 1024**3 else 1024
            if total >= 48 * 1024**3 and free >= 8 * 1024**3:
                # A full prompt and its aligned partial prompt use different plans.
                # During admission and drain the active decode batch also changes.
                self.plan_limits.update(long_prefill=8, decode=24)
        mixed = self._mixed_window(ids, pos, table, slots, lengths, chunks, contiguous, caches)
        if mixed is not None:
            return torch.nn.functional.pad(mixed,
                                           (0, 0, 0, positions.numel() - rows)) if rows < positions.numel() else mixed
        parts = []
        for single, group in groupby(range(len(chunks)), key=lambda b: chunks[b] == 1):
            requests = list(group)
            if single:
                # The scheduler can append prompt chunks to a batch of running decode requests.
                width = 32
                for offset in range(0, len(requests), width):
                    batch = requests[offset:offset + width]
                    first, last = batch[0], batch[-1]
                    section = slice(ends[first] - 1, ends[last])
                    inputs = ids[section], pos[section], table[first:last + 1], slots[section]
                    parts.append(
                        self._decode_window(inputs, lengths[first:last + 1], contiguous[first:last + 1], caches))
                continue
            # Equal adjacent prompts share the token-local projections. Their
            # causal ranges still index distinct rows of the scheduler's table.
            if len(requests) > 1 and sum(chunks[b] for b in requests) <= self.prefill_group_rows:
                first, last = requests[0], requests[-1]
                start = ends[first] - chunks[first]
                sequences = []
                host_pos = []
                for b in requests:
                    offset = ends[b] - chunks[b] - start
                    prefix = lengths[b] - chunks[b]
                    host_pos.extend(range(prefix, lengths[b]))
                    sequences.extend(
                        (b - first, offset + i, min(128, chunks[b] - i), prefix + i) for i in range(0, chunks[b], 128))
                window = TokenWindow([], host_pos, sequences, [])
                inputs = ids[start:ends[last]], pos[start:ends[last]], table[first:last + 1], slots[start:ends[last]]
                parts.append(self._prepared_window(inputs, sequences, caches, window=window))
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
            self.reported_modes.add(mode)
        if rows < positions.numel():
            output = torch.nn.functional.pad(output, (0, 0, 0, positions.numel() - rows))
        return output

    def _check_pages(self, caches, lengths, chunks, table, slots, positions, *, host=None):
        from qwen3_pyasc.model.scheduling import contiguous_pages
        # Check the host scheduler's ownership contract before the fused kernel writes K/V.
        expected = []
        expected_positions = []
        pages = caches[0][0].shape[0]
        used = set()
        contiguous = []
        tables, write_slots, live_positions = host if host is not None else (table.tolist(), slots.tolist(),
                                                                             positions.tolist())
        for length, count, row in zip(lengths, chunks, tables):
            if not count <= length <= self.max_context or length > 128 * len(row):
                raise ValueError('Scheduled sequence exceeds its KV page table or context')
            active = row[:(length + 127) // 128]
            if min(active) < 0 or max(active) >= pages or len(set(active)) != len(active) or used.intersection(active):
                raise ValueError('Expected distinct vLLM-owned KV pages with prefix caching disabled')
            used.update(active)
            contiguous.append(contiguous_pages(active, length))
            for pos in range(length - count, length):
                expected_positions.append(pos)
                expected.append(row[pos // 128] * 128 + pos % 128)
        if write_slots != expected or live_positions != expected_positions:
            raise ValueError('vLLM token positions or write slots disagree with the KV page table')
        return contiguous

    def compute_logits(self, hidden_states):
        ready = getattr(self, 'ready_logits', None)
        self.ready_logits = None
        if ready is not None:
            expected, logits = ready
            # vLLM gathers the selected row before asking for its vocabulary
            # projection. Reuse only the exact hidden from the validated step.
            if (hidden_states.shape == expected.shape and hidden_states.dtype == expected.dtype
                    and hidden_states.device == expected.device and not torch.npu.is_current_stream_capturing()
                    and torch.equal(hidden_states, expected)):
                self.verified_head_hits = getattr(self, 'verified_head_hits', 0) + 1
                if self.verified_head_hits == 1 or self.verified_head_hits % 128 == 0:
                    logger.info('Reused verified HF BF16 vocabulary rows: %d', self.verified_head_hits)
                return logits.clone()
        return self._project_logits(hidden_states)

    def _project_logits(self, hidden_states):
        from asc.runtime.launcher import torch_npu_launch_batch
        from qwen3_pyasc.adapters.vllm.graphs import GraphLaunches
        from qwen3_pyasc.kernels.gemm.panel_mlp import project_mlp
        from qwen3_pyasc.kernels.vector_ops import cast_fp32
        if not hasattr(self, 'head_launches'):
            self.head_launches = GraphLaunches(self.device)
        with self.head_launches.on_stream(), torch_npu_launch_batch(synchronize=False):
            return cast_fp32(project_mlp(hidden_states.contiguous(), self.vocab_panel, 128, 'lm_head'))
