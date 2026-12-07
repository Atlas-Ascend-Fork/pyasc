# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Stage changing page tables before vLLM-Ascend replays its full decode graph."""
from functools import wraps

import torch
from asc.runtime.launcher import torch_npu_graph_capture, torch_npu_launch_batch
from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context

from .graphs import GraphLaunches
from qwen3_pyasc.runtime.decode_buffers import DecodeBufferArena


class EngineDecode(GraphLaunches):

    def __init__(self, model, rows, table, caches):
        super().__init__(model.device)
        self.model = model
        self.caches = caches
        self.ids = torch.zeros(rows, device=self.device, dtype=torch.int32)
        self.pos = torch.zeros_like(self.ids)
        self.slots = torch.full_like(self.ids, -1)
        self.table = table.new_zeros((rows, table.size(1)), dtype=torch.int32)
        # A graph can serve different context lengths. The paged kernel
        # reads the actual causal bounds from pos for every query row.
        self.segments = [(i, i, 1, model.max_context - 1) for i in range(rows)]
        self.arena = DecodeBufferArena(max_bytes=192 * 1024**2)
        with torch_npu_launch_batch():
            self.compute()

    def compute(self):
        with self.arena.activate(), self.on_stream():
            return self.model._window(self.ids, self.pos, self.table, self.slots, self.segments, 'decode', self.caches)

    def capture(self):
        context = torch_npu_graph_capture if torch.npu.is_current_stream_capturing() else torch_npu_launch_batch
        with context():
            return self.compute()

    def stage(self, ids, pos, meta, live):
        self.slots.fill_(-1)
        self.pos.zero_()
        self.table.zero_()
        if live:
            lengths = list(meta.seq_lens_list[:live])
            pages = meta.block_tables[:live].contiguous()
            slots = meta.slot_mapping[:live].contiguous()
            self.model._check_pages(self.caches, lengths, [1] * live, pages, slots, pos[:live])
            self.ids[:live].copy_(ids[:live])
            self.pos[:live].copy_(pos[:live])
            self.table[:live].copy_(pages)
            self.slots[:live].copy_(slots)


def install_engine_staging(runner):
    forward = runner._model_forward
    dummy_run = runner._dummy_run
    dummy = False
    plans = {}

    @wraps(dummy_run)
    def dummy_forward(*args, **kwargs):
        nonlocal dummy
        dummy = True
        try:
            return dummy_run(*args, **kwargs)
        finally:
            dummy = False

    runner._dummy_run = dummy_forward

    @wraps(forward)
    def stage(num_tokens_padded, input_ids=None, positions=None, intermediate_tensors=None, inputs_embeds=None,
              **kwargs):
        ctx = get_forward_context()
        if ctx.cudagraph_runtime_mode != CUDAGraphMode.FULL and not (dummy and ctx.attn_metadata):
            return forward(num_tokens_padded, input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs)
        model = runner.get_model()
        meta = ctx.attn_metadata[model.names[0]]
        if dummy and num_tokens_padded not in (1, 2, 4, 8, 16, 32):
            return torch.zeros((num_tokens_padded, model.config.hidden_size), dtype=torch.bfloat16, device=model.device)
        if num_tokens_padded not in plans:
            caches = [attn.kv_cache[ctx.virtual_engine] for attn in model.attention]
            plans[num_tokens_padded] = EngineDecode(model, num_tokens_padded, meta.block_tables, caches)
        plan = plans[num_tokens_padded]
        live = 0 if dummy else runner.input_batch.num_reqs
        if live and (meta.num_actual_tokens != live
                     or list(meta.actual_seq_lengths_q[:live]) != list(range(1, live + 1))):
            raise ValueError('Full decode graph requires one scheduled token per active request')
        plan.stage(input_ids, positions, meta, live)
        model.engine_decode = plan
        try:
            return forward(num_tokens_padded, input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs)
        finally:
            model.engine_decode = None

    runner._model_forward = stage
