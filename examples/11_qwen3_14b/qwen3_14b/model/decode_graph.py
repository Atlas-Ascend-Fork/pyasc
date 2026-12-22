# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Replay a warmed decode window with mutable token IDs, positions, slots and page tables."""
from collections import OrderedDict

import torch
from asc.runtime.launcher import torch_npu_graph_capture, torch_npu_launch_batch

from qwen3_14b.config import PAGE
from qwen3_14b.kernels.attention.paged_attention import HF_DECODE_BUCKET, _qk_intervals
from qwen3_14b.kernels.gemm.ordered_matmul import schedule
from qwen3_14b.model.pages import Window


class DecodeGraphs:
    """One owner per cache pool. Each recording retains all external storage it references."""

    def __init__(self):
        self.entries = OrderedDict()
        self.cache_storage = None
        self.stream = None

    def run(self, model, ids, window, caches):
        device = ids.device
        current = torch.npu.current_stream(device)
        storage = (caches[0][0].stride(), tuple(tensor.data_ptr() for pair in caches for tensor in pair))
        if self.cache_storage != storage:
            if self.entries:
                torch.npu.synchronize(device)
                self.entries.clear()
            self.cache_storage = storage
            free, total = torch.npu.mem_get_info(device)
            self.capacity = 24 if total >= 48 * 1024**3 and free >= 8 * 1024**3 else 4
        if self.stream is None:
            self.stream = torch.npu.Stream(device=device)
        width = max(window.positions) // HF_DECODE_BUCKET + 1
        live = ids.numel()
        rows = 1 << (live - 1).bit_length()
        padding = rows - live
        if padding:
            ids = torch.cat((ids, ids.new_zeros(padding)))
        positions = window.positions + [0] * padding
        slots = window.slots + [-1] * padding
        tables = window.table + [window.table[0]] * padding
        columns = width * (HF_DECODE_BUCKET // PAGE)
        table = [page for row in tables for page in row[:columns] + [0] * max(0, columns - len(row))]
        if caches[0][0].stride(1) == 128:
            # The pinned allocator tracks in-flight DMA before recycling the host storage.
            host = torch.tensor(positions + slots + table, dtype=torch.int32, pin_memory=True)
            metadata = host.to(device=device, non_blocking=True)
        else:
            metadata = model.integer(positions + slots + table)
        # Page IDs and the active QK interval are device inputs, not graph variants.
        key = (rows, width, current.npu_stream)
        inputs = (ids, metadata)
        if key not in self.entries:
            if len(self.entries) >= self.capacity:
                torch.npu.synchronize(device)
                self.entries.popitem(last=False)
            window = Window(0, [(i, i, 1, p) for i, p in enumerate(positions)], tables, positions, slots)
            window.decode_layout = "paged"
            stable = tuple(t.clone() for t in inputs)
            tok, packed = stable
            positions, mapping = packed[:rows], packed[rows:2 * rows]
            blocks = packed[2 * rows:].view(rows, columns)
            indices = torch.arange(rows, device=device, dtype=torch.int32)
            graph = torch.npu.NPUGraph()
            self.stream.wait_stream(current)
            with torch.npu.stream(self.stream):
                # Keep cached schedules and indices valid across later eager requests.
                external = [indices, _qk_intervals(device)]
                for role, k, n in (("qkv", 5120, 7168), ("o", 5120, 5120), ("gate_up", 5120, 34816), ("down", 17408,
                                                                                                      5120)):
                    external.append(schedule(ids.numel(), role, k, n, 1, 0, device)[0])
                with torch_npu_launch_batch(synchronize=False):
                    first_output = model._window(tok, window, caches, positions, mapping, indices, blocks)
                self.stream.synchronize()
                with torch.npu.graph(graph, stream=self.stream), torch_npu_graph_capture():
                    out = model._window(tok, window, caches, positions, mapping, indices, blocks)
            current.wait_stream(self.stream)
            self.entries[key] = (graph, stable, out, external)
            out = first_output
        else:
            self.entries.move_to_end(key)
            graph, stable, out, _ = self.entries[key]
            for target, value in zip(stable, inputs):
                target.copy_(value)
            graph.replay()
        # Another window may replay the same recording before the caller consumes this row.
        return out[:live].clone()
