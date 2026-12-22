# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Capture and replay single-window and grouped prefill graphs."""
from collections import OrderedDict
from threading import Lock

import torch
from asc.runtime.launcher import torch_npu_graph_capture, torch_npu_launch_batch

from qwen3_14b.config import PAGE, PREFILL_ROWS
from qwen3_14b.kernels.gemm.ordered_matmul import natural_panels, schedule, short_order_schedule
from qwen3_14b.model.pages import Window


class PrefillReplay:

    def __init__(self):
        self.lock = Lock()
        self.entries = {}
        self.recent = OrderedDict()
        self.seen = set()
        self.pool = None
        self.owner = None

    def run(self, model, ids, w, caches):
        rows, live, start = PREFILL_ROWS, len(w.slots), w.positions[0]
        # Short, complete prompts can replay at their native row count and reduction order.
        exact = 1 < live < rows and not start and not w.row_offset and live == w.logical_rows and len(w.sequences) == 1
        if exact:
            rows = live
        elif (not 3 * rows // 4 <= live <= rows or len(w.sequences) != 1 or w.logical_rows not in (1024, 4096)
              or start != w.row_offset or start % PREFILL_ROWS or start + rows > w.logical_rows):
            return None
        current = torch.npu.current_stream(model.device)
        key = (start, w.logical_rows)
        with self.lock:
            if self.owner is not None and self.owner != current.npu_stream:
                return None
            if exact and self.pool is not None and self.layers[0][0].stride() != caches[0][0].stride():
                return None
            if key not in self.seen:
                self.seen.add(key)
                return None
            # Bound optional shapes separately so they never evict full-window graphs.
            entries = self.recent if exact else self.entries
            if exact:
                if key in entries:
                    entries.move_to_end(key)
                else:
                    if torch.npu.mem_get_info(model.device)[0] < 4 * 1024**3:
                        return None
                    if len(entries) >= 8:
                        current.synchronize()
                        entries.popitem(last=False)
            if self.pool is None:
                self.owner = current.npu_stream
                self.stream = torch.npu.Stream(device=model.device)
                pages = (min(model.context, 4096) + PAGE - 1) // PAGE
                # Preserve the caller's page stride to reuse the same warmed kernels.
                by_head = caches[0][0].stride(1) == 128
                layout = (8, PAGE, 128) if by_head else (PAGE, 8, 128)
                pool = torch.empty((len(caches), 2, pages, *layout), device=model.device, dtype=torch.bfloat16)
                self.pool = pool.transpose(3, 4) if by_head else pool
                self.layers = [tuple(pair.unbind()) for pair in self.pool.unbind()]
            prefix = start // PAGE
            end = (start + rows + PAGE - 1) // PAGE
            full, tail = divmod(live, PAGE)
            actual_pages = w.table[0][:prefix + full + bool(tail)]
            if prefix:
                source = actual_pages[:prefix]
                dense = source[-1] - source[0] + 1 == len(source) and all(b == a + 1
                                                                          for a, b in zip(source, source[1:]))
                index = None if dense else torch.tensor(source, device=model.device, dtype=torch.long)
                for original, local in zip(caches, self.layers):
                    for a, b in zip(original, local):
                        b[:prefix].copy_(a.narrow(0, source[0], prefix) if dense else a.index_select(0, index))
            if key not in entries:
                tok = ids.new_zeros((rows, ))
                tok[:live].copy_(ids)
                positions = list(range(start, start + rows))
                capture = Window(0, [(0, 0, rows, start)], [list(range(end))], positions, positions, w.logical_rows,
                                 start)
                pos = model.integer(positions)
                indices = torch.arange(rows, device=model.device, dtype=torch.int32)
                table = model.integer([list(range(end))])
                self.stream.wait_stream(current)
                with torch.npu.stream(self.stream):
                    pinned = [pos, indices, table]
                    if w.logical_rows == 1024:
                        pinned.extend(short_order_schedule(rows, role, model.device)[0] for role in ('gate_up', 'down'))
                    for role, k, n in (("qkv", 5120, 7168), ("q", 5120, 5120), ("kv", 5120, 2048), ("o", 5120, 5120),
                                       ("gate_up", 5120, 34816), ("down", 17408, 5120)):
                        pinned.append(schedule(rows, role, k, n, w.logical_rows, start, model.device)[0])
                    # The first native execution already warmed this exact shape.
                    # Padded windows still need a run with the private dimensions.
                    if not exact:
                        with torch_npu_launch_batch(synchronize=False):
                            first_output = model._window(tok, capture, self.layers, pos, pos, indices, table)
                        self.stream.synchronize()
                    graph = torch.npu.NPUGraph()
                    with torch.npu.graph(graph, stream=self.stream), torch_npu_graph_capture():
                        hidden = model._window(tok, capture, self.layers, pos, pos, indices, table)
                current.wait_stream(self.stream)
                entries[key] = graph, tok, hidden, pinned
                if exact:
                    graph.replay()
                else:
                    hidden = first_output
            else:
                graph, tok, hidden, _ = entries[key]
                tok[:live].copy_(ids)
                if live < rows:
                    tok[live:].zero_()
                graph.replay()
            dest = actual_pages[prefix:prefix + full]
            dense = all(b == a + 1 for a, b in zip(dest, dest[1:]))
            index = None if dense else torch.tensor(dest, device=model.device, dtype=torch.long)
            for original, local in zip(caches, self.layers):
                for a, b in zip(original, local):
                    if full and dense:
                        a.narrow(0, dest[0], full).copy_(b[prefix:prefix + full])
                    elif full:
                        a.index_copy_(0, index, b[prefix:prefix + full])
                    if tail:
                        a[actual_pages[-1], :tail].copy_(b[prefix + full, :tail])
            return hidden[:live].clone()


def natural_window(w):
    return (len(w.sequences) == 1 and w.positions[0] == w.row_offset
            and natural_panels(len(w.positions), w.logical_rows))


def panel_rows(w):
    return (w.row_offset % 128 + len(w.positions) + 127) // 128 * 128


def compatible(w):
    return (w.logical_rows == 1 and len(w.positions) <= 32 or natural_window(w) or w.logical_rows > 1
            and len(w.sequences) == 1 and w.positions[0] == w.row_offset and w.row_offset % 16 == 0)


def panel_windows(plan):
    """Keep the request's native reduction shape when separating an incomplete panel."""
    for w in plan:
        rows = len(w.positions)
        full = rows // 256 * 256
        if (full == rows or len(w.sequences) != 1 or w.logical_rows <= 1 or w.positions[0] != w.row_offset
                or not natural_panels(full, w.logical_rows)):
            yield w
            continue
        for begin, end in ((0, full), (full, rows)):
            yield Window(w.offset + begin, [(0, 0, end - begin, w.positions[begin])], w.table, w.positions[begin:end],
                         w.slots[begin:end], w.logical_rows, w.row_offset + begin)


def prefill_groups(plan):
    """Retain scheduler order and group up to the original four aligned prefill windows."""
    group = []
    total = 0
    for w in panel_windows(plan):
        if group and (not compatible(w) or total + panel_rows(w) > 4096 or
                      (natural_window(w) != natural_window(group[-1])) or
                      (w.logical_rows == 1 and group[-1].logical_rows == 1)):
            yield group
            group = []
            total = 0
        if not compatible(w):
            yield [w]
            continue
        group.append(w)
        total += panel_rows(w)
    if group:
        yield group


class SharedPrefill:

    def __init__(self):
        self.lock = Lock()
        self.graphs = OrderedDict()
        self.pending = OrderedDict()
        self.cache = None
        self.stream = None

    def run(self, model, ids, group, caches, *, sample_stride=0):
        with self.lock:
            return self._replay(model, ids, group, caches, sample_stride)

    def _replay(self, model, ids, group, caches, sample_stride):
        dev = ids.device
        current = torch.npu.current_stream(dev)
        binding = (tuple(
            (t.data_ptr(), t.shape[0]) for pair in caches for t in pair), current.npu_stream, caches[0][0].stride())
        if self.cache != binding:
            if self.graphs:
                torch.npu.synchronize(dev)
                self.graphs.clear()
            self.pending.clear()
            self.cache = binding
        if self.stream is None:
            self.stream = torch.npu.Stream(device=dev)
        pos, slots, tables, sequences, select, live, layout = [], [], [], [], [], [], []
        for w in group:
            count = len(w.slots)
            padded = panel_rows(w)
            left = w.row_offset % 128
            right = padded - left - count
            row = len(slots) + left
            owner = len(tables)
            select.extend([w.offset] * left)
            select.extend(range(w.offset, w.offset + count))
            select.extend([w.offset] * right)
            live.extend(range(row, row + count))
            pos.extend([0] * left + w.positions + [0] * right)
            slots.extend([-1] * left + w.slots + [-1] * right)
            tables.extend(w.table)
            sequences.append((owner, row, count, w.sequences, w.logical_rows, w.row_offset))
            layout.append((padded, w.logical_rows, w.row_offset - left))
        width = max(len(t) for t in tables)
        blocks = [t + [0] * (width - len(t)) for t in tables]
        shape = tuple(layout)
        # Decode ranges are replayed at the width recorded for their own maximum position.
        from qwen3_14b.kernels.attention.paged_attention import HF_DECODE_BUCKET

        def widths(w):
            # Ragged 17–31 row windows issue two independent attention launches.
            step = 16 if w.logical_rows == 1 and 16 < len(w.positions) < 32 else len(w.positions)
            return tuple(max(w.positions[i:i + step]) // HF_DECODE_BUCKET for i in range(0, len(w.positions), step))

        key = (sample_stride, shape, width,
               tuple((w.row_offset, len(w.positions), len(w.sequences), widths(w)) for w in group))
        valid = ids.new_tensor(live, dtype=torch.long) if len(live) != len(slots) else None
        gather = ids.new_tensor(select, dtype=torch.long)
        values = ids.index_select(0, gather), model.integer(pos), model.integer(slots), model.integer(blocks)
        if key not in self.graphs:
            # When all four slots are in use, run a new shape directly
            # until it recurs. Keep only keys, never graph buffers or KV.
            if len(self.graphs) >= 4:
                if key not in self.pending:
                    if len(self.pending) >= 32:
                        self.pending.popitem(last=False)
                    self.pending[key] = None
                    tok, p, mapping, table = values
                    idx = torch.arange(len(slots), device=dev, dtype=torch.int32)
                    w = Window(0, sequences, blocks, pos, slots, shape)
                    with torch_npu_launch_batch(synchronize=False):
                        out = model._window(tok, w, caches, p, mapping, idx, table, sample_stride)
                    return out.index_select(0, valid) if valid is not None else out
                del self.pending[key]
                torch.npu.synchronize(dev)
                self.graphs.popitem(last=False)
            stable = tuple(t.clone() for t in values)
            tok, p, mapping, table = stable
            idx = torch.arange(len(slots), device=dev, dtype=torch.int32)
            w = Window(0, sequences, blocks, pos, slots, shape)
            self.stream.wait_stream(current)
            with torch.npu.stream(self.stream):
                refs = [idx]
                if all(n == 1024 and logical == 1024 for n, logical, _ in shape):
                    refs.extend(short_order_schedule(len(slots), role, dev)[0] for role in ('gate_up', 'down'))
                if not natural_panels(len(slots), shape):
                    for role, k, n in (("q", 5120, 5120), ("kv", 5120, 2048), ("o", 5120, 5120),
                                       ("gate_up", 5120, 34816), ("down", 17408, 5120)):
                        refs.append(schedule(len(slots), role, k, n, shape, 0, dev)[0])
                if sample_stride:
                    for role, k, n in (("o", 5120, 5120), ("gate_up", 5120, 34816), ("down", 17408, 5120)):
                        refs.append(schedule(len(group), role, k, n, sample_stride, 0, dev)[0])
                with torch_npu_launch_batch(synchronize=False):
                    first_output = model._window(tok, w, caches, p, mapping, idx, table, sample_stride)
                self.stream.synchronize()
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph, stream=self.stream), torch_npu_graph_capture():
                    out = model._window(tok, w, caches, p, mapping, idx, table, sample_stride)
            current.wait_stream(self.stream)
            self.graphs[key] = graph, stable, out, refs
            out = first_output
        else:
            self.graphs.move_to_end(key)
            graph, stable, out, _ = self.graphs[key]
            for dest, src in zip(stable, values):
                dest.copy_(src)
            graph.replay()
        return out.index_select(0, valid) if valid is not None else out.clone()
