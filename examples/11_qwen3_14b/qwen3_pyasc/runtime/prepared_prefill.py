# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Owned native replay of bounded single-request prompt geometry."""
import os
import threading
import torch
from qwen3_pyasc.runtime.decode_buffers import create_prefill_arena
from qwen3_pyasc.runtime.prepared_decode import PreparedDecodeExecutor


class PreparedPrefillExecutor:
    """Cache one complete prompt plan, including every causal prefill window.

    Positions and row maps belong to the immutable geometry. Each replay
    copies IDs, page table and physical slots into storage owned by this plan.
    All prefix KV is recomputed.
    """

    def __init__(self, runner):
        self.runner = runner
        self.sequence = None
        self.arena = None
        self.output = None
        self.inputs = None
        self.signature = None
        self.builds = self.replays = 0
        self.lock = threading.RLock()

    def close(self):
        if self.sequence is not None:
            self.sequence.close()
            self.sequence = None
        if self.arena is not None:
            self.arena.clear()
            self.arena = None
        self.output = None
        self.inputs = None
        self.signature = None

    def run(self, ids, table, slots, windows, out):
        from qwen3_pyasc.runtime.qwen_replay import capture_prepared_launches
        runner = self.runner
        geometry = tuple((tuple(w.token_indices), tuple(w.input_indices), tuple(w.positions), tuple(w.sequences),
                          tuple(w.final_rows)) for w in windows)
        signature = (tuple(ids.shape), ids.dtype, ids.device, tuple(table.shape), tuple(slots.shape), geometry,
                     runner.k_cache.data_ptr(), runner.v_cache.data_ptr(), runner.rope_cos.data_ptr(),
                     runner.rope_sin.data_ptr(), id(runner.weights), getattr(runner, 'numerics', 'native'),
                     runner.weights.projection_layout, os.environ.get('PYASC_BATCHED_ATTENTION', '1'))
        with self.lock:
            if signature != self.signature:
                self.close()
                arena = create_prefill_arena(runner, ids.numel(), windows)
                stable_ids, stable_table, stable_slots = ids.clone(), table.clone(), slots.clone()
                try:
                    with arena.activate(), capture_prepared_launches() as sequence:
                        output = runner._run(stable_ids, stable_table, stable_slots, windows, 1, None)
                except BaseException:
                    arena.clear()
                    raise
                self.sequence, self.arena, self.output = sequence, arena, output
                self.inputs = stable_ids, stable_table, stable_slots
                self.signature = signature
                self.builds += 1
            else:
                sequence = self.sequence
                stable_ids, stable_table, stable_slots = self.inputs
                stable_ids.copy_(ids)
                stable_table.copy_(table)
                stable_slots.copy_(slots)
                torch.npu.synchronize(runner.device)
                sequence.run()
                self.replays += 1
            return PreparedDecodeExecutor._publish(self.output, out, runner)
