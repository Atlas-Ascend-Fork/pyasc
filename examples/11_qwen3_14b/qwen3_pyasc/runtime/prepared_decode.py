# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Prepared BF16 decode: stable scratch and one ordered native submission."""

import threading

import torch

from qwen3_pyasc.runtime.decode_buffers import DecodeBufferArena
from qwen3_pyasc.model.scheduling import HF_DECODE_BUCKET


class PreparedDecodeExecutor:
    """Own one bounded plan; rebuild only when its attention bucket changes.

    Kernels and their arithmetic are unchanged. The native stream executes all
    commands in order, so stage scratch can be reused across layers and request
    segments without keeping forty independent sets of intermediates alive.
    Public output tensors are copied out to retain ordinary call ownership.
    """

    def __init__(self, runner):
        self.runner = runner
        self.sequence = None
        self.arena = None
        self.outputs = None
        self.inputs = None
        self.packed_inputs = None
        self.patches_end = False
        self.signature = None
        self.builds = 0
        self.replays = 0
        self._lock = threading.RLock()

    def close(self):
        if self.sequence is not None:
            self.sequence.close()
            self.sequence = None
        if self.arena is not None:
            self.arena.clear()
            self.arena = None
        self.outputs = None
        self.inputs = None
        self.packed_inputs = None
        self.patches_end = False
        self.signature = None

    def _signature(self, ids, table, lengths):
        import os
        runner = self.runner
        bucket = HF_DECODE_BUCKET if runner.numerics == 'hf' else 512
        return (len(lengths), (max(lengths) + bucket - 1) // bucket, tuple(table.shape), runner.k_cache.data_ptr(),
                runner.v_cache.data_ptr(), runner.rope_cos.data_ptr(), runner.rope_sin.data_ptr(), id(runner.weights),
                ids.device, ids.dtype, runner.numerics, runner.weights.projection_layout,
                os.environ.get('PYASC_BATCHED_ATTENTION', '1'))

    @staticmethod
    def _publish(value, destination, runner):
        if destination is None:
            return value.clone()
        runner._check(destination, value.dtype, 'prepared output')
        if destination.shape != value.shape:
            raise ValueError('Prepared output shape differs from the regular interface')
        destination.copy_(value)
        return destination

    def decode(self, ids, seq_lens, table, slots, windows, lengths, out=None, sampled_ids=None, next_hidden=None, *,
               host_storage=None, contiguous_kv=False):
        from qwen3_pyasc.runtime.qwen_replay import capture_prepared_launches

        with self._lock:
            signature = self._signature(ids, table, lengths), contiguous_kv
            if signature != self.signature:
                self.close()
                arena = DecodeBufferArena(max_bytes=(128 if len(lengths) >= 8 else 64) * 1024**2)
                runner = self.runner
                hidden = torch.empty((len(lengths), runner.config.hidden_size), dtype=torch.bfloat16,
                                     device=runner.device)
                # Each decode window has one position per active request. Keep its
                # inputs at stable addresses shared by all forty recorded layers.
                if len(windows) != 1:
                    raise ValueError('Prepared decode requires one window')
                packed_inputs = None
                if host_storage is None:
                    stable_ids = ids.view(-1).clone()
                    stable_table, stable_slots = table.clone(), slots.clone()
                    positions = runner._indices(windows[0].positions)
                else:
                    packed_inputs = host_storage.to(runner.device)

                    def device_view(source):
                        return packed_inputs.narrow(0, source.storage_offset(), source.numel()).view(source.shape)

                    stable_ids = device_view(ids).view(-1)
                    stable_table, stable_slots = device_view(table), device_view(slots)
                    positions = device_view(seq_lens)
                try:
                    with arena.activate(), capture_prepared_launches() as sequence:
                        logits = runner._run(stable_ids, stable_table, stable_slots, windows, len(lengths), None,
                                             hidden, 'decode', decode_positions=positions, contiguous_kv=contiguous_kv)
                        selected = runner.compute.greedy(logits, runner.config.vocab_size)
                except BaseException:
                    arena.clear()
                    raise
                self.sequence, self.arena = sequence, arena
                self.inputs = stable_ids, stable_table, stable_slots, positions
                self.packed_inputs = packed_inputs
                self.patches_end = bool(sequence.argument_bindings('end'))
                self.outputs = logits, selected, hidden
                self.signature = signature
                self.builds += 1
            else:
                sequence = self.sequence
                length = lengths[0]
                if host_storage is not None:
                    # Every recorded input view aliases this one stable device allocation.
                    self.packed_inputs.copy_(host_storage)
                else:
                    stable_ids, stable_table, stable_slots, positions = self.inputs
                    stable_ids.copy_(ids.view(-1))
                    stable_table.copy_(table)
                    stable_slots.copy_(slots)
                    if min(lengths) != max(lengths):
                        torch.sub(seq_lens, 1, out=positions)
                    else:
                        positions.fill_(length - 1)
                # HF reads the stable positions for both RoPE and each causal limit.
                if self.runner.numerics != 'hf':
                    sequence.patch_scalar('start', length - 1)
                    sequence.patch_scalar('history_end', length)
                    if self.patches_end:
                        sequence.patch_scalar('end', length)
                # Torch produces the input and metadata on its own stream.
                # Bridge once at the step boundary; the native batch performs
                # its own completion synchronization before any output read.
                torch.npu.synchronize(self.runner.device)
                sequence.run()
                self.replays += 1
            return tuple(
                self._publish(value, destination, self.runner)
                for value, destination in zip(self.outputs, (out, sampled_ids, next_hidden)))
