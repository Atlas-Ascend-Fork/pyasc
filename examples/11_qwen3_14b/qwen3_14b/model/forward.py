# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""One BF16 decoder for standalone and vLLM. Each window owns its cache writes."""
from threading import Lock

import asc.runtime.config as runtime
import torch
import torch_npu  # noqa: F401  # Register NPU devices before constructing the model.
from asc.runtime.launcher import torch_npu_launch_batch

from qwen3_14b.config import HF_MAX_CONTEXT, KV_PAGE_STRIDES, PAGE
from qwen3_14b.kernels.attention.decode import grouped_decode_attention
from qwen3_14b.kernels.attention.paged_attention import attend
from qwen3_14b.kernels.embedding import embedding_packed
from qwen3_14b.kernels.gemm.fused_gate_up import project_activated_gate
from qwen3_14b.kernels.gemm.ordered_matmul import natural_panels, project
from qwen3_14b.kernels.gemm.panel_projection import mlp_panel, vocabulary_projection
from qwen3_14b.kernels.gemm.tiling import reduction_order
from qwen3_14b.kernels.launch import launch
from qwen3_14b.kernels.rmsnorm import canonical_add, canonical_rmsnorm
from qwen3_14b.kernels.rope_kv import joined_norm_rope_store, joined_row_norm_rope_store, prepare_hf_tables_npu
from qwen3_14b.kernels.swiglu import canonical_swiglu
from qwen3_14b.model.pages import decode_runs
from qwen3_14b.model.prefill_graph import PrefillReplay, SharedPrefill, prefill_groups
from qwen3_14b.model.weights import load


class Model:

    def __init__(self, checkpoint, context, device="npu:0"):
        device = torch.device(device)
        if device.type != "npu":
            raise ValueError("The BF16 decoder requires an NPU")
        self.device = torch.device("npu", torch.npu.current_device() if device.index is None else device.index)
        torch.npu.set_device(self.device)
        runtime.set_platform(runtime.Backend.NPU, device_id=torch.npu.current_device())
        if not 1 <= context <= HF_MAX_CONTEXT:
            raise ValueError(f"Context must be in [1,{HF_MAX_CONTEXT}]")
        self.weights = load(checkpoint, self.device)
        self.config = self.weights.config
        if context > self.config.max_position_embeddings:
            raise ValueError("Context exceeds checkpoint configuration")
        self.context = context
        self.prefill = PrefillReplay()
        self.shared_prefill = SharedPrefill()
        self._batch_buffers = None
        self._batch_lock = Lock()
        inverse = 1.0 / (self.config.rope_theta**(torch.arange(0, 128, 2, dtype=torch.float32, device="cpu") / 128))
        self.cos, self.sin = prepare_hf_tables_npu(inverse, context, self.device)

    def integer(self, values):
        return torch.as_tensor(values, dtype=torch.int32, device=self.device).contiguous()

    def embed(self, ids):
        indices = torch.arange(ids.numel(), dtype=torch.int32, device=self.device)
        return embedding_packed(ids, self.weights.embedding, indices)

    def _layer(self, hidden, w, cache, positions, slots, indices, table, sequences, logical_rows, row_offset,
               decode_layout, sample_stride=0, delta=None):
        eps = self.config.rms_norm_eps
        grouped = isinstance(logical_rows, tuple)
        natural = natural_panels(hidden.shape[0], logical_rows)
        use_nz = natural or grouped or hidden.shape[0] == 1024 and logical_rows in (1024,
                                                                                    4096) and row_offset % 1024 == 0
        if delta is None:
            norm = canonical_rmsnorm(hidden, w.input_norm, eps, packed_output=use_nz)
        else:
            hidden, norm = canonical_rmsnorm(hidden, w.input_norm, eps, residual_delta=delta, packed_output=use_nz)
        packed = project(norm, w.qkv, 512, "qkv", logical_rows, row_offset, packed_input=use_nz)
        rows = packed.shape[0]
        q = packed.new_empty((rows, 40, 128))
        k = packed[:, 5120:6144].view(rows, 8, 128)
        v = packed[:, 6144:].view(rows, 8, 128)
        key, value = cache
        args = (packed, w.q_norm, w.k_norm, self.cos, self.sin, positions, q, key, value, slots, indices, rows,
                self.context, float(eps), rows, key.shape[0] * PAGE)
        if rows >= 128:
            launch(joined_row_norm_rope_store, 40, self.device, *args, key.stride(1) == 128)
        else:
            kb = min(8, rows)
            launch(joined_norm_rope_store, kb + min(32, rows * 5), self.device, *args, kb, key.stride(1) == 128)
        if decode_layout:
            attended = grouped_decode_attention(q, key, value, table, positions, sequences)
        else:
            attended = attend(q, k, v, key, value, table, slots, sequences, indices, positions=positions,
                              logical_rows=logical_rows, row_offset=row_offset)
        if sample_stride:
            # All positions have committed K/V. Only selected rows feed logits,
            # with each projection retaining the full prompt's reduction order.
            hidden = hidden[sample_stride - 1::sample_stride].contiguous()
            attended = attended[sample_stride - 1::sample_stride].contiguous()
            logical_rows = sample_stride
            natural = grouped = use_nz = False
        projected = project(attended, w.output, 5120, "o", logical_rows, row_offset)
        residual, norm = canonical_rmsnorm(hidden, w.post_norm, eps, residual_delta=projected, packed_output=use_nz)
        if natural:
            # In NZ each projection half is contiguous, including every row of its last 16-channel fragment.
            down = mlp_panel(project_activated_gate(norm, w.gate_up, False), w.down)
        else:
            short_nz = use_nz and (logical_rows == 1024 or grouped and all(n == size == 1024
                                                                           for n, size, _ in logical_rows))
            if short_nz:
                activated = project_activated_gate(norm, w.gate_up, True)
            else:
                gates = project(norm, w.gate_up, 512, "gate_up", logical_rows, row_offset, packed_input=use_nz)
                activated = canonical_swiglu(gates)
            down = project(activated, w.down, 512, "down", logical_rows, row_offset, packed_input=short_nz)
        return residual, down

    @staticmethod
    def can_sample_ends(plan):
        length = plan[0].logical_rows
        if length < 256 or length % 256 or length * len(plan) > 4096:
            return False
        if any(w.logical_rows != length or len(w.positions) != length or w.row_offset or len(w.sequences) != 1
               or w.positions[0] != 0 for w in plan):
            return False
        # Compaction must not move a selected row into a different reduction stripe.
        for n, k in ((5120, 5120), (17408, 5120), (5120, 17408)):
            order = reduction_order(length, n, k)
            if order and order[0] == "row":
                return False
        return True

    def _window(self, ids, w, caches, pos, slots, indices, table, sample_stride=0):
        hidden = embedding_packed(ids, self.weights.embedding, indices)
        # Carry the two operands to the next input norm. The fused kernel
        # rounds their sum to BF16 before it evaluates the variance.
        delta = None
        for layer, cache in zip(self.weights.layers, caches):
            stride = sample_stride if layer is self.weights.layers[-1] else 0
            hidden, delta = self._layer(hidden, layer, cache, pos, slots, indices, table, w.sequences, w.logical_rows,
                                        w.row_offset, w.decode_layout, stride, delta)
        hidden = canonical_add(hidden, delta)
        return canonical_rmsnorm(hidden, self.weights.norm, self.config.rms_norm_eps)

    def forward(self, ids, plan, caches, *, graphs=None, sample_ends=False):
        """Return normalized hidden rows; caller has validated the logical page plan."""
        if len(caches) != len(self.weights.layers) or not plan:
            raise ValueError("Expected one KV cache per layer and a nonempty plan")
        expected = (caches[0][0].shape[0], PAGE, 8, 128)
        strides = caches[0][0].stride()
        if strides not in KV_PAGE_STRIDES:
            raise ValueError("Expected dense BSND or BNSD KV pages")
        for key, value in caches:
            for tensor in (key, value):
                if (tensor.shape != expected or tensor.stride() != strides or tensor.device != self.device
                        or tensor.dtype != torch.bfloat16):
                    raise ValueError("Expected matching BF16 [pages,128,8,128] cache views on the model device")
        ids = self.integer(ids)
        if ids.ndim != 1 or sum(len(w.slots) for w in plan) != ids.numel():
            raise ValueError("Input IDs must cover exactly the scheduled rows")
        if sample_ends:
            if not self.can_sample_ends(plan):
                raise ValueError("Expected complete equal-length prompts with row-independent projection order")
            return self.shared_prefill.run(self, ids, plan, caches, sample_stride=plan[0].logical_rows)
        output = []
        groups = prefill_groups(decode_runs(plan)) if graphs is not None else ([w] for w in plan)
        for group in groups:
            if len(group) > 1 and any(w.logical_rows > 1 for w in group):
                output.append(self.shared_prefill.run(self, ids, group, caches))
                continue
            w, = group
            rows = len(w.positions)
            if graphs is not None and w.logical_rows > 1:
                replayed = self.prefill.run(self, ids[w.offset:w.offset + rows], w, caches)
                if replayed is not None:
                    output.append(replayed)
                    continue
            token_ids = ids[w.offset:w.offset + rows]
            if graphs is not None and w.logical_rows == 1:
                hidden = graphs.run(self, token_ids, w, caches)
            else:
                pos, slots, table = map(self.integer, (w.positions, w.slots, w.table))
                indices = torch.arange(rows, device=self.device, dtype=torch.int32)
                with torch_npu_launch_batch(synchronize=False):
                    hidden = self._window(token_ids, w, caches, pos, slots, indices, table)
            output.append(hidden)
        return output[0] if len(output) == 1 else torch.cat(output)

    def logits(self, hidden):
        return vocabulary_projection(hidden, self.weights.head)
