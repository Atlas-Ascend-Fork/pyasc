# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""PyAsc packed prefill and dynamic-batch decode for Qwen3-14B.

Python schedules request windows and layers. PyAsc kernels execute model
arithmetic and device copies. The Torch backend provides the CPU reference.
"""

from collections import Counter, OrderedDict
from dataclasses import dataclass, field

import torch
from contextlib import nullcontext

from qwen3_pyasc.model.config import Qwen3Config
from qwen3_pyasc.model.weights import LayerWeights
from qwen3_pyasc.model.scheduling import HF_MAX_CONTEXT, make_decode_plan, make_prefill_plan


@dataclass
class ContractWeights:
    embedding: torch.Tensor
    layers: list[LayerWeights]
    final_norm: torch.Tensor
    lm_head: torch.Tensor
    projection_layout: str = field(default='io', kw_only=True)

    @classmethod
    def from_tensors(cls, values, config):
        """Create views of stacked IO weights; no transpose or device copy."""
        h, i, d, layer_count = config.hidden_size, config.intermediate_size, config.head_dim, config.num_hidden_layers
        kv = config.num_key_value_heads * d
        vocab = values['embed_weight'].shape[0]
        if vocab < config.vocab_size or vocab % 16:
            raise ValueError('embedding vocabulary must cover the real vocabulary and be 16 aligned')
        shapes = dict(input_rms_weight=(layer_count, h), wq=(layer_count * h, h), wk=(layer_count * h, kv),
                      wv=(layer_count * h, kv), q_norm_weight=(layer_count, d), k_norm_weight=(layer_count, d),
                      wo=(layer_count * h, h), w_gate=(layer_count * h, i), w_up=(layer_count * h, i),
                      w_down=(layer_count * i, h), post_rms_weight=(layer_count, h), final_norm_weight=(1, h),
                      lm_head_weight=(vocab, h), embed_weight=(vocab, h))
        fp32_names = {'input_rms_weight', 'q_norm_weight', 'k_norm_weight', 'post_rms_weight', 'final_norm_weight'}
        device = values['embed_weight'].device
        for name, shape in shapes.items():
            value = values[name]
            dtype = torch.float32 if name in fp32_names else torch.bfloat16
            if tuple(value.shape) != shape or value.dtype != dtype:
                raise ValueError(f'{name}: expected {shape}, {dtype}; got {tuple(value.shape)}, {value.dtype}')
            if value.device != device or not value.is_contiguous():
                raise ValueError(f'{name} must be contiguous on {device}')
        layers = []
        for index in range(layer_count):
            hs, ins = slice(index * h, (index + 1) * h), slice(index * i, (index + 1) * i)
            layers.append(
                LayerWeights(values['input_rms_weight'][index], values['wq'][hs], values['wk'][hs], values['wv'][hs],
                             values['q_norm_weight'][index], values['k_norm_weight'][index], values['wo'][hs],
                             values['post_rms_weight'][index], values['w_gate'][hs], values['w_up'][hs],
                             values['w_down'][ins]))
        return cls(values['embed_weight'], layers, values['final_norm_weight'].view(h), values['lm_head_weight'])


class PyAscPagedOps:

    def __init__(self, ops):
        from qwen3_pyasc.runtime.qwen_launch_args import cached_launch_arguments
        from qwen3_pyasc.kernels.gemm.linear_bf16 import linear_bf16, linear_bf16_io
        from qwen3_pyasc.kernels.packed_ops import embedding_packed, greedy_logits, scatter_rows
        from qwen3_pyasc.kernels.attention.paged_attention import paged_attention_bf16
        from qwen3_pyasc.kernels.norm_rope.precision_ops import add_fp32, rope_positions, scale_rows
        from qwen3_pyasc.kernels.norm_rope.native_norm import rmsnorm_native
        from qwen3_pyasc.kernels.tensor_ops import copy_tensor, zeros
        from qwen3_pyasc.kernels.mlp.native_mlp_ops import columns, swiglu_native
        from qwen3_pyasc.kernels.vector_ops import cast_bf16, cast_fp32
        from qwen3_pyasc.kernels.norm_rope.fused_elementwise import norm_pad, post_qkv, linear_o
        self.post_qkv, self.linear_o = post_qkv, linear_o
        from qwen3_pyasc.kernels.norm_rope.norm_pairs import norm_qkv_projection, residual_norm
        self.norm_projection, self.residual_norm = norm_qkv_projection, residual_norm
        self.norm, self.swiglu = rmsnorm_native, swiglu_native
        self.columns = columns
        self.cast_bf16, self.cast_fp32 = cast_bf16, cast_fp32
        self.deferred, self.scale, self.add = norm_pad, scale_rows, add_fp32
        self.embedding, self.scatter, self.copy = embedding_packed, scatter_rows, copy_tensor
        self.zeros = zeros
        self.rope, self.greedy = rope_positions, greedy_logits
        self._paged_attention = paged_attention_bf16
        self._linear_io, self._linear_oi = linear_bf16_io, linear_bf16
        self.execution_scope = cached_launch_arguments

    def linear(self, x, weight, *, io=True):
        return (self._linear_io if io else self._linear_oi)(x, weight, output_dtype=torch.float32)

    def linear_group(self, x, weights):
        from qwen3_pyasc.kernels.norm_rope.fused_elementwise import prepared_projections
        return prepared_projections(x, weights)

    def final_norm(self, x, weight, eps, mode):
        return self.norm(x, weight, eps, reduction_chunk=128, raw_rsqrt=True)

    def head_norm(self, x, weight, eps):
        return self.norm(x, weight, eps, reduction_chunk=128, gamma_first=True)

    def attention(self, *args, precision_mode='prefill', **kwargs):
        kwargs.setdefault('attention_tile', 512 if precision_mode == 'decode' else 128)
        return self._paged_attention(*args, precision_mode=precision_mode, **kwargs)

    def attention_projection(self, *args, weight, precision_mode='prefill', **kwargs):
        import os
        layout = kwargs.pop('weight_layout', 'io')

        def project(attended):
            if layout == 'nz':
                from qwen3_pyasc.kernels.gemm.linear_nz_bf16 import linear_nz_bf16
                return linear_nz_bf16(attended, weight, output_dtype=torch.float32, name='attention.o')
            return self._linear_io(attended, weight, output_dtype=torch.float32)

        if (precision_mode == 'decode' and kwargs.get('_three_groups')
                and os.environ.get('PYASC_BATCHED_ATTENTION', '1') != '0'):
            from qwen3_pyasc.kernels.attention.batched_decode_attention import batched_decode_attention, supports_batched_decode_attention
            if supports_batched_decode_attention(args[0], args[7]):
                attended = batched_decode_attention(args[0], args[3], args[4], args[5], args[7])
                return project(attended)
        if layout == 'nz':
            kwargs.setdefault('attention_tile', 512 if precision_mode == 'decode' else 128)
            attended = self._paged_attention(*args, precision_mode=precision_mode, **kwargs)
            return project(attended)
        kwargs.setdefault('attention_tile', 512 if precision_mode == 'decode' else 128)
        return self._paged_attention(*args, precision_mode=precision_mode, _projection_weight=weight, **kwargs)


class PagedQwen3Runner:

    def __init__(self, config: Qwen3Config, weights: ContractWeights, rope_cos, rope_sin, k_cache, v_cache, *, ops=None,
                 backend='pyasc', prefill_window=128, fuse_mlp=False, fuse_decode_mlp=True, fuse_prefill_mlp=True,
                 prepared_decode=None, numerics=None):
        import os
        self.numerics = numerics or os.environ.get('PYASC_NUMERICS', 'native')
        if self.numerics not in ('native', 'hf'):
            raise ValueError('numerics must be native or hf')
        self._prepared_decode = None
        self._decode_plans = OrderedDict()
        self._prepared_prefill = None
        self._verifier = None
        self._prepared_enabled = (os.environ.get('PYASC_PREPARED_DECODE', '1') != '0'
                                  if prepared_decode is None else bool(prepared_decode))
        config.validate()
        if config.head_dim % 16 or config.intermediate_size % 16:
            raise ValueError('D and I must be 16 aligned')
        self.config, self.weights = config, weights
        self.device = weights.embedding.device
        self.rope_cos, self.rope_sin = rope_cos, rope_sin
        limit = HF_MAX_CONTEXT if self.numerics == 'hf' and backend == 'pyasc' else 4096
        self.max_context = min(config.max_position_embeddings, limit, rope_cos.shape[0])
        self.prefill_group_rows = 2048
        if self.numerics == 'hf' and self.device.type == 'npu':
            # A 4096-row NZ projection plan needs more resident scratch. Keep
            # the smaller-card plan when the loaded weights and KV leave little room.
            free_bytes, total_bytes = torch.npu.mem_get_info(self.device)
            if total_bytes >= 48 * 1024**3 and free_bytes >= 4 * 1024**3:
                self.prefill_group_rows = 4096
        self.prefill_window = prefill_window
        self.layer_observer = None
        self._fused_mlp = None
        self._fused_decode_mlp = None
        self._fused_prefill_mlp = None
        if any(getattr(layer, 'gate_up', None) is not None for layer in weights.layers):
            if self.numerics != 'hf' or weights.projection_layout != 'nz' or backend != 'pyasc':
                raise ValueError('Joined gate/up requires HF BF16 with PyAsc NZ projections')
        if not 1 <= prefill_window <= 128:
            raise ValueError('prefill_window must be in [1,128]')
        if len(weights.layers) != config.num_hidden_layers:
            raise ValueError('layer count differs from config')
        shape = (config.num_hidden_layers, -1, 128, config.num_key_value_heads, config.head_dim)
        elements_per_page = config.num_hidden_layers * 128 * config.num_key_value_heads * config.head_dim
        if k_cache.numel() == 0 or k_cache.numel() % elements_per_page or v_cache.shape != k_cache.shape:
            raise ValueError('KV cache must contain whole BSND pages in every layer')
        for name, tensor, dtype in [('k_cache', k_cache, torch.bfloat16), ('v_cache', v_cache, torch.bfloat16),
                                    ('rope_cos', rope_cos, torch.float32), ('rope_sin', rope_sin, torch.float32)]:
            self._check(tensor, dtype, name)
        if rope_cos.ndim != 2 or rope_sin.shape != rope_cos.shape or rope_cos.shape[1] != config.head_dim:
            raise ValueError('RoPE tables must be [MAX_SEQ,D]')
        self.k_cache, self.v_cache = k_cache.view(shape), v_cache.view(shape)
        if backend == 'pyasc':
            if ops is None:
                raise ValueError('provide configured PyAscOps for the pyasc backend')
            self.compute = PyAscPagedOps(ops)
            if (fuse_mlp or fuse_prefill_mlp) and config.hidden_size % 256 == 0 and config.intermediate_size % 256 == 0:
                from qwen3_pyasc.kernels.mlp.prefill_mlp import fused_prefill_mlp_bf16
                self._fused_prefill_mlp = fused_prefill_mlp_bf16
            if fuse_mlp or fuse_decode_mlp:
                from qwen3_pyasc.kernels.mlp.fused_mlp import fused_mlp_bf16
                if fuse_decode_mlp:
                    self._fused_decode_mlp = fused_mlp_bf16
            if fuse_mlp:
                self._fused_mlp = fused_mlp_bf16
        elif backend == 'torch':
            if self.device.type != 'cpu':
                raise ValueError('the explicit torch numeric reference runs on CPU')
            from qwen3_pyasc.model.reference_ops import TorchPagedOps
            self.compute = TorchPagedOps()
        else:
            raise ValueError('backend must be pyasc or torch')

    def _check(self, tensor, dtype, name, *, device=None):
        if not isinstance(tensor, torch.Tensor) or tensor.dtype != dtype:
            raise TypeError(f'{name} must have dtype {dtype}')
        expected = self.device if device is None else device
        if tensor.device != expected or not tensor.is_contiguous():
            raise ValueError(f'{name} must be contiguous on {expected}')

    def _metadata(self, seq_lens, block_table, slot_mapping, original_tokens, *, device=None):
        for name, tensor in [('seq_lens', seq_lens), ('block_table', block_table), ('slot_mapping', slot_mapping)]:
            self._check(tensor, torch.int32, name, device=device)
        if seq_lens.ndim != 1 or seq_lens.numel() < 1 or slot_mapping.shape != (original_tokens, ):
            raise ValueError('seq_lens must be [B] and slot_mapping must match original tokens')
        batch = seq_lens.numel()
        if block_table.numel() % batch or block_table.numel() == 0:
            raise ValueError('block_table must contain an equal positive stride for every request')
        table = block_table.view(batch, -1)
        lengths = seq_lens.cpu().tolist()
        if min(lengths) < 0 or max(lengths) > self.max_context:
            raise ValueError('sequence lengths must fit the configured context')
        if max(lengths) > table.shape[1] * 128:
            raise ValueError('sequence length exceeds block_table capacity')
        host_table = table.cpu().tolist()
        page_references = Counter()
        for length, row in zip(lengths, host_table):
            active = row[:(length + 127) // 128]
            if any(page < 0 or page >= self.k_cache.shape[1] for page in active):
                raise ValueError('active block_table page is outside the KV pool')
            page_references.update(active)
        host_slots = slot_mapping.cpu().tolist()
        capacity = self.k_cache.shape[1] * 128
        if any(slot < 0 or slot >= capacity for slot in host_slots):
            raise ValueError('slot_mapping is outside the KV pool')
        if len(set(host_slots)) != len(host_slots):
            raise ValueError('current token writes must use distinct KV slots')
        writable_pages = {slot // 128 for slot in host_slots}
        if any(page_references[page] > 1 for page in writable_pages):
            raise ValueError('KV writes require an exclusive physical page')
        # Lengths are host scheduling metadata. Model tensors/IDs stay on device.
        return lengths, table, host_table, host_slots

    def _validate_write_plan(self, host_table, host_slots, windows):
        """Reject inconsistent host metadata before any device cache write."""
        for window in windows:
            for batch, first, count, start in window.sequences:
                for row in range(count):
                    position = start + row
                    expected = host_table[batch][position // 128] * 128 + position % 128
                    original_index = window.token_indices[first + row]
                    if host_slots[original_index] != expected:
                        raise ValueError('slot_mapping disagrees with block_table and token position')

    def _indices(self, values):
        return torch.tensor(values, dtype=torch.int32, device=self.device)

    def _layer(self, hidden, layer, index, positions, table, slots, window, indices, mode, *, normalized_input=None,
               next_norm_weight=None, contiguous_kv=False):
        c, cfg = self.compute, self.config
        if self.numerics == 'hf' and type(c) is PyAscPagedOps:
            from qwen3_pyasc.model.hf_bf16 import canonical_layer
            # After the final layer writes K/V, prefill only consumes the
            # hidden row used for each request's logits. Observers need all rows.
            final_rows = None
            if mode == 'prefill' and index == len(self.weights.layers) - 1 and self.layer_observer is None:
                final_rows = window.final_rows
            return canonical_layer(hidden, layer, cfg, mode=mode, cos=self.rope_cos, sin=self.rope_sin,
                                   positions=positions, k_cache=self.k_cache[index], v_cache=self.v_cache[index],
                                   table=table, slots=slots, sequences=window.sequences, indices=indices,
                                   weights_layout=self.weights.projection_layout, exclusive_slots=True,
                                   final_rows=final_rows, normalized_input=normalized_input,
                                   next_norm_weight=next_norm_weight, contiguous_kv=contiguous_kv)
        rows, d = hidden.shape[0], cfg.head_dim
        if (hasattr(c, 'attention_projection') and d == 128 and cfg.hidden_size % 256 == 0
                and cfg.intermediate_size % 256 == 0
                and (self._fused_mlp is not None or (mode == 'decode' and self._fused_decode_mlp is not None) or
                     (mode == 'prefill' and self._fused_prefill_mlp is not None))):
            from qwen3_pyasc.kernels.three_groups import front_group, mlp_group
            q, k, v = front_group(hidden, layer, self.rope_cos, self.rope_sin, positions, self.k_cache[index],
                                  self.v_cache[index], slots, indices, cfg, mode,
                                  nz=self.weights.projection_layout == 'nz')
            projected = c.attention_projection(q, k, v, self.k_cache[index], self.v_cache[index], table, slots,
                                               window.sequences, indices, weight=layer.o, precision_mode=mode,
                                               _three_groups=True, weight_layout=self.weights.projection_layout)
            return mlp_group(hidden, projected, layer, cfg, mode, nz=self.weights.projection_layout == 'nz')
        if self.weights.projection_layout == 'nz':
            raise ValueError('NZ weights require the full-width fused BF16 model path')
        # The native path projects BF16(x * gamma) before applying the FP32 inverse RMS.
        project = getattr(c, 'linear_group', lambda x, weights: tuple(c.linear(x, w) for w in weights))
        if hasattr(c, 'norm_projection'):
            q, k, v, inverse = c.norm_projection(hidden, layer.input_norm, (layer.q, layer.k, layer.v),
                                                 cfg.rms_norm_eps)
        else:
            normed, inverse = c.deferred(hidden, layer.input_norm, cfg.rms_norm_eps)
            q, k, v = project(normed, (layer.q, layer.k, layer.v))
        if hasattr(c, 'post_qkv') and d == 128:
            q, k, v = c.post_qkv(q, k, v, inverse, layer.q_norm, layer.k_norm, self.rope_cos, self.rope_sin, positions,
                                 cfg, mode)
        else:
            q, k, v = c.scale(q, inverse), c.scale(k, inverse), c.scale(v, inverse)
            q, k = q.view(rows, cfg.num_attention_heads, d), k.view(rows, cfg.num_key_value_heads, d)
            v = c.cast_bf16(v).view(rows, cfg.num_key_value_heads, d)
            head_norm = c.head_norm if mode == 'decode' else c.norm
            q = head_norm(q, layer.q_norm, cfg.rms_norm_eps)
            k = head_norm(k, layer.k_norm, cfg.rms_norm_eps)
            q, k = c.rope(q, self.rope_cos, self.rope_sin, positions), c.rope(k, self.rope_cos, self.rope_sin,
                                                                              positions)
        if hasattr(c, 'attention_projection'):
            projected = c.attention_projection(q, k, v, self.k_cache[index], self.v_cache[index], table, slots,
                                               window.sequences, indices, weight=layer.o, precision_mode=mode)
        else:
            attended = c.attention(q, k, v, self.k_cache[index], self.v_cache[index], table, slots, window.sequences,
                                   indices, precision_mode=mode)
            projected = c.linear_o(attended, layer.o) if hasattr(c, 'linear_o') else c.linear(attended, layer.o)
        if hasattr(c, 'residual_norm'):
            residual, mlp_input, post_inverse = c.residual_norm(hidden, projected, layer.post_norm, cfg.rms_norm_eps,
                                                                mode)
        else:
            residual = c.add(hidden, projected)
            mlp_input, post_inverse = None, None
        if mode == 'decode':
            if mlp_input is None:
                mlp_input, post_inverse = c.deferred(residual, layer.post_norm, cfg.rms_norm_eps)
            fused = self._fused_mlp or self._fused_decode_mlp
            if fused is not None:
                return fused(mlp_input, layer.gate, layer.up, layer.down, residual, post_inverse, round_output=False)
            gate, up = project(mlp_input, (layer.gate, layer.up))
            gate, up = c.scale(gate, post_inverse), c.scale(up, post_inverse)
        else:
            if mlp_input is None:
                mlp_input = c.norm(residual, layer.post_norm, cfg.rms_norm_eps)
            mlp_input = c.cast_bf16(mlp_input)
            if self._fused_prefill_mlp is not None:
                return self._fused_prefill_mlp(mlp_input, layer.gate, layer.up, layer.down, residual)
            if self._fused_mlp is not None:
                return self._fused_mlp(mlp_input, layer.gate, layer.up, layer.down, residual, round_output=True)
            gate, up = project(mlp_input, (layer.gate, layer.up))
        activated = c.cast_bf16(c.swiglu(gate, up))
        if mode == 'prefill' and cfg.intermediate_size % 64 == 0:
            # Native prefill seeds residual and adds four independent down
            # projection bands. Keep its FP32 accumulation grouping before
            # the layer's BF16 carry (atomic arrival order may still vary).
            width = cfg.intermediate_size // 4
            result = residual
            for start in range(0, cfg.intermediate_size, width):
                partial = c.linear(c.columns(activated, start, width), layer.down[start:start + width])
                result = c.add(result, partial)
        else:
            result = c.add(residual, c.linear(activated, layer.down))
        return c.cast_fp32(c.cast_bf16(result)) if mode == 'prefill' else result

    def _run(self, ids, table, slots, windows, batch, out, next_hidden=None, mode='prefill', decode_positions=None,
             contiguous_kv=False):
        c, cfg = self.compute, self.config
        expected = (batch, self.weights.lm_head.shape[0])
        if out is None:
            out = torch.empty(expected, dtype=torch.float32, device=self.device)
        self._check(out, torch.float32, 'out')
        if out.shape != expected:
            raise ValueError(f'out must have shape {expected}')
        if len({b for window in windows for _, b in window.final_rows}) < batch:
            # Empty chunks return zero logits.
            c.copy(c.zeros(expected, torch.float32, self.device), out)
        if next_hidden is not None:
            self._check(next_hidden, torch.bfloat16, 'next_hidden')
            if next_hidden.shape != (batch, cfg.hidden_size):
                raise ValueError('next_hidden must be [B,H]')
        with getattr(c, 'execution_scope', nullcontext)():
            for window in windows:
                self._forward_window(ids, table, slots, window, out, next_hidden, mode, decode_positions, contiguous_kv)
        return out

    def _forward_window(self, ids, table, slots, window, out, next_hidden, mode, decode_positions, contiguous_kv=False):
        """Run embedding and decoder layers for one window, then publish the requested logits."""
        from qwen3_pyasc.runtime.decode_buffers import decode_layer
        c = self.compute
        indices = self._indices(window.token_indices)
        positions = self._indices(window.positions) if decode_positions is None else decode_positions
        embedded = c.embedding(ids, self.weights.embedding, self._indices(window.input_indices))
        source_rows = self._indices([row for row, _ in window.final_rows])
        dest_rows = self._indices([b for _, b in window.final_rows])
        if next_hidden is not None:
            # Return the input token embedding for each request.
            c.scatter(embedded, next_hidden, source_rows, dest_rows)
        # HF layers consume the original BF16 embedding as their residual.
        hf = self.numerics == 'hf' and type(c) is PyAscPagedOps
        hidden = embedded if hf else c.cast_fp32(embedded)
        fuse_decode_norm = hf and mode == 'decode' and self.layer_observer is None
        normalized = None
        layer_options = {}
        for index, layer in enumerate(self.weights.layers):
            if fuse_decode_norm:
                next_index = index + 1
                next_weight = (self.weights.layers[next_index].input_norm
                               if next_index < len(self.weights.layers) else self.weights.final_norm)
                layer_options = dict(normalized_input=normalized, next_norm_weight=next_weight)
            if contiguous_kv:
                layer_options['contiguous_kv'] = True
            with decode_layer(index):
                hidden = self._layer(hidden, layer, index, positions, table, slots, window, indices, mode,
                                     **layer_options)
            if fuse_decode_norm:
                hidden, normalized = hidden
            if self.layer_observer is not None:
                if mode == 'prefill' and len(window.sequences) > 1:
                    for _, first, count, _ in window.sequences:
                        self.layer_observer(index, hidden[first:first + count])
                else:
                    self.layer_observer(index, hidden)

        if window.final_rows:
            # Prefill returns the last row of its request; decode returns one row per request.
            if len(window.final_rows) == 1:
                last = hidden[-1:]
            elif mode == 'prefill' and len(window.final_rows) < hidden.shape[0]:
                from qwen3_pyasc.kernels.packed_ops import gather_rows
                last = gather_rows(hidden, source_rows)
            else:
                last = hidden
            logits = self._project_logits(last, normalized, mode, hf)
            local_rows = self._indices(list(range(logits.shape[0])))
            c.scatter(logits, out, local_rows, dest_rows)

    def _project_logits(self, last, normalized, mode, hf):
        c, cfg = self.compute, self.config
        if hf:
            from qwen3_pyasc.model.hf_bf16 import canonical_rmsnorm
            from qwen3_pyasc.kernels.gemm.linear_bf16 import linear_bf16
            if normalized is None:
                normalized = canonical_rmsnorm(last, self.weights.final_norm, cfg.rms_norm_eps, name='model.final_norm')
            if self.weights.projection_layout == 'nz':
                from qwen3_pyasc.kernels.gemm.linear_nz_bf16 import linear_nz_bf16
                logits = linear_nz_bf16(normalized, self.weights.lm_head, name='lm_head')
            else:
                logits = linear_bf16(normalized, self.weights.lm_head, output_dtype=torch.bfloat16)
            return c.cast_fp32(logits)

        normalized = c.cast_bf16(c.final_norm(last, self.weights.final_norm, cfg.rms_norm_eps, mode))
        if self.weights.projection_layout == 'nz':
            from qwen3_pyasc.kernels.gemm.linear_nz_bf16 import linear_nz_bf16
            return linear_nz_bf16(normalized, self.weights.lm_head, output_dtype=torch.float32, name='lm_head')
        return c.linear(normalized, self.weights.lm_head, io=False)

    def close(self):
        """Complete owned work before releasing execution plans and scratch."""
        for plan in self._decode_plans.values():
            plan.close()
        self._decode_plans.clear()
        self._prepared_decode = None
        for name in ('_prepared_prefill', '_verifier'):
            plan = getattr(self, name, None)
            if plan is not None:
                plan.close()
                setattr(self, name, None)

    @torch.no_grad()
    def prefill(self, input_ids, seq_lens, chunk_lens, chunk_offsets, block_table, slot_mapping, *, out=None):
        self._check(input_ids, torch.int32, 'input_ids')
        if input_ids.ndim != 1:
            raise ValueError('packed input_ids must have shape [T]')
        lengths, table, host_table, host_slots = self._metadata(seq_lens, block_table, slot_mapping, input_ids.numel())
        for name, tensor in [('chunk_lens', chunk_lens), ('chunk_offsets', chunk_offsets)]:
            self._check(tensor, torch.int32, name)
            if tensor.shape != seq_lens.shape:
                raise ValueError(f'{name} must have shape [B]')
        chunks = chunk_lens.cpu().tolist()
        windows = make_prefill_plan(lengths, chunks,
                                    chunk_offsets.cpu().tolist(), input_ids.numel(), self.max_context,
                                    self.prefill_window)
        self._validate_write_plan(host_table, host_slots, windows)
        import os
        from qwen3_pyasc.model.scheduling import group_hf_prefill_windows, group_prefill_windows
        grouped_hf = self.numerics == 'hf' and type(self.compute) is PyAscPagedOps
        joined = (grouped_hf and self.layer_observer is None and len(lengths) in (2, 4)
                  and input_ids.numel() <= self.prefill_group_rows and all(n == 1024 for n in lengths)
                  and chunks == lengths and self.prefill_window == 128)
        if joined:
            windows = group_prefill_windows(windows, self.prefill_group_rows, across_requests=True)
        elif grouped_hf:
            windows = group_hf_prefill_windows(windows, self.prefill_group_rows)
        if (os.environ.get('PYASC_PREPARED_PREFILL', '1') != '0' and self.layer_observer is None
                and type(self.compute) is PyAscPagedOps and self.device.type == 'npu' and (len(lengths) == 1 or joined)
                and windows and (joined or 1 <= input_ids.numel() <=
                                 (self.max_context if grouped_hf else 1024)) and windows[0].positions[0] == 0):
            if self._prepared_prefill is None:
                from qwen3_pyasc.runtime.prepared_prefill import PreparedPrefillExecutor
                self._prepared_prefill = PreparedPrefillExecutor(self)
            return self._prepared_prefill.run(input_ids, table, slot_mapping, windows, out)
        return self._run(input_ids, table, slot_mapping, windows, len(lengths), out)

    @torch.no_grad()
    def decode(self, sampled_ids_in, seq_lens, block_table, slot_mapping, *, out=None, sampled_ids=None,
               next_hidden=None, host_inputs=False):
        """Decode from model-device tensors, or validate and transfer a CPU input batch together."""
        if type(host_inputs) is not bool:
            raise TypeError('host_inputs must be bool')
        input_device = torch.device('cpu') if host_inputs else self.device
        self._check(sampled_ids_in, torch.int32, 'sampled_ids_in', device=input_device)
        self._check(seq_lens, torch.int32, 'seq_lens', device=input_device)
        if sampled_ids_in.shape != (seq_lens.numel(), 8):
            raise ValueError('sampled_ids_in must be [B,8]')
        if host_inputs:
            inputs = (sampled_ids_in, seq_lens, block_table, slot_mapping)
            for tensor, name in zip(inputs[2:], ('block_table', 'slot_mapping')):
                self._check(tensor, torch.int32, name, device=input_device)
            sizes = tuple(t.numel() for t in inputs)
            shapes = tuple(t.shape for t in inputs)
            capacities = tuple((size + 7) // 8 * 8 for size in sizes)

            def views(storage):
                return tuple(part[:size].view(shape)
                             for part, size, shape in zip(storage.split(capacities), sizes, shapes))

            # Each device segment starts on a 32-byte DMA boundary. Validation
            # and device upload use the same owned snapshot of the caller's inputs.
            packed = torch.zeros(sum(capacities), dtype=torch.int32, device=input_device)
            snapshot = views(packed)
            for target, source in zip(snapshot, inputs):
                target.copy_(source)
            sampled_ids_in, seq_lens, block_table, slot_mapping = snapshot
            if any(token < 0 or token >= self.config.vocab_size for token in sampled_ids_in[:, 0].tolist()):
                raise ValueError('sampled token outside vocabulary')
        lengths, table, host_table, host_slots = self._metadata(seq_lens, block_table, slot_mapping, seq_lens.numel(),
                                                                device=input_device)
        batch = len(lengths)
        replay = (self._prepared_enabled and type(self.compute) is PyAscPagedOps and self.layer_observer is None
                  and self.device.type == 'npu'
                  and (batch in (1, 4) or (self.numerics == 'hf' and (batch <= 16 or batch == 32)))
                  and (self.numerics == 'hf' or min(lengths) == max(lengths))
                  and (self._fused_mlp is not None or self._fused_decode_mlp is not None))
        windows = make_decode_plan(lengths, self.max_context, window=32 if replay and batch == 32 else 16)
        self._validate_write_plan(host_table, host_slots, windows)
        if replay:
            from qwen3_pyasc.model.scheduling import contiguous_pages
            contiguous_kv = (self.numerics == 'hf'
                             and all(contiguous_pages(row, n) for row, n in zip(host_table, lengths)))
            key = batch, host_inputs
            if key in self._decode_plans:
                self._decode_plans.move_to_end(key)
            else:
                from qwen3_pyasc.runtime.prepared_decode import PreparedDecodeExecutor
                # Requests can finish at different steps after verified greedy decoding.
                # Keep the two active batch sizes warm when the device has room.
                capacity = 2 if self.prefill_group_rows >= 4096 else 1
                if len(self._decode_plans) >= capacity:
                    _, oldest = self._decode_plans.popitem(last=False)
                    oldest.close()
                self._decode_plans[key] = PreparedDecodeExecutor(self)
            self._prepared_decode = self._decode_plans[key]
            if host_inputs:
                # The captured RoPE and causal limits both take zero-based positions.
                # Only our private CPU snapshot is modified.
                seq_lens.sub_(1)
            return self._prepared_decode.decode(sampled_ids_in, seq_lens, table, slot_mapping, windows, lengths, out,
                                                sampled_ids, next_hidden, host_storage=packed if host_inputs else None,
                                                contiguous_kv=contiguous_kv)
        if host_inputs and self.device != input_device:
            sampled_ids_in, seq_lens, block_table, slot_mapping = views(packed.to(self.device))
            table = block_table.view(len(lengths), -1)
        if next_hidden is None:
            next_hidden = torch.empty((len(lengths), self.config.hidden_size), dtype=torch.bfloat16, device=self.device)
        logits = self._run(sampled_ids_in.view(-1), table, slot_mapping, windows, len(lengths), out, next_hidden,
                           'decode')
        sampled_ids = self.compute.greedy(logits, self.config.vocab_size, sampled_ids)
        return logits, sampled_ids, next_hidden
