# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Paged Qwen3 A8W8 model with mode-specific prefill and decode rounding.

Q/K/V/O use dynamic activation quantization in both modes. Gate/up use
BF16-dequantized INT8 weights during prefill and dynamic A8W8 during decode.
Down, embedding, and LM weights stay BF16. Public KV storage is BNSD,
``[layer,page,KV,128,D]``.

The explicit CPU backend is a numeric reference. PyASC performs all device
arithmetic and copies; Python schedules windows and layers.
"""

from dataclasses import dataclass
import math

import torch

from qwen3_pyasc.model.paged_model import ContractWeights, PagedQwen3Runner
from qwen3_pyasc.model.weights import LayerWeights

# Keep CPU reference imports usable without the PyASC extension/CANN. No
# computation falls back automatically: backend='pyasc' still requires it.
try:
    import asc
    import asc.runtime.config as asc_config
except ImportError:
    asc = None
    asc_config = None

_QUANTIZED_FIELDS = dict(wq='q', wk='k', wv='v', wo='o', w_gate='gate', w_up='up')
_WEIGHT_TILE = 256


def load_a8w8_weights(directory, config, device, *, evidence_directory):
    """Stream the real BF16 checkpoint into six per-column INT8 projections.

    Offline CPU conversion is explicit and reproducible. Down, embedding and
    LM weights stay BF16; no second complete BF16 model is put on the NPU.
    """
    import hashlib
    import json
    from pathlib import Path
    import numpy as np
    from qwen3_pyasc.model.weights import load_weights

    scales = [{} for _ in range(config.num_hidden_layers)]
    saved_scales, tensors, loaded_tensors = {}, {}, {}
    suffixes = dict(q_proj='q', k_proj='k', v_proj='v', o_proj='o', gate_proj='gate', up_proj='up')

    def convert(name, value):
        stem = name.split('.')[-2]
        if stem not in suffixes:
            return value
        layer = int(name.split('.')[2])
        column_scale = value.float().abs().amax(dim=0).clamp_min(1e-4) / 127.0
        quantized = (value.float() / column_scale).round().clamp(-127, 127).to(torch.int8)
        saved_scales[name] = column_scale.numpy().copy()
        scales[layer][suffixes[stem]] = column_scale.to(device)
        tensors[name] = dict(shape=list(quantized.shape), dtype='int8',
                             sha256=hashlib.sha256(memoryview(quantized.numpy())).hexdigest(),
                             scale_sha256=hashlib.sha256(memoryview(column_scale.numpy())).hexdigest())
        return quantized

    def observe(name, value):
        loaded_tensors[name] = dict(shape=list(value.shape), dtype=str(value.dtype),
                                    sha256=hashlib.sha256(memoryview(value.view(torch.uint8).numpy())).hexdigest())

    base = load_weights(Path(directory), config, device, projection_layout='io', _projection_transform=convert,
                        _tensor_observer=observe)
    output = Path(evidence_directory)
    output.mkdir(parents=True, exist_ok=True)
    np.savez(output / 'column-scales.npz', **saved_scales)
    manifest = dict(recipe_version=1, source='fixed official BF16 checkpoint', layout='IO',
                    quantization='symmetric per-output-column; scale=max(abs(W),1e-4)/127; RNE; clamp[-127,127]',
                    quantized_fields=list(suffixes.values()), bf16_fields=['down', 'embedding', 'lm_head'],
                    layers=config.num_hidden_layers, tensors=tensors, loaded_tensors=loaded_tensors)
    (output / 'quantization-manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return A8W8ContractWeights(base.embedding, base.layers, base.final_norm, base.lm_head, scales)


if asc is not None:

    @asc.jit(kernel_type=asc_config.KernelType.AIV_ONLY, insert_sync=False, auto_sync=False)
    def _head_norm_gamma_first_kernel(x: asc.GlobalAddress, gamma: asc.GlobalAddress, output: asc.GlobalAddress,
                                      rows: asc.ConstExpr[int], dim: asc.ConstExpr[int], eps: asc.ConstExpr[float]):
        x_gm, gamma_gm, output_gm = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
        x_gm.set_global_buffer(x)
        gamma_gm.set_global_buffer(gamma)
        output_gm.set_global_buffer(output)
        source = asc.LocalTensor(asc.float32, asc.TPosition.VECIN, 0, dim)
        gamma_local = asc.LocalTensor(asc.float32, asc.TPosition.VECIN, dim * 4, dim)
        weighted = asc.LocalTensor(asc.float32, asc.TPosition.VECOUT, dim * 8, dim)
        squares = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, dim * 12, dim)
        scratch = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, dim * 16, dim)
        variance = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, dim * 20, 8)
        asc.data_copy(gamma_local, gamma_gm, count=dim)
        asc.set_flag(asc.HardEvent.MTE2_V)
        asc.wait_flag(asc.HardEvent.MTE2_V)
        for row in asc.range(asc.get_block_idx(), rows, asc.get_block_num()):
            asc.data_copy(source, x_gm[row * dim:], count=dim)
            asc.set_flag(asc.HardEvent.MTE2_V)
            asc.wait_flag(asc.HardEvent.MTE2_V)
            asc.mul(squares, source, source, count=dim)
            asc.mul(weighted, source, gamma_local, count=dim)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.reduce_sum(variance, squares, scratch, count=dim)
            asc.set_flag(asc.HardEvent.V_S)
            asc.wait_flag(asc.HardEvent.V_S)
            square_sum = variance.get_value(0)
            asc.set_flag(asc.HardEvent.S_V)
            asc.wait_flag(asc.HardEvent.S_V)
            asc.duplicate(variance, square_sum, count=8)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.muls(variance, variance, 1.0 / dim, count=8)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.adds(variance, variance, eps, count=8)
            asc.pipe_barrier(asc.PipeID.PIPE_V)
            asc.sqrt(variance, variance, count=8)
            asc.set_flag(asc.HardEvent.V_S)
            asc.wait_flag(asc.HardEvent.V_S)
            root = variance.get_value(0)
            inverse = 1.0 / root
            asc.set_flag(asc.HardEvent.S_V)
            asc.wait_flag(asc.HardEvent.S_V)
            asc.muls(weighted, weighted, inverse, count=dim)
            asc.set_flag(asc.HardEvent.V_MTE3)
            asc.wait_flag(asc.HardEvent.V_MTE3)
            asc.data_copy(output_gm[row * dim:], weighted, count=dim)
            asc.set_flag(asc.HardEvent.MTE3_V)
            asc.wait_flag(asc.HardEvent.MTE3_V)
            asc.set_flag(asc.HardEvent.MTE3_MTE2)
            asc.wait_flag(asc.HardEvent.MTE3_MTE2)
        asc.pipe_barrier(asc.PipeID.PIPE_ALL)

    @asc.jit(kernel_type=asc_config.KernelType.AIV_ONLY, insert_sync=False, auto_sync=False)
    def _dequantize_weight_bf16_kernel(weight: asc.GlobalAddress, scales: asc.GlobalAddress, output: asc.GlobalAddress,
                                       rows: asc.ConstExpr[int], width: asc.ConstExpr[int]):
        weight_gm, scales_gm, output_gm = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
        weight_gm.set_global_buffer(weight)
        scales_gm.set_global_buffer(scales)
        output_gm.set_global_buffer(output)
        source = asc.LocalTensor(asc.int8, asc.TPosition.VECIN, 0, _WEIGHT_TILE)
        source_half = asc.LocalTensor(asc.float16, asc.TPosition.VECCALC, 256, _WEIGHT_TILE)
        source_float = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, 768, _WEIGHT_TILE)
        column_scales = asc.LocalTensor(asc.float32, asc.TPosition.VECIN, 1792, _WEIGHT_TILE)
        result = asc.LocalTensor(asc.bfloat16, asc.TPosition.VECOUT, 2816, _WEIGHT_TILE)
        for row in asc.range(asc.get_block_idx(), rows, asc.get_block_num()):
            for column in asc.range(0, width, _WEIGHT_TILE):
                count = (width - column).min(_WEIGHT_TILE)
                asc.data_copy(source, weight_gm[row * width + column:], count=count)
                asc.data_copy(column_scales, scales_gm[column:], count=count)
                asc.set_flag(asc.HardEvent.MTE2_V)
                asc.wait_flag(asc.HardEvent.MTE2_V)
                asc.cast(source_half, source, asc.RoundMode.CAST_NONE, count=count)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.cast(source_float, source_half, asc.RoundMode.CAST_NONE, count=count)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.mul(source_float, source_float, column_scales, count=count)
                asc.pipe_barrier(asc.PipeID.PIPE_V)
                asc.cast(result, source_float, asc.RoundMode.CAST_RINT, count=count)
                asc.set_flag(asc.HardEvent.V_MTE3)
                asc.wait_flag(asc.HardEvent.V_MTE3)
                asc.data_copy(output_gm[row * width + column:], result, count=count)
                asc.set_flag(asc.HardEvent.MTE3_V)
                asc.wait_flag(asc.HardEvent.MTE3_V)
                asc.set_flag(asc.HardEvent.MTE3_MTE2)
                asc.wait_flag(asc.HardEvent.MTE3_MTE2)
        asc.pipe_barrier(asc.PipeID.PIPE_ALL)


def dequantize_weight_bf16(weight, scales):
    """INT8 IO weights times FP32 output-column scales, rounded to BF16."""
    if asc is None:
        raise RuntimeError('PyASC/CANN is required by backend=pyasc')
    if weight.dtype != torch.int8 or weight.ndim != 2 or min(weight.shape) < 1 or weight.shape[1] % 32:
        raise ValueError('weight must be INT8[K,N] with 32-aligned N')
    if scales.dtype != torch.float32 or scales.shape != (weight.shape[1], ):
        raise ValueError('scales must be FP32[N]')
    if weight.device != scales.device or not weight.is_contiguous() or not scales.is_contiguous():
        raise ValueError('weight and scales must be contiguous on the same device')
    from qwen3_pyasc.runtime.launch import launch
    result = torch.empty(weight.shape, dtype=torch.bfloat16, device=weight.device)
    launch(_dequantize_weight_bf16_kernel, min(32, weight.shape[0]), weight.device, weight, scales, result,
           weight.shape[0], weight.shape[1])
    return result


def head_norm_gamma_first(x, gamma, eps, *, backend):
    """Decode Q/K norm: compute FP32 (x*gamma)*(1/sqrt(mean(x*x)+eps))."""
    if backend == 'torch':
        inverse = torch.ones_like(x[..., :1]) / torch.sqrt(x.square().mean(-1, keepdim=True) + eps)
        return (x * gamma) * inverse
    if asc is None:
        raise RuntimeError('PyASC/CANN is required by backend=pyasc')
    if x.dtype != torch.float32 or gamma.dtype != torch.float32 or x.ndim != 3 or gamma.shape != (x.shape[-1], ):
        raise ValueError('head norm requires FP32 x[T,heads,D] and gamma[D]')
    if not x.is_contiguous() or not gamma.is_contiguous() or x.device != gamma.device:
        raise ValueError('head norm inputs must be contiguous on one device')
    if x.shape[-1] % 16 or 20 * x.shape[-1] + 32 > 192 * 1024:
        raise ValueError('head dimension must be 16-aligned and fit UB')
    from qwen3_pyasc.runtime.launch import launch
    output = torch.empty(x.shape, dtype=torch.float32, device=x.device)
    rows = x.shape[0] * x.shape[1]
    launch(_head_norm_gamma_first_kernel, min(32, rows), x.device, x, gamma, output, rows, x.shape[-1], eps)
    return output


@dataclass
class A8W8ContractWeights(ContractWeights):
    column_scales: list[dict[str, torch.Tensor]]

    @classmethod
    def from_tensors(cls, values, config):
        """Create views of mixed INT8/BF16 IO weights and per-output scales."""
        hidden, intermediate = config.hidden_size, config.intermediate_size
        layers, dim = config.num_hidden_layers, config.head_dim
        kv = config.num_key_value_heads * dim
        vocab = values['embed_weight'].shape[0]
        if hidden % 32 or intermediate % 32 or kv % 32 or vocab < config.vocab_size or vocab % 16:
            raise ValueError('A8W8 widths must be 32 aligned and vocabulary must cover real IDs')
        widths = dict(wq=hidden, wk=kv, wv=kv, wo=hidden, w_gate=intermediate, w_up=intermediate)
        shapes = dict(input_rms_weight=(layers, hidden), q_norm_weight=(layers, dim), k_norm_weight=(layers, dim),
                      post_rms_weight=(layers, hidden), w_down=(layers * intermediate, hidden),
                      final_norm_weight=(1, hidden), embed_weight=(vocab, hidden), lm_head_weight=(vocab, hidden))
        for name, width in widths.items():
            shapes[name] = (layers * hidden, width)
            shapes[name + '_scale'] = (layers, width)
        fp32 = {'input_rms_weight', 'q_norm_weight', 'k_norm_weight', 'post_rms_weight', 'final_norm_weight'}
        device = values['embed_weight'].device
        for name, shape in shapes.items():
            value = values[name]
            dtype = torch.int8 if name in widths else torch.float32 if name in fp32 or name.endswith(
                '_scale') else torch.bfloat16
            if not isinstance(value, torch.Tensor) or value.shape != shape or value.dtype != dtype:
                raise ValueError(f'{name} must have shape {shape} and dtype {dtype}')
            if value.device != device or not value.is_contiguous():
                raise ValueError(f'{name} must be contiguous on {device}')
        weights, scales = [], []
        for layer in range(layers):
            hs = slice(layer * hidden, (layer + 1) * hidden)
            ins = slice(layer * intermediate, (layer + 1) * intermediate)
            weights.append(
                LayerWeights(values['input_rms_weight'][layer], values['wq'][hs], values['wk'][hs], values['wv'][hs],
                             values['q_norm_weight'][layer], values['k_norm_weight'][layer], values['wo'][hs],
                             values['post_rms_weight'][layer], values['w_gate'][hs], values['w_up'][hs],
                             values['w_down'][ins]))
            scales.append({field: values[name + '_scale'][layer] for name, field in _QUANTIZED_FIELDS.items()})
        return cls(values['embed_weight'], weights, values['final_norm_weight'].view(hidden), values['lm_head_weight'],
                   scales)


def _quantize_reference(x):
    values = x.float()
    amax = values.abs().amax(-1, keepdim=True).clamp_min(1e-4)
    # Tensor division computes 127 / amax with a single FP32 rounding.
    quant_scale = torch.full_like(amax, 127.0) / amax
    quantized = (values * quant_scale).round().clamp(-127, 127).to(torch.int8)
    return quantized, amax / 127.0


def _a8w8_attention_reference(q, k, v, k_cache, v_cache, table, slots, sequences, token_indices, attention_tile=128):
    """Independent BNSD, FP32-QK/PV, BF16-exp-denominator attention golden."""
    tokens, heads, dim = q.shape
    kv_heads = k.shape[1]
    group = heads // kv_heads
    for row, index in enumerate(token_indices.tolist()):
        slot = max(0, int(slots[index]))
        page, offset = divmod(slot, 128)
        k_cache[page, :, offset, :] = k[row]
        v_cache[page, :, offset, :] = v[row]
    output = torch.empty((tokens, heads, dim), dtype=torch.bfloat16)
    for batch, row_start, count, absolute_start in sequences:
        end = absolute_start + count
        query_positions = torch.arange(absolute_start, end).repeat(group)
        for head in range(kv_heads):
            queries = q[row_start:row_start + count, head * group:(head + 1) * group]
            queries = queries.transpose(0, 1).reshape(group * count, dim).float()
            maximum = torch.full((group * count, 1), -1e30)
            denominator = torch.zeros_like(maximum)
            accumulated = torch.zeros(group * count, dim)
            for start in range(0, end, attention_tile):
                physical = int(table[batch, start // 128])
                page_offset = start % 128
                keys = k_cache[physical, head, page_offset:page_offset + attention_tile].float()
                values = v_cache[physical, head, page_offset:page_offset + attention_tile].float()
                scores = queries @ keys.T / math.sqrt(dim)
                allowed = torch.arange(start, start + attention_tile)[None, :] <= query_positions[:, None]
                scores = scores.masked_fill(~allowed, -1e30)
                current_max = scores.max(-1, keepdim=True).values
                exp_bf16 = (scores - current_max).exp().masked_fill(~allowed, 0).bfloat16().float()
                current_sum = exp_bf16.sum(-1, keepdim=True)
                current_output = exp_bf16 @ values
                next_max = torch.maximum(maximum, current_max)
                alpha, beta = (maximum - next_max).exp(), (current_max - next_max).exp()
                denominator = denominator * alpha + current_sum * beta
                accumulated = accumulated * alpha + current_output * beta
                maximum = next_max
            result = (accumulated / denominator).bfloat16().view(group, count, dim).transpose(0, 1)
            output[row_start:row_start + count, head * group:(head + 1) * group] = result
    return output.view(tokens, heads * dim)


class _A8W8Compute:
    """Delegate BF16 primitives and select INT8 projections by tensor identity."""

    def __init__(self, base, weights, backend):
        self.base, self.backend = base, backend
        self.scales = {
            id(getattr(layer, field)): scales[field]
            for layer, scales in zip(weights.layers, weights.column_scales)
            for field in _QUANTIZED_FIELDS.values()
        }

    def __getattr__(self, name):
        return getattr(self.base, name)

    def linear(self, x, weight, *, io=True):
        if weight.dtype == torch.bfloat16:
            return self.base.linear(x, weight, io=io)
        if weight.dtype != torch.int8 or not io:
            raise TypeError('A8W8 projections require INT8 IO weights')
        scale = self.scales[id(weight)]
        if self.backend == 'torch':
            quantized, row_scale = _quantize_reference(x)
            accumulator = quantized.to(torch.int32) @ weight.to(torch.int32)
            return accumulator.float() * scale * row_scale
        from qwen3_pyasc.kernels.gemm.quant_ops import linear_a8w8_io
        return linear_a8w8_io(x, weight, scale)

    def prefill_mlp_linear(self, x, weight):
        scale = self.scales[id(weight)]
        if self.backend == 'torch':
            dequantized = (weight.float() * scale).bfloat16()
        else:
            dequantized = dequantize_weight_bf16(weight, scale)
        # Release each layer's temporary dequantized matrix after projection;
        # caching all gate/up BF16 matrices would defeat A8W8 memory savings.
        return self.base.linear(x, dequantized)

    def attention(self, q, k, v, k_cache, v_cache, table, slots, sequences, token_indices, *, attention_tile=128):
        if self.backend == 'torch':
            return _a8w8_attention_reference(q, k, v, k_cache, v_cache, table, slots, sequences, token_indices,
                                             attention_tile)
        return self.base.attention(q, k, v, k_cache, v_cache, table, slots, sequences, token_indices,
                                   precision_mode='a8w8', cache_layout='BNSD', attention_tile=attention_tile)


class A8W8PagedQwen3Runner(PagedQwen3Runner):
    """Run A8W8 projections with mode-specific rounding and a BNSD cache."""

    def __init__(self, config, weights, rope_cos, rope_sin, k_cache, v_cache, *, ops=None, backend='pyasc',
                 prefill_window=32):
        if not isinstance(weights, A8W8ContractWeights):
            raise TypeError('weights must be A8W8ContractWeights')
        super().__init__(config, weights, rope_cos, rope_sin, k_cache, v_cache, ops=ops, backend=backend,
                         prefill_window=prefill_window)
        pages = self.k_cache.shape[1]
        bnsd = (config.num_hidden_layers, pages, config.num_key_value_heads, 128, config.head_dim)
        self.k_cache, self.v_cache = self.k_cache.view(bnsd), self.v_cache.view(bnsd)
        self.compute = _A8W8Compute(self.compute, weights, backend)

    @torch.no_grad()
    def prefill_hidden(self, hidden_states, seq_lens, chunk_lens, chunk_offsets, block_table, slot_mapping, *,
                       out=None):
        """Return the BF16 hidden states [T,H] after prefill.

        This path accepts already embedded BF16 packed tokens and executes
        all layers without applying embedding, final norm, or LM projection.
        """
        from qwen3_pyasc.model.scheduling import make_prefill_plan
        self._check(hidden_states, torch.bfloat16, 'hidden_states')
        if hidden_states.ndim != 2 or hidden_states.shape[1] != self.config.hidden_size:
            raise ValueError('hidden_states must have shape [T,H]')
        lengths, table, host_table, host_slots = self._metadata(seq_lens, block_table, slot_mapping,
                                                                hidden_states.shape[0])
        for name, tensor in [('chunk_lens', chunk_lens), ('chunk_offsets', chunk_offsets)]:
            self._check(tensor, torch.int32, name)
            if tensor.shape != seq_lens.shape:
                raise ValueError(f'{name} must have shape [B]')
        windows = make_prefill_plan(lengths,
                                    chunk_lens.cpu().tolist(),
                                    chunk_offsets.cpu().tolist(), hidden_states.shape[0], self.max_context,
                                    self.prefill_window)
        self._validate_write_plan(host_table, host_slots, windows)
        if out is None:
            out = torch.empty(hidden_states.shape, dtype=torch.bfloat16, device=self.device)
        self._check(out, torch.bfloat16, 'out')
        if out.shape != hidden_states.shape:
            raise ValueError('out must match hidden_states shape')
        for window in windows:
            indices = self._indices(window.token_indices)
            positions = self._indices(window.positions)
            if self.compute.backend == 'torch':
                embedded = hidden_states[indices.long()]
            else:
                from qwen3_pyasc.kernels.packed_ops import gather_rows
                embedded = gather_rows(hidden_states, indices)
            hidden = self.compute.cast_fp32(embedded)
            for index, layer in enumerate(self.weights.layers):
                hidden = self._layer(hidden, layer, index, positions, table, slot_mapping, window, indices, 'prefill')
            local_rows = self._indices(list(range(len(window.token_indices))))
            self.compute.scatter(self.compute.cast_bf16(hidden), out, local_rows, indices)
        return out

    def _layer(self, hidden, layer, index, positions, table, slots, window, indices, mode):
        c, cfg = self.compute, self.config
        rows, dim = hidden.shape[0], cfg.head_dim
        if mode == 'decode':
            normed, inverse = c.deferred(hidden, layer.input_norm, cfg.rms_norm_eps)
            q = c.scale(c.linear(normed, layer.q), inverse)
            k = c.scale(c.linear(normed, layer.k), inverse)
            v = c.scale(c.linear(normed, layer.v), inverse)
        else:
            normed = c.cast_bf16(c.norm(hidden, layer.input_norm, cfg.rms_norm_eps))
            q, k, v = c.linear(normed, layer.q), c.linear(normed, layer.k), c.linear(normed, layer.v)
        q, k = q.view(rows, cfg.num_attention_heads, dim), k.view(rows, cfg.num_key_value_heads, dim)
        v = c.cast_bf16(v).view(rows, cfg.num_key_value_heads, dim)
        if mode == 'decode':
            q = head_norm_gamma_first(q, layer.q_norm, cfg.rms_norm_eps, backend=self.compute.backend)
            k = head_norm_gamma_first(k, layer.k_norm, cfg.rms_norm_eps, backend=self.compute.backend)
        else:
            q, k = c.norm(q, layer.q_norm, cfg.rms_norm_eps), c.norm(k, layer.k_norm, cfg.rms_norm_eps)
        q = c.rope(q, self.rope_cos, self.rope_sin, positions)
        k = c.rope(k, self.rope_cos, self.rope_sin, positions)
        attended = c.attention(q, k, v, self.k_cache[index], self.v_cache[index], table, slots, window.sequences,
                               indices, attention_tile=16 if mode == 'decode' else 128)
        residual = c.add(hidden, c.linear(attended, layer.o))
        if mode == 'decode':
            # RMS and numerator use the unrounded residual; add-back carries
            # BF16(residual), as in decode_layer_a8w8.py residual_rms_cast.
            residual_addback = c.cast_fp32(c.cast_bf16(residual))
            mlp_input, post_inverse = c.deferred(residual, layer.post_norm, cfg.rms_norm_eps)
            gate = c.scale(c.linear(mlp_input, layer.gate), post_inverse)
            up = c.scale(c.linear(mlp_input, layer.up), post_inverse)
        else:
            residual_addback = residual
            mlp_input = c.cast_bf16(c.norm(residual, layer.post_norm, cfg.rms_norm_eps))
            gate = c.prefill_mlp_linear(mlp_input, layer.gate)
            up = c.prefill_mlp_linear(mlp_input, layer.up)
        activated = c.cast_bf16(c.swiglu(gate, up))
        down = c.linear(activated, layer.down)
        if mode == 'decode':
            down = c.cast_fp32(c.cast_bf16(down))
        return c.cast_fp32(c.cast_bf16(c.add(residual_addback, down)))
