# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Adapt vLLM's convolution and recurrent state slots to PyAsc DeltaNet."""

import torch

from qwen4_35b_a3b.kernels.deltanet.conv_window import paged_window
from qwen4_35b_a3b.kernels.deltanet.delta_coeff import coefficients
from qwen4_35b_a3b.kernels.deltanet.delta_gate import gated_norm
from qwen4_35b_a3b.kernels.deltanet.delta_prefill import chunk_forward
from qwen4_35b_a3b.kernels.deltanet.recurrent import recurrent
from qwen4_35b_a3b.kernels.linear.routed_projection import project_shared
from qwen4_35b_a3b.kernels.deltanet.paged_recurrent import decode_conv, state_rows
from qwen4_35b_a3b.kernels.attention.paged_rows import page_rows
from qwen4_35b_a3b.kernels.deltanet.sequence_cube import prefill_conv


def run_requests(mixed, g, beta, taps, output, conv_cache, ssm_cache, starts, slots, has_state, *, device_slots,
                 checkpoints=None, checkpoint_slots=None):
    """Each checkpoint is (offset inside this request, destination cache slot)."""
    if (conv_cache.shape[1] < 3 or conv_cache.shape[2] != 8192 or ssm_cache.shape[1:] != (32, 128, 128)
            or mixed.shape[-1] != 8192 or taps.shape != (128, 64, 256)):
        raise ValueError("Unexpected Qwen4 convolution or recurrent state geometry")
    if len(starts) != len(slots) + 1 or len(has_state) != len(slots) or starts[0] != 0 or starts[-1] != len(mixed):
        raise ValueError("DeltaNet request offsets must cover exactly the live packed tokens")
    for row, (lo, hi, slot, warm) in enumerate(zip(starts, starts[1:], slots, has_state)):
        length = hi - lo
        if length == 0:
            continue
        if length < 0 or slot <= 0 or slot >= len(ssm_cache):
            raise ValueError("Invalid live DeltaNet request span or state slot")
        raw = mixed[lo:hi]
        window = paged_window(raw, conv_cache[slot, :3], warm, update=True)
        convolved = prefill_conv(window[None].transpose(1, 2), taps, length).transpose(1, 2)
        q, k, v = (t.reshape(1, length, -1, 128) for t in convolved.split((2048, 2048, 4096), -1))
        # The physical state page is [H,V,K], while both independent kernels consume [B,H,K,V].
        page = device_slots[row:row + 1]
        state = state_rows(ssm_cache, page) if warm else None
        offset, target = checkpoints[row] if checkpoints is not None else (0, 0)
        if offset and not (0 < offset <= length and 0 < target < len(ssm_cache)):
            raise ValueError("Invalid DeltaNet checkpoint offset or page")
        ends = [offset, length] if 0 < offset < length else [length]
        begin = 0
        for end in ends:
            coeffs = slice(lo + begin, lo + end)
            args = (q[:, begin:end], k[:, begin:end], v[:, begin:end], g[None, coeffs], beta[None, coeffs])
            dest = output[None, coeffs]
            if end - begin == 1 and state is not None:
                _, state = recurrent(*args, state, out=dest)
            else:
                _, state = chunk_forward(None, *args, initial_state=state, output_final_state=True,
                                         use_qk_l2norm_in_kernel=True, pyasc_out=dest)
            if end == offset:
                checkpoint = (page.new_tensor([target]) if checkpoint_slots is None else checkpoint_slots[row:row + 1])
                state_rows(ssm_cache, checkpoint, state)
                if end < length:
                    # Resume from the same transposed, checkpoint-rounded state as a cache hit.
                    state = state_rows(ssm_cache, checkpoint)
                if target != slot:
                    page_rows(conv_cache, checkpoint, 0, 3, window[end:end + 3])
            begin = end
        if offset != length or target != slot:
            state_rows(ssm_cache, page, state)


def _inputs(self, hidden_states):
    # Single-card Qwen4 uses contiguous Q/K/V groups and a separate output gate.
    if hasattr(self, "in_proj_qkv"):
        mixed_qkv = self.in_proj_qkv(hidden_states)[0]
        z = self.in_proj_z(hidden_states)[0]
    else:
        mixed_qkv, z = self.in_proj_qkvz(hidden_states)[0].split((8192, 4096), dim=-1)
    b, a = self._split_ba_for_tp(self.in_proj_ba(hidden_states)[0])
    return mixed_qkv, z, b, a


def paged_delta_forward(self, hidden_states, output=None):
    from vllm.forward_context import get_forward_context
    from vllm_ascend.attention.utils import maybe_save_kv_layer_to_connector, wait_for_kv_layer_from_connector
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.attention_fence import record_attention_compute_start

    mixed_qkv, z, b, a = _inputs(self, hidden_states)
    metadata = get_forward_context().attn_metadata
    if metadata is None or self.prefix not in metadata:
        return hidden_states.new_zeros(hidden_states.shape)
    meta = metadata[self.prefix]
    if meta.num_spec_decodes:
        raise ValueError("Qwen4 PyAsc does not support speculative decoding")
    wait_for_kv_layer_from_connector(self.prefix)
    record_attention_compute_start()
    live = meta.num_actual_tokens
    core_attn_out = hidden_states.new_empty((len(hidden_states), 32, 128))
    if live < len(hidden_states):
        core_attn_out[live:].zero_()
    run_layer(self, meta, mixed_qkv, b, a, core_attn_out)
    maybe_save_kv_layer_to_connector(self.prefix, [])
    result = self.out_proj(gated_norm(core_attn_out, z, self.norm.weight, self.norm.eps))[0]
    if output is not None:
        output[:len(result)].copy_(result)
    return result


def _decode(self, mixed_qkv, g, beta, slots, dest):
    n = len(slots)
    conv, state = self.kv_cache[:2]
    mixed = decode_conv(mixed_qkv, conv, slots, self.pyasc_conv_taps)
    q, k, v = (t.view(n, 1, -1, 128) for t in mixed.split((2048, 2048, 4096), -1))
    recurrent(q, k, v, g[:, None], beta[:, None], state, slots=slots, out=dest[:, None])


def decode_step(self, hidden, slots):
    n = len(slots)
    projected = project_shared(hidden, self.pyasc_decode_weight)
    mixed, z, ba = projected.split((8192, 4096, 64), dim=-1)
    b, a = self._split_ba_for_tp(ba)
    g, beta = coefficients(a.reshape(1, n, 32), b.reshape(1, n, 32), self.pyasc_dt_bias, self.pyasc_rate)
    dest = hidden.new_empty((n, 32, 128))
    _decode(self, mixed, g[0], beta[0], slots, dest)
    return self.out_proj(gated_norm(dest, z, self.norm.weight, self.norm.eps))[0]


def _prefill_requests(meta):
    from .paged_qsa import step_tensors

    shared = step_tensors.get()
    if meta.num_actual_tokens - meta.num_decode_tokens >= 1024:
        # Let the allocator recycle the previous layer's large prefill buffers
        # before submitting the next layer alongside the resident KV cache.
        torch.npu.current_stream(meta.prefill_state_indices.device).synchronize()
    key = ("delta_prefill", id(meta))
    if key not in shared:
        device_slots = meta.prefill_state_indices.reshape(-1)
        checkpoints = checkpoint_slots = None
        if meta.checkpoint is not None:
            checkpoint_slots = meta.checkpoint.state_indices.reshape(-1)
            checkpoints = list(zip(meta.checkpoint.checkpoint_offsets.tolist(), checkpoint_slots.tolist()))
        shared[key] = (meta.prefill_query_start_loc.tolist(), device_slots.tolist(),
                       meta.prefill_has_initial_state.reshape(-1).tolist(), device_slots, checkpoints, checkpoint_slots)
    return shared[key]


def run_layer(self, meta, mixed_qkv, b, a, core_attn_out):
    live, dec = meta.num_actual_tokens, meta.num_decode_tokens
    taps = self.pyasc_diagonal_taps
    conv, state = self.kv_cache[:2]
    g, beta = coefficients(a[:live].reshape(1, live, 32), b[:live].reshape(1, live, 32), self.pyasc_dt_bias,
                           self.pyasc_rate)
    g, beta = g[0], beta[0]
    if dec:
        n = meta.num_decodes
        slots = meta.non_spec_state_indices_tensor[:n].reshape(n, -1)[:, 0]
        if n != dec:
            raise ValueError("Expected one token per decode request")
        _decode(self, mixed_qkv[:dec], g[:dec], beta[:dec], slots, core_attn_out[:dec])
    if meta.num_prefills:
        starts, slots, warm, device_slots, checkpoints, checkpoint_slots = _prefill_requests(meta)
        run_requests(mixed_qkv[dec:live], g[dec:], beta[dec:], taps, core_attn_out[dec:live], conv, state, starts,
                     slots, warm, device_slots=device_slots, checkpoints=checkpoints, checkpoint_slots=checkpoint_slots)
