# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Bridge vLLM's three QSA cache descriptors to independent PyAsc attention."""

from contextvars import ContextVar
from functools import lru_cache
from typing import NamedTuple

import torch
from vllm.forward_context import get_forward_context
from vllm_ascend.models.qwen4_exp.model_state import AscendQwen4ExpModelState

from qwen4_35b_a3b.kernels.layers.embedding import lexical_history
from qwen4_35b_a3b.kernels.attention.index_cache import join_index_rows
from qwen4_35b_a3b.kernels.attention.index_score import index_scores
from qwen4_35b_a3b.kernels.attention.paged_rows import batch_page_rows, decode_kv, page_rows
from qwen4_35b_a3b.kernels.attention.packed_rope import packed_angles
from qwen4_35b_a3b.kernels.attention.qsa_forward import cube_attention, sparse_window_context
from qwen4_35b_a3b.kernels.attention.qsa_gate import gate_output
from qwen4_35b_a3b.kernels.attention.qsa_mask import causal_mask, select_mask
from qwen4_35b_a3b.kernels.attention.rotary import index_heads, rotate_qk
from qwen4_35b_a3b.kernels.linear.routed_projection import project_shared

request_spans = ContextVar("pyasc_qwen4_request_spans", default=())
step_tensors = ContextVar("pyasc_qwen4_step_tensors")


class AttentionPages(NamedTuple):
    block_table: torch.Tensor


@lru_cache(maxsize=None)
def _paged_backend(base):
    # Preserve Ascend's physical cache shape and kernel block size for each
    # backend. PyAsc selects logical rows from the scheduler block table itself.
    class PageBuilder(base.get_builder_cls()):

        def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
            return AttentionPages(common_attn_metadata.block_table_tensor)

    class PageBackend(base):

        @staticmethod
        def get_builder_cls():
            return PageBuilder

    return PageBackend


def install_attention_pages(cache):
    backend = _paged_backend(cache.get_attn_backend())
    cache.get_attn_backend = lambda: backend


class ModelState(AscendQwen4ExpModelState):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.qsa_prepared_input_adapter.prepare_attention_metadata = self._prepare_eager
        self.qsa_prepared_input_adapter.prepare_positions = self._positions_ready_in_forward

    @staticmethod
    def _positions_ready_in_forward(positions, num_tokens):
        return None

    @staticmethod
    def _prepare_eager(metadata, *, full_graph):
        if full_graph:
            raise ValueError("Qwen4 PyAsc requires eager mode")

    def _prepare_ngram_context(self, input_batch, req_states):
        if input_batch.pcp is not None:
            return super()._prepare_ngram_context(input_batch, req_states)
        return lexical_history(req_states.all_token_ids.gpu, req_states.num_computed_tokens.gpu,
                               input_batch.idx_mapping, input_batch.num_reqs, self.ngram_context,
                               self.ngram_eos_token_id)

    def custom_sampler(self, sampler):
        from vllm.v1.worker.gpu.sample.sampler import Sampler

        inherited = super().custom_sampler(sampler)
        if inherited is not None or type(sampler) is not Sampler:
            return inherited
        from .sampling import install_sampler

        install_sampler(sampler)
        return sampler, None

    def prepare_inputs(self, input_batch, req_states):
        inputs = super().prepare_inputs(input_batch, req_states)
        starts = input_batch.query_start_loc_np
        inputs["pyasc_spans"] = tuple((int(starts[r]), int(starts[r + 1]), int(input_batch.num_computed_tokens_np[r]))
                                      for r in range(input_batch.num_reqs))
        return inputs


def _index_cache(idx, raw, comp, request, start, key, pos):
    bank, ring = idx.compressed_key_cache.kv_cache, idx.raw_key_cache.key_cache
    rp = raw.block_table[request]
    cp = comp.block_table[request]
    pending = start % 4
    pc = idx.raw_key_cache.rope_position_cache
    if pending + len(key) < 4:
        page_rows(ring, rp, pending, len(key), key.reshape(len(key), *ring.shape[2:]), circular=True)
        if pc is not None:
            axes = pos.expand(3, -1).T.reshape(len(key), *pc.shape[2:])
            page_rows(pc, rp, pending, len(key), axes, circular=True)
        return cp
    keys, positions = key, pos
    if pending:
        old = page_rows(ring, rp, 0, pending, circular=True).view(-1, 128)
        prior = page_rows(pc, rp, 0, pending, circular=True).reshape(pending, 3).T if pc is not None else None
        joined, positions = join_index_rows(old[None], key[None], pos, prior, start)
        keys = joined[0]
    complete = len(keys) // 4
    if complete:
        x = keys[:complete * 4].reshape(1, complete, 4, 128)
        cos, sin = packed_angles(idx.rotary_emb.pyasc_frequencies, positions[:, :complete * 4:4])
        values = index_heads(x, cos, sin, idx.k_layernorm.pyasc_scale, idx.k_layernorm.variance_epsilon, pool=True)
        page_rows(bank, cp, start // 4, complete, values.view(complete, *bank.shape[2:]))
    tail = len(keys) % 4
    if tail:
        page_rows(ring, rp, 0, tail, keys[-tail:].view(tail, *ring.shape[2:]), circular=True)
        if pc is not None:
            axes = positions[:, -tail:].expand(3, -1).T
            page_rows(pc, rp, 0, tail, axes.reshape(tail, *pc.shape[2:]), circular=True)
    return cp


def _decode_index_cache(idx, pages, compressed_pages, start, key, positions):
    batch = len(key)
    ring = idx.raw_key_cache.key_cache
    pc = idx.raw_key_cache.rope_position_cache
    pending = start % 4
    if pending < 3:
        batch_page_rows(ring, pages, pending, 1, key.view(batch, 1, *ring.shape[2:]), circular=True)
        if pc is not None:
            axes = positions.expand(3, -1).T.reshape(batch, 1, *pc.shape[2:])
            batch_page_rows(pc, pages, pending, 1, axes, circular=True)
        return
    if ring.size(1) >= 4:
        batch_page_rows(ring, pages, 3, 1, key.view(batch, 1, *ring.shape[2:]), circular=True)
        group = batch_page_rows(ring, pages, 0, 4, circular=True).view(batch, 1, 4, 128)
    else:
        old = batch_page_rows(ring, pages, 0, 3, circular=True).view(batch, 3, 128)
        group = join_index_rows(old, key[:, None])[0][:, None]
    if pc is not None:
        first = batch_page_rows(pc, pages, 0, 1, circular=True).reshape(batch, 3).T
    else:
        first = positions.new_full((1, batch), start - 3)
    cos, sin = packed_angles(idx.rotary_emb.pyasc_frequencies, first)
    values = index_heads(group, cos.view(batch, 1, 64), sin.view(batch, 1, 64), idx.k_layernorm.pyasc_scale,
                         idx.k_layernorm.variance_epsilon, pool=True)
    bank = idx.compressed_key_cache.kv_cache
    batch_page_rows(bank, compressed_pages, start // 4, 1, values.view(batch, 1, *bank.shape[2:]))


def _decode_runs(spans):
    runs = []
    for lo, hi, start in spans:
        if hi != lo + 1 or start >= 65536:
            return ()
        # A head-major K/V pair needs 2048 bytes per token. Limit each gather to 128 MiB.
        if runs and runs[-1][2] == start and (hi - runs[-1][0]) * (start + 1) <= 65536:
            runs[-1] = (runs[-1][0], hi, start)
        else:
            runs.append((lo, hi, start))
    return runs


def qsa_forward(layer, positions, hidden_states):
    spans = request_spans.get()
    metadata = get_forward_context().attn_metadata
    if not spans or metadata is None:
        return hidden_states.new_zeros(hidden_states.shape)
    main = metadata[layer.layer_name]
    idx = layer.indexer
    raw, comp = metadata[idx.raw_key_cache.prefix], metadata[idx.compressed_key_cache.prefix]
    kcache, vcache = layer.kv_cache
    packed = project_shared(hidden_states, layer.pyasc_input_weight)
    qg, key, value, iq, ik = packed.split((8192, 512, 512, 512, 128), dim=-1)
    q, gate = qg.view(-1, 16, 512).chunk(2, dim=-1)
    axes = positions.reshape(-1, positions.size(-1))
    shared = step_tensors.get()
    table = layer.rotary_emb.pyasc_frequencies
    table_key = ("rotary", table.data_ptr())
    if table_key not in shared:
        shared[table_key] = packed_angles(table, axes)
    cos, sin = shared[table_key]
    scales = (layer.q_norm.pyasc_scale, layer.k_norm.pyasc_scale)
    out = packed.new_empty((len(packed), 4096))
    if "decode_runs" not in shared:
        shared["decode_runs"] = _decode_runs(spans) if len(spans) == len(packed) else ()
    runs = shared["decode_runs"]
    if (runs and kcache.size(1) % 16 == 0 and kcache.shape[2:] == (2, 256) and kcache.stride()[2:] == (256, 1)
            and kcache.stride() == vcache.stride() and kcache.stride(1) % 16 == 0
            and (kcache.stride(1) - 256) // 16 <= 65535):
        cos, sin = cos.view(-1, 1, 64), sin.view(-1, 1, 64)
        q, key = rotate_qk(q[:, None], key.view(-1, 1, 2, 256), cos, sin, scales, layer.q_norm.variance_epsilon)
        for lo, hi, start in runs:
            batch, total = hi - lo, start + 1
            pages = comp.block_table[lo:hi]
            keys, values = decode_kv(kcache, vcache, main.block_table[lo:hi], key[lo:hi, :, 0],
                                     value[lo:hi].view(batch, 2, 256), total)
            _decode_index_cache(idx, raw.block_table[lo:hi], pages, start, ik[lo:hi], axes[:, lo:hi])
            mask, groups = None, 2 * batch
            if total > 2048:
                queries = index_heads(iq[lo:hi].view(batch, 1, 4, 128), cos[lo:hi], sin[lo:hi],
                                      idx.q_layernorm.pyasc_scale, idx.q_layernorm.variance_epsilon, fp32=True)
                bank = batch_page_rows(idx.compressed_key_cache.kv_cache, pages, 0, total // 4,
                                       widen=True).reshape(batch, -1, 128)
                mask = select_mask(index_scores(queries, bank), total, query_start=start)[:, None]
                groups = 16 * batch
            context, _ = cube_attention(q[lo:hi], keys, values, mask, 1 / 16, groups, contiguous_output=False)
            gate_output(context, gate[lo:hi, None], out[lo:hi, None])
        return layer.o_proj(out)[0]
    q, key = rotate_qk(q[None], key.view(1, -1, 2, 256), cos, sin, scales, layer.q_norm.variance_epsilon)
    for r, (lo, hi, start) in enumerate(spans):
        n, total = hi - lo, start + hi - lo
        if not n:
            continue
        pages = main.block_table[r]
        page_rows(kcache, pages, start, n, key[0, :, lo:hi].transpose(0, 1))
        page_rows(vcache, pages, start, n, value[lo:hi].view(n, 2, 256))
        cp = _index_cache(idx, raw, comp, r, start, ik[lo:hi], axes[:, lo:hi])
        keys, values = (page_rows(cache, pages, 0, total).transpose(0, 1)[None] for cache in (kcache, vcache))
        if total <= 2048:
            mask = None
            if n > 1:
                mask_key = ("causal", n, total)
                if mask_key not in shared:
                    shared[mask_key] = causal_mask(iq[None, lo:hi, 0], total)
                mask = shared[mask_key]
            context, _ = cube_attention(q[:, :, lo:hi], keys, values, mask, 1 / 16, 2, contiguous_output=False)
            gate_output(context, gate[None, lo:hi], out[None, lo:hi])
        else:
            queries = index_heads(iq[lo:hi].view(1, n, 4, 128), cos[:, lo:hi], sin[:, lo:hi],
                                  idx.q_layernorm.pyasc_scale, idx.q_layernorm.variance_epsilon, fp32=True)
            bank = page_rows(idx.compressed_key_cache.kv_cache, cp, 0, total // 4, widen=True).reshape(1, -1, 128)
            window = max(1, min(256, (32 << 20) // (16 * total)))
            for a in range(0, n, window):
                b = min(a + window, n)
                scores = index_scores(queries[:, a:b], bank)
                mask = select_mask(scores, total, query_start=start + a)
                context = sparse_window_context(q[:, :, lo + a:lo + b], keys, values, mask[:, None], 1 / 16, start + b)
                gate_output(context, gate[None, lo + a:lo + b], out[None, lo + a:lo + b])
    return layer.o_proj(out)[0]
