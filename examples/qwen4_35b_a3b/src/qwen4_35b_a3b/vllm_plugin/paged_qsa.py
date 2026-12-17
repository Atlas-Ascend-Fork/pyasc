# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Bridge vLLM's three QSA cache descriptors to independent PyAsc attention."""

from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import lru_cache

import torch
from vllm.forward_context import get_forward_context
from vllm_ascend.models.qwen4_exp.model_state import AscendQwen4ExpModelState

from qwen4_35b_a3b.kernels.layers.embedding import lexical_history
from qwen4_35b_a3b.kernels.attention.index_cache import join_index_rows
from qwen4_35b_a3b.kernels.attention.index_score import index_scores
from qwen4_35b_a3b.kernels.attention.paged_decode import (append_decode_kv, decode_rotate_and_append,
                                                          gather_decode_starts, paged_qsa_decode,
                                                          update_decode_index_cache)
from qwen4_35b_a3b.kernels.attention.paged_rows import batch_page_rows, page_rows
from qwen4_35b_a3b.kernels.attention.packed_rope import packed_angles
from qwen4_35b_a3b.kernels.attention.paged_verify import paged_qsa_verify, verify_lengths
from qwen4_35b_a3b.kernels.attention.qsa_forward import cube_attention, sparse_window_context
from qwen4_35b_a3b.kernels.attention.sparse_cube import compact_qsa, supports_compact_qsa
from qwen4_35b_a3b.kernels.attention.qsa_gate import gate_output
from qwen4_35b_a3b.kernels.attention.qsa_mask import causal_mask, select_mask
from qwen4_35b_a3b.kernels.attention.rotary import index_heads, rotate_qk
from qwen4_35b_a3b.kernels.linear.routed_projection import project_shared

request_spans = ContextVar("pyasc_qwen4_request_spans", default=())
decode_starts_ctx = ContextVar("pyasc_qwen4_decode_starts", default=None)
step_tensors = ContextVar("pyasc_qwen4_step_tensors")


@dataclass(eq=False)
class AttentionPages:
    block_table: torch.Tensor
    query_start_loc: torch.Tensor | None = None
    seq_lens: torch.Tensor | None = None
    num_reqs: int = 0
    num_actual_tokens: int = 0
    slot_mapping: torch.Tensor | None = None
    # Ascend V2 assigns DecodeOnly in place before draft iterations 1..K-1.
    attn_state: object | None = None
    max_query_len: int = 0
    max_seq_len: int = 0


def _page_spans(main):
    # V2 calls the drafter without the target model's pyasc_spans. Use the current
    # device lengths, which reflect rejection and can differ from CPU upper bounds.
    starts = main.query_start_loc[:main.num_reqs + 1].tolist()
    lengths = main.seq_lens[:main.num_reqs].tolist()
    mapping = main.slot_mapping[:main.num_actual_tokens].tolist() if main.slot_mapping is not None else None
    spans = []
    for r, length in enumerate(lengths):
        lo, hi = starts[r], min(starts[r + 1], main.num_actual_tokens)
        if lo >= main.num_actual_tokens:
            break
        # Dummy requests can have nonzero lengths but stale page tables. The runner
        # marks those slots PAD, including any trailing padding in a live request.
        start = length - (hi - lo)
        if mapping is not None:
            while hi > lo and mapping[hi - 1] < 0:
                hi -= 1
        if length <= 0 or hi == lo:
            spans.append((lo, lo, 0))
        else:
            if start < 0 or (mapping is not None and -1 in mapping[lo:hi]):
                raise ValueError("Invalid live QSA request span")
            spans.append((lo, hi, start))
    return tuple(spans)


@lru_cache(maxsize=None)
def _paged_backend(base):
    # Preserve Ascend's physical cache shape and kernel block size for each
    # backend. PyAsc selects logical rows from the scheduler block table itself.
    class PageBuilder(base.get_builder_cls()):
        supports_update_block_table = True
        supports_draft_decode_metadata_update = True

        def update_block_table(self, metadata, blk_table, slot_mapping):
            return replace(metadata, block_table=blk_table, slot_mapping=slot_mapping)

        def update_draft_decode_metadata(self, metadata):
            # The live device buffers are updated in place. Each draft forward reads them anew.
            pass

        def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
            m = common_attn_metadata
            # V2 can set max_seq_len to the configured model length even for
            # short step-0 drafts. Prefer the scheduler's CPU upper bound.
            upper = getattr(m, "max_seq_len", 0)
            bounds = getattr(m, "seq_lens_cpu_upper_bound", None)
            if upper > 8192 and m.num_reqs and bounds is not None and bounds.device.type == "cpu":
                upper = int(bounds[:m.num_reqs].numpy().max())
            return AttentionPages(m.block_table_tensor, m.query_start_loc, m.seq_lens, m.num_reqs, m.num_actual_tokens,
                                  m.slot_mapping, max_query_len=getattr(m, "max_query_len", 0), max_seq_len=upper)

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
        # install_sampler mutates the runner's sampler in place. Returning a tuple
        # would also override its rejection sampler, disabling MTP verification.
        return None

    def prepare_inputs(self, input_batch, req_states):
        inputs = super().prepare_inputs(input_batch, req_states)
        starts = input_batch.query_start_loc_np
        inputs["pyasc_spans"] = tuple((int(starts[r]), int(starts[r + 1]), int(input_batch.num_computed_tokens_np[r]))
                                      for r in range(input_batch.num_reqs))
        inputs["pyasc_decode_starts"] = (req_states.num_computed_tokens.gpu, input_batch.idx_mapping,
                                         input_batch.num_reqs)
        return inputs


def _index_cache(idx, raw, comp, request, start, key, pos):
    bank, ring = idx.compressed_key_cache.kv_cache, idx.raw_key_cache.key_cache
    rp = raw.block_table[request]
    cp = comp.block_table[request]
    pending = start % 4
    pc = idx.raw_key_cache.rope_position_cache
    # Read the open group's committed prefix before writing any speculative row.
    keys, positions = key, pos
    if pending and pending + len(key) >= 4:
        first = start - pending
        old = page_rows(ring, rp, first, pending, circular=True).view(-1, 128)
        prior = page_rows(pc, rp, first, pending, circular=True).reshape(pending, 3).T if pc is not None else None
        joined, positions = join_index_rows(old[None], key[None], pos, prior, start)
        keys = joined[0]
    complete = len(keys) // 4
    if complete:
        x = keys[:complete * 4].reshape(1, complete, 4, 128)
        cos, sin = packed_angles(idx.rotary_emb.pyasc_frequencies, positions[:, :complete * 4:4])
        values = index_heads(x, cos, sin, idx.k_layernorm.pyasc_scale, idx.k_layernorm.variance_epsilon, pool=True)
        page_rows(bank, cp, start // 4, complete, values.view(complete, *bank.shape[2:]))
    # Circular page_rows uses absolute position modulo the actual 4- or 8-row capacity.
    keep = min(len(key), ring.size(1))
    first = start + len(key) - keep
    page_rows(ring, rp, first, keep, key[-keep:].reshape(keep, *ring.shape[2:]), circular=True)
    if pc is not None:
        axes = pos[:, -keep:].expand(3, -1).T.to(pc.dtype)
        page_rows(pc, rp, first, keep, axes.reshape(keep, *pc.shape[2:]), circular=True)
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
        if hi != lo + 1 or start >= 16384:
            return ()
        if runs and runs[-1][2] == start:
            runs[-1] = (runs[-1][0], hi, start)
        else:
            runs.append((lo, hi, start))
    return runs


def qsa_forward(layer, positions, hidden_states, *, pyasc_packed=None, return_pre_oproj=False):
    spans = request_spans.get()
    metadata = get_forward_context().attn_metadata
    if metadata is None or layer.layer_name not in metadata:
        if return_pre_oproj:
            rows = len(pyasc_packed) if pyasc_packed is not None else len(hidden_states)
            ref = pyasc_packed if pyasc_packed is not None else hidden_states
            return ref.new_zeros((rows, 4096))
        return hidden_states.new_zeros(hidden_states.shape)
    main = metadata[layer.layer_name]
    idx = layer.indexer
    raw, comp = metadata[idx.raw_key_cache.prefix], metadata[idx.compressed_key_cache.prefix]
    kcache, vcache = layer.kv_cache
    shared = step_tensors.get()
    draft = hasattr(layer, "pyasc_groups")
    spec = draft or idx.raw_key_cache.key_cache.size(1) > 4
    if "uniform" not in shared and (not spans or (spec and main.query_start_loc is not None)):
        if "page_spans" not in shared:
            shared["page_spans"] = _page_spans(main)
        spans = shared["page_spans"]
    packed = project_shared(hidden_states, layer.pyasc_input_weight) if pyasc_packed is None else pyasc_packed
    qg, key, value, iq, ik = packed.split((8192, 512, 512, 512, 128), dim=-1)
    q, gate = qg.view(-1, 16, 512).chunk(2, dim=-1)
    axes = positions.reshape(-1, positions.size(-1))
    table = layer.rotary_emb.pyasc_frequencies
    table_key = ("rotary", table.data_ptr())
    if table_key not in shared:
        shared[table_key] = packed_angles(table, axes)
    cos, sin = shared[table_key]
    scales = (layer.q_norm.pyasc_scale, layer.k_norm.pyasc_scale)
    out = packed.new_empty((len(packed), 4096))
    if "uniform" in shared:
        context = _batched(layer, main, raw, comp, packed, axes, cos, sin, iq, ik, scales, shared)
        gate_output(context, gate[:, None], out[:, None])
        return out if return_pre_oproj else layer.o_proj(out)[0]
    if sum(hi - lo for lo, hi, _ in spans) < len(packed):
        out.zero_()
    if "decode_runs" not in shared:
        shared["decode_runs"] = _decode_runs(spans) if len(spans) == len(packed) else ()
    runs = () if spec else shared["decode_runs"]
    # (kcache.stride(1) - 256) // 16 is uint16 DMA src_gap (<= 65535 32B blocks).
    if (runs and kcache.size(1) % 16 == 0 and kcache.shape[2:] == (2, 256) and kcache.stride()[2:] == (256, 1)
            and kcache.stride() == vcache.stride() and kcache.stride(1) % 16 == 0
            and (kcache.stride(1) - 256) // 16 <= 65535):
        cos, sin = cos.view(-1, 1, 64), sin.view(-1, 1, 64)
        if len(runs) > 1:
            max_total = max(start + 1 for _, _, start in runs)
            batch = len(packed)
            if "decode_varlen" not in shared:
                src_starts = decode_starts_ctx.get()
                if src_starts is not None and src_starts[2] == batch:
                    shared["decode_varlen"] = gather_decode_starts(src_starts[0], src_starts[1], batch)
                else:
                    starts_list = [start for _, _, start in spans]
                    starts_t = torch.tensor(starts_list, dtype=torch.int32, device=packed.device)
                    lengths_t = starts_t + 1
                    shared["decode_varlen"] = (starts_t, lengths_t, lengths_t // 4)
            starts_t, lengths_t, comp_lengths_t = shared["decode_varlen"]
            kv_pages = main.block_table[:batch]
            q = decode_rotate_and_append(packed, cos, sin, scales, kcache, vcache, kv_pages, starts_t,
                                         layer.q_norm.variance_epsilon)
            if not update_decode_index_cache(idx, raw.block_table[:batch], comp.block_table[:batch], starts_t, ik,
                                             axes):
                for lo, hi, start in runs:
                    _decode_index_cache(idx, raw.block_table[lo:hi], comp.block_table[lo:hi], start, ik[lo:hi],
                                        axes[:, lo:hi])
            mask = None
            if max_total > 2048:
                queries = index_heads(iq.view(batch, 1, 4, 128), cos, sin, idx.q_layernorm.pyasc_scale,
                                      idx.q_layernorm.variance_epsilon)
                bank = batch_page_rows(idx.compressed_key_cache.kv_cache, comp.block_table[:batch], 0, max_total // 4,
                                       lengths=comp_lengths_t).reshape(batch, -1, 128)
                mask = select_mask(index_scores(queries, bank), max_total, query_start=starts_t)[:, None]
            context = paged_qsa_decode(q, kcache, vcache, kv_pages, mask, lengths_t, max_length=max_total)
            gate_output(context, gate[:, None], out[:, None])
            return out if return_pre_oproj else layer.o_proj(out)[0]
        lo, hi, start = runs[0]
        batch, total = hi - lo, start + 1
        pages = comp.block_table[lo:hi]
        kv_pages = main.block_table[lo:hi]
        q = decode_rotate_and_append(packed[lo:hi], cos[lo:hi], sin[lo:hi], scales, kcache, vcache, kv_pages, start,
                                     layer.q_norm.variance_epsilon)
        if not update_decode_index_cache(idx, raw.block_table[lo:hi], pages, start, ik[lo:hi], axes[:, lo:hi]):
            _decode_index_cache(idx, raw.block_table[lo:hi], pages, start, ik[lo:hi], axes[:, lo:hi])
        mask = None
        if total > 2048:
            queries = index_heads(iq[lo:hi].view(batch, 1, 4, 128), cos[lo:hi], sin[lo:hi], idx.q_layernorm.pyasc_scale,
                                  idx.q_layernorm.variance_epsilon)
            bank = batch_page_rows(idx.compressed_key_cache.kv_cache, pages, 0, total // 4).reshape(batch, -1, 128)
            mask = select_mask(index_scores(queries, bank), total, query_start=start)[:, None]
        context = paged_qsa_decode(q, kcache, vcache, kv_pages, mask, total)
        gate_output(context, gate[lo:hi, None], out[lo:hi, None])
        return out if return_pre_oproj else layer.o_proj(out)[0]
    q, key = rotate_qk(q[None], key.view(1, -1, 2, 256), cos, sin, scales, layer.q_norm.variance_epsilon)
    dec_count = 0
    # (kcache.stride(1) - 256) // 16 must fit in uint16 DMA src_gap (<= 65535 32B blocks).
    if (not spec and kcache.size(1) % 16 == 0 and kcache.shape[2:] == (2, 256) and kcache.stride()[2:] == (256, 1)
            and kcache.stride() == vcache.stride() and kcache.stride(1) % 16 == 0
            and (kcache.stride(1) - 256) // 16 <= 65535):
        while dec_count < len(spans):
            lo, hi, start = spans[dec_count]
            if lo != dec_count or hi != dec_count + 1 or start >= 16384:
                break
            dec_count += 1
    if dec_count > 0:
        q_dec = q[0, :, :dec_count].transpose(0, 1).contiguous().unsqueeze(2)
        k_dec = key[0, :, :dec_count].transpose(0, 1).contiguous()
        v_dec = value[:dec_count].view(dec_count, 2, 256)
        cos_dec = cos[:, :dec_count].view(dec_count, 1, 64)
        sin_dec = sin[:, :dec_count].view(dec_count, 1, 64)
        kv_pages = main.block_table[:dec_count]
        comp_pages = comp.block_table[:dec_count]
        raw_pages = raw.block_table[:dec_count]
        if dec_count == 1:
            start = spans[0][2]
            total = start + 1
            append_decode_kv(kcache, vcache, kv_pages, k_dec, v_dec, start)
            if not update_decode_index_cache(idx, raw_pages, comp_pages, start, ik[:1], axes[:, :1]):
                _decode_index_cache(idx, raw_pages, comp_pages, start, ik[:1], axes[:, :1])
            mask = None
            if total > 2048:
                queries = index_heads(iq[:1].view(1, 1, 4, 128), cos_dec, sin_dec, idx.q_layernorm.pyasc_scale,
                                      idx.q_layernorm.variance_epsilon)
                bank = batch_page_rows(idx.compressed_key_cache.kv_cache, comp_pages, 0, total // 4).reshape(1, -1, 128)
                mask = select_mask(index_scores(queries, bank), total, query_start=start)[:, None]
            context = paged_qsa_decode(q_dec, kcache, vcache, kv_pages, mask, total)
        else:
            if "mixed_dec_varlen" not in shared:
                starts_list = [spans[i][2] for i in range(dec_count)]
                starts_t = torch.tensor(starts_list, dtype=torch.int32, device=packed.device)
                lengths_t = starts_t + 1
                shared["mixed_dec_varlen"] = (starts_t, lengths_t, lengths_t // 4, max(starts_list) + 1)
            starts_t, lengths_t, comp_lengths_t, max_total = shared["mixed_dec_varlen"]
            append_decode_kv(kcache, vcache, kv_pages, k_dec, v_dec, starts_t)
            if not update_decode_index_cache(idx, raw_pages, comp_pages, starts_t, ik[:dec_count], axes[:, :dec_count]):
                for lo_d, hi_d, st_d in _decode_runs(spans[:dec_count]):
                    _decode_index_cache(idx, raw.block_table[lo_d:hi_d], comp.block_table[lo_d:hi_d], st_d,
                                        ik[lo_d:hi_d], axes[:, lo_d:hi_d])
            mask = None
            if max_total > 2048:
                queries = index_heads(iq[:dec_count].view(dec_count, 1, 4, 128), cos_dec, sin_dec,
                                      idx.q_layernorm.pyasc_scale, idx.q_layernorm.variance_epsilon)
                bank = batch_page_rows(idx.compressed_key_cache.kv_cache, comp_pages, 0, max_total // 4,
                                       lengths=comp_lengths_t).reshape(dec_count, -1, 128)
                mask = select_mask(index_scores(queries, bank), max_total, query_start=starts_t)[:, None]
            context = paged_qsa_decode(q_dec, kcache, vcache, kv_pages, mask, lengths_t, max_length=max_total)
        gate_output(context, gate[:dec_count, None], out[:dec_count, None])
    for r in range(dec_count, len(spans)):
        lo, hi, start = spans[r]
        n, total = hi - lo, start + hi - lo
        if not n:
            continue
        pages = main.block_table[r]
        page_rows(kcache, pages, start, n, key[0, :, lo:hi].transpose(0, 1))
        page_rows(vcache, pages, start, n, value[lo:hi].view(n, 2, 256))
        cp = _index_cache(idx, raw, comp, r, start, ik[lo:hi], axes[:, lo:hi])
        if draft or (spec and n <= 4):
            _verify(layer, (q, gate, iq, cos, sin, out), pages, cp, lo, hi, start)
            continue
        compact = supports_compact_qsa(q[:, :, lo:hi], kcache, vcache, start, 1 / 16, pages)
        if not compact:
            keys, values = (page_rows(cache, pages, 0, total).transpose(0, 1)[None] for cache in (kcache, vcache))
        prefix = min(n, max(0, 2048 - start))
        if prefix:
            mask = None
            if prefix > 1:
                mask_key = ("causal", prefix, start + prefix)
                if mask_key not in shared:
                    shared[mask_key] = causal_mask(iq[None, lo:lo + prefix, 0], start + prefix)
                mask = shared[mask_key]
            context, _ = cube_attention(q[:, :, lo:lo + prefix], keys[:, :, :start + prefix],
                                        values[:, :, :start + prefix], mask, 1 / 16, 2, contiguous_output=False)
            gate_output(context, gate[None, lo:lo + prefix], out[None, lo:lo + prefix])
        if prefix == n:
            continue
        queries = index_heads(iq[lo + prefix:hi].view(1, n - prefix, 4, 128), cos[:, lo + prefix:hi],
                              sin[:, lo + prefix:hi], idx.q_layernorm.pyasc_scale, idx.q_layernorm.variance_epsilon)
        bank = page_rows(idx.compressed_key_cache.kv_cache, cp, 0, total // 4).reshape(1, -1, 128)
        # Cap per-window score buffer at 32M elements; align compact QSA window to 56-core multiples [56..224].
        window = (max(56, min(224, ((32 << 20) // total // 56) *
                              56)) if compact else max(1, min(256, (32 << 20) // (16 * total))))
        for a in range(prefix, n, window):
            b = min(a + window, n)
            visible_groups = (start + b) // 4
            scores = index_scores(queries[:, a - prefix:b - prefix], bank[:, :visible_groups])
            query = q[:, :, lo + a:lo + b]
            if compact:
                context = compact_qsa(query, kcache, vcache, scores, start + a, pages)
            else:
                mask = select_mask(scores, start + b, query_start=start + a)
                context = sparse_window_context(query, keys[:, :, :start + b], values[:, :, :start + b], mask[:, None],
                                                1 / 16, start + b)
            gate_output(context, gate[None, lo + a:lo + b], out[None, lo + a:lo + b])
    return out if return_pre_oproj else layer.o_proj(out)[0]


def _verify(layer, tensors, pages, cp, lo, hi, start):
    q, gate, iq, cos, sin, out = tensors
    idx = layer.indexer
    buf = getattr(layer, "pyasc_groups", None)
    reuse = buf is not None and idx.skip_topk
    bank = None
    # Sparse top-k activates once visible length reaches 2052 (2048 budget + 4-token compressed group).
    if start + hi - lo >= 2052 and not reuse:
        bank = page_rows(idx.compressed_key_cache.kv_cache, cp, 0, (start + hi - lo) // 4).reshape(1, -1, 128)
    for a in range(lo, hi, 64):
        b = min(a + 64, hi)
        first = max(a, lo + 2048 - start)
        scores = None
        if start + b - lo >= 2052 and not reuse:
            queries = index_heads(iq[first:b].view(1, b - first, 4, 128), cos[:, first:b], sin[:, first:b],
                                  idx.q_layernorm.pyasc_scale, idx.q_layernorm.variance_epsilon)
            scores = index_scores(queries, bank[:, :(start + b - lo) // 4])
        groups = None if buf is None else buf[a:b]
        ctx = paged_qsa_verify(q[:, :, a:b], *layer.kv_cache, pages, start + a - lo, scores, groups=groups, reuse=reuse)
        gate_output(ctx, gate[None, a:b], out[None, a:b])


def _batched(layer, main, raw, comp, packed, axes, cos, sin, iq, ik, scales, shared):
    batch, width, limit = shared["uniform"]
    if "verify_lengths" not in shared:
        shared["verify_lengths"] = verify_lengths(main.seq_lens[:batch], width)
    pos, lengths, starts, groups = shared["verify_lengths"]
    pages = main.block_table[:batch]
    key = ("expanded", pages.data_ptr())
    if key not in shared:
        shared[key] = pages[:, None].expand(-1, width, -1).reshape(batch * width, -1)
    expanded = shared[key]
    keys, values = layer.kv_cache
    q = decode_rotate_and_append(packed, cos, sin, scales, keys, values, expanded, pos, layer.q_norm.variance_epsilon)
    idx = layer.indexer
    # Sequential updates along the (at most four) time rows, all requests in
    # parallel. Each completed group can safely consume earlier rows in GM.
    for t in range(width):
        if not update_decode_index_cache(idx, raw.block_table, comp.block_table, pos[t::width], ik[t::width],
                                         axes[:, t::width]):
            raise ValueError("Expected a packed BF16 speculative index cache")
    mask = None
    if limit > 2048:
        queries = index_heads(iq.view(batch, width, 4, 128), cos.reshape(batch, width,
                                                                         64), sin.reshape(batch, width, 64),
                              idx.q_layernorm.pyasc_scale, idx.q_layernorm.variance_epsilon)
        bank = batch_page_rows(idx.compressed_key_cache.kv_cache, comp.block_table[:batch], 0, limit // 4,
                               lengths=groups).reshape(batch, -1, 128)
        mask = select_mask(index_scores(queries, bank), limit, query_start=starts).reshape(-1, 1, 1, limit)
    return paged_qsa_decode(q, keys, values, expanded, mask, lengths, max_length=limit)
