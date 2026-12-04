# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Eager QSA over vllm-ascend request boundaries and paged caches on one NPU."""

import torch

from .qsa_attention import attention
from .qsa_index import sparse_indices
from .rotary import rotate


def select_paged_groups(self, query, metadata, out):
    rows = query.size(0)
    cache = self.compressed_key_cache.kv_cache
    if (query.shape[1:] != (4, 128) or cache.shape[2:] != (1, 128) or self.token_topk != 2048
            or self.compress_ratio != 4):
        raise ValueError("Unexpected Qwen4 compressed-key layout")
    if out is None:
        out = query.new_empty((rows, self.output_width), dtype=torch.int32)
    out.fill_(-1)
    starts = metadata.query_start_loc.clamp(0, rows).tolist()
    lengths = metadata.seq_lens.tolist()
    for req, (start, stop) in enumerate(zip(starts, starts[1:])):
        if stop <= start:
            continue
        length = lengths[req]
        complete = length // 4
        if complete:
            pages = metadata.block_table[req, :(complete + cache.size(1) - 1) // cache.size(1)].long()
            keys = cache.index_select(0, pages).reshape(-1, 128)[:complete]
        else:
            keys = query.new_zeros((1, 128))
        # The Ascend indexer ABI uses contiguous query suffixes in each request.
        counts = torch.arange(length + 1, dtype=torch.int32, device=query.device)
        expanded = sparse_indices(query[None, start:stop], keys[None], counts)[0]
        out[start:stop, :512] = expanded[:, :2048:4] // 4
        out[start:stop, 512:515] = expanded[:, 2048:]
    return out


def paged_attention(self, layer, query, kv_cache, attn_metadata, output, *, token_to_req, logical_positions=None,
                    seq_lens=None):
    live = attn_metadata.num_actual_tokens
    output.zero_()
    if live == 0:
        return output
    if logical_positions is None or seq_lens is None:
        raise ValueError("QSA requires the scheduler's logical positions and sequence lengths")
    keys, values = kv_cache
    if keys.shape[2:] != (2, 256) or keys.shape != values.shape or query.shape[1:] != (16, 256):
        raise ValueError("Expected a paged 16:2 QSA head layout with 256 channels")
    compact = layer.topk_indices_buffer[:live, :515]
    requests, sizes = torch.unique_consecutive(token_to_req[:live], return_counts=True)
    lengths = seq_lens.tolist()
    offset = 0
    group_lanes = torch.arange(4, device=query.device)
    for request, size in zip(requests.tolist(), sizes.tolist()):
        length = lengths[request]
        for start in range(offset, offset + size, 64):
            stop = min(start + 64, offset + size)
            groups = compact[start:stop, :512].long()
            group_tokens = (groups.unsqueeze(-1) * 4 + group_lanes).flatten(1)
            ids = torch.cat((group_tokens, compact[start:stop, 512:515]), dim=1)
            valid = (ids >= 0) & (ids <= logical_positions[start:stop, None]) & (ids < length)
            if length <= 4096:
                # A dense logical range here avoids a row-dependent gather for short contexts.
                logical = torch.arange(length, device=query.device)
                columns = ids
            else:
                # At most 64 × 2051 keys per tile, independent of the allocated context.
                logical, columns = ids.masked_fill(~valid, 0).unique(sorted=True, return_inverse=True)
            if not logical.numel():
                continue
            page = attn_metadata.block_table[request].long().index_select(0, logical // keys.size(1))
            slot = logical % keys.size(1)
            k = keys[page, slot].transpose(0, 1)[None]
            v = values[page, slot].transpose(0, 1)[None]
            n = logical.numel()
            allowed = torch.zeros((stop - start, n + 1), dtype=torch.bool, device=query.device)
            allowed.scatter_(1, columns.masked_fill(~valid, n), True)
            mask = query.new_zeros((stop - start, n)).masked_fill_(~allowed[:, :n], torch.finfo(query.dtype).min)
            q = query[start:stop].transpose(0, 1)[None]
            y, _ = attention(q, k, v, mask[None, None], 1.0 / 16)
            y = y[0].masked_fill(~valid.any(-1)[:, None, None], 0)
            output[start:stop].copy_(y.view_as(output[start:stop]))
        offset += size
    return output


def prepare_qkv(self, qkv, positions):
    q_gate, k, value = qkv.split((2 * self.q_size, self.kv_size, self.kv_size), -1)
    q, gate = q_gate.view(-1, self.num_heads, 2 * self.head_dim).chunk(2, -1)
    k = k.view(-1, self.num_kv_heads, self.head_dim)

    def normalize(x, norm):
        fp = x.float()
        scaled = fp * torch.rsqrt(fp.square().mean(-1, keepdim=True) + norm.variance_epsilon)
        return (scaled * (1.0 + norm.weight.float())).to(x.dtype)

    # The three MRoPE axes use interleaved frequency lanes. Text positions
    # normally coincide, including when two differently sized requests are packed.
    axes = positions.unsqueeze(0) if positions.ndim == 1 else positions
    phase = axes.float().unsqueeze(-1) * self.pyasc_inv_freq
    angles = phase[0]
    if phase.size(0) == 3:
        angles = angles.clone()
        for axis in (1, 2):
            lanes = slice(axis, 3 * self.rotary_emb.mrope_section[axis], 3)
            angles[:, lanes] = phase[axis, :, lanes]
    cos = angles.cos().repeat(1, 2).to(q.dtype)[None]
    sin = angles.sin().repeat(1, 2).to(q.dtype)[None]

    def rotated(x, norm):
        heads = rotate(normalize(x, norm)[None], cos, sin)
        return heads.transpose(1, 2)[0].flatten(1)

    return rotated(q, self.q_norm), rotated(k, self.k_norm), value, gate.flatten(1)
