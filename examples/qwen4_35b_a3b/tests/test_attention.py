# Copyright (c) 2026 The PyAsc Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import torch
import pytest
from types import SimpleNamespace
from asc.runtime import config
from transformers import DynamicCache, Qwen4MoeTextConfig
from transformers.masking_utils import build_selection_mask
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextAttention,
    Qwen4MoeTextQSAIndexer,
    apply_rotary_pos_emb,
    eager_attention_forward,
)

from qwen4_35b_a3b.model.indexer import grouped_attention, install_attention, short_context_indices, unpadded_selection_mask, visible_keys
from qwen4_35b_a3b.kernels.attention.rotary import rotate_qk
from qwen4_35b_a3b.kernels.attention.qsa_gate import gate_output
from qwen4_35b_a3b.kernels.attention.qsa_mask import group_mask
from qwen4_35b_a3b.kernels.deltanet.triangular import solve


@pytest.mark.parametrize("batch,length", [(1, 1), (4, 1), (2, 235)])
def test_strided_qsa_output_gate(batch, length):
    config.set_platform(config.Backend.NPU, device_id=0)
    x = torch.randn(batch, length, 9216, device="npu", dtype=torch.bfloat16)
    gate = x[..., :8192].unflatten(-1, (16, 512))[..., 256:]
    heads_first = torch.randn(batch, 16, length, 256, device=gate.device, dtype=gate.dtype).transpose(1, 2)
    for context in (heads_first, heads_first.contiguous()):
        torch.testing.assert_close(gate_output(context, gate), (context * gate.sigmoid()).flatten(-2), rtol=0, atol=0)


@pytest.mark.parametrize("keys", [64, 235, 256, 513, 1024])
def test_tiled_qsa_softmax_keeps_per_query_mask(keys):
    from qwen4_35b_a3b.kernels.attention.qsa_softmax import masked_softmax
    from qwen4_35b_a3b.kernels.vision.vision_softmax import vision_softmax

    config.set_platform(config.Backend.NPU, device_id=0)
    scores = torch.randn(2, 16, 32, keys, device="npu", dtype=torch.bfloat16)
    mask = torch.randn(2, 1, 32, keys, device="npu", dtype=scores.dtype)
    mask[..., ::7] = torch.finfo(scores.dtype).min
    mask[0, :, 16] = torch.finfo(scores.dtype).min
    expected = masked_softmax(scores, mask, 0.0625)
    torch.testing.assert_close(vision_softmax(scores, 0.0625, mask), expected, rtol=0, atol=0)


@pytest.mark.parametrize("length", [2049, 4096, 4097, 8191, 8192])
def test_pyasc_decode_group_mask(length):
    config.set_platform(config.Backend.NPU, device_id=0)
    torch.manual_seed(173)
    complete = length // 4
    selected = torch.stack([torch.randperm(complete)[:512] for _ in range(3)])[:, None]
    counts = torch.arange(length + 1, dtype=torch.int64).expand(3, -1)
    expected = torch.full((3, 1, (length + 3) // 4), torch.finfo(torch.bfloat16).min, dtype=torch.bfloat16)
    expected.scatter_(2, selected, 0)
    if length % 4:
        expected[..., -1] = 0
    actual = group_mask(selected.npu(), counts.npu()).cpu()
    torch.testing.assert_close(actual, expected.repeat_interleave(4, dim=-1)[..., :length], rtol=0, atol=0)


@pytest.mark.parametrize("length,queries", [(2049, 1), (2055, 15), (4099, 1), (4096, 512), (8192, 17), (8200, 17),
                                            (16384, 9), (16389, 17), (65537, 3)])
def test_qsa_selection_mask_including_tied_scores(length, queries):
    from qwen4_35b_a3b.kernels.attention.qsa_mask import select_mask

    config.set_platform(config.Backend.NPU, device_id=0)
    torch.manual_seed(597)
    keys = (length + 3) // 4
    scores = torch.randn(3, queries, keys, device="npu").relu()
    scores[1].round_()
    scores[2].zero_()
    stop = torch.arange(length - queries + 1, length + 1, device=scores.device)[:, None]
    group_ids = torch.arange(keys, device=scores.device)
    visible = group_ids < stop // 4
    selected = scores.masked_fill(~visible, -torch.inf).topk(512, -1).indices
    groups = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, selected, True) & visible
    positions = torch.arange(length, device=scores.device)
    keep = groups.repeat_interleave(4, dim=-1)[..., :length] | ((positions >= stop // 4 * 4) & (positions < stop))
    expected = torch.zeros_like(keep, dtype=torch.bfloat16).masked_fill_(~keep, torch.finfo(torch.bfloat16).min)
    torch.testing.assert_close(select_mask(scores, length), expected, rtol=0, atol=0)
    if queries > 1:
        split = queries // 2
        actual = select_mask(scores[:, :split].contiguous(), length, query_start=length - queries)
        torch.testing.assert_close(actual, expected[:, :split], rtol=0, atol=0)


@pytest.mark.parametrize("length,queries", [(65, 65), (2048, 63), (2059, 2059), (4099, 1)])
def test_left_padded_qsa_masks(length, queries):
    from qwen4_35b_a3b.kernels.attention.qsa_mask import causal_mask, select_mask

    config.set_platform(config.Backend.NPU, device_id=0)
    pad = torch.tensor([0, 11, length - 3], device="npu", dtype=torch.int32)
    position = torch.arange(length, device="npu")[None, None]
    stop = torch.arange(length - queries + 1, length + 1, device="npu")[None, :, None]
    visible = (position >= pad[:, None, None]) & (position < stop)
    tokens = torch.empty((3, queries), device="npu", dtype=torch.int64)
    if length <= 2048:
        actual = causal_mask(tokens, length, pad)
    else:
        keys = (length + 3) // 4
        scores = torch.randn(3, queries, keys, device="npu").relu()
        logical_stop = (stop - pad[:, None, None]).clamp_min(0)
        complete = logical_stop // 4
        candidates = torch.arange(keys, device="npu") < complete
        selected = scores.masked_fill(~candidates, -torch.inf).topk(512, -1).indices
        chosen = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, selected, True) & candidates
        logical = (position - pad[:, None, None]).clamp_min(0)
        groups = (logical // 4).expand(-1, queries, -1)
        visible &= chosen.gather(-1, groups) | (groups == complete)
        actual = select_mask(scores, length, pad)[:, None]
    expected = torch.zeros_like(visible, dtype=torch.bfloat16).masked_fill_(~visible, torch.finfo(torch.bfloat16).min)
    torch.testing.assert_close(actual[:, 0], expected, rtol=0, atol=0)


@pytest.mark.parametrize("batch,length", [(1, 128), (8, 1), (1, 4096)])
def test_joint_rotary_matches_bf16_products(batch, length):
    config.set_platform(config.Backend.NPU, device_id=0)
    torch.manual_seed(54)
    q, k = [torch.randn(batch, length, h, 256, device="npu", dtype=torch.bfloat16) for h in (16, 2)]
    angle = torch.randn(1, length, 64, device="npu", dtype=torch.bfloat16)
    cos, sin = angle.cos(), angle.sin()
    expected = apply_rotary_pos_emb(q.transpose(1, 2), k.transpose(1, 2), cos, sin)
    torch.testing.assert_close(rotate_qk(q, k, cos, sin), expected, rtol=0, atol=0)


@pytest.mark.parametrize("batch,length", [(1, 1), (4, 1), (1, 17), (2, 64), (2, 235), (1, 4096)])
def test_packed_query_normalization_and_rotary(batch, length):
    config.set_platform(config.Backend.NPU, device_id=0)
    torch.manual_seed(119 + batch + length)
    opts = {"device": "npu", "dtype": torch.bfloat16}
    packed = torch.randn(batch, length, 9216, **opts)
    q = packed[..., :8192].unflatten(-1, (16, 512))[..., :256]
    k = packed[..., 8192:8704].unflatten(-1, (2, 256))
    angle = torch.randn(1, length, 64, **opts)
    cos, sin = angle.cos(), angle.sin()
    scales = tuple(1 + torch.randn(256, **opts).float() for _ in range(2))

    def normalized(x, scale):
        value = x.float()
        inv = torch.rsqrt(value.square().mean(-1, keepdim=True) + 1e-6)
        return (value * inv * scale).bfloat16().transpose(1, 2)

    expected = apply_rotary_pos_emb(normalized(q, scales[0]), normalized(k, scales[1]), cos, sin)
    torch.testing.assert_close(rotate_qk(q, k, cos, sin, scales), expected, rtol=0, atol=0)


@pytest.mark.parametrize("batch,length,pool", [(1, 1, True), (2, 257, True), (1, 1025, True), (4, 1, False),
                                               (1, 257, False), (2, 2049, False)])
def test_compressed_index_normalization_and_rotary(batch, length, pool):
    from qwen4_35b_a3b.kernels.attention.rotary import index_heads

    config.set_platform(config.Backend.NPU, device_id=0)
    torch.manual_seed(817 + length)
    packed = torch.randn(batch, length, 4, 256, dtype=torch.bfloat16, device="npu")
    x = packed[..., :128]
    cos, sin = packed[:, :, 0, 128:192], packed[:, :, 0, 192:]
    scale = 1.0 + torch.randn(128, device=x.device, dtype=x.dtype).float()
    values = x.float().mean(2, keepdim=True).bfloat16() if pool else x
    value = values.float()
    expected = (value * torch.rsqrt(value.square().mean(-1, keepdim=True) + 1e-6) * scale).bfloat16()
    expected = apply_rotary_pos_emb(expected, cos=cos, sin=sin, unsqueeze_dim=2)
    torch.testing.assert_close(index_heads(x, cos, sin, scale, 1e-6, pool=pool), expected, atol=0, rtol=0)


@pytest.mark.parametrize("padding", [None, [0, 0, 0], [0, 11, 2041]])
def test_compression_cache_keeps_completed_groups(padding):
    from qwen4_35b_a3b.model.indexer import _append_compressed
    from qwen4_35b_a3b.kernels.attention.index_cache import append_groups
    from qwen4_35b_a3b.kernels.attention.index_score import index_scores

    config.set_platform(config.Backend.NPU, device_id=0)
    torch.manual_seed(964)
    batch = len(padding) if padding is not None else 1
    cfg = Qwen4MoeTextConfig(
        indexer_n_heads=4, indexer_kv_heads=1, indexer_head_dim=128, indexer_compress_ratio=4,
        rope_parameters={"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25})
    layer = next(i for i, kind in enumerate(cfg.layer_types) if kind != "linear_attention")
    indexer = Qwen4MoeTextQSAIndexer(cfg, layer).bfloat16().npu()
    reference = DynamicCache(config=cfg)
    fast = SimpleNamespace(pyasc_index_buffers={}, pyasc_kv_capacity=2100, pyasc_index_padding=padding)
    start = 0
    for end in (2039, 2041, 2048, 2049, 2052, 2057):
        length = end - start
        packed = torch.randn(batch, length, 640, device="npu", dtype=torch.bfloat16)
        x = packed[..., -128:]
        cos, sin = packed[..., :64], packed[..., 64:128]
        counts = torch.arange(end + 1, device="npu").expand(batch, -1)
        if padding is not None:
            counts = (counts - counts.new_tensor(padding)[:, None]).clamp_min(0)
        gold = _append_compressed(indexer, x, (cos, sin), counts, reference)
        norm = SimpleNamespace(pyasc_scale=1.0 + indexer.k_layernorm.weight.float(), eps=indexer.k_layernorm.eps)
        bank = append_groups(SimpleNamespace(k_layernorm=norm, layer_idx=layer), x, cos, sin, fast, end)
        for row, pad in enumerate(padding or [0]):
            complete = max(end - pad, 0) // 4
            torch.testing.assert_close(bank[row, :complete], gold[row, :complete].float(), rtol=0, atol=0)
        q = packed[..., :512].view(batch, length, 4, 128).float()
        product = torch.bmm(q.reshape(batch, -1, 128), bank.transpose(1, 2))
        scores = product.view(batch, length, 4, -1).relu().sum(-2) / 128**0.5
        torch.testing.assert_close(index_scores(q, bank), scores, atol=0, rtol=0)
        start = end


@pytest.mark.parametrize("keys", [1, 15, 64, 65, 129, 2049, 4097, 8192])
def test_scaled_masked_softmax_matches_device_reduction(keys):
    from qwen4_35b_a3b.kernels.attention.qsa_softmax import masked_softmax

    config.set_platform(config.Backend.NPU, device_id=0)
    torch.manual_seed(1021 + keys)
    scores = torch.randn(2, 16, 7, keys, dtype=torch.bfloat16, device="npu")
    mask = torch.zeros(2, 1, 7, keys, dtype=scores.dtype, device=scores.device)
    mask[..., ::3] = torch.finfo(scores.dtype).min
    mask[0, :, 0] = torch.finfo(scores.dtype).min
    for bias in (None, mask):
        scaled = scores * 0.0625
        if bias is not None:
            scaled = scaled + bias
        ref = scaled.softmax(dim=-1, dtype=torch.float32).to(scores.dtype)
        torch.testing.assert_close(masked_softmax(scores, bias, 0.0625), ref, atol=0, rtol=0)


@pytest.mark.parametrize("mask_dtype", [torch.float32, torch.bfloat16])
def test_attention_weights_accept_broadcast_mask(mask_dtype):
    from qwen4_35b_a3b.model.indexer import _attention_weights

    scores = torch.randn(2, 4, 3, 7, dtype=torch.bfloat16)
    bias = torch.randn(1, 1, 3, 7, dtype=mask_dtype)
    expected = (scores * 0.25 + bias).softmax(-1, dtype=torch.float32).to(scores.dtype)
    torch.testing.assert_close(_attention_weights(scores, bias, 0.25), expected, rtol=0, atol=0)


@pytest.mark.parametrize("keys,per_key,dtype", [(127, False, torch.bfloat16), (513, True, torch.float32),
                                                (16401, True, torch.float32), (8193, False, torch.float32)])
def test_cube_attention_broadcast_bias(keys, per_key, dtype):
    from qwen4_35b_a3b.model.indexer import _supports_cube

    config.set_platform(config.Backend.NPU, device_id=0)
    torch.manual_seed(keys)
    q = torch.randn(2, 4, 3, 256, dtype=torch.bfloat16, device="npu")
    k, v = (torch.randn(2, 1, keys, 256, dtype=q.dtype, device=q.device) for _ in range(2))
    bias = torch.randn(1, 4, 1, keys * 2 if per_key else 1, dtype=dtype, device=q.device)[..., ::2]
    assert _supports_cube(q, k, v, bias)
    scores = q @ k.transpose(-1, -2)
    reference = (scores * 0.0625 + bias).softmax(-1, dtype=torch.float32).bfloat16()
    out, probs = grouped_attention(q, k, v, bias, 0.0625)
    torch.testing.assert_close(probs, reference, rtol=0.008, atol=1.e-6)
    torch.testing.assert_close(out, (reference @ v).transpose(1, 2), rtol=0.008, atol=0.0005)


@pytest.mark.parametrize("keys", [1279, 8193, 16401])
def test_grouped_attention_batched_decode(keys):
    config.set_platform(config.Backend.NPU, device_id=0)
    torch.manual_seed(173)
    batch = 8 if keys == 1279 else 2
    q, k, v = [
        torch.randn(batch, h, n, 256, device="npu", dtype=torch.bfloat16) for h, n in ((16, 1), (2, keys), (2, keys))
    ]
    mask = torch.zeros(batch, 1, 1, keys, dtype=q.dtype, device=q.device)
    mask[:, :, :, :13] = torch.finfo(q.dtype).min
    module = SimpleNamespace(num_key_value_groups=8, training=False)
    expected = eager_attention_forward(module, q, k, v, mask, 1 / 16)
    actual = grouped_attention(q, k, v, mask, 1 / 16)
    torch.testing.assert_close(actual, expected, atol=0 if keys <= 8192 else 0.00025, rtol=0 if keys <= 8192 else 0.008)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_qsa_indices_mask(dtype):
    from qwen4_35b_a3b.kernels.attention.qsa_mask import indices_mask

    config.set_platform(config.Backend.NPU, device_id=0)
    ids = torch.full((2, 4, 513), -1, dtype=dtype)
    ids[1, 2, :5] = torch.tensor([0, 4096, 4104, 4096, 4105])
    ids[0, 0, -1] = 10
    expected = torch.full((2, 2, 4105), torch.finfo(torch.bfloat16).min, dtype=torch.bfloat16)
    expected[1, 1, [0, 4096, 4104]] = 0
    expected[0, 0, 10] = 0
    torch.testing.assert_close(indices_mask(ids.npu()[:, ::2], 4105).cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("batch,queries,keys,sparse", [
    (1, 1, 127, False),
    (2, 1, 4099, False),
    (1, 32, 127, False),
    (1, 235, 235, False),
    (1, 17, 4097, True),
    (1, 256, 2049, True),
])
def test_cube_attention_with_shared_heads(batch, queries, keys, sparse):
    from qwen4_35b_a3b.model.indexer import _cube_attention

    config.set_platform(config.Backend.NPU, device_id=0)
    torch.manual_seed(700 + keys)
    q = torch.randn(batch, 16, queries, 256, device="npu", dtype=torch.bfloat16)
    k, v = (torch.randn(batch, 2, keys, 256, device=q.device, dtype=q.dtype) for _ in range(2))
    mask = torch.randn(batch, 1, queries, keys, device=q.device, dtype=q.dtype)
    mask[..., ::5] = torch.finfo(q.dtype).min
    mask[0, :, 0] = torch.finfo(q.dtype).min
    groups = batch * (16 if sparse else 2)
    ref_key, ref_value = (t.repeat_interleave(8, 1) if sparse else t for t in (k, v))
    scores = torch.bmm(q.view(groups, -1, 256), ref_key.view(groups, keys, 256).transpose(1, 2))
    weights = (scores.view(batch, 16, queries, keys) * 0.0625 + mask).softmax(-1, dtype=torch.float32).bfloat16()
    out = torch.bmm(weights.view(groups, -1, keys), ref_value.view(groups, keys, 256))
    expected = out.view_as(q).transpose(1, 2), weights
    torch.testing.assert_close(_cube_attention(q, k, v, mask, 0.0625, groups), expected, rtol=0, atol=0)


@pytest.mark.parametrize("key_end", [129, 2049, 8193])
def test_sparse_window_context_keeps_cached_prefix(key_end):
    from qwen4_35b_a3b.kernels.attention.qsa_forward import cube_attention, sparse_window_context

    config.set_platform(config.Backend.NPU, device_id=0)
    torch.manual_seed(925)
    total, length = 8193, 16
    q = torch.randn(1, 16, length, 256, device="npu", dtype=torch.bfloat16)
    k, v = (q.new_empty((1, 2, total, 256)).normal_() for _ in range(2))
    keys = torch.arange(total, device=q.device)
    stop = torch.arange(key_end - length + 1, key_end + 1, device=q.device)[:, None]
    mask = q.new_zeros((length, total)).masked_fill_((keys >= stop) | (keys % 5 == 1), torch.finfo(q.dtype).min)
    if key_end == total:
        # A fully masked padding row uses the full physical softmax denominator.
        mask[0].fill_(torch.finfo(q.dtype).min)
    mask = mask[None, None]
    expected, _ = cube_attention(q, k, v, mask, 1 / 16, 16)
    actual = sparse_window_context(q, k, v, mask, 1 / 16, key_end)
    torch.testing.assert_close(actual, expected, rtol=.008, atol=.0005)


@pytest.mark.parametrize("batch", [1, 4])
def test_reserved_qsa_cache_appends_strided_projections(batch):
    from qwen4_35b_a3b.model.indexer import _update_kv

    config.set_platform(config.Backend.NPU, device_id=0)
    cfg = Qwen4MoeTextConfig()
    layer = next(i for i, kind in enumerate(cfg.layer_types) if kind != "linear_attention")
    cache, reference = DynamicCache(config=cfg), DynamicCache(config=cfg)
    cache.pyasc_kv_capacity = 37
    pointers = None
    for width in (17, 1, 19, 1):
        packed = torch.randn(batch, width, 9216, dtype=torch.bfloat16, device="npu")
        k, v = [t.view(batch, width, 2, 256).transpose(1, 2) for t in packed[..., -1024:].split(512, -1)]
        actual = _update_kv(cache, layer, k, v, {})
        expected = reference.update(k, v, layer)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

        if actual[0].size(2) <= 37:
            current = tuple(t.untyped_storage().data_ptr() for t in actual)
            if pointers is not None:
                assert pointers == current
            pointers = current
        q = torch.randn(batch, 16, 1, 256, device=k.device, dtype=k.dtype)
        out = grouped_attention(q, *actual, None, 0.0625)
        ref = eager_attention_forward(SimpleNamespace(num_key_value_groups=8, training=False), q, *expected, None,
                                      0.0625)
        torch.testing.assert_close(out, ref, rtol=0, atol=0)


@pytest.mark.parametrize("length,queries", [(127, 15), (2047, 17), (2055, 256), (4099, 3)])
def test_binary_mask_with_interior_gaps(length, queries):
    from qwen4_35b_a3b.kernels.attention.mask_layout import MaskLayout, mask_positions, physical_mask
    from qwen4_35b_a3b.kernels.attention.qsa_mask import select_mask
    from transformers.models.qwen4_moe.modeling_qwen4_moe import select_compression_indices

    config.set_platform(config.Backend.NPU, device_id=0)
    valid = torch.ones(3, length, dtype=torch.long)
    valid[0, ::5] = 0
    valid[1, 120:129] = 0
    valid[2, -2:] = 0
    layout = MaskLayout(valid, 3, torch.device("npu"))
    shift = torch.tensor([[-2], [0], [3]], device="npu")
    counts, pos = mask_positions(layout, shift)
    full = torch.nn.functional.pad(valid, (0, 3), value=1).npu()
    prefix = torch.nn.functional.pad(full.cumsum(-1), (1, 0))
    torch.testing.assert_close(counts, prefix)
    torch.testing.assert_close(pos, (prefix[:, 1:] - 1).masked_fill(full == 0, 0) + shift)
    prefix = counts[:, :length + 1]
    keep = visible_keys(prefix, queries)
    expected = torch.zeros_like(keep, dtype=torch.bfloat16).masked_fill_(~keep, torch.finfo(torch.bfloat16).min)
    torch.testing.assert_close(physical_mask(layout, queries, length, length - queries), expected)
    if length > 2048:
        scores = torch.randn(3, queries, (length + 3) // 4, device="npu")
        selected = select_compression_indices(scores, prefix, budget=2048, group_size=4)
        visible = build_selection_mask(selected, length)
        expected = torch.zeros_like(visible, dtype=torch.bfloat16).masked_fill_(~visible,
                                                                                torch.finfo(torch.bfloat16).min)
        torch.testing.assert_close(select_mask(scores, length, layout=layout), expected)


@pytest.mark.parametrize("systems", [1, 17, 512])
def test_prefill_solve_matches_reference_bits(systems):
    config.set_platform(config.Backend.NPU, device_id=0)
    torch.manual_seed(72)
    a = torch.randn(systems, 64, 64, device="npu") * 0.02
    rhs = torch.randn(systems, 128, 64, device="npu").transpose(-1, -2)
    expected = torch.linalg.solve_triangular(a, rhs, upper=False, unitriangular=True)
    torch.testing.assert_close(solve(a, rhs), expected, rtol=0, atol=0)


@torch.inference_mode()
@pytest.mark.parametrize("budget,prefill", [(16, 17), (2048, 2049), (2048, 4096)])
def test_sparse_group_mask_and_cached_tail(budget, prefill):
    torch.manual_seed(17)
    cfg = Qwen4MoeTextConfig(indexer_budget=budget)
    idx = next(i for i, kind in enumerate(cfg.layer_types) if kind != "linear_attention")
    indexer = Qwen4MoeTextQSAIndexer(cfg, idx).eval().bfloat16().npu()
    ref_cache, cache = DynamicCache(config=cfg), DynamicCache(config=cfg)
    additive_cache = DynamicCache(config=cfg)
    start = 0
    for end in (prefill, prefill + 1, prefill + 4):
        length = end - start
        x = torch.randn(1, length, cfg.hidden_size, device="npu", dtype=torch.bfloat16)
        theta = torch.randn(1, length, 64, device="npu", dtype=torch.bfloat16)
        rope = theta.cos(), theta.sin()
        counts = torch.arange(end + 1, device="npu")[None]
        indices = indexer(x, rope, counts, cache=ref_cache)
        actual = unpadded_selection_mask(indexer, x, rope, counts, cache)
        torch.testing.assert_close(actual, build_selection_mask(indices, end))
        additive = unpadded_selection_mask(indexer, x, rope, counts, additive_cache, additive_dtype=x.dtype)
        expected = torch.zeros_like(actual, dtype=x.dtype).masked_fill_(~actual, torch.finfo(x.dtype).min)
        torch.testing.assert_close(additive, expected, rtol=0, atol=0)
        start = end


@torch.inference_mode()
def test_short_indexer_crosses_budget():
    torch.manual_seed(29)
    cfg = Qwen4MoeTextConfig(indexer_budget=16)
    idx = next(i for i, kind in enumerate(cfg.layer_types) if kind != "linear_attention")
    module = Qwen4MoeTextQSAIndexer(cfg, idx).eval().bfloat16().npu()
    ref_cache, cache = DynamicCache(config=cfg), DynamicCache(config=cfg)
    valid = torch.ones(2, 25, dtype=torch.int64, device="npu")
    valid[0, :2] = 0
    valid[0, 5] = 0
    mask = torch.nn.functional.pad(valid.cumsum(-1), (1, 0))
    start = 0
    for end in (11, 12, 16, 17, 25):
        length = end - start
        x = torch.randn(2, length, cfg.hidden_size, dtype=torch.bfloat16, device="npu")
        angle = torch.randn(2, length, module.index_head_dim, device="npu")
        rope = angle.cos().bfloat16(), angle.sin().bfloat16()
        counts = mask[:, :end + 1]
        ref = module(x, rope, counts, cache=ref_cache)
        result = short_context_indices(module, x, rope, counts, cache=cache)
        torch.testing.assert_close(build_selection_mask(result, end), build_selection_mask(ref, end))
        start = end


@torch.inference_mode()
@pytest.mark.parametrize("precomputed", [True, False])
def test_bounded_attention_prefill_and_decode(precomputed):
    torch.manual_seed(41)
    cfg = Qwen4MoeTextConfig(indexer_budget=16)
    cfg._attn_implementation = "eager"
    idx = next(i for i, kind in enumerate(cfg.layer_types) if kind != "linear_attention")
    module = Qwen4MoeTextAttention(cfg, idx).eval().bfloat16().npu()
    original_forward = module.forward
    state_keys = set(module.state_dict())
    install_attention(module)
    assert set(module.state_dict()) == state_keys
    for proj in (module.q_proj, module.k_proj, module.v_proj):
        assert proj.weight.untyped_storage().data_ptr() == module.pyasc_qkv.untyped_storage().data_ptr()
    ref_cache, cache = DynamicCache(config=cfg), DynamicCache(config=cfg)
    valid = torch.ones(2, 10, dtype=torch.int64, device="npu")
    valid[0, :2] = 0
    counts = torch.nn.functional.pad(valid.cumsum(-1), (1, 0))
    start = 0
    for end in (9, 10):
        length = end - start
        x = torch.randn(2, length, cfg.hidden_size, dtype=torch.bfloat16, device="npu")
        angle = torch.randn(2, length, 64, device="npu")
        rope = angle.cos().bfloat16(), angle.sin().bfloat16()
        prefix = counts[:, :end + 1]
        visible = visible_keys(prefix, length)[:, None]
        if precomputed:
            cache.pyasc_attention_mask = torch.zeros_like(visible, dtype=x.dtype).masked_fill_(
                ~visible,
                torch.finfo(x.dtype).min)
        ref, _ = original_forward(x, rope, prefix, cache=ref_cache)
        out, _ = module(x, rope, prefix, cache=cache)
        torch.testing.assert_close(out, ref, rtol=0, atol=0)
        start = end
