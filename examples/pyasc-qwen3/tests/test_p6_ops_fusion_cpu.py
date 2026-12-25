# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""CPU tests for the device Python bodies. No CANN, vLLM, asc or torch_npu."""

import runpy
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "perf"))
try:
    from p6_cpu_model import Asc, Buffer, ROOT, kernel
finally:
    sys.path.pop(0)


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(6144)
        yield
    torch.set_num_threads(previous)


def rnd(*shape):
    return torch.randn(shape).bfloat16()


def buf(x):
    return Buffer(x.view(-1))


def exact(x, y):
    assert torch.equal(x.view(torch.int16), y.view(torch.int16))


def panels(x):
    m, k = x.shape
    return x.view(m // 16, 16, k // 64, 4, 16).permute(2, 0, 3, 1, 4).contiguous().view_as(x)


@pytest.mark.parametrize("add", [True, False])
@pytest.mark.parametrize("nd", [True, False])
def test_paired_norm_keeps_residual_rounding_and_two_reductions(nd, add):
    device = Asc()
    ops = kernel("norm_rope/fused_add_rmsnorm.py", device)
    x, r, w = rnd(16, 4096), rnd(16, 4096), rnd(4096)
    r[1] *= 32
    y, z = torch.empty_like(x), torch.empty_like(x)
    group = 2 if nd else 4
    for i in range(len(x) // group):
        device.core = i
        ops.norm_group_kernel(*map(buf, (x, r, w, y, z)), len(x), group, not nd, add, 2, nd)
    merged = (x.float() + r.float()).bfloat16() if add else x
    if add:
        exact(z, merged)
    square = merged.float().square().view(len(x), 64, 64).sum(2).sum(1, keepdim=True)
    inv = torch.ones_like(square) / (square / 4096 + 1e-6).sqrt()
    gold = (merged.float() * inv * w.float()).bfloat16()
    exact(y, gold if nd else panels(gold))
    assert not device.flags


@pytest.mark.parametrize("m,tile", [(64, 6144), (128, 8192), (192, 4096)])
def test_swiglu_dma_and_fp32_order(m, tile):
    device = Asc(cores=40)
    ops = kernel("activation/fused_swiglu.py", device)
    x = rnd(m, 24576)
    a, b = x.float().chunk(2, dim=1)
    expected = (a / ((-a).exp() + 1) * b).bfloat16()
    out = torch.empty_like(expected)
    if m != 64:
        x = x.view(m, -1, 16).transpose(0, 1).contiguous()
        expected = panels(expected)
    for i in range(40):
        device.core = i
        ops.stream_swiglu(buf(x), buf(out), m, tile, m != 64)
        assert not device.flags
    exact(out, expected)


@pytest.mark.parametrize("dense,query_only", [(False, False), (True, False), (True, True)])
def test_qkv_grouped_nz_pages_negative_scattered_and_cross_page_slots(dense, query_only):
    device = Asc()
    ops = kernel("norm_rope/fused_qknorm_rope_kv.py", device)
    m, length = 128, 64
    x, wq, wk, angles = rnd(m, 6144), rnd(128), rnd(128), rnd(256, 128)
    pos = torch.arange(m) + 53
    slots = torch.arange(m)
    slots[:12] = torch.tensor([126, 127, 128, 129, -1, 138, 133, -1, 155, 159, 160, 161])
    slots[126:] = -1
    group = 4 if dense else 2

    def outputs():
        return [torch.zeros(n, dtype=torch.bfloat16) for n in (m * 4096, 2 * 131072, 2 * 131072, m * 1024, m * 1024)]

    ref, got = outputs(), outputs()
    for i in range(m):
        device.core = i
        q, k, v, kh, vh = ref
        ops.prepare_rows(*map(buf, (x, q, k, v, wq, wk, angles, pos, slots, kh, vh, slots)), length, dense, True,
                         query_only)
    for i in range(m // group):
        device.core = i
        q, k, v, kh, vh = got
        ops.prepare_group(*map(buf, (x, q, k, v, wq, wk, angles, pos, slots, kh, vh)), length if dense else 0, group,
                          dense, query_only)
    for a, b in zip(ref, got):
        exact(a, b)
    # Independent arithmetic oracle, including the conversion before RoPE.
    qk = x[:, :5120].reshape(m, 40, 128).float()
    weights = torch.cat((wq.expand(32, -1), wk.expand(8, -1))).float()
    lo, hi = qk.square().chunk(2, dim=-1)
    inv = torch.ones(m, 40, 1) / ((lo + hi).sum(-1, keepdim=True) / 128 + 1e-6).sqrt()
    lo, hi = (qk * inv * weights).bfloat16().float().chunk(2, dim=-1)
    cos, sin = angles[pos, None].float().chunk(2, dim=-1)
    rotated = torch.cat((lo * cos - hi * sin, hi * cos + lo * sin), -1).bfloat16()
    queries = rotated[:, :32].contiguous()
    if dense:
        queries = queries.view(-1, length, 32, 128).transpose(1, 2).contiguous()
    exact(got[0], queries.flatten())
    for src, cache in zip((rotated[:, 32:], x[:, 5120:]), got[1:3]):
        gold = torch.zeros(256, 1024, dtype=torch.bfloat16)
        valid = slots >= 0
        gold[slots[valid]] = src[valid].flatten(1)
        exact(cache, gold.view(-1, 128, 64, 16).transpose(1, 2).contiguous().flatten())
    assert not device.flags


@pytest.mark.parametrize("rows", [5, 8, 64])
def test_native_draft_qkv_matches_duplicated_heads(rows):
    # The draft shares _rotate with the 8B grouped scatter. Check both
    # Rocket windows and head-major prefill against the 4:1 duplicate path.
    device = Asc()
    ops = kernel("norm_rope/fused_qknorm_rope_kv.py", device)
    q, kv = rnd(rows, 16, 128), rnd(rows, 16, 128)
    wq, wk, angles = rnd(128), rnd(128), rnd(256, 128)
    pos = torch.arange(rows) + 124

    def prepare(queries):
        heads = queries.shape[1]
        packed = torch.cat((queries, kv), 1)
        out = torch.empty_like(queries)
        k, v = torch.zeros(2, 2, 8, 8, 128, 16, dtype=torch.bfloat16)
        for device.core in range(rows):
            ops.prepare_rows(*map(buf, (packed, out, k, v, wq, wk, angles, pos, pos, k, v, pos)), rows, rows == 64,
                             True, True, False, heads)
        return (out.view(heads, rows, 128).transpose(0, 1) if rows == 64 else out), k, v

    native, k, v = prepare(q)
    duplicated, kd, vd = prepare(q.repeat_interleave(2, dim=1))
    exact(native, duplicated[:, ::2])
    exact(k, kd)
    exact(v, vd)
    assert not device.flags


@pytest.mark.parametrize("m", [64, 96, 128, 129, 160, 192, 256])
def test_head_reuse_k_order_and_odd_tail(m):
    # Three physical panels exercise a full pair and the unpaired final panel.
    n = 384
    device = Asc()
    ops = kernel("gemm/lm_head_opt.py", device, VOCAB=n, PANELS=n // 128)
    x, w = rnd(m, 4096), rnd(n, 4096)
    w[256] = w[127]
    packed = w.view(-1, 128, 256, 16).transpose(1, 2).contiguous()
    out = torch.empty((m, n), dtype=torch.bfloat16)
    ops.head_kernel(buf(x), buf(packed), buf(out), m, (m + 15) // 16 * 16)
    gold = torch.zeros(m, n)
    for a, b in zip(x.split(128, dim=1), w.split(128, dim=1)):
        gold.add_(a.float() @ b.float().T)
    exact(out, gold.bfloat16())
    assert not device.flags


@pytest.mark.parametrize("bucket", [64, 96, 160, 256, 512])
def test_active_head_replays_only_live_rows(bucket):
    # Poison the padded suffix. Exercise both arms of a single capture,
    # including the K128 fallback and the 128-row reuse direction change.
    n = 384
    device = Asc(cores=2)
    tile = kernel("gemm/raw_prefill_mm.py", device)._cube_tile
    calls = []

    def baseline(*args):
        calls.append(args[4])
        tile(*args)

    ops = kernel("gemm/lm_head_opt.py", device, VOCAB=n, PANELS=n // 128, _cube_tile=baseline)
    x, w = rnd(bucket, 4096), rnd(n, 4096)
    packed = w.view(-1, 128, 256, 16).transpose(1, 2).contiguous()
    gold = torch.zeros(bucket, n)
    for a, b in zip(x.split(128, dim=1), w.split(128, dim=1)):
        gold.add_(a.float() @ b.float().T)
    header = torch.zeros(4, dtype=torch.int32)
    out = torch.empty((bucket, n), dtype=torch.bfloat16)
    for live in (bucket, 0, 48, 63, 64, 65, 128, 129, 159, 257, 384, 385):
        if live > bucket:
            continue
        header[1] = live
        out.fill_(torch.nan)
        calls.clear()
        for device.core in range(device.cores):
            ops.active_head_kernel(buf(x), buf(packed), buf(out), buf(header), bucket)
            assert not device.flags
        assert sorted(calls) == ([0, 1, 2] if 0 < live < 64 else [])
        exact(out[:live], gold[:live].bfloat16())
        assert out[live:].isnan().all()


def test_serving_options_default_off_and_invalid_values_fail(monkeypatch):
    names = ("NORM", "QKV", "SWIGLU", "HEAD")
    for name in names:
        monkeypatch.delenv("PYASC_P6_" + name, raising=False)
    path = ROOT / "kernels/p6.py"
    settings = runpy.run_path(str(path))
    assert not any(settings[name] for name in names)
    monkeypatch.setenv("PYASC_P6_HEAD", "1")
    assert runpy.run_path(str(path))["HEAD"]
    monkeypatch.setenv("PYASC_P6_HEAD", "yes")
    with pytest.raises(ValueError, match="PYASC_P6_HEAD"):
        runpy.run_path(str(path))
