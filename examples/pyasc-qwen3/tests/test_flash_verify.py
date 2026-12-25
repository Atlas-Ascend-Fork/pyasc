# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
import asc.runtime.config as config
import pytest
import torch
import torch_npu  # noqa: F401
from asc.runtime.launcher import torch_npu_graph_capture, torch_npu_launch_batch

from adapters.vllm_plugin.verification_graph import pack_verify_groups
from kernels.attention.flash_verify import flash_decode, flash_verify
from kernels.attention.flash_verify_opt import allocate_workspace, flash_verify_opt
from models.qwen3_8b.decode_step import prepare_verify_workspace, verify_attention


@pytest.mark.parametrize("splits,tail", [(1, False), (2, False), (4, False), (5, False), (5, True)])
def test_opt_causal_suffix_support(splits, tail):
    """A one-hot V page makes even a single leaked future position observable."""
    config.set_platform(config.Backend.NPU, config.Platform("Ascend910B4"))
    q = torch.zeros(16, 32, 128, dtype=torch.bfloat16, device="npu:0")
    key = q.new_zeros(8, 8, 8, 128, 16)
    value = torch.zeros_like(key)
    eye = torch.eye(128).bfloat16().reshape(128, 8, 16).transpose(0, 1)
    value[-1].copy_(eye.expand(8, -1, -1, -1).contiguous())
    table = torch.arange(8, device=q.device, dtype=torch.int32).view(1, -1)
    groups = torch.tensor(pack_verify_groups([16], 16), dtype=torch.int32, device=q.device)
    scratch = allocate_workspace(16, q.device, splits=splits, tail_only=tail)
    for start in (896, 951, 1008):
        pos = torch.arange(start, start + 16, device=q.device)
        actual = flash_verify_opt(q, key, value, table, pos, pos, groups[4:].view(-1, 4), groups[:4],
                                  output=torch.empty_like(q), scratch=scratch).cpu()
        visible = torch.arange(896, 1024) <= pos.cpu()[:, None]
        assert torch.equal(actual != 0, visible[:, None, :].expand_as(actual))


@pytest.mark.parametrize("mode", ["v2", "auto", "v2_splitk"])
def test_verify_replay_from_empty_capture(mode):
    """Exercise changes in live heads, tail size, block order and padding on a single graph."""
    config.set_platform(config.Backend.NPU, config.Platform("Ascend910B4"))
    device = "npu:0"
    rng = torch.Generator().manual_seed(711)
    q = torch.randn(64, 32, 128, generator=rng).bfloat16().to(device)
    kv = torch.randn(2, 33, 8, 8, 128, 16, generator=rng).bfloat16().to(device)
    key, value = kv.unbind()
    table = torch.full((8, 34), -1, dtype=torch.int32, device=device)[:, :33]
    pos = torch.zeros(64, dtype=torch.int64, device=device)
    slots = torch.full_like(pos, -1)
    groups = torch.zeros(4 + 64 * 4, dtype=torch.int32, device=device)
    desc, meta = groups[4:].view(-1, 4), groups[:4]
    out = torch.empty_like(q)
    scratch = prepare_verify_workspace(64, device, mode, max_pages=33)

    def update(counts, ends):
        start, stops = 0, []
        slots.fill_(-1)
        table.fill_(-1)
        for owner, (count, end) in enumerate(zip(counts, ends)):
            stop = start + count
            order = torch.randperm(33, generator=rng)
            p = torch.arange(end - count, end)
            table[owner].copy_(order.int())
            pos[start:stop].copy_(p)
            slots[start:stop].copy_(order[p // 128] * 128 + p % 128)
            stops.append(stop)
            start = stop
        payload = pack_verify_groups(stops, 64)
        groups[:len(payload)].copy_(torch.tensor(payload, dtype=torch.int32))

    def body():
        verify_attention(q, key, value, table, slots, pos, desc, meta, output=out, scratch=scratch)

    update([], [])
    with torch_npu_launch_batch(synchronize=False):
        body()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph), torch_npu_graph_capture():
        body()
    for counts, ends in (([8] * 8, [4096] * 8), ([1], [1]), ([5, 7, 16, 1,
                                                              15], [129, 513, 1025, 1,
                                                                    4097]), ([], []), ([9, 11], [1023, 2051])):
        update(counts, ends)
        if len(counts) == 2:
            slots[1] = -1  # A hole within a live descriptor in addition to the padding tail.
        out.fill_(float("nan"))
        graph.replay()
        replayed = out.cpu()
        out.fill_(float("nan"))
        with torch_npu_launch_batch(synchronize=False):
            body()
        assert torch.equal(replayed.view(torch.int16), out.cpu().view(torch.int16))
        assert not replayed[slots.cpu() < 0].count_nonzero()
        expected = flash_verify(q, key, value, table, slots, pos, desc, meta).cpu()
        if mode == "v2":
            assert torch.equal(replayed.view(torch.int16), expected.view(torch.int16))
        else:
            torch.testing.assert_close(replayed.float(), expected.float(), rtol=0.015, atol=0.012)


@pytest.mark.parametrize("tile_pages", [2, 4, 8])
@pytest.mark.parametrize("starts,counts", [
    ([125, 253, 509, 1021, 4093, 1, 382], [5, 7, 16, 12, 9, 3, 1]),
    ([127, 255, 511, 1023, 4095], [16, 15, 9, 4, 13]),
    ([128, 256, 512, 1024], [1, 2, 8, 16]),
])
def test_flash_verify_matches_fp32_and_is_bit_exact_with_flash_decode(tile_pages, starts, counts):
    config.set_platform(config.Backend.NPU, config.Platform("Ascend910B4"))
    rng = torch.Generator().manual_seed(20261210)
    max_len = max(s + c for s, c in zip(starts, counts))
    pages_total = max(80, (max_len + 127) // 128 + 4)
    cols = (max_len + 127) // 128
    key = torch.randn(pages_total, 8, 8, 128, 16, generator=rng).bfloat16().npu()
    value = torch.randn(pages_total, 8, 8, 128, 16, generator=rng).bfloat16().npu()
    table = torch.stack([torch.randperm(pages_total, generator=rng)[:cols] for _ in starts]).int().npu()
    total_rows = sum(counts)
    bucket = ((total_rows + 15) // 16) * 16 + 7  # Include unaligned padding tail.
    q = torch.randn(bucket, 32, 128, generator=rng).bfloat16().npu()
    owners = torch.cat([torch.full((c, ), i, dtype=torch.int32) for i, c in enumerate(counts)]).npu()
    ends = torch.cat([torch.arange(s + 1, s + c + 1, dtype=torch.int32) for s, c in zip(starts, counts)]).npu()

    pos = torch.full((bucket, ), 20000, dtype=torch.int32, device=q.device)
    pos[:total_rows] = ends - 1
    slots = torch.full((bucket, ), -1, dtype=torch.int32, device=q.device)
    slots[:total_rows] = 0
    stops = torch.tensor(counts).cumsum(0).tolist()
    payload = pack_verify_groups(stops, bucket)
    gbuf = torch.tensor(payload, dtype=torch.int32, device=q.device)
    gmeta, gdesc = gbuf[:4], gbuf[4:].view(-1, 4)

    exp_table = torch.zeros((bucket, cols), dtype=torch.int32, device=q.device)
    exp_table[:total_rows] = table[owners]

    with torch_npu_launch_batch(synchronize=False):
        out_verify = flash_verify(q, key, value, table, slots, pos, gdesc, gmeta, tile_pages=tile_pages, scheduled=True)
        out_sched = flash_decode(q, key, value, exp_table, slots, pos, tile_pages=tile_pages, scheduled=True)
        out_unsched = flash_decode(q[:total_rows], key, value, table, owners, ends, tile_pages=tile_pages,
                                   scheduled=False)
    torch.npu.synchronize()

    assert torch.equal(out_verify.cpu(), out_sched.cpu())
    assert torch.equal(out_verify[:total_rows].cpu(), out_unsched.cpu())
    assert out_verify[total_rows:].count_nonzero() == 0
    if tile_pages == 8:
        scratch = prepare_verify_workspace(bucket, q.device, "v2")
        opt = flash_verify_opt(q, key, value, table, slots, pos, gdesc, gmeta, output=torch.empty_like(q),
                               scratch=scratch)
        assert torch.equal(opt.cpu().view(torch.int16), out_verify.cpu().view(torch.int16))

    # Verify accuracy against FP32 reference.
    idx = 0
    for oi, (s, c) in enumerate(zip(starts, counts)):
        k_full = key[table[oi]].permute(0, 3, 1, 2, 4).reshape(-1, 8, 128).float().cpu()
        v_full = value[table[oi]].permute(0, 3, 1, 2, 4).reshape(-1, 8, 128).float().cpu()
        for r in range(c):
            length = s + 1 + r
            dots = torch.einsum("hgd,thd->hgt", q[idx].float().cpu().view(8, 4, 128), k_full[:length]) / 128**0.5
            ref = torch.einsum("hgt,thd->hgd", dots.softmax(-1), v_full[:length]).reshape(32, 128)
            torch.testing.assert_close(out_verify[idx].float().cpu(), ref, rtol=0.015, atol=0.012)
            idx += 1


@pytest.mark.parametrize("length", [16385, 40945])
def test_flash_verify_long_context_up_to_40k(length):
    config.set_platform(config.Backend.NPU, config.Platform("Ascend910B4"))
    rng = torch.Generator().manual_seed(9104)
    count = 16
    cols = (length + count - 1 + 127) // 128
    pages_total = cols + 4
    key = torch.randn(pages_total, 8, 8, 128, 16, generator=rng).bfloat16().npu()
    value = torch.randn(pages_total, 8, 8, 128, 16, generator=rng).bfloat16().npu()
    table = torch.randperm(pages_total, generator=rng)[:cols].unsqueeze(0).int().npu()
    q = torch.randn(count, 32, 128, generator=rng).bfloat16().npu()
    ends = torch.arange(length, length + count, dtype=torch.int32, device=q.device)
    slots = torch.zeros_like(ends)
    gbuf = torch.tensor(pack_verify_groups([count], count), dtype=torch.int32, device=q.device)
    with torch_npu_launch_batch(synchronize=False):
        out_v = flash_verify(q, key, value, table, slots, ends - 1, gbuf[4:].view(-1, 4), gbuf[:4], scheduled=True)
        out_d = flash_decode(q, key, value, table.expand(count, -1).contiguous(), slots, ends - 1, scheduled=True)
    torch.npu.synchronize()
    assert torch.equal(out_v.cpu(), out_d.cpu())
    scratch = prepare_verify_workspace(count, q.device, "v2")
    opt = flash_verify_opt(q, key, value, table, slots, ends - 1, gbuf[4:].view(-1, 4), gbuf[:4],
                           output=torch.empty_like(q), scratch=scratch)
    assert torch.equal(opt.cpu().view(torch.int16), out_v.cpu().view(torch.int16))
    k_full = key[table[0]].permute(0, 3, 1, 2, 4).reshape(-1, 8, 128).float().cpu()
    v_full = value[table[0]].permute(0, 3, 1, 2, 4).reshape(-1, 8, 128).float().cpu()
    dots = torch.einsum("hgd,thd->hgt", q[-1].float().cpu().view(8, 4, 128), k_full[:length + count - 1]) / 128**0.5
    ref = torch.einsum("hgt,thd->hgd", dots.softmax(-1), v_full[:length + count - 1]).reshape(32, 128)
    torch.testing.assert_close(out_v[-1].float().cpu(), ref, rtol=0.015, atol=0.012)
