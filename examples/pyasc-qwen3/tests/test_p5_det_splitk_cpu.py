# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Bit-level checks of the actual fixed-page jobs, Cube/vector pipeline and reducer on CPU."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_flash_verify_opt_cpu import Global, bench, make_cpu_kernel, mixed, run, step  # noqa: E402

_kernel_fixture = pytest.fixture(scope="module", name="kernel")(make_cpu_kernel)


@pytest.fixture(scope="module")
def history(kernel):
    # The same logical token must see exactly the same Q and paged KV in all layouts.
    gen = torch.Generator().manual_seed(9104)
    q = torch.randn(4128, 32, 128, generator=gen).bfloat16()
    k, v = torch.randn(2, 33, 8, 8, 128, 16, generator=gen).bfloat16()
    return q, k, v, torch.randperm(33, generator=gen).int()


def inputs(history, blocks, *, padding=0):
    q, k, v, order = history
    active = sum(n for _, n in blocks)
    bucket = active + padding
    pos = torch.zeros(bucket, dtype=torch.int64)
    slots = torch.full_like(pos, -1)
    groups = torch.zeros(bucket + 1, 4, dtype=torch.int32)
    table = torch.full((len(blocks), len(order) + 1), -1, dtype=torch.int32)
    start = 0
    for owner, (first, count) in enumerate(blocks):
        rows = slice(start, start + count)
        table[owner, :-1] = order
        pos[rows] = torch.arange(first, first + count)
        slots[rows] = order[pos[rows] // 128] * 128 + pos[rows] % 128
        groups[owner + 1] = torch.tensor([owner, start, count, 0])
        start += count
    for i, p in enumerate(range(active, bucket, 16), len(blocks) + 1):
        groups[i] = torch.tensor([0, p, min(16, bucket - p), 0])
    groups[0] = torch.tensor([len(blocks) + (padding + 15) // 16, active, 1, 0])
    return (q[pos], k, v), (table[:, :-1], slots, pos, groups)


def same_bits(actual, expected):
    assert torch.isfinite(actual).all()
    delta = bench.bf16_delta(actual.bfloat16()[None], expected.bfloat16()[None], len(actual))
    assert delta["unequal_bits"] == delta["max_ulp"] == 0, delta


@pytest.mark.parametrize("pages", [16, 320])
def test_serial_graph_workspace_views_share_storage_and_match_split_pitch(kernel, pages):
    arena = kernel.allocate_det_workspace(512, "cpu", pages, chunk_pages=32)
    for bucket in (1, 16, 160, 256, 512, 32):
        view = arena.for_rows(bucket)
        assert view.rows == bucket and view.splits == arena.splits
        for name in ("scores", "probs", "partial", "state"):
            buf = getattr(view, name)
            assert buf.is_contiguous() and buf.data_ptr() == getattr(arena, name).data_ptr()
        if pages <= 32:
            assert view.state is view.partial
        else:
            assert view.state.shape == (10, bucket * 32, kernel.STATE)
            assert view.state.stride(0) == bucket * 32 * kernel.STATE
    for rows in (0, 513):
        with pytest.raises(ValueError):
            arena.for_rows(rows)


def test_serial_graph_workspace_reuse_across_live_shapes(kernel, history):
    arena = kernel.allocate_det_workspace(32, "cpu", 33, chunk_pages=32)
    for width in (16, 1, 7, 16):
        layer, metadata = inputs(history, [(4094, width)])
        expected = run(kernel, layer, metadata, kernel.allocate_det_workspace(width, "cpu", 33))
        arena.state.fill_(float("nan"))
        same_bits(run(kernel, layer, metadata, arena.for_rows(width)), expected)


@pytest.mark.parametrize("pages", [16, 8, 32])
def test_decode_batch_and_verify_bits(kernel, history, pages):
    positions = [*range(124, 140), *range(2040, 2061), *range(4090, 4111)]
    scratch = kernel.allocate_det_workspace(1, "cpu", 33, chunk_pages=pages)
    single = {}
    for t in positions:
        layer, (table, slots, pos, _) = inputs(history, [(t, 1)])
        single[t] = run(kernel, layer, (table, slots, pos, None), scratch)[0]

    # Pack the same steps as independent requests. Rotate slots, and use the
    # standalone (owner, exclusive end) ABI in addition to (slot, position).
    for batch in (8, 32):
        scratch = kernel.allocate_det_workspace(batch, "cpu", 33, chunk_pages=pages)
        for start in range(0, len(positions), batch):
            ts = [positions[((start + j) * 5) % len(positions)] for j in range(batch)]
            layer, (table, slots, pos, _) = inputs(history, [(t, 1) for t in ts])
            if batch == 8:
                meta = table, slots, pos, None
            else:
                meta = table, torch.arange(batch - 1, -1, -1), pos + 1, None
            got = run(kernel, layer, meta, scratch, scheduled=batch == 8)
            same_bits(got, torch.stack([single[t] for t in ts]))

    layouts = [[(2040, 16)], [(2056, 5)], [(4094, 8)], [(4090, 16)], [(4106, 5)]]
    for batch in (1, 8, 32):
        variable = [((124, 2040, 4090)[n % 3], n) for n in range(1, 17)]
        if batch == 32:
            variable.extend((4090 if n % 3 == 1 else 2040, n) for n in range(1, 17))
        layouts.extend(variable[i:i + batch] for i in range(0, len(variable), batch))
    for blocks in layouts:
        layer, meta = inputs(history, blocks, padding=7 if len(blocks) > 1 else 0)
        scratch = kernel.allocate_det_workspace(len(layer[0]), "cpu", 33, chunk_pages=pages)
        got = run(kernel, layer, meta, scratch)
        active = int(meta[3][0, 1])
        same_bits(got[:active], torch.stack([single[t] for t in meta[2][:active].tolist()]))
        assert not got[active:].count_nonzero()
        if blocks == [(4094, 8)]:
            torch.testing.assert_close(got, bench.reference(layer, meta), rtol=0.015, atol=0.012)


def test_tail_reduction_does_not_depend_on_shorter_sibling(kernel):
    # The 961..1023 optimization and reduce_row round at different points in
    # the CPU primitives. Test probability bits and the FP32 states directly.
    gen = torch.Generator().manual_seed(0)
    kernel.asc.lane = 1
    for initial in (True, False):
        for i in range(100):
            scores = torch.randn(4096, generator=gen) * 12
            pos = Global(torch.tensor([960 + i % 15]))
            slots = Global(torch.tensor([0]))

            def tail(low):
                prob = torch.empty(4096, dtype=torch.bfloat16)
                den, high = torch.ones(32), torch.zeros(32)
                kernel._online_exact(prob, scores.clone(), den, high,
                                     torch.empty(32), torch.empty(1024), torch.empty(16), torch.empty(128),
                                     torch.empty(384), pos, slots, 0, 0, 4, 0, 1024, low, initial, True, True)
                return prob, den, high

            for a, b in zip(tail(960), tail(961)):
                assert torch.equal(a.view(torch.int16), b.view(torch.int16))


@pytest.mark.parametrize("pages", [8, 16, 32])
def test_page_tails_and_single_chunk_match_v2(kernel, history, pages):
    # 128-token page edges, the short first tile, a later tile and a later
    # chunk. A singleton with a narrower graph must agree with packed rows.
    blocks = [(122, 13), (1019, 12), (2173, 9), (3069, 7)]
    layer, meta = inputs(history, blocks, padding=3)
    bucket = len(layer[0])
    scratch = kernel.allocate_det_workspace(bucket, "cpu", 320, chunk_pages=pages)
    actual = run(kernel, layer, meta, scratch)
    expected = run(kernel, layer, meta, kernel.allocate_workspace(bucket, "cpu", tile_pages=8))
    short = meta[2] < pages * 128
    same_bits(actual[short], expected[short])
    for row, t in enumerate(meta[2][:sum(n for _, n in blocks)].tolist()):
        cols = t // 128 + 1
        one = kernel.allocate_det_workspace(1, "cpu", cols, chunk_pages=pages)
        single = (layer[0][row:row + 1], *layer[1:])
        inputs_one = meta[0][:1, :cols], meta[1][row:row + 1], meta[2][row:row + 1], None
        same_bits(actual[row:row + 1], run(kernel, single, inputs_one, one))


@pytest.mark.parametrize("pages,batch,ctx,tasks", [
    (8, 1, 4096, 32),
    (16, 8, 4096, 128),
    (8, 8, 4096, 256),
    (16, 32, 1024, 256),
    (8, 1, 40960, 320),
    (16, 1, 40960, 160),
    (32, 1, 40960, 80),
])
def test_fixed_intervals_and_core_load(kernel, pages, batch, ctx, tasks):
    _, slots, pos, groups = bench.layout(batch, 1, ctx, batch)
    desc, slots, pos = Global(groups[1:]), Global(slots), Global(pos)
    intervals = []
    loads = []
    for core in range(20):
        offset, info, work = core, [None] * 9, 0
        for group in range(batch):
            limit, next_offset = kernel._job_range(info, group, offset, batch * 8, desc, pos, slots, True, True, pages)
            for job in range(offset, limit, 20):
                kernel._chunk_job(info, group, job, pages)
                intervals.append((info[0], info[1], info[7], info[8]))
                work += 1
            offset = next_offset
        loads.append(work)
    assert len(intervals) == tasks
    assert sorted(intervals) == [(head, left // pages, left, min(left + pages, ctx // 128))
                                 for head in range(batch * 8)
                                 for left in range(0, ctx // 128, pages)]
    assert max(loads) - min(loads) == (0 if tasks % 20 == 0 else 1)


def test_replay_from_empty_and_long_window(kernel):
    scratch = kernel.allocate_det_workspace(16, "cpu", 320, chunk_pages=8)
    assert scratch.state.shape == (40, 16 * 32, 144)
    for counts, ends in [([16], [40960]), ([1], [1]), ([3, 1, 9], [129, 2050, 4097])]:
        layer, meta = mixed(counts, ends, 16)
        slots = meta[1].clone()
        meta[1].fill_(-1)
        assert not run(kernel, layer, meta, scratch).count_nonzero()
        meta[1].copy_(slots)
        if len(counts) > 1:
            meta[1][5] = -1
        actual = run(kernel, layer, meta, scratch)
        torch.testing.assert_close(actual, bench.reference(layer, meta), rtol=0.015, atol=0.012)
        assert not actual[meta[1] < 0].count_nonzero()
        if ends == [40960]:
            # q=1 fits all states in one DMA. q=16 crosses nine UB windows.
            one = kernel.allocate_det_workspace(1, "cpu", 320, chunk_pages=8)
            tail = (layer[0][-1:], *layer[1:])
            single = run(kernel, tail, (meta[0], meta[1][-1:], meta[2][-1:], None), one)
            same_bits(actual[-1:], single)


def test_standalone_owner_indirection(kernel):
    layer, (table, slots, pos, groups) = mixed([1, 1, 1], [2174, 2175, 2176], 3)
    scratch = kernel.allocate_det_workspace(3, "cpu", table.size(1))
    expected = run(kernel, layer, (table, slots, pos, groups), scratch)
    owners = torch.tensor([1, 2, 0], dtype=torch.int32)
    got = run(kernel, layer, (table[[2, 0, 1]], owners, pos + 1, None), scratch, scheduled=False)
    same_bits(got, expected)


@pytest.mark.parametrize("boundary", [2048, 4096])
def test_masked_last_chunk_is_skipped(kernel, history, boundary):
    layer, meta = inputs(history, [(boundary - 2, 8)])
    _, slots, pos, groups = meta
    scratch = kernel.allocate_det_workspace(8, "cpu", 33, chunk_pages=16)
    baseline = run(kernel, layer, meta, scratch)
    # First AIV owns the first four tokens. The first two have no keys in
    # the final chunk. Check the identity and then poison it to detect even
    # an ostensibly neutral FP32 multiply/add on the masked rows.
    for block in range(8):
        offset = kernel._state_offset(block, 0, 0, 8, boundary // 2048, 0, scratch.splits, False)
        state = scratch.state.view(-1)[offset:]
        m, denom, acc = state[:64], state[128:192], state[256:256 + 8 * 128]
        assert (m < -1e20).all() and not denom.count_nonzero() and not acc.count_nonzero()
        for x in (m, denom, acc):
            x.fill_(torch.nan)
    out = torch.full_like(layer[0], torch.nan)
    for lane in range(40):
        kernel.asc.lane = lane
        kernel.merge_chunks_kernel(scratch.state, out, groups[1:], groups[0], slots, pos, 8, scratch.splits, 16, True,
                                   True)
    same_bits(out, baseline)


@pytest.mark.parametrize("pages,max_pages", [(None, 320), (8, 33), (16, 16), (32, 33)])
def test_mode_and_capture_dispatch(kernel, history, monkeypatch, pages, max_pages):
    monkeypatch.setenv("PYASC_FLASH_VERIFY", "det_splitk")
    if pages is None:
        monkeypatch.delenv("PYASC_FLASH_VERIFY_CHUNK_PAGES", raising=False)
        pages = 32
    else:
        monkeypatch.setenv("PYASC_FLASH_VERIFY_CHUNK_PAGES", str(pages))
    monkeypatch.setitem(sys.modules, "kernels.attention.flash_verify_opt", kernel)
    scratch = step.prepare_verify_workspace(1, "cpu", step.verify_mode(), max_pages=max_pages)
    assert scratch.chunk_pages == pages and scratch.tile_pages == 8 and not scratch.tail_only
    assert scratch.splits == (max_pages + pages - 1) // pages
    layer, (table, slots, pos, groups) = inputs(history, [(127, 1)])
    out = torch.empty_like(layer[0])
    if max_pages < table.size(1):
        assert scratch.state is scratch.partial
        with pytest.raises(ValueError, match="Workspace"):
            kernel.flash_decode(*layer, table, slots, pos, output=out, scratch=scratch)
        table = table[:, :max_pages]
    launches = []

    class Launch:

        def __getitem__(self, setting):
            return lambda *args: launches.append((setting[0], args))

    npu = SimpleNamespace(current_stream=lambda: SimpleNamespace(npu_stream=1))
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    for key in ("flash_verify_opt_kernel", "merge_chunks_kernel", "flash_verify_kernel"):
        monkeypatch.setitem(kernel.flash_verify_opt.__globals__, key, Launch())
    # Raw entry points must honor the environment without a supplied workspace.
    assert kernel.flash_decode(*layer, table, slots, pos, output=out) is out
    assert kernel.flash_verify(*layer, table, slots, pos, groups[1:], groups[0], output=out) is out
    if table.size(1) <= pages:
        # A statically bounded singleton uses the compact decode kernel.
        assert launches[0][1][-5:] == (8, True, False, 4, 0)
        assert [cores for cores, _ in launches] == [20, 20]
    else:
        assert [args[-1] for cores, args in launches if cores == 20] == [False, True]
    decode = step.prepare_decode_workspace(1, table)
    assert decode.chunk_pages == scratch.chunk_pages
    monkeypatch.setattr(torch, "empty", lambda *a, **kw: pytest.fail("allocation in graph dispatch"))
    launches.clear()
    assert step.verify_attention(*layer, table, slots, pos, groups[1:], groups[0], output=out, scratch=scratch) is out
    assert kernel.flash_decode(*layer, table, slots, pos, output=out, scratch=scratch) is out
    assert kernel.flash_decode(*layer, table, slots, pos + 1, scheduled=False, output=out, scratch=scratch) is out
    assert [cores for cores, _ in launches] == ([20, 40] if scratch.splits > 1 else [20]) * 3
    main = [args for cores, args in launches if cores == 20]
    assert [args[-4:] for args in main] == [(scheduled, 8, pages, grouped)
                                            for scheduled, grouped in [(True, True), (True, False), (False, False)]]
    assert all(args[11] is scratch.state for args in main)


@pytest.mark.parametrize("invalid", ["0", "12", "typo"])
def test_reject_invalid_chunk_size(kernel, monkeypatch, invalid):
    monkeypatch.setitem(sys.modules, "kernels.attention.flash_verify_opt", kernel)
    monkeypatch.setenv("PYASC_FLASH_VERIFY_CHUNK_PAGES", invalid)
    with pytest.raises(ValueError, match="PYASC_FLASH_VERIFY_CHUNK_PAGES"):
        step.prepare_verify_workspace(8, "cpu", "det_splitk", max_pages=320)
