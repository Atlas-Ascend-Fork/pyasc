# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Execute the P8 kernel bodies on CPU with checked DMA, events and Cube layouts."""

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from kernels.gemm.verify_plan import CORES, ROWS, SHAPES, schedule

ROOT = Path(__file__).resolve().parents[1]

GEMM = ROOT / "kernels/gemm/verify_hbm_opt.py"


def bodies(path, names, **env):
    """Run the actual Python DSL statements without importing asc, vLLM or torch_npu."""
    tree = ast.parse(path.read_text(encoding="utf8"))
    tree.body = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name in names]
    assert {f.name for f in tree.body} == set(names)
    for f in tree.body:
        f.decorator_list = []
        for arg in f.args.args:
            arg.annotation = None
    exec(compile(tree, str(path), "exec"), env)
    return SimpleNamespace(**env)


def bf16(x):
    bits = x.view(np.uint32)
    return ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def fp32(x):
    return (x.astype(np.uint32) << 16).view(np.float32)


def panel(x):
    m, k = x.shape
    return x.reshape(m // 16, 16, k // 64, 4, 16).transpose(2, 0, 3, 1, 4).flatten()


class Global:

    def set_global_buffer(self, data):
        self.data = data

    def __getitem__(self, index):
        return self.data[index]


class Cube:
    GlobalTensor = Global
    range = static_range = staticmethod(range)
    bfloat16, float32 = np.uint16, np.float32
    TPosition = SimpleNamespace(A1="A1", B1="B1", A2="A2", B2="B2", CO1="CO1")
    HardEvent = SimpleNamespace(MTE1_MTE2="free1", M_MTE1="free0", MTE2_MTE1="load1", MTE1_M="load0", M_FIX="store")
    PipeID = SimpleNamespace(PIPE_ALL="all")
    QuantModes = SimpleNamespace(F322BF16="bf16")
    FixpipeConfig = SimpleNamespace(cfg_nz=lambda: True, cfg_row_major=lambda: False)
    DataCopyParams = Nd2NzParams = LoadData2DParams = staticmethod(lambda *args: args)
    MmadParams = FixpipeParamsV220 = SimpleNamespace

    def __init__(self):
        self.events = set()
        self.kernel = bodies(GEMM, ("_stage_b", "verify_kernel"), asc=self, CORES=CORES).verify_kernel

    def get_block_idx(self):
        return self.core

    def set_flag(self, pipe, slot):
        if pipe == "free0":
            assert slot in (3, 4)
        assert (pipe, slot) not in self.events
        self.events.add((pipe, slot))

    def wait_flag(self, pipe, slot):
        self.events.remove((pipe, slot))

    def pipe_barrier(self, pipe):
        assert not self.events

    def LocalTensor(self, dtype, pos, offset, count):
        capacity = dict(A1=512, B1=512, A2=64, B2=64, CO1=128)[pos] * 1024
        assert offset + count * np.dtype(dtype).itemsize <= capacity
        if pos == "A1":
            self.end_a = offset + count * 2
        if pos == "B1":
            assert offset >= self.end_a
        if pos == "CO1":
            assert dtype == np.float32
        return np.empty(count, dtype=dtype)

    @staticmethod
    def data_copy(dst, src, params):
        if len(params) == 8:  # ND -> NZ
            _, rows, width, _, pitch, height, _, _ = params
            assert rows == height
            nd = src[:(rows - 1) * pitch + width]
            nd = np.lib.stride_tricks.sliding_window_view(nd, width)[::pitch]
            dst[:rows * width] = nd.reshape(rows, -1, 16).transpose(1, 0, 2).flatten()
        else:
            count, length, gap_in, gap_out = params
            for i in range(count):
                a, b = i * (length + gap_in) * 16, i * (length + gap_out) * 16
                dst[b:b + length * 16] = src[a:a + length * 16]

    @staticmethod
    def load_data(dst, src, params):
        _, count, stride, _, _, transpose, _ = params
        assert not transpose
        dst[:count * 256] = src.reshape(-1, 256)[:count * stride:stride].flatten()

    @staticmethod
    def operands(a, b, p):
        x = a[:p.m * p.k].reshape(p.m // 16, p.k // 16, 16, 16).transpose(0, 2, 1, 3)
        w = b[:p.n * p.k].reshape(p.k // 16, p.n, 16).transpose(1, 0, 2)
        return fp32(x.reshape(p.m, p.k)), fp32(w.reshape(p.n, p.k))

    def mmad(self, co, a, b, p):
        x, w = self.operands(a, b, p)
        if p.cmatrix_init_val:
            co.fill(0)
        co[:p.m * p.n] += np.einsum("mk,nk->mn", x, w).flatten()

    def fixpipe(self, dst, co, p, nz):
        assert p.quant_pre == "bf16" and p.src_stride == p.m_size
        m, n = p.m_size, p.n_size
        data = bf16(co[:m * n].reshape(m, n))
        if nz:
            assert p.dst_stride == m
            dst[:m * n] = data.reshape(m, -1, 16).transpose(1, 0, 2).flatten()
        else:
            for row in range(m):
                dst[row * p.dst_stride:row * p.dst_stride + n] = data[row]


class Audit(Cube):
    """Virtual GM pointers allow exact 4096/12288-K coverage without device allocations."""

    def data_copy(self, dst, src, params):
        if not src:  # virtual A
            return
        count, length, gap_in, gap_out = params
        assert count == 16 and length + gap_in == 256 and length % 16 == 0
        assert src.start % 256 == 0
        # One bit per K16 x N16 fractal. Each DMA covers 16 consecutive K fractals.
        panel_id, within = divmod(src.start, self.k * 256)
        ki, lane = divmod(within, 256 * 16)
        assert lane + length * 16 <= 256 * 16
        col = panel_id * 16 + lane // 256
        self.visits[ki:ki + count, col:col + length // 16] += 1

    def load_data(self, dst, src, params):
        assert params[1] * 256 <= len(dst)

    def mmad(self, co, a, b, p):
        assert p.m == self.m and p.n * p.m <= len(co)
        assert p.cmatrix_init_val == (self.depth == 0)
        self.depth += p.k

    def fixpipe(self, dst, co, p, nz):
        assert self.depth == self.k
        self.depth = 0
        start = dst.start // self.m if nz else dst.start
        assert 0 <= start < start + p.n_size <= self.n
        self.writes[start:start + p.n_size] += 1
        self.loads[self.core] += p.n_size

    def run(self, m, name, fixed):
        self.m, (self.n, self.k) = m, SHAPES[name]
        n, k = self.n, self.k
        self.depth = 0
        self.visits = np.zeros((k // 16, n // 16), dtype=np.uint8)
        self.writes = np.zeros(n, dtype=np.uint8)
        self.loads = np.zeros(CORES, dtype=int)
        for self.core in range(CORES):
            self.kernel(range(0), range(n * k), range(m * n), m, n, k, *schedule(m, n, k, fixed), m >= 128, m >= 128
                        and name == "gate_up")
        assert np.all(self.visits == 1) and np.all(self.writes == 1)
        assert self.loads.min() and self.loads.max() - self.loads.min() <= (fixed or 16)
        assert not self.events and self.depth == 0


@pytest.mark.parametrize("m", ROWS)
@pytest.mark.parametrize("name", SHAPES)
def test_every_weight_fractal_requested_once(m, name):
    Audit().run(m, name, 0)
    if name in ("o", "down"):
        for width in (64, 128):
            Audit().run(m, name, width)


@pytest.mark.parametrize("m", ROWS)
@pytest.mark.parametrize("name", SHAPES)
def test_bf16_fp32_bf16_bit_contract(m, name):
    # Run a crossing core with three K256 stages (including L1 reuse).
    # Dyadic inputs keep all FP32 partial sums exact and expose early BF16 rounding.
    n, depth = SHAPES[name]
    k = 768
    rng = np.random.default_rng(m + n)
    x = rng.integers(-32, 33, (m, k)).astype(np.float32) / 128
    w = rng.integers(-32, 33, (n, k)).astype(np.float32) / 128
    packed = bf16(w).reshape(-1, 256, k // 16, 16).transpose(0, 2, 1, 3).flatten()
    panel_in = m >= 128
    nz = m >= 128 and name == "gate_up"
    output = np.full(m * n, 0xffff, dtype=np.uint16)
    cube = Cube()
    cube.core = 1
    cube.kernel(
        panel(bf16(x)) if panel_in else bf16(x).flatten(), packed, output, m, n, k, *schedule(m, n, depth), panel_in,
        nz)
    if nz:
        output = output.reshape(-1, m, 16).transpose(1, 0, 2)
    output = output.reshape(m, n)
    start, stop = (i * (n // 16) // CORES * 16 for i in (1, 2))
    assert np.all(output[:, :start] == 0xffff) and np.all(output[:, stop:] == 0xffff)
    expected = np.einsum("mk,nk->mn", x, w[start:stop])
    np.testing.assert_array_equal(output[:, start:stop], bf16(expected))
