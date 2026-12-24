# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Execute selected PyAsc Python bodies on CPU for address and rounding tests.

Only models the primitive forms used here. It cannot model pipeline timing,
hardware math approximations, compiler lowering or the 910B4 memory system.
"""

import ast
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[2]


def kernel(path, asc, **constants):
    """Load only device functions, omitting decorators and native imports."""
    source = ROOT / "kernels" / path
    tree = ast.parse(source.read_text(encoding="utf8"))
    tree.body = [fn for fn in tree.body if isinstance(fn, ast.FunctionDef) and fn.decorator_list]
    for fn in tree.body:
        fn.decorator_list.clear()
        for arg in fn.args.args:
            arg.annotation = None
    env = dict(asc=asc, **constants)
    exec(compile(tree, str(source), "exec"), env)
    return SimpleNamespace(**env)


class Index(int):

    def __radd__(self, left):
        return Index(left + int(self))

    def cast(self, dtype):
        return int(self)


class Buffer:

    def __init__(self, data=None):
        self.data = data

    def __getitem__(self, index):
        return Buffer(self.data[index])

    def __add__(self, offset):
        return self[offset:]

    def set_global_buffer(self, buf):
        self.data = buf.data

    def get(self, dtype):
        return Buffer(self.data.view(dtype))

    reinterpret_cast = get

    @property
    def dtype(self):
        if self.data.dtype == torch.int32:
            return SimpleNamespace(sizeof=self.data.element_size)
        return self.data.dtype

    def set_value(self, index, value):
        self.data[index] = value

    def get_value(self, index):
        value = self.data[index].item()
        return Index(value) if self.data.dtype == torch.int32 else value


class Names:

    def __getattr__(self, key):
        return key


def fields(*args):
    return args


def binary(op):

    def apply(out, a, b, *repeat, count=None):
        if count is not None:
            operand = b.data[:count] if isinstance(b, Buffer) else b
            out.data[:count] = op(a.data[:count], operand)
            return
        width, reps, strides = repeat

        def view(buf, i):
            return buf.data.as_strided((reps, width // 8, 8), (8 * strides[i + 3], 8 * strides[i], 1))

        view(out, 0).copy_(op(view(a, 1), view(b, 2)))

    return staticmethod(apply)


class Asc:
    HardEvent = PipeID = TPosition = RoundMode = QuantModes = ReduceOrder = Names()
    FixpipeConfig = SimpleNamespace(cfg_row_major=lambda: "ND")
    bfloat16, float32, float16 = torch.bfloat16, torch.float32, torch.float16
    int32 = torch.int32
    static_range = range
    range = range
    GlobalTensor = TBuf = Buffer
    MmadParams = FixpipeParamsV220 = SimpleNamespace
    DataCopyParams = BrcbRepeatParams = BinaryRepeatParams = staticmethod(fields)
    Nd2NzParams = LoadData2DParams = staticmethod(fields)
    CopyRepeatParams = SimpleNamespace
    mul = muls = binary(torch.mul)
    add = adds = binary(torch.add)
    sub, div = binary(torch.sub), binary(torch.div)

    def __init__(self, core=0, cores=1):
        self.core, self.cores, self.flags = core, cores, set()

    def get_block_idx(self):
        return self.core

    def get_block_num(self):
        return self.cores

    def set_flag(self, event, slot):
        if event == "M_MTE1":
            assert slot in (3, 4)
        assert (event, slot) not in self.flags
        self.flags.add((event, slot))

    def wait_flag(self, event, slot):
        self.flags.remove((event, slot))

    def TPipe(self):
        return self

    def init_buffer(self, buf, size):
        assert 0 < size <= 192 * 1024
        buf.data = torch.zeros(size, dtype=torch.uint8)

    def pipe_barrier(self, pipe):
        pass

    def cast(self, out, x, mode, count):
        assert mode == ("CAST_RINT" if out.data.dtype == torch.bfloat16 else "CAST_NONE")
        out.data[:count].copy_(x.data[:count])

    def brcb(self, dst, src, reps, params):
        dst.data[:64 * reps] = src.data[:8 * reps].repeat_interleave(8)

    def whole_reduce_sum(self, dst, src, mask, repeat_time, dst_rep_stride, src_blk_stride, src_rep_stride):
        assert dst_rep_stride == src_blk_stride == 1
        rows = src.data.as_strided((repeat_time, mask), (8 * src_rep_stride, 1))
        dst.data[:repeat_time] = rows.sum(-1)

    def whole_reduce_max(self, dst, src, mask, reps, _, __, stride, order):
        values, which = src.data.as_strided((reps, mask), (stride * 8, 1)).max(1)
        dst.data[:reps] = values
        if order == "ORDER_VALUE_INDEX":
            assert reps == 1
            dst.data.view(torch.int32)[1] = which.item()

    def sqrt(self, out, src, count):
        out.data[:count] = src.data[:count].sqrt()

    def exp(self, out, src, count):
        out.data[:count] = src.data[:count].exp()

    def duplicate(self, out, value, count):
        out.data[:count] = value

    def copy(self, dst, src, mask, repeat, order):

        def view(buf, step, stride):
            return buf.data.as_strided((repeat, mask // 16, 16), (step * 16, stride * 16, 1))

        view(dst, order.dst_repeat_size, order.dst_stride).copy_(view(src, order.src_repeat_size, order.src_stride))

    def data_copy(self, dst, src, params=None, *, count=None):
        d, s = dst.data, src.data
        if count is not None:
            assert d.numel() >= count and s.numel() >= count
            d[:count].copy_(s[:count])
        elif len(params) == 8:
            _, live, width, _, stride, pitch, _, _ = params
            nd = s.as_strided((live, width // 16, 16), (stride, 16, 1))
            d[:pitch * width].view(-1, pitch, 16)[:, :live].copy_(nd.transpose(0, 1))
        else:
            reps, length, gap, pad = params
            assert all(0 <= x < 65536 for x in params)
            shape = (reps, length * 16)
            d.as_strided(shape, ((length + pad) * 16, 1)).copy_(s.as_strided(shape, ((length + gap) * 16, 1)))

    def LocalTensor(self, dtype, position, offset, count):
        if position in ("A1", "B1"):
            assert offset + count * 2 <= 512 * 1024
        else:
            assert count <= 32768
        return Buffer(torch.zeros(count, dtype=dtype))

    def load_data(self, dst, src, params):
        _, blocks, step, _, _, _, _ = params
        dst.data[:blocks * 256].view(-1, 256).copy_(src.data.as_strided((blocks, 256), (step * 256, 1)))

    def mmad(self, dst, a, b, p):
        left = a.data[:p.m * p.k].view(p.m // 16, -1, 16, 16).transpose(1, 2).reshape(p.m, p.k)
        right = b.data[:p.n * p.k].view(-1, p.n, 16).transpose(0, 1).reshape(p.n, p.k)
        acc = dst.data[:p.m * p.n].view(p.m, p.n)
        if p.cmatrix_init_val:
            acc.zero_()
        acc.add_(left.float() @ right.float().T)

    def fixpipe(self, dst, src, params, config):
        assert config == "ND" and params.quant_pre == "F322BF16"
        m, n = params.m_size, params.n_size
        dst.data.as_strided((m, n), (params.dst_stride, 1)).copy_(src.data[:m * n].view(m, n))
