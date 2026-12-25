# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""C310 instruction selection for the stream IR. No source parsing or kernel substitution."""

from contextlib import contextmanager

from .vector import emit_vf


class _Index(str):
    """The same generation and last-use expressions can run over integers in tests."""

    def _op(self, op, other):
        return _Index(f"({self}{op}{other})")

    def __floordiv__(self, other):
        return self._op("/", other)

    def __mod__(self, other):
        return self._op("%", other)

    def __mul__(self, other):
        return self._op("*", other)

    def __add__(self, other):
        return self._op("+", other)

    def __eq__(self, other):
        return self._op("==", other)

    def __ge__(self, other):
        return self._op(">=", other)


class _Emitter:
    def __init__(self):
        self.lines = []
        self.indent = 0

    def __call__(self, instruction):
        self.lines.append("    " * self.indent + instruction)

    @contextmanager
    def block(self, statement):
        self(statement + " {")
        self.indent += 1
        yield
        self.indent -= 1
        self("}")

    def call(self, name, *args, when=True):
        prefix = "" if when is True else f"if ({when}) "
        self(prefix + name + "(" + ", ".join(map(str, args)) + ");")

    def event(self, kind, pipe, idx, when=True):
        self.call(f"{kind}Flag<HardEvent::{pipe}>", idx, when=when)

    def fence(self, pipe, idx):
        for action in ("Set", "Wait"):
            self.event(action, pipe, idx)

    def sync(self, pipe, event, arrive, both=False, when=True):
        action = "arrive" if arrive else "wait"
        for offset in ((0, 16) if both else (0,)):
            self.call("asc_sync_intra_" + action, "PIPE_" + pipe, event + offset, when=when)


def _ub(dtype, address):
    return f"((__ubuf__ {dtype}*)(uintptr_t)({address}))"


def _l1(address):
    return f"((__cbuf__ bf*)(uintptr_t)({address}))"


def _step(w, stage, plan):
    # The two issue streams advance their own reduction indices.
    row, start, end = [stage + attr for attr in ("r", "b", "n")]
    paired = plan.row_step == 2
    causal = plan.reduction.causal
    if paired:
        with w.block(f"if (!({row}&1))"):
            w(f"++{row};")
            if causal:
                w(f"++{end};")
    with w.block(("else " if paired else "") + f"if (({start}+=2)>={end})"):
        w(f"++{row};")
        w(f"{start}=0;")
        if causal:
            w(f"{end}=({end}==pages ? 1 : {end}+1);")
    if paired:
        with w.block("else"):
            w(f"--{row};")
            if causal:
                w(f"--{end};")


def _fill(w, read, clock, stage):
    gen, first, last = read.access(_Index(clock), *(_Index(stage+x) for x in "rbn"))
    bank = read.operand + "_bank"
    slot = f"({read.base}+{read.width}*{bank})"
    w(f"int {bank} = {gen}&1;")
    condition = f"{gen}>=2" if first is True else f"{first} && {gen}>=2"
    w.event("Wait", "MTE1_MTE2", f"{read.event}+{bank}", condition)
    if read.operand == "value":
        pages = "2" if read.lifetime == "pair" else "count"
        with w.block(f"for (int i=0; i<{pages}; ++i)"):
            w.call("asc_copy_gm2l1_dn2nz", _l1(f"({slot}+i)*32768"), "v+(source+cb+i)*16384",
                   256, "asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM", 128, 128, 0, "false", when=first)
    else:
        query = read.operand == "query"
        tensor = "qt" if query else "kt"
        w(f"GlobalTensor<bf> {tensor};")
        w.call(tensor + ".SetGlobalBuffer", "q+(base+ar)*16384" if query else "k+(source+ab)*16384")
        for i in range(read.width):
            guard = "count==2" if i and read.lifetime != "pair" else first
            w.call("DataCopy", f"{'l1a' if query else 'l1b'}[({slot}+{i})*16384]",
                   f"{tensor}[{i*16384}]", "layout", when=guard)
    return slot, (read.event, bank, last)


def _release(w, event):
    base, bank, last = event
    condition = "i+1==count" if last is True else f"{last} && i+1==count"
    w.event("Set", "MTE1_MTE2", f"{base}+{bank}", condition)


def _write(w, bank, address, wait, when):
    w.sync("FIX", wait, False, True, when)
    w.call("asc_copy_l0c2ub", _ub("float", address), f"(__cc__ float*)(uintptr_t)(({bank})*65536)",
           128, 128, 128, 128, 0, "static_cast<asc_dual_dst_mode>(1)", "static_cast<asc_unit_flag_mode>(0)",
           "static_cast<asc_quant_mode>(0)", "static_cast<asc_relu_pre_mode>(0)", 0, 1, 0, 0)


def _product(w, plan, score):
    """Lower one contraction with streamed operands and two rotating L0 banks."""
    rec = plan.reduction
    stage, job = ("a", "t") if score else ("c", "u")
    w(f"int h = {job}&1;")
    w(f"int count = {stage}b+1 < {stage}n ? 2 : 1;")
    if score:
        lhs, qdone = _fill(w, plan.query, job, stage)
    rhs, done = _fill(w, plan.key if score else plan.value, job, stage)
    w.fence("MTE2_MTE1", "h" if score else "2+h")
    carried = not score and not rec.normalized
    bank = "ac" if score else ("2+(cr&1)" if carried else "2+h")
    with w.block("for (int i=0; i<count; ++i)"):
        w("int lane=issued&1;")
        if score:
            w("int ac=scores&1;")
        w.event("Wait", "M_MTE1", "4+lane", "issued>=2")
        if score:
            w.call("LoadData", "l0a[lane*16384]", f"l1a[{lhs}*16384]", "ld")
        w.call("LoadData", "l0b[lane*16384]", f"l1b[({rhs}+i)*16384]", "ld")
        _release(w, done)
        if score:
            _release(w, qdone)
        else:
            w.sync("MTE1", 1, False, True, "!i")
            w.call("LoadData", "l0a[lane*16384]", "l1a[(6+2*h+i)*16384]", "ld")
            w.sync("MTE1", 4, True, True, "i+1==count")
        w.fence("MTE1_M", "lane")
        init = "true" if score else ("!i && !cb" if carried else "!i")
        wait = "scores>=2" if score else f"{init} && {'cr' if carried else 'u'}>=2"
        w.event("Wait", "FIX_M", bank, wait)
        w(f"mm.cmatrixInitVal={init};")
        w.call("Mmad", f"l0c[({bank})*16384]", "l0a[lane*16384]", "l0b[lane*16384]", "mm")
        w.event("Set", "M_MTE1", "4+lane")
        w("++issued;")
        if score:
            w.fence("M_FIX", 0)
            pos = "0" if plan.wait_at == (0, 0) else "count-1"
            page = plan.scores.page(_Index("t"), "i")
            _write(w, bank, f"{page}*32768", 3, f"t>={plan.scores.distance} && i=={pos}")
            w.event("Set", "FIX_M", bank)
            w("++scores;")
    if score:
        w.sync("FIX", 0, True, True)
    else:
        with w.block("if (cb+2>=cn)" if carried else ""):
            w.fence("M_FIX", 1)
            if plan.returns_to_vector:
                address = f"{plan.scores.capacity * 32768}" + ("" if carried else "+h*32768")
                _write(w, bank, address, 5, "cr" if carried else "u")
            else:
                w.call("asc_copy_l0c2gm", "out+(base+cr)*16384", f"(__cc__ float*)(uintptr_t)(({bank})*65536)",
                       128, 128, 128, 128, "asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM",
                       "asc_unit_flag_mode::DISABLE", "asc_quant_mode::F322BF16", "asc_relu_pre_mode::NONE",
                       "false", "true", "false", "false")
            w.event("Set", "FIX_M", bank)
            if plan.returns_to_vector:
                w.sync("FIX", 2, True, True)
    _step(w, stage, plan)


def _cube(w, plan):
    for name, mem, size in [("l1a", "A1", 229376), ("l1b", "B1", 229376),
                             ("l0a", "A2", 32768), ("l0b", "B2", 32768), ("l0c", "CO1", 65536)]:
        dtype = "float" if name == "l0c" else "bf"
        w(f"LocalTensor<{dtype}> {name}(TPosition::{mem},0,{size});")
    w("LoadData2DParams ld{0,64,1,0,0,false,0};")
    w("MmadParams mm{128,128,128,0,false,true};")
    w("Nd2NzParams layout{1,128,128,0,128,128,1,0};")
    w.call("asc_set_l0c_copy_nz_para", 1, 0, 0)
    w.call("asc_set_gm2l1_nz_para", 1, 1, 128, 0)
    w("int issued=0, scores=0;")
    with w.block("for (int t=0; t<jobs+f; ++t)"):
        with w.block("if (t<jobs)"):
            _product(w, plan, True)
        with w.block("if (t>=f)"):
            w("int u=t-f;")
            _product(w, plan, False)
    with w.block("for (int j=0; j<2; ++j)"):
        w.event("Wait", "M_MTE1", "4+j", "issued>j")
        w.event("Wait", "FIX_M", "j", "scores>j")
        w.event("Wait", "FIX_M", "2+j", "jobs>j" if plan.reduction.normalized else "rows>j")
        for read in (plan.query, plan.key, plan.value):
            count = {"row": "rows", "pair": "jobs/2", "job": "jobs"}[read.lifetime]
            w.event("Wait", "MTE1_MTE2", f"{read.event}+j", f"{count}>j")
    for _ in range(plan.scores.distance):
        w.sync("FIX", 3, False, True)
    if plan.returns_to_vector:
        w.sync("FIX", 5, False, True)
    w.call("PipeBarrier<PIPE_ALL>")


def _dispatch(w, variants, stage, plan, args):
    choices = [(key, fn) for key, fn in variants.items() if key[0] == stage]
    for j, ((_, width, first, last), fn) in enumerate(choices):
        conditions = []
        prefix = "a" if stage == "weights" else "c"
        if stage == "weights" and plan.reduction.causal:
            conditions.append(f"count=={width}")
        if plan.reduction.normalized:
            conditions.append(f"{prefix}b==0" if first else f"{prefix}b!=0")
        if plan.reduction.causal:
            conditions.append(f"{prefix}b+2{'>' if last else '<'}{'=' if last else ''}{prefix}n")
        branch = "else " if j else ""
        if j + 1 < len(choices):
            branch += "if (" + " && ".join(conditions) + ")"
        with w.block(branch):
            w.call(fn, *args)


def _vector(w, plan, variants):
    partial = plan.scores.capacity * 32768
    pack = partial + plan.output_banks * 32768
    dst = pack + plan.pack_banks * 33280
    state = dst + 16384
    w("int sub=asc_get_sub_block_id();")
    limit = "jobs+g" if plan.returns_to_vector else "jobs"
    with w.block(f"for (int t=0; t<{limit}; ++t)"):
        with w.block("if (t<jobs)"):
            w("int h=t&1;")
            w("int count=ab+1<an ? 2 : 1;")
            packed = _ub("bf", f"{pack}+{33280 if plan.pack_banks == 2 else 0}*h")
            slot = "h" if plan.pack_banks == 2 else "0"
            w.sync("V", 0, False)
            w.event("Wait", "MTE3_V", slot, f"t>={plan.pack_banks}")
            pages = [_ub("float", f"{plan.scores.page(_Index('t'), i)}*32768") for i in range(2)]
            aux = _ub("float", f"{state+512}+512*(t&3)")
            _dispatch(w, variants, "weights", plan, [*pages, packed, _ub("float", state), aux, "sub"])
            w.sync("V", 3, True)
            w.fence("V_MTE3", "h")
            w.sync("MTE3", 4, False, when="t>=2")
            w.call("asc_copy_ub2l1", _l1("(6+2*h)*32768+2048*sub"), packed, "8*count", 64, 1, 64)
            w.event("Set", "MTE3_V", slot)
            w.sync("MTE3", 1, True)
            _step(w, "a", plan)
        if plan.returns_to_vector:
            with w.block("if (t>=g)"):
                w("int u=t-g;")
                w("bool last=cb+2>=cn;")
                with w.block("" if plan.reduction.normalized else "if (last)"):
                    w.sync("V", 2, False)
                    w.event("Wait", "MTE3_V", 2, "last && cr")
                    current = _ub("float", f"{partial}+32768*(u&1)" if plan.reduction.normalized else partial)
                    other = _ub("float", f"{partial}+32768*(1-(u&1))") if plan.reduction.normalized else current
                    aux = _ub("float", f"{state+512}+512*(u&3)")
                    dest = _ub("bf", dst)
                    _dispatch(w, variants, "output", plan, [current, other, aux, dest, "1.f/(128*pages)"])
                    w.sync("V", 5, True)
                    with w.block("if (last)"):
                        w.fence("V_MTE3", 2)
                        w.call("asc_copy_ub2gm_align", "(__gm__ uint8_t*)(out+(base+cr)*16384+8192*sub)",
                               "(__ubuf__ uint8_t*)" + dest, 16384)
                        w.event("Set", "MTE3_V", 2)
                _step(w, "c", plan)
    for bank in range(plan.pack_banks):
        w.event("Wait", "MTE3_V", bank)
    for _ in range(2):
        w.sync("MTE3", 4, False)
    if plan.returns_to_vector:
        w.event("Wait", "MTE3_V", 2)
    w.call("PipeBarrier<PIPE_ALL>")


def emit(plan):
    w = _Emitter()
    vector_only = "#if defined(__DAV_VEC__) || defined(__DAV_C310_VEC__)"
    w('#include "kernel_operator.h"')
    w('#include "c_api/asc_simd.h"')
    w("using namespace AscendC;")
    w("using bf=bfloat16_t;")
    w(vector_only)
    variants = emit_vf(w, plan)
    w("#endif")
    args = [f"__gm__ bf* {a}" for a in ("q", "k", "v", "out")]
    args += ["int32_t " + a for a in ("pages", "groups", "f", "g")]
    with w.block('extern "C" __global__ __aicore__ void stream_reduce(' + ", ".join(args) + ")"):
        w("TPipe pipe;")
        w("int core=(int)block_idx;")
        if plan.reduction.broadcast:
            w("int rows=groups, source=0, jobs=(pages/2)*groups;")
        else:
            w("int rows=pages*groups, source=core*pages, jobs=((pages+1)/2)*((pages+2)/2)*groups;")
        w("int base=core*rows;")
        for stage in "ac":
            end = "1" if plan.reduction.causal else "pages"
            w(f"int {stage}r=0, {stage}b=0, {stage}n={end};")
        with w.block("if ASC_IS_AIC"):
            _cube(w, plan)
        w(vector_only)
        with w.block("if ASC_IS_AIV"):
            _vector(w, plan, variants)
        w("#endif")
    return "\n".join(w.lines) + "\n"
