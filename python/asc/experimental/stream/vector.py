# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Lower the reduction and epilogue to vector register operations."""

from itertools import product


def _row_load(w, reg, ptr):
    w.call("LoadAlign<float, LoadDist::DIST_BRC_B32>", reg, ptr)


def _row_store(w, ptr, reg):
    w.call("StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>", ptr, reg, "all")


def _fold(w, op, names, dest):
    level = list(names)
    while len(level) > 1:
        reduced = []
        for i in range(0, len(level), 2):
            name = f"{dest}_{len(level)}_{i}"
            w(f"RegTensor<float> {name};")
            w.call(op, name, level[i], level[i + 1], "all")
            reduced.append(name)
        level = reduced
    w.call("Reduce" + ("Sum" if op == "Add" else op), dest, level[0], "all")


def _softmax(w, regs, first, last):
    w("RegTensor<float> mx, total;")
    _fold(w, "Max", regs, "mx")
    w.call("Duplicate", "mx", "mx", "all")
    if not first:
        w("RegTensor<float> prev, factor, denom;")
        _row_load(w, "prev", "state+r")
        w.call("Max", "mx", "mx", "prev", "all")
        w.call("ExpSub", "factor", "prev", "mx", "all")
        _row_store(w, "aux+r", "factor")
    for reg in regs:
        w.call("ExpSub", reg, reg, "mx", "all")
    _fold(w, "Add", regs, "total")
    if not first:
        _row_load(w, "denom", "state+64+r")
        w.call("Mul", "denom", "denom", "factor", "all")
        w.call("Add", "total", "total", "denom", "all")
    if not last:
        _row_store(w, "state+r", "mx")
    _row_store(w, ("aux" if last else "state") + "+64+r", "total")


def _silu(w, regs):
    for reg in regs:
        w(f"RegTensor<float> tmp_{reg};")
    for op, suffix in (("Muls", ["-1.f"]), ("Exp", []), ("Adds", ["1.f"])):
        for reg in regs:
            tmp = "tmp_" + reg
            w.call(op, tmp, reg if op == "Muls" else tmp, *suffix, "all")
    for reg in regs:
        w.call("Div", reg, reg, "tmp_" + reg, "all")


def _pack(w, regs):
    w("RegTensor<bf> lo, hi;")
    w("RegTensor<uint16_t> data, spare;")
    for i in range(0, len(regs), 2):
        for half, reg in zip(("lo", "hi"), regs[i:i + 2]):
            w.call("Cast<bf, float, rounding>", half, reg, "all")
        w.call("DeInterleave", "data", "spare", "(RegTensor<uint16_t>&)lo", "(RegTensor<uint16_t>&)hi")
        w.call("StoreAlign<uint16_t, DataCopyMode::DATA_BLOCK_COPY>",
               f"(__ubuf__ uint16_t*)packed + {8320 * (i // 2)} + r*16", "data", 65, "full")


def weights(w, reduction, width, first, last):
    regs = [f"x{i}" for i in range(2 * width)]
    w("RegTensor<float> " + ", ".join(regs) + ";")
    for i, reg in enumerate(regs):
        w.call("LoadAlign", reg, f"s{i // 2}+128*r+{64 * (i % 2)}")
        if reduction.scale != 1.0:
            w.call("Muls", reg, reg, f"{reduction.scale:.16e}f", "all")
    if reduction.causal and last:
        w("uint32_t remaining = sub*64+r+1;")
        for reg in regs[-2:]:
            w(f"MaskReg valid_{reg} = UpdateMask<float>(remaining);")
            w.call("Select", reg, reg, "masked", "valid_" + reg)
    if reduction.normalized:
        _softmax(w, regs, first, last)
    else:
        _silu(w, regs)
    _pack(w, regs)


def output(w, reduction, first, last):
    w("RegTensor<float> x, y;")
    for lane, reg in enumerate("xy"):
        w.call("LoadAlign", reg, f"partial+128*r+{lane * 64}")
    if not first:
        w("RegTensor<float> factor, a, b;")
        _row_load(w, "factor", "aux+r")
        for lane, (reg, carry) in enumerate(zip("xy", "ab")):
            w.call("LoadAlign", carry, f"previous+128*r+{64 * lane}")
            w.call("Mul", carry, carry, "factor", "all")
            w.call("Add", reg, reg, carry, "all")
    if last and reduction.normalized:
        w("RegTensor<float> denom;")
        _row_load(w, "denom", "aux+64+r")
    for lane, reg in enumerate("xy"):
        if last:
            if reduction.normalized:
                w.call("Div", reg, reg, "denom", "all")
            if reduction.divide_by_length:
                w.call("Muls", reg, reg, "scale", "all")
            w(f"RegTensor<bf> res_{reg};")
            w.call("Cast<bf, float, rounding>", "res_" + reg, reg, "all")
            w.call("StoreAlign<bf, StoreDist::DIST_PACK_B32>", f"dst+128*r+{64 * lane}", "res_" + reg, "all")
        else:
            w.call("StoreAlign", f"partial+128*r+{64 * lane}", reg, "all")


def emit_vf(w, sched):
    w("using namespace AscendC::Reg;")
    w("static constexpr CastTrait rounding = {RegLayout::ZERO, SatMode::NO_SAT, "
      "MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};")
    rec = sched.reduction
    variants = {}
    for stage in ("weights", "output"):
        if stage == "output" and not sched.returns_to_vector:
            continue
        for width, first, last in product((1, 2), (False, True), (False, True)):
            if stage == "output" and width != 1:
                continue
            if stage == "weights" and width == 1 and (not last or not rec.causal):
                continue
            key = (stage, width, first if rec.normalized else True, last if rec.causal else True)
            if key in variants:
                continue
            name = f"{stage}_{len(variants)}"
            variants[key] = name
            if stage == "weights":
                args = ("__ubuf__ float* s0, __ubuf__ float* s1, __ubuf__ bf* packed, "
                        "__ubuf__ float* state, __ubuf__ float* aux, int sub")
            else:
                if not rec.normalized and not (key[2] and key[3]):
                    del variants[key]
                    continue
                args = ("__ubuf__ float* partial, __ubuf__ float* previous, __ubuf__ float* aux, "
                        "__ubuf__ bf* dst, float scale")
            with w.block(f"__simd_vf__ inline void {name}({args})"):
                w("MaskReg all = CreateMask<float, MaskPattern::ALL>();")
                if stage == "weights":
                    w("MaskReg full = CreateMask<uint16_t, MaskPattern::ALL>();")
                    if rec.causal and key[3]:
                        w("RegTensor<float> masked;")
                        w.call("Duplicate", "masked", "-1.e30f" if rec.normalized else "0.f", "all")
                with w.block("for (uint16_t r=0; r<64; ++r)"):
                    if stage == "weights":
                        weights(w, rec, *key[1:])
                    else:
                        output(w, rec, *key[2:])
    return variants
