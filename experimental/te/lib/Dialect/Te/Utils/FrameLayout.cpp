/*
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "te/Dialect/Te/Utils/FrameLayout.h"

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/Support/ErrorHandling.h"

#include <limits>

using namespace mlir;
using namespace mlir::te;

namespace {

// layout.py:FRACTAL_FIXED
constexpr int64_t kFractalFixed = 16;

// layout.py:_ceil_div / _ceil_align
int64_t ceilDiv(int64_t a, int64_t b) { return (a + b - 1) / b; }
int64_t ceilAlign(int64_t a, int64_t b) { return ceilDiv(a, b) * b; }

IntTupleAttr leaf(MLIRContext* ctx, int64_t v)
{
    // te int_tuple leaves are int32 (matching AscendC); guard the narrowing so a frame-layout
    // dimension that overflows int32 fails loudly instead of silently wrapping.
    if (v > std::numeric_limits<int32_t>::max() || v < std::numeric_limits<int32_t>::min())
        llvm::report_fatal_error("te frame-layout int_tuple leaf overflows int32");
    return IntTupleAttr::get(ctx, IntAttr::getStatic(ctx, static_cast<int32_t>(v)));
}

IntTupleAttr pair(MLIRContext* ctx, IntTupleAttr a, IntTupleAttr b)
{
    return IntTupleAttr::get(ctx, ArrayAttr::get(ctx, {a, b}));
}

// Build a 2x2 nested int_tuple ((a0,a1),(b0,b1)), matching layout.py's
// ((x,y),(z,w)) shape/stride structure for every frame builder.
IntTupleAttr tuple2x2(MLIRContext* ctx, int64_t a0, int64_t a1, int64_t b0, int64_t b1)
{
    return pair(ctx, pair(ctx, leaf(ctx, a0), leaf(ctx, a1)), pair(ctx, leaf(ctx, b0), leaf(ctx, b1)));
}

// C0 used inside the NZ/ZN/ZZ shape/stride formulas (trait's C0 or the
// LayoutTraitDefault<> uint16_t default of 16); pinned values for L0C/NN.
int64_t formulaC0(LayoutPattern pattern, LayoutTraitAttr trait)
{
    switch (pattern) {
        case LayoutPattern::NZ:
        case LayoutPattern::ZN:
        case LayoutPattern::ZZ:
            return trait ? trait.getC0() : 16;
        case LayoutPattern::L0C:
            return 16; // _PATTERN_DEFAULT_C0[L0C]
        case LayoutPattern::NN:
            return 2; // _PATTERN_DEFAULT_C0[NN]
        default:
            return 1; // unused by ND/DN/*EXT/Scale formulas
    }
}

// Resolved trait carried by the materialized LayoutAttr. For data fractal
// patterns (NZ/ZN/ZZ) a supplied trait is preserved verbatim (dtype + C0 are
// consistent with the formula); otherwise a NoneType-dtype trait carrying the
// resolved/pinned C0 is synthesized so the te.layout verifier's canonical-C0
// check is a no-op for the pinned-C0 (L0C/NN/Scale) and default cases.
LayoutTraitAttr resolvedTrait(MLIRContext* ctx, LayoutPattern pattern, LayoutTraitAttr trait)
{
    switch (pattern) {
        case LayoutPattern::NZ:
        case LayoutPattern::ZN:
        case LayoutPattern::ZZ:
            if (trait)
                return trait;
            return LayoutTraitAttr::get(ctx, NoneType::get(ctx), /*c0=*/16);
        case LayoutPattern::L0C:
            return LayoutTraitAttr::get(ctx, NoneType::get(ctx), /*c0=*/16);
        case LayoutPattern::NN:
            return LayoutTraitAttr::get(ctx, NoneType::get(ctx), /*c0=*/2);
        case LayoutPattern::ScaleADN:
        case LayoutPattern::ScaleAND:
        case LayoutPattern::ScaleBDN:
        case LayoutPattern::ScaleBND:
            return LayoutTraitAttr::get(ctx, NoneType::get(ctx), trait ? trait.getC0() : 2);
        default: // ND / DN / ND_EXT / DN_EXT
            return LayoutTraitAttr::get(ctx, NoneType::get(ctx), trait ? trait.getC0() : 1);
    }
}

} // namespace

LayoutAttr mlir::te::materializeFrameLayout(
    MLIRContext* ctx, LayoutPattern pattern, int64_t m, int64_t n, LayoutTraitAttr trait)
{
    const int64_t c0 = formulaC0(pattern, trait);
    IntTupleAttr shape;
    IntTupleAttr stride;

    switch (pattern) {
        case LayoutPattern::ND:
        case LayoutPattern::ND_EXT:
            // _build_nd_layout: shape ((1,m),(1,n)) stride ((0,n),(0,1))
            shape = tuple2x2(ctx, 1, m, 1, n);
            stride = tuple2x2(ctx, 0, n, 0, 1);
            break;
        case LayoutPattern::DN:
        case LayoutPattern::DN_EXT:
            // _build_dn_layout: shape ((1,m),(1,n)) stride ((0,1),(0,m))
            shape = tuple2x2(ctx, 1, m, 1, n);
            stride = tuple2x2(ctx, 0, 1, 0, m);
            break;
        case LayoutPattern::NZ:
            // _build_nz_layout
            shape = tuple2x2(ctx, kFractalFixed, ceilDiv(m, kFractalFixed), c0, ceilDiv(n, c0));
            stride = tuple2x2(ctx, c0, c0 * kFractalFixed, 1, c0 * ceilAlign(m, kFractalFixed));
            break;
        case LayoutPattern::ZN:
            // _build_zn_layout
            shape = tuple2x2(ctx, c0, ceilDiv(m, c0), kFractalFixed, ceilDiv(n, kFractalFixed));
            stride = tuple2x2(ctx, 1, c0 * ceilAlign(n, kFractalFixed), c0, c0 * kFractalFixed);
            break;
        case LayoutPattern::ZZ:
            // _build_zz_layout
            shape = tuple2x2(ctx, kFractalFixed, ceilDiv(m, kFractalFixed), c0, ceilDiv(n, c0));
            stride = tuple2x2(ctx, c0, kFractalFixed * ceilAlign(n, c0), 1, c0 * kFractalFixed);
            break;
        case LayoutPattern::NN:
            // _build_nn_layout (c0 pinned to 2). asc-devkit MakeNnFrameLayout uses a TRUNCATING
            // row/c0 (requires even m) paired with a raw m*FRACTAL_FIXED stride; m/c0 == ceilDiv for
            // even m (the only supported case — the frontend rejects odd m in make_nn_layout).
            shape = tuple2x2(ctx, c0, m / c0, kFractalFixed, ceilDiv(n, kFractalFixed));
            stride = tuple2x2(ctx, 1, c0 * kFractalFixed, c0, m * kFractalFixed);
            break;
        case LayoutPattern::L0C:
            // _build_l0c_layout (c0 pinned to 16, structurally identical to NZ)
            shape = tuple2x2(ctx, kFractalFixed, ceilDiv(m, kFractalFixed), c0, ceilDiv(n, c0));
            stride = tuple2x2(ctx, c0, c0 * kFractalFixed, 1, c0 * ceilAlign(m, kFractalFixed));
            break;
        case LayoutPattern::ScaleADN: {
            // _build_scale_adn_layout (es = 2)
            constexpr int64_t es = 2;
            shape = tuple2x2(ctx, 1, m, es, n / es);
            stride = tuple2x2(ctx, 0, es, 1, es * m);
            break;
        }
        case LayoutPattern::ScaleAND:
            // _build_scale_and_layout (same structure as ND)
            shape = tuple2x2(ctx, 1, m, 1, n);
            stride = tuple2x2(ctx, 0, n, 0, 1);
            break;
        case LayoutPattern::ScaleBDN:
            // _build_scale_bdn_layout (same structure as DN)
            shape = tuple2x2(ctx, 1, m, 1, n);
            stride = tuple2x2(ctx, 0, 1, 0, m);
            break;
        case LayoutPattern::ScaleBND: {
            // _build_scale_bnd_layout (es = 2)
            constexpr int64_t es = 2;
            shape = tuple2x2(ctx, es, m / es, 1, n);
            stride = tuple2x2(ctx, 1, es * n, 0, es);
            break;
        }
    }

    if (!shape || !stride)
        llvm::report_fatal_error("materializeFrameLayout: unhandled layout pattern");

    LayoutPatternAttr patternAttr = LayoutPatternAttr::get(ctx, pattern);
    return LayoutAttr::get(ctx, patternAttr, resolvedTrait(ctx, pattern, trait), shape, stride);
}
