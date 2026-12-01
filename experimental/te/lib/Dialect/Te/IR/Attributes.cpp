/*
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "te/Dialect/Te/IR/Te.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/OpImplementation.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/TypeSwitch.h"

#include "te/Dialect/Te/IR/TeEnums.cpp.inc"

#define GET_ATTRDEF_CLASSES
#include "te/Dialect/Te/IR/TeAttributes.cpp.inc"

using namespace mlir;
using namespace mlir::te;

//===----------------------------------------------------------------------===//
// Helpers
//===----------------------------------------------------------------------===//

namespace {

bool isLeafTuple(IntTupleAttr tuple) { return isa<IntAttr>(tuple.getValue()); }

// shape and stride must share the same nesting profile (rank-isomorphic).
bool isIsomorphicTuple(IntTupleAttr lhs, IntTupleAttr rhs)
{
    bool lhsLeaf = isLeafTuple(lhs);
    bool rhsLeaf = isLeafTuple(rhs);
    if (lhsLeaf != rhsLeaf)
        return false;
    if (lhsLeaf)
        return true;
    auto lhsArr = dyn_cast<ArrayAttr>(lhs.getValue());
    auto rhsArr = dyn_cast<ArrayAttr>(rhs.getValue());
    if (!lhsArr || !rhsArr || lhsArr.size() != rhsArr.size())
        return false;
    for (auto [l, r] : llvm::zip(lhsArr, rhsArr)) {
        auto lt = dyn_cast<IntTupleAttr>(l);
        auto rt = dyn_cast<IntTupleAttr>(r);
        if (!lt || !rt || !isIsomorphicTuple(lt, rt))
            return false;
    }
    return true;
}

// Canonical C0_ELEMENT<T> = 32 bytes / sizeof(T) for fixed-width int/float types
// (layout.py:_C0_TABLE). Returns 0 to mean "no canonical value to check" (e.g.
// sub-byte / non-standard element types: the 4-bit packed C0 is ambiguous from
// bit width alone, so it is left unchecked here).
int32_t canonicalC0(Type dtype)
{
    if (!dtype)
        return 0;
    // Dialect element types with no upstream builtin: te.hif8 (Huawei HiFloat8)
    // is byte-wide, so the canonical 32-byte / 1-byte rule applies and is
    // checked rather than skipped.
    if (isa<HiFloat8Type>(dtype))
        return 32;
    // te.fp8_e8m0 (OCP MX scale) is byte-wide for the same reason - the MLIR
    // builtin it mirrors only exists from 20.0.
    if (isa<Fp8E8M0Type>(dtype))
        return 32;
    if (!dtype.isIntOrFloat())
        return 0;
    unsigned bits = dtype.getIntOrFloatBitWidth();
    if (bits == 0 || (bits % 8) != 0)
        return 0;
    return 32 / static_cast<int32_t>(bits / 8);
}

} // namespace

//===----------------------------------------------------------------------===//
// IntAttr
//===----------------------------------------------------------------------===//

IntAttr IntAttr::getStatic(MLIRContext* ctx, int32_t value)
{
    return IntAttr::get(ctx, value, /*width=*/32, /*staticFlag=*/true);
}

//===----------------------------------------------------------------------===//
// LayoutAttr
//===----------------------------------------------------------------------===//

LogicalResult LayoutAttr::verify(
    function_ref<InFlightDiagnostic()> emitError, LayoutPatternAttr pattern, LayoutTraitAttr trait, IntTupleAttr shape,
    IntTupleAttr stride)
{
    if (!pattern || !trait || !shape || !stride)
        return emitError() << "te.layout requires non-null pattern/trait/shape/stride";
    if (!isIsomorphicTuple(shape, stride))
        return emitError() << "te.layout shape and stride profiles must be isomorphic";
    if (Type dtype = trait.getDtype()) {
        // The pinned-C0 fractal patterns deliberately fix C0 to a value that differs from the
        // element type's canonical C0, and the frontend legitimately emits them carrying a real
        // dtype; the canonical-C0 relationship (C0 == 32/sizeof(T)) does not hold for them, so skip
        // the check there. This pinned set must stay in sync with FrameLayout.cpp's
        // resolvedTrait/formulaC0 (the per-pattern C0 authority).
        LayoutPattern p = pattern.getValue();
        bool pinnedC0 = p == LayoutPattern::L0C || p == LayoutPattern::NN || p == LayoutPattern::ScaleADN ||
                        p == LayoutPattern::ScaleAND || p == LayoutPattern::ScaleBDN || p == LayoutPattern::ScaleBND;
        int32_t expected = canonicalC0(dtype);
        if (!pinnedC0 && expected != 0 && trait.getC0() != expected)
            return emitError() << "te.layout trait C0 " << trait.getC0() << " does not match canonical C0 " << expected
                               << " for the element type";
    }
    return success();
}

//===----------------------------------------------------------------------===//
// CopyTraitAttr
//===----------------------------------------------------------------------===//

LogicalResult CopyTraitAttr::verify(
    function_ref<InFlightDiagnostic()> emitError, CopyTraitKindAttr kind, bool transposed, RoundModeAttr roundMode,
    bool enableRelu, bool enableChannelSplit, DualDstModeAttr dualDst)
{
    if (!kind || !roundMode || !dualDst)
        return emitError() << "te.copy_trait requires non-null kind/roundMode/dualDst";
    bool roundDefault = roundMode.getValue() == RoundMode::DEFAULT;
    bool dualDefault = dualDst.getValue() == DualDstMode::DUAL_DST_DISABLE;
    switch (kind.getValue()) {
        case CopyTraitKind::DataCopy:
            if (transposed || !roundDefault || enableRelu || enableChannelSplit || !dualDefault)
                return emitError() << "te.copy_trait DataCopy kind requires all optional fields default";
            break;
        case CopyTraitKind::LoadData:
            if (!roundDefault || enableRelu || enableChannelSplit || !dualDefault)
                return emitError() << "te.copy_trait LoadData kind only allows the 'transposed' field";
            break;
        case CopyTraitKind::Fixpipe:
            if (transposed)
                return emitError() << "te.copy_trait Fixpipe kind does not allow 'transposed'";
            break;
    }
    return success();
}

//===----------------------------------------------------------------------===//
// TeDialect
//===----------------------------------------------------------------------===//

void TeDialect::registerAttributes()
{
    addAttributes<
#define GET_ATTRDEF_LIST
#include "te/Dialect/Te/IR/TeAttributes.cpp.inc"
        >();
}
