/*
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ascir/Support/MLIRCompat.h"
#include "te/Dialect/Te/Transforms/Passes.h"
#include "te/Dialect/Te/Transforms/TeLoweringInterop.h"
#include "te/Dialect/Te/Utils/FrameLayout.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/PatternMatch.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir {
namespace te {
#define GEN_PASS_DEF_TEFOLDFRAMELAYOUT
#include "te/Dialect/Te/Transforms/Passes.h.inc"
} // namespace te
} // namespace mlir

using namespace mlir;
using namespace mlir::te;

namespace {

// Rewrite a constant-dims te.make_frame_layout into materialized te.make_shape +
// te.make_stride + te.make_layout whose (InferType-derived) te.layout result
// type carries the concrete shape/stride from the ported _build_*_layout
// formulas. (M, N) form only; non-constant dims are left dynamic.
//
// NOTE: te.make_frame_layout is an InferType op whose inferReturnTypes always
// yields a dynamic layout, so it cannot itself carry a materialized result type
// (the inferred-vs-actual verifier would reject it). Rewriting to make_layout
// (which infers its layout from the operand int_tuple types) yields a
// self-describing, verifier-clean materialized te.layout value. A direct walk
// (rather than the greedy driver) is used so the materialized ops survive even
// when the frame layout has no users (the pass surfaces shape/stride for D2).
bool foldOne(IRRewriter& rewriter, MakeFrameLayoutOp op)
{
    if (op.getDims().size() != 2)
        return false;
    std::optional<int64_t> m = getConstantIntValue(op.getDims()[0]);
    std::optional<int64_t> n = getConstantIntValue(op.getDims()[1]);
    if (!m || !n)
        return false;

    MLIRContext* ctx = rewriter.getContext();
    LayoutPatternAttr patternAttr = op.getPatternAttr();
    LayoutPattern pattern = patternAttr ? patternAttr.getValue() : LayoutPattern::ND;
    LayoutAttr mat = materializeFrameLayout(ctx, pattern, *m, *n, op.getTraitAttr());

    Location loc = op.getLoc();
    rewriter.setInsertionPoint(op);
    Value shape = ascir::createOp<MakeShapeOp>(rewriter, loc, ValueRange{}, mat.getShape());
    Value stride = ascir::createOp<MakeStrideOp>(rewriter, loc, ValueRange{}, mat.getStride());
    Value layout = ascir::createOp<MakeLayoutOp>(rewriter, loc, shape, stride, mat.getPattern(), mat.getTrait());
    rewriter.replaceOp(op, layout);
    return true;
}

struct TeFoldFrameLayoutPass : public mlir::te::impl::TeFoldFrameLayoutBase<TeFoldFrameLayoutPass> {
    void runOnOperation() override
    {
        SmallVector<MakeFrameLayoutOp> ops;
        getOperation()->walk([&](MakeFrameLayoutOp op) { ops.push_back(op); });
        IRRewriter rewriter(&getContext());
        for (MakeFrameLayoutOp op : ops)
            (void)foldOne(rewriter, op);
    }
};

} // namespace

std::unique_ptr<Pass> mlir::te::createTeFoldFrameLayoutPass() { return std::make_unique<TeFoldFrameLayoutPass>(); }
