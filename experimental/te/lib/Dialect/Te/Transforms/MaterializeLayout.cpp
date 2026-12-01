/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ascir/Support/MLIRCompat.h"
#include "te/Dialect/Te/IR/Te.h"
#include "te/Dialect/Te/Transforms/Passes.h"
#include "te/Dialect/Te/Utils/LayoutAlgebra.h"

#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir {
namespace te {
#define GEN_PASS_DEF_TEMATERIALIZELAYOUT
#include "te/Dialect/Te/Transforms/Passes.h.inc"
} // namespace te
} // namespace mlir

using namespace mlir;
using namespace mlir::te;

namespace {

// Layout-algebra ops materialized away by this pass. Their result type already
// carries the concrete shape/stride (folded in InferType).
bool isAlgebraOp(Operation* op)
{
    return isa<CompositionOp, LogicalDivideOp, CoalesceOp, ComplementOp, BlockedProductOp>(op);
}

// Replace one algebra op by te.make_shape + te.make_stride + te.make_layout,
// re-tagging the materialized pattern to NZ/ZN/L0C when classifiable.
//
// A direct IRRewriter walk (rather than the greedy driver) is used so the
// materialized, possibly-unused te.make_layout survives DCE -- matching the
// FoldFrameLayout precedent in this directory.
void materializeOne(IRRewriter& rewriter, Operation* op)
{
    auto layoutTy = dyn_cast<LayoutType>(op->getResult(0).getType());
    if (!layoutTy)
        return;
    LayoutAttr mat = layoutTy.getAttr();

    MLIRContext* ctx = rewriter.getContext();
    LayoutPatternAttr pattern = mat.getPattern();
    if (std::optional<LayoutPattern> tag = classifyFractalPattern(mat))
        pattern = LayoutPatternAttr::get(ctx, *tag);

    Location loc = op->getLoc();
    rewriter.setInsertionPoint(op);
    Value shape = ascir::createOp<MakeShapeOp>(rewriter, loc, ValueRange{}, mat.getShape());
    Value stride = ascir::createOp<MakeStrideOp>(rewriter, loc, ValueRange{}, mat.getStride());
    Value layout = ascir::createOp<MakeLayoutOp>(rewriter, loc, shape, stride, pattern, mat.getTrait());
    rewriter.replaceOp(op, layout);
}

// Re-tagging an algebra result's pattern (ND -> NZ/ZN/L0C) changes its !te.layout type, so
// every downstream te InferType consumer (te.make_tensor -> te.slice -> ...) that captured the
// pre-materialization type must be refreshed, or its declared result type would no longer match
// what InferType derives from the new operand. Re-infer te ops to a fixpoint; only make_tensor /
// slice actually move (their type embeds the layout), everything else is stable.
void refreshTeInferredTypes(Operation* root)
{
    bool changed = true;
    while (changed) {
        changed = false;
        root->walk([&](Operation* op) {
            if (op->getName().getDialectNamespace() != "te")
                return;
            auto iface = dyn_cast<InferTypeOpInterface>(op);
            if (!iface)
                return;
            SmallVector<Type> inferred;
            if (failed(iface.inferReturnTypes(
                    op->getContext(), op->getLoc(), op->getOperands(), op->getAttrDictionary(),
                    op->getPropertiesStorage(), op->getRegions(), inferred)))
                return;
            if (inferred.size() != op->getNumResults())
                return;
            for (auto [res, ty] : llvm::zip(op->getResults(), inferred)) {
                if (res.getType() != ty) {
                    res.setType(ty);
                    changed = true;
                }
            }
        });
    }
}

struct TeMaterializeLayoutPass : public mlir::te::impl::TeMaterializeLayoutBase<TeMaterializeLayoutPass> {
    void runOnOperation() override
    {
        SmallVector<Operation*> ops;
        getOperation()->walk([&](Operation* op) {
            if (isAlgebraOp(op))
                ops.push_back(op);
        });
        IRRewriter rewriter(&getContext());
        for (Operation* op : ops)
            materializeOne(rewriter, op);
        if (!ops.empty())
            refreshTeInferredTypes(getOperation());
    }
};

} // namespace

std::unique_ptr<Pass> mlir::te::createTeMaterializeLayoutPass() { return std::make_unique<TeMaterializeLayoutPass>(); }
