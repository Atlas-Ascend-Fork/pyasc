/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "asctile/Dialect/AscVF2/IR/AscVF2.h"
#include "asctile/Dialect/AscVF2/Transforms/Passes.h"
#include "asctile/Dialect/AscVF2/Utils/Utils.h"

#include "ascir/Support/MLIRCompat.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace mlir {
namespace ascvf2 {
#define GEN_PASS_DEF_MERGEINTOTRANSFER
#include "asctile/Dialect/AscVF2/Transforms/Passes.h.inc"
} // namespace ascvf2
} // namespace mlir

using namespace mlir;

namespace {

struct MergeBroadcastIntoTransfer : public OpRewritePattern<vector::BroadcastOp> {
    using OpRewritePattern<vector::BroadcastOp>::OpRewritePattern;

    LogicalResult matchAndRewrite(vector::BroadcastOp op, PatternRewriter& rewriter) const override
    {
        auto read = op.getSource().getDefiningOp<vector::TransferReadOp>();
        if (!read || read->getNextNode() != op)
            return failure();
        if (!op.getSource().hasOneUse())
            return failure();
        if (read.getMask() || read.hasOutOfBoundsDim())
            return failure();

        auto sourceType = dyn_cast<VectorType>(op.getSource().getType());
        auto resultType = op.getResultVectorType();
        if (!sourceType || sourceType.getRank() != 1 || sourceType.getDimSize(0) != 1 || resultType.getRank() != 1 ||
            resultType.getScalableDims()[0] || sourceType.getElementType() != resultType.getElementType())
            return failure();

        FailureOr<unsigned> vectorWidth = ascvf2::getVFVectorWidth(op, resultType.getElementType());
        if (failed(vectorWidth) || resultType.getDimSize(0) <= 1 || resultType.getDimSize(0) > *vectorWidth)
            return failure();

        AffineMap broadcastMap = AffineMap::get(
            cast<ShapedType>(ascvf2::getTransferBase(read).getType()).getRank(), 0,
            getAffineConstantExpr(0, op.getContext()), op.getContext());
        rewriter.replaceOpWithNewOp<vector::TransferReadOp>(
            op, resultType, ascvf2::getTransferBase(read), read.getIndices(), AffineMapAttr::get(broadcastMap),
            read.getPadding(), Value(), rewriter.getBoolArrayAttr({true}));
        if (read->use_empty())
            rewriter.eraseOp(read);
        return success();
    }
};

// Widening casts need an unpacking load, narrowing casts need a packing store.
int getCastLayoutRatio(ascvf2::CastOp castOp)
{
    Type srcType = cast<VectorType>(castOp.getOperand().getType()).getElementType();
    Type dstType = cast<VectorType>(castOp.getResult().getType()).getElementType();
    FailureOr<unsigned> srcSize = ascvf2::getElementSizeInBytes(srcType);
    FailureOr<unsigned> dstSize = ascvf2::getElementSizeInBytes(dstType);
    if (failed(srcSize) || failed(dstSize))
        return 0;
    if (*srcSize <= 2 && *dstSize == 2 * *srcSize)
        return 2;
    if (*dstSize <= 2 && *srcSize == 2 * *dstSize)
        return -2;
    return 0;
}

bool hasMatchingSlotSize(ascvf2::CastOp lhs, ascvf2::CastOp rhs)
{
    FailureOr<unsigned> lhsSize = ascvf2::getCastSlotSize(lhs);
    FailureOr<unsigned> rhsSize = ascvf2::getCastSlotSize(rhs);
    return succeeded(lhsSize) && succeeded(rhsSize) && *lhsSize == *rhsSize;
}

LogicalResult annotateCastTransfers(func::FuncOp func)
{
    MLIRContext* context = func.getContext();
    auto castResult = func.walk([&](ascvf2::CastOp castOp) -> WalkResult {
        int ratio = getCastLayoutRatio(castOp);
        if (ratio == 0)
            return WalkResult::advance();
        if (ratio > 0) {
            if (auto read = castOp.getOperand().getDefiningOp<vector::TransferReadOp>()) {
                if (read.getPermutationMap().isMinorIdentity())
                    read->setAttr(ascvf2::loadUnpackAttr, UnitAttr::get(context));
                return WalkResult::advance();
            }
            Operation* producer = castOp.getOperand().getDefiningOp();
            if (auto maskOp = dyn_cast_if_present<vector::MaskOp>(producer))
                producer = ascvf2::getMaskedOperation(maskOp);
            if (isa_and_nonnull<vector::BroadcastOp>(producer))
                return WalkResult::advance();
            auto castProducer = dyn_cast_if_present<ascvf2::CastOp>(producer);
            if (castProducer && hasMatchingSlotSize(castOp, castProducer))
                return WalkResult::advance();
            castOp.emitError("widening cast requires an unpacking load or a producer with a matching register layout");
            return WalkResult::interrupt();
        }
        Value result = castOp.getResult();
        if (auto maskOp = dyn_cast_if_present<vector::MaskOp>(castOp->getParentOp()))
            result = maskOp->getResult(0);
        for (Operation* user : result.getUsers()) {
            if (isa<vector::TransferWriteOp>(user)) {
                user->setAttr(ascvf2::storePackAttr, UnitAttr::get(context));
                continue;
            }
            auto consumer = dyn_cast<ascvf2::CastOp>(user);
            if (consumer && hasMatchingSlotSize(castOp, consumer))
                continue;
            castOp.emitError("narrowing cast requires packing stores or users with a matching register layout");
            return WalkResult::interrupt();
        }
        return WalkResult::advance();
    });
    if (castResult.wasInterrupted())
        return failure();

    auto readResult = func.walk([&](vector::TransferReadOp read) -> WalkResult {
        if (!read->hasAttr(ascvf2::loadUnpackAttr))
            return WalkResult::advance();
        for (Operation* user : read->getUsers()) {
            auto castOp = dyn_cast<ascvf2::CastOp>(user);
            if (castOp && castOp.getOperand() == read.getResult() && getCastLayoutRatio(castOp) > 0)
                continue;
            read.emitError("load has consumers with incompatible register layouts");
            return WalkResult::interrupt();
        }
        return WalkResult::advance();
    });
    return failure(readResult.wasInterrupted());
}

struct MergeIntoTransferPass : public ascvf2::impl::MergeIntoTransferBase<MergeIntoTransferPass> {
    void runOnOperation() override
    {
        func::FuncOp func = getOperation();
        if (!func->getAttr(ascvf2::vectorFuncAttr))
            return;

        RewritePatternSet patterns(&getContext());
        patterns.add<MergeBroadcastIntoTransfer>(&getContext());
        if (failed(ascir::applyPatternsAndFoldGreedily(func, std::move(patterns)))) {
            signalPassFailure();
            return;
        }
        if (failed(annotateCastTransfers(func)))
            signalPassFailure();
    }
};

} // namespace

std::unique_ptr<Pass> mlir::ascvf2::createMergeIntoTransferPass() { return std::make_unique<MergeIntoTransferPass>(); }
