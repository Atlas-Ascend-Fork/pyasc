/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "asctile/Conversion/LowerToAsc/Passes.h"

#include "ascir/Dialect/Asc/IR/Asc.h"
#include "ascir/Support/MLIRCompat.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace mlir {
namespace asclower {
#define GEN_PASS_DEF_REALIZECONVERSIONCAST
#include "asctile/Conversion/LowerToAsc/Passes.h.inc"
} // namespace asclower
} // namespace mlir

using namespace mlir;
using namespace mlir::asclower;

namespace {

struct FoldCastChain : public OpRewritePattern<UnrealizedConversionCastOp> {
    using OpRewritePattern::OpRewritePattern;

    static Value riseToCast(Value value)
    {
        Operation* op = value.getDefiningOp();
        if (!isa_and_present<UnrealizedConversionCastOp, ascendc::LocalTensorReinterpretCastOp>(op))
            return {};
        if (op->getNumOperands() != 1 || op->getNumResults() != 1)
            return {};
        return op->getOperand(0);
    }

    LogicalResult matchAndRewrite(UnrealizedConversionCastOp op, PatternRewriter& rewriter) const override
    {
        if (op->getNumOperands() != 1 || op->getNumResults() != 1)
            return failure();
        Value input = op.getOperand(0);
        while (auto operand = riseToCast(input)) {
            input = operand;
        }
        if (input == op.getOperand(0))
            return failure();
        rewriter.replaceOpWithNewOp<UnrealizedConversionCastOp>(op, op.getType(0), input);
        return success();
    }
};

struct RealizeReinterpretCast : public OpRewritePattern<UnrealizedConversionCastOp> {
    using OpRewritePattern::OpRewritePattern;

    LogicalResult matchAndRewrite(UnrealizedConversionCastOp op, PatternRewriter& rewriter) const override
    {
        if (op->getNumOperands() != 1 || op->getNumResults() != 1)
            return failure();
        Value input = op.getOperand(0);
        if (isa_and_present<UnrealizedConversionCastOp, ascendc::LocalTensorReinterpretCastOp>(input.getDefiningOp()))
            return failure(); // handle in FoldCastChain
        Type result = op.getType(0);
        if (!isa<ascendc::LocalTensorType>(input.getType()) || !isa<ascendc::LocalTensorType>(result))
            return failure();
        rewriter.replaceOpWithNewOp<ascendc::LocalTensorReinterpretCastOp>(op, result, input);
        return success();
    }
};

struct RealizeConversionCastPass : public asclower::impl::RealizeConversionCastBase<RealizeConversionCastPass> {
    void runOnOperation() override
    {
        func::FuncOp funcOp = getOperation();
        MLIRContext* context = &getContext();
        RewritePatternSet patterns(context);
        patterns.insert<FoldCastChain, RealizeReinterpretCast>(context);
        if (ascir::applyPatternsAndFoldGreedily(funcOp, std::move(patterns)).failed())
            signalPassFailure();
    }
};

} // namespace

std::unique_ptr<Pass> mlir::asclower::createRealizeConversionCastPass()
{
    return std::make_unique<RealizeConversionCastPass>();
}
