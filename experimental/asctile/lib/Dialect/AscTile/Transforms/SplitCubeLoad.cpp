/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "asctile/Dialect/AscTile/IR/AscTile.h"
#include "asctile/Dialect/AscTile/Transforms/Passes.h"
#include "asctile/Dialect/AscTile/Utils/Attributes.h"

#include "ascir/Support/MLIRCompat.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"

namespace mlir {
namespace asctile {
#define GEN_PASS_DEF_SPLITCUBELOAD
#include "asctile/Dialect/AscTile/Transforms/Passes.h.inc"
} // namespace asctile
} // namespace mlir

using namespace mlir;
using namespace mlir::asctile;

namespace {

struct ConvertLoadGMToL0 : OpRewritePattern<asctile::LoadOp> {
    using OpRewritePattern::OpRewritePattern;

    LogicalResult matchAndRewrite(asctile::LoadOp op, PatternRewriter& rewriter) const override
    {
        auto opType = op.getType();
        auto tileLoc = opType.getLoc();
        if (tileLoc != TensorLocation::L0A && tileLoc != TensorLocation::L0B && tileLoc != TensorLocation::BT) {
            return failure();
        }
        auto l1Type = LocalTensorType::get(opType.getShape(), opType.getElementType(), TensorLocation::L1);
        Value l1Tile = rewriter.create<asctile::LoadOp>(
            op.getLoc(), l1Type, op.getBase(), op.getOffsets(), op.getPadValue(), op.getRealShape());
        if (tileLoc == TensorLocation::BT)
            l1Tile.getDefiningOp()->setAttr(attr::isBias, rewriter.getUnitAttr());
        Value zero = rewriter.create<arith::ConstantOp>(op.getLoc(), rewriter.getI32IntegerAttr(0));
        SmallVector<Value> offsets(opType.getShape().size(), zero);
        rewriter.replaceOpWithNewOp<asctile::CopyOp>(op, op.getType(), l1Tile, offsets, DistribModeAttr{});
        return success();
    }
};

LogicalResult collectConsumerCopies(Value root, SmallVectorImpl<asctile::CopyOp>& copies)
{
    SmallVector<Value> worklist = {root};
    DenseSet<Value> visited;
    while (!worklist.empty()) {
        Value cur = worklist.pop_back_val();
        if (!visited.insert(cur).second)
            continue;
        for (auto& use : cur.getUses()) {
            Operation* user = use.getOwner();
            if (auto copyOp = dyn_cast<asctile::CopyOp>(user)) {
                copies.push_back(copyOp);
            } else if (auto transposeOp = dyn_cast<asctile::TransposeOp>(user)) {
                worklist.push_back(transposeOp.getResult());
            } else if (auto forOp = dyn_cast<scf::ForOp>(user)) {
                auto iterArg = forOp.getTiedLoopRegionIterArg(&use);
                if (!iterArg) {
                    user->emitError() << "L1 tensor used by scf.for must be an init argument.";
                    return failure();
                }
                worklist.push_back(iterArg);
            } else if (auto yieldOp = dyn_cast<scf::YieldOp>(user)) {
                auto forOp = dyn_cast<scf::ForOp>(yieldOp->getParentOp());
                if (!forOp) {
                    yieldOp->emitError() << "L1 tensor is yielded outside of a scf.for loop.";
                    return failure();
                }
                unsigned idx = use.getOperandNumber();
                if (idx >= forOp.getRegionIterArgs().size()) {
                    yieldOp->emitError() << "Unexpected scf.yield operand for L1 tensor.";
                    return failure();
                }
                worklist.push_back(forOp.getRegionIterArgs()[idx]);
            } else {
                user->emitError()
                    << "L1 tensor is expected to be used for copy, transpose or loop-carried copies only.";
                return failure();
            }
        }
    }
    return success();
}

struct MarkTileOperandInMmad : OpRewritePattern<asctile::LoadOp> {
    using OpRewritePattern::OpRewritePattern;

    LogicalResult matchAndRewrite(asctile::LoadOp op, PatternRewriter& rewriter) const override
    {
        auto opType = op.getType();
        auto tileLoc = opType.getLoc();
        if (opType.getLoc() != TensorLocation::L1 || op->use_empty() || op->hasAttr(attr::isMatrixA)) {
            return failure();
        }

        SmallVector<asctile::CopyOp> copies;
        if (failed(collectConsumerCopies(op.getResult(), copies))) {
            return failure();
        }
        if (copies.empty()) {
            return failure();
        }
        std::optional<bool> isTensorA;
        for (asctile::CopyOp& copyOp : copies) {
            auto l0TileLoc = copyOp.getType().getLoc();
            if (l0TileLoc != TensorLocation::L0A && l0TileLoc != TensorLocation::L0B &&
                l0TileLoc != TensorLocation::BT) {
                auto diag = op.emitError() << "L1 tensor copy to L0A/L0B/BT location is expected only.";
                diag.attachNote(copyOp->getLoc()) << "used here unexpectedly";
                return failure();
            }
            if (!isTensorA.has_value()) {
                isTensorA = l0TileLoc == TensorLocation::L0A;
            } else if (isTensorA.value() != (l0TileLoc == TensorLocation::L0A)) {
                auto diag = op.emitError()
                            << "The same L1 tensor should be copied only to tiles in same L0A/L0B location.";
                diag.attachNote(copyOp->getLoc()) << "copied here unexpectedly";
                return failure();
            }
        }
        if (isTensorA.value()) {
            rewriter.modifyOpInPlace(op, [&]() { op->setAttr(attr::isMatrixA, rewriter.getUnitAttr()); });
            return success();
        }

        return failure();
    }
};

struct SplitCubeLoadPass : public asctile::impl::SplitCubeLoadBase<SplitCubeLoadPass> {
    void runOnOperation() override
    {
        func::FuncOp funcOp = getOperation();
        MLIRContext* context = &getContext();
        RewritePatternSet patterns(context);
        patterns.insert<ConvertLoadGMToL0, MarkTileOperandInMmad>(context);
        if (ascir::applyPatternsAndFoldGreedily(funcOp, std::move(patterns)).failed())
            signalPassFailure();
    }
};

} // namespace

std::unique_ptr<Pass> mlir::asctile::createSplitCubeLoadPass() { return std::make_unique<SplitCubeLoadPass>(); }
