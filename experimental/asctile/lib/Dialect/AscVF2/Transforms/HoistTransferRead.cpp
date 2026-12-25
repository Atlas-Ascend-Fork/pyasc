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

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"

namespace mlir {
namespace ascvf2 {
#define GEN_PASS_DEF_HOISTTRANSFERREAD
#include "asctile/Dialect/AscVF2/Transforms/Passes.h.inc"
} // namespace ascvf2
} // namespace mlir

using namespace mlir;

namespace {

bool isDefinedOutsideLoop(Value value, affine::AffineForOp loopOp)
{
    Operation* definingOperation = value.getDefiningOp();
    if (!definingOperation) {
        auto argument = cast<BlockArgument>(value);
        definingOperation = argument.getOwner()->getParentOp();
    }
    return !loopOp->isAncestor(definingOperation);
}

bool canHoist(vector::TransferReadOp readOp, affine::AffineForOp loopOp)
{
    if (!llvm::all_of(readOp.getOperands(), [&](Value operand) { return isDefinedOutsideLoop(operand, loopOp); }))
        return false;
    std::optional<Value> readRoot = ascvf2::resolveTensorAliasRoot(readOp.getBase());
    if (!readRoot)
        return false;
    auto result = loopOp->walk([&](vector::TransferWriteOp writeOp) {
        auto writeRoot = ascvf2::resolveTensorAliasRoot(writeOp.getBase());
        if (!writeRoot || *writeRoot == *readRoot)
            return WalkResult::interrupt();
        return WalkResult::advance();
    });
    return !result.wasInterrupted();
}

void hoistTransferReads(affine::AffineForOp forOp)
{
    for (Operation& operation : llvm::make_early_inc_range(forOp.getBody()->without_terminator())) {
        auto readOp = dyn_cast<vector::TransferReadOp>(operation);
        if (!readOp || !canHoist(readOp, forOp))
            continue;
        readOp->moveBefore(forOp);
    }
}

struct HoistTransferReadPass : public ascvf2::impl::HoistTransferReadBase<HoistTransferReadPass> {
    void runOnOperation() override
    {
        func::FuncOp func = getOperation();
        if (!func->getAttr(ascvf2::vectorFuncAttr))
            return;
        func->walk(hoistTransferReads);
    }
};

} // namespace

std::unique_ptr<Pass> mlir::ascvf2::createHoistTransferReadPass() { return std::make_unique<HoistTransferReadPass>(); }
