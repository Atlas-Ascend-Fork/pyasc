/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ascir/Dialect/EmitAsc/IR/EmitAsc.h"
#include "te/Dialect/Te/Transforms/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/EmitC/IR/EmitC.h"
#include "mlir/IR/Block.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <optional>

namespace mlir::te {
#define GEN_PASS_DEF_TEREMOVEREDUNDANTSYNC
#include "te/Dialect/Te/Transforms/Passes.h.inc"
} // namespace mlir::te

using namespace mlir;

namespace {

struct WaitInfo {
    emitasc::CallOpaqueOp call;
    bool isPipeSync = false;
    bool isFullFence = false;
    StringRef pipe;
};

StringRef pipeSelector(Value value)
{
    auto constant = value.getDefiningOp<emitc::ConstantOp>();
    if (!constant)
        return {};
    auto type = dyn_cast<emitc::OpaqueType>(constant.getResult().getType());
    if (!type || type.getValue() != "pipe_t")
        return {};
    auto attr = dyn_cast<emitc::OpaqueAttr>(constant.getValue());
    return attr ? attr.getValue() : StringRef();
}

std::optional<WaitInfo> classifyWait(Operation* operation)
{
    auto call = dyn_cast<emitasc::CallOpaqueOp>(operation);
    if (!call || call.getTemplateArgs() || call->getNumResults() != 0)
        return std::nullopt;
    StringRef callee = call.getCallee();
    if (callee == "sync_pipe" && call->getNumOperands() == 1) {
        StringRef selector = pipeSelector(call->getOperand(0));
        if (selector.empty())
            return std::nullopt;
        return WaitInfo{call, true, selector == "pipe_t::PIPE_ALL", selector};
    }
    static constexpr StringLiteral tokenWaits[] = {"PyAscTeWaitTokenMTE1", "PyAscTeWaitTokenMTE2",
                                                   "PyAscTeWaitTokenMTE3", "PyAscTeWaitTokenFIX",
                                                   "PyAscTeWaitTokenCUBE", "PyAscTeWaitTokenV"};
    // Today's token is only a resource marker. Its wait is a resource-wide
    // pipeline wait, not an independent hardware event with payload or state.
    if (call->getNumOperands() == 1 && llvm::is_contained(tokenWaits, callee))
        return WaitInfo{call, false, false, {}};
    return std::nullopt;
}

void optimizeBlock(Block* block, SmallVectorImpl<Operation*>& erased)
{
    SmallVector<WaitInfo> waits;
    for (Operation& operation : block->getOperations()) {
        if (isa<arith::ConstantOp, emitc::ConstantOp>(operation))
            continue;
        std::optional<WaitInfo> current = classifyWait(&operation);
        if (!current) {
            // Constructors, unknown calls, hardware actions, and terminators all
            // break the proof. Do not infer pipeline behavior from their names.
            waits.clear();
            continue;
        }
        if (current->isFullFence) {
            // With no intervening work, this full fence waits for everything the
            // earlier waits covered, including resource-wide token waits.
            for (const WaitInfo& previous : waits)
                erased.push_back(previous.call);
            waits.clear();
            waits.push_back(*current);
            continue;
        }
        if (llvm::any_of(waits, [](const WaitInfo& previous) { return previous.isFullFence; })) {
            // No work has been issued since the full fence, so this wait cannot
            // observe a new completion and is already covered.
            erased.push_back(current->call);
            continue;
        }
        if (current->isPipeSync) {
            for (WaitInfo& previous : waits) {
                if (previous.isPipeSync && previous.pipe == current->pipe)
                    erased.push_back(previous.call);
            }
            llvm::erase_if(
                waits, [&](const WaitInfo& previous) { return previous.isPipeSync && previous.pipe == current->pipe; });
        }
        waits.push_back(*current);
    }
}

struct TeRemoveRedundantSyncPass : public te::impl::TeRemoveRedundantSyncBase<TeRemoveRedundantSyncPass> {
    void runOnOperation() override
    {
        SmallVector<Operation*> erased;
        getOperation()->walk([&](Block* block) { optimizeBlock(block, erased); });
        for (Operation* operation : erased)
            operation->erase();
    }
};

} // namespace

std::unique_ptr<Pass> mlir::te::createTeRemoveRedundantSyncPass()
{
    return std::make_unique<TeRemoveRedundantSyncPass>();
}
