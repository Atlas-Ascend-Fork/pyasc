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

#include "ascir/Dialect/Asc/IR/Asc.h"
#include "ascir/Dialect/Asc/Utils/Utils.h"
#include "ascir/Dialect/Utils/Utils.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "llvm/ADT/STLExtras.h"

#include <deque>
#include <set>

namespace mlir {
namespace ascvf2 {
#define GEN_PASS_DEF_ERASEBARRIER2
#include "asctile/Dialect/AscVF2/Transforms/Passes.h.inc"
} // namespace ascvf2
} // namespace mlir

using namespace mlir;

namespace {

Value resolveTensorRoot(Value value)
{
    std::optional<Value> root = ascvf2::resolveTensorAliasRoot(value);
    return root ? *root : value;
}

template <typename T>
std::set<T> setDiff(const std::set<T>& setA, const std::set<T>& setB)
{
    std::set<T> result;
    std::set_difference(setA.begin(), setA.end(), setB.begin(), setB.end(), std::inserter(result, result.begin()));
    return result;
}

struct EraseBarrierPass : public ascvf2::impl::EraseBarrier2Base<EraseBarrierPass> {
    void runOnOperation() override
    {
        func::FuncOp funcOp = getOperation();
        if (!funcOp->getAttr(ascvf2::vectorFuncAttr))
            return;

        ValueMap<std::deque<Operation*>> useTensors;
        SmallVector<Operation*> ops;
        funcOp->walk([&](Operation* operation) {
            if (auto readOp = dyn_cast<vector::TransferReadOp>(operation)) {
                useTensors[resolveTensorRoot(readOp.getBase())].push_back(readOp);
            }
            if (auto writeOp = dyn_cast<vector::TransferWriteOp>(operation)) {
                useTensors[resolveTensorRoot(writeOp.getBase())].push_back(writeOp);
            }
            if (auto barrierOp = dyn_cast<ascvf2::BarrierOp>(operation)) {
                ops.push_back(barrierOp);
            }
        });
        for (auto& [tensor, uses] : useTensors) {
            while (!uses.empty() && isa<vector::TransferReadOp>(uses.front()))
                uses.pop_front();
            while (!uses.empty() && isa<vector::TransferWriteOp>(uses.back()))
                uses.pop_back();
            llvm::copy(uses, std::back_inserter(ops));
        }
        DominanceInfo di;
        std::set<Operation*> activeStores, intersectedStores;
        ascvf2::BarrierOp activeBarrier = nullptr;
        llvm::sort(ops, [&](Operation* lhs, Operation* rhs) { return ascendc::opPrecedes(lhs, rhs, di); });
        for (auto* op : ops) {
            if (isa<vector::TransferReadOp>(op)) {
                auto diff = setDiff<Operation*>(activeStores, intersectedStores);
                if (!diff.empty()) {
                    op->emitWarning("before op absent LocalMemBar");
                }
                intersectedStores.clear();
                activeBarrier = nullptr;
                activeStores.clear();
            }
            if (isa<vector::TransferWriteOp>(op)) {
                activeStores.insert(op);
            }
            if (auto barrierOp = dyn_cast<ascvf2::BarrierOp>(op)) {
                // greedily choose the last available barrier
                if (activeBarrier) {
                    activeBarrier.erase();
                    activeBarrier = nullptr;
                }
                if (activeStores.empty()) {
                    barrierOp.erase();
                } else {
                    activeBarrier = barrierOp;
                    intersectedStores = activeStores;
                }
            }
        }
    }
};

} // namespace

std::unique_ptr<Pass> mlir::ascvf2::createEraseBarrierPass() { return std::make_unique<EraseBarrierPass>(); }
