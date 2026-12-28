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
#include "ascir/Dialect/Asc/IR/Asc.h"
#include "ascir/Dialect/Asc/Transforms/Passes.h"
#include "ascir/Dialect/Asc/Utils/Attributes.h"
#include "ascir/Dialect/Asc/Utils/Constants.h"
#include "ascir/Dialect/Asc/Utils/Utils.h"
#include "ascir/Dialect/Utils/ConstantOpBuilder.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"

namespace mlir {
namespace ascendc {
#define GEN_PASS_DEF_INPUTOUTPUTTENSOR
#include "ascir/Dialect/Asc/Transforms/Passes.h.inc"
} // namespace ascendc
} // namespace mlir

using namespace mlir;

namespace {

using TensorOp = ascendc::LocalTensorAutoOp;

int getCopyCount(ascendc::BaseTensorType type)
{
    size_t byteSize = llvm::alignTo<ascendc::ubBlockSize>(getTypeSize(type));
    return static_cast<int>(byteSize / ascendc::getElementTypeSize(type));
}

template <typename ControlFlowOp>
void createResultDataCopy(ControlFlowOp op)
{
    for (auto& use : op->getUses()) {
        auto copyOp = dyn_cast<ascendc::DataCopyOp>(use.getOwner());
        if (!copyOp || !copyOp.isLocalToGlobal())
            return;
        OpBuilder builder(op);
        ascir::ConstantOpBuilder consts(builder);
        auto type = cast<ascendc::BaseTensorType>(use.get().getType());
        auto dst =
            ascir::createOp<TensorOp>(builder, op->getLoc(), type, /*input*/ false, /*output*/ true, ValueRange{});
        builder.setInsertionPointAfter(op);
        Value calCount = consts.i64(getCopyCount(type));
        auto extraOp = ascir::createOp<ascendc::DataCopyL2Op>(builder, op->getLoc(), dst, use.get(), calCount);
        extraOp.setDirection(ascendc::TPosition::VECCALC, ascendc::TPosition::VECCALC);
        copyOp.setSrc(dst);
    }
}

template <typename ControlFlowOp>
void createDataCopyIfNeeded(ControlFlowOp op)
{
    createResultDataCopy(op);
}

void collectAllocationRoots(Value val, SmallVectorImpl<TensorOp>& roots, DenseSet<Value>& visited)
{
    if (!val || !visited.insert(val).second)
        return;
    if (auto blockArg = dyn_cast<BlockArgument>(val)) {
        if (auto parentFor = dyn_cast<scf::ForOp>(blockArg.getOwner()->getParentOp())) {
            unsigned initIdx = blockArg.getArgNumber() - parentFor.getNumInductionVars();
            if (initIdx < parentFor.getInitArgs().size())
                collectAllocationRoots(parentFor.getInitArgs()[initIdx], roots, visited);
        }
        return;
    }
    Operation* defOp = val.getDefiningOp();
    if (!defOp)
        return;
    if (auto op = dyn_cast<TensorOp>(defOp)) {
        if (!llvm::is_contained(roots, op))
            roots.push_back(op);
        return;
    }
    if (auto op = dyn_cast<ascendc::LocalTensorReinterpretCastOp>(defOp)) {
        collectAllocationRoots(op.getIn(), roots, visited);
        return;
    }
    if (auto op = dyn_cast<ascendc::LocalTensorSubIndexOp>(defOp)) {
        collectAllocationRoots(op.getTensor(), roots, visited);
        return;
    }
    if (auto selectOp = dyn_cast<arith::SelectOp>(defOp)) {
        collectAllocationRoots(selectOp.getTrueValue(), roots, visited);
        collectAllocationRoots(selectOp.getFalseValue(), roots, visited);
        return;
    }
    auto result = dyn_cast<OpResult>(val);
    if (!result)
        return;
    unsigned idx = result.getResultNumber();
    if (auto aiv = dyn_cast<ascendc::IfAIVOp>(defOp)) {
        collectAllocationRoots(aiv.getBody()->getTerminator()->getOperand(idx), roots, visited);
        return;
    }
    if (auto aic = dyn_cast<ascendc::IfAICOp>(defOp)) {
        collectAllocationRoots(aic.getBody()->getTerminator()->getOperand(idx), roots, visited);
        return;
    }
    if (auto ifOp = dyn_cast<scf::IfOp>(defOp)) {
        collectAllocationRoots(ifOp.thenYield().getOperand(idx), roots, visited);
        if (ifOp.elseBlock())
            collectAllocationRoots(ifOp.elseYield().getOperand(idx), roots, visited);
        return;
    }
    if (auto innerFor = dyn_cast<scf::ForOp>(defOp)) {
        collectAllocationRoots(innerFor.getInitArgs()[idx], roots, visited);
        auto yieldOp = cast<scf::YieldOp>(innerFor.getBody()->getTerminator());
        collectAllocationRoots(yieldOp.getOperand(idx), roots, visited);
    }
}

bool writesToAnyRoot(Operation* op, ArrayRef<TensorOp> roots)
{
    auto dstOp = dyn_cast<ascendc::OpWithDst>(op);
    if (!dstOp)
        return false;
    return llvm::any_of(dstOp.getDstTensors(), [&](Value dst) {
        SmallVector<TensorOp, 2> dstRoots;
        DenseSet<Value> visited;
        collectAllocationRoots(dst, dstRoots, visited);
        return llvm::any_of(dstRoots, [&](TensorOp dstRoot) { return llvm::is_contained(roots, dstRoot); });
    });
}

void collectTensorReaders(Value val, SmallVectorImpl<Operation*>& readers)
{
    for (Operation* user : val.getUsers()) {
        if (isa<ascendc::LocalTensorSubIndexOp, ascendc::LocalTensorReinterpretCastOp>(user)) {
            collectTensorReaders(user->getResult(0), readers);
        } else if (!llvm::is_contained(readers, user)) {
            readers.push_back(user);
        }
    }
}

bool canWritePrecedeReadInIter(Operation* writeOp, Operation* readOp, scf::ForOp forOp, DominanceInfo& di)
{
    if (writeOp == readOp || !forOp->isProperAncestor(readOp))
        return false;
    for (Operation* parent = writeOp->getParentOp(); parent && parent != forOp.getOperation();
         parent = parent->getParentOp()) {
        if (isa<scf::ForOp, scf::WhileOp>(parent) && parent->isProperAncestor(readOp))
            return true;
    }
    Block* domBlock = di.findNearestCommonDominator(writeOp->getBlock(), readOp->getBlock());
    if (!domBlock)
        return false;
    Operation* writeAnc = domBlock->findAncestorOpInBlock(*writeOp);
    Operation* readAnc = domBlock->findAncestorOpInBlock(*readOp);
    if (!writeAnc || !readAnc)
        return false;
    if (writeAnc != readAnc)
        return writeAnc->isBeforeInBlock(readAnc);
    if (writeOp->isAncestor(readOp))
        return true;
    if (readOp->isAncestor(writeOp) || isa<scf::IfOp>(writeAnc))
        return false;
    return ascendc::opPrecedes(writeOp, readOp, di);
}

template <>
void createDataCopyIfNeeded(scf::ForOp forOp)
{
    createResultDataCopy(forOp);

    auto isUBTensor = [](Value val) {
        // Resolve through control-flow results, reinterpret_cast, subindex and outer loop iter args.
        SmallVector<TensorOp, 4> roots;
        DenseSet<Value> visited;
        collectAllocationRoots(val, roots, visited);
        return llvm::any_of(roots, [](TensorOp tensor) {
            auto argPos = tensor.getPosition();
            return argPos == ascendc::TPosition::VECCALC || argPos == ascendc::TPosition::VECIN ||
                   argPos == ascendc::TPosition::VECOUT;
        });
    };

    DominanceInfo di(forOp->template getParentOfType<func::FuncOp>());

    SmallVector<OpOperand*, 4> operandsForCopy;
    for (auto& operand : forOp.getInitArgsMutable()) {
        Value operandVal = operand.get();
        if (!isUBTensor(operandVal))
            continue;
        // Iter args re-assignment at yield may be emitted into shallow copy of local tensor objects as well.
        // Make a deep copy of yielded arg buffer before yield if corresponding iter arg is used after yielded value
        // definition to prevent data corruption of iter arg buffer through writes into yielded buffer.
        BlockArgument iterArg = forOp.getTiedLoopRegionIterArg(&operand);
        OpOperand* yieldOperand = forOp.getTiedLoopYieldedValue(iterArg);
        SmallVector<TensorOp, 4> yieldRoots;
        DenseSet<Value> visited;
        collectAllocationRoots(yieldOperand->get(), yieldRoots, visited);
        if (yieldRoots.empty())
            continue;
        SmallVector<Operation*, 4> tensorWriteOps;
        forOp.getBody()->walk([&](Operation* op) {
            if (writesToAnyRoot(op, yieldRoots))
                tensorWriteOps.push_back(op);
        });
        SmallVector<Operation*, 4> tensorReadOps;
        collectTensorReaders(iterArg, tensorReadOps);
        bool needCopy = llvm::any_of(tensorWriteOps, [&](Operation* tensorWriteOp) {
            return llvm::any_of(tensorReadOps, [&](Operation* tensorReadOp) {
                return canWritePrecedeReadInIter(tensorWriteOp, tensorReadOp, forOp, di);
            });
        });
        if (needCopy)
            operandsForCopy.push_back(yieldOperand);
    }

    for (auto* operand : operandsForCopy) {
        Operation* user = operand->getOwner();
        Location loc = user->getLoc();
        OpBuilder builder(forOp.getBody()->getTerminator());
        ascir::ConstantOpBuilder consts(builder);
        auto type = cast<ascendc::BaseTensorType>(operand->get().getType());
        Value dst = ascir::createOp<TensorOp>(builder, loc, type, /*input*/ false, /*output*/ false, ValueRange{});
        auto ifAIVOp = ascir::createOp<ascendc::IfAIVOp>(builder, loc, TypeRange{}, ValueRange{});
        builder.setInsertionPointToStart(&ifAIVOp.getRegion().emplaceBlock());
        Value calCount = consts.i64(getCopyCount(type));
        auto copyOp = ascir::createOp<ascendc::DataCopyL2Op>(builder, loc, dst, operand->get(), calCount);
        copyOp.setDirection(ascendc::TPosition::VECCALC, ascendc::TPosition::VECCALC);
        ascir::createOp<ascendc::YieldOp>(builder, loc);
        operand->set(dst);
    }
}

TensorOp findTensorOrigin(Value tensor)
{
    auto* defOp = tensor.getDefiningOp();
    if (!defOp)
        return {};
    if (auto op = dyn_cast<TensorOp>(defOp))
        return op;
    if (auto op = dyn_cast<ascendc::LocalTensorReinterpretCastOp>(defOp))
        return findTensorOrigin(op.getIn());
    if (auto op = dyn_cast<ascendc::LocalTensorSubIndexOp>(defOp))
        return findTensorOrigin(op.getTensor());
    return {};
}

void setInOutTensors(func::FuncOp funcOp)
{
    funcOp.walk([](ascendc::DataCopyOp op) {
        auto src = findTensorOrigin(op.getSrc());
        if (src && op.isLocalToGlobal())
            src.setOutput(true);
        auto dst = findTensorOrigin(op.getDst());
        if (dst && op.isGlobalToLocal())
            dst.setInput(true);
        if (!op.isLocalToLocal())
            return;
        if (isa<ascendc::CopyToL0Op, ascendc::FixpipeOp>(*op)) {
            if (src)
                src.setOutput(true);
            if (dst)
                dst.setInput(true);
        }
    });
    funcOp.walk(createDataCopyIfNeeded<scf::ForOp>);
    funcOp.walk(createDataCopyIfNeeded<scf::IfOp>);
    funcOp.walk(createDataCopyIfNeeded<scf::WhileOp>);
}

void fixInOutTensor(func::FuncOp& funcOp)
{
    funcOp.walk([](TensorOp inTensor) {
        if (!inTensor.getInput() || inTensor.getOutput())
            return;
        auto loc = inTensor.getLoc();
        OpBuilder builder(inTensor);
        auto tensorType = inTensor.getResult().getType();
        inTensor.setOutput(false);
        for (auto& use : inTensor->getUses()) {
            auto* owner = use.getOwner();
            auto copyOp = dyn_cast<ascendc::DataCopyOp>(owner);
            if (!copyOp || !copyOp.isLocalToGlobal()) {
                builder.setInsertionPoint(owner);
                return;
            }
            ascir::ConstantOpBuilder consts(builder);
            Value calCount = consts.i64(getCopyCount(tensorType));
            auto outTensor =
                ascir::createOp<TensorOp>(builder, loc, tensorType, /*input*/ false, /*output*/ true, ValueRange{});
            auto extraOp = ascir::createOp<ascendc::DataCopyL2Op>(builder, loc, outTensor, inTensor, calCount);
            extraOp.setDirection(ascendc::TPosition::VECCALC, ascendc::TPosition::VECCALC);
            owner->setOperand(use.getOperandNumber(), outTensor);
        }
    });
}

struct InputOutputTensorPass : public ascendc::impl::InputOutputTensorBase<InputOutputTensorPass> {
    void runOnOperation() override
    {
        func::FuncOp funcOp = getOperation();
        setInOutTensors(funcOp);
        fixInOutTensor(funcOp);
    }
};

} // namespace

std::unique_ptr<Pass> mlir::ascendc::createInputOutputTensorPass() { return std::make_unique<InputOutputTensorPass>(); }
