/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

//===----------------------------------------------------------------------===//
// ReuseTensorAllocation Pass
//===----------------------------------------------------------------------===//
//
// Reduces on-chip memory by reusing freed tensor allocations. Covers VECCALC (UB),
// A1 (L1), A2 (L0A), B2 (L0B), and CO1 (L0C) positions. Reuse is restricted to
// tensors of the same position, since each position maps to a distinct hardware buffer.
//
// Reuse decision:
// 1. Input/output tensor restriction: if both tensors are I/O and both have unroll_iter
//    attributes with different values, they cannot be reused (each iteration loads/stores
//    different data). If either tensor doesn't have unroll_iter, no restriction applies.
// 2. Lifetime overlap: top's endLife must precede bottom's beginLife in program order.
//    Uses opPrecedes with DominanceInfo to correctly handle operations in different blocks.
// 3. Same-op reuse: when top's endLife and bottom's beginLife are the same compute op,
//    hardware reads all inputs before writing the output — safe to share one allocation.
//
// User collection traverses CastOpInterface and LocalTensorSubIndexOp chains to find
// indirect users (ops that use a view of the allocation). View-producing ops themselves
// are skipped during read/write classification.
//
// Loop-carried values (scf.yield in ForOp/WhileOp, scf.condition in WhileOp) are excluded
// from the reuse list — their data persists across all iterations.
//
//===----------------------------------------------------------------------===//

#include "asctile/Dialect/AscVF/IR/AscVF.h"
#include "asctile/Dialect/AscVF2/IR/AscVF2.h"
#include "asctile/Dialect/AscendC/IR/Interfaces.h"
#include "asctile/Dialect/AscendC/Transforms/Passes.h"
#include "asctile/Dialect/AscendC/Utils/Attributes.h"
#include "asctile/Dialect/AscendC/Utils/Utils.h"

#include "ascir/Dialect/Asc/IR/Asc.h"
#include "ascir/Dialect/Asc/Utils/Constants.h"
#include "ascir/Dialect/Asc/Utils/Utils.h"
#include "ascir/Dialect/Utils/Utils.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/MathExtras.h"

#include <unordered_map>
#include <unordered_set>

#define DEBUG_TYPE "ascendc-reuse-tensor-allocation"

namespace mlir {
namespace ascendc {
#define GEN_PASS_DEF_REUSETENSORALLOCATION
#include "asctile/Dialect/AscendC/Transforms/Passes.h.inc"
} // namespace ascendc
} // namespace mlir

using namespace mlir;

namespace {

constexpr const char* const eraseMeAttr = "asc.erase_me";

using TensorOp = ascendc::LocalTensorAutoOp;
using Color = int64_t;
using ColorMap = std::unordered_map<TensorOp, Color, PointerLikeTypeHash<TensorOp>>;
using ColorSet = std::unordered_set<Color>;
using TensorSet = std::unordered_set<TensorOp, PointerLikeTypeHash<TensorOp>>;

class LifetimeInfo {
    TensorOp tensor;
    OpOperand* firstUse = nullptr;
    OpOperand* lastUse = nullptr;
    Operation* beginLifeOp = nullptr;
    Operation* endLifeOp = nullptr;
    DominanceInfo* di;

    // Examples:
    // common uses:
    // {
    //  write(a) <- first use       ┐
    //  ...                         | lifetime
    //  read(a) <- last use         ┘
    // }
    //
    // for-op yield value uses:
    // b = for(...) {             ┐
    //   ...                      |
    //   write(a) <- first use    |
    //   ...                      |
    //   read(a)                  | lifetime (because recursive effect memory)
    //   ...                      |
    //   yield a                  |
    // }                          |
    // ...                        |
    // read(b) <- last use        ┘
    OpOperand* findFirstUse(ArrayRef<OpOperand*> uses) const
    {
        OpOperand* operand = uses.front();
        if (auto forOp = dyn_cast<scf::ForOp>(operand->getOwner())) {
            // A case when a first use of a tensor is setting of yielded value of a for-loop.
            // In this case the tensor leaves from this setting operation till the end of the loop
            // and it's first use was selected as init value for corresponding iteration argument
            // of the loop.
            for (auto* use : uses) {
                Operation* user = use->getOwner();
                auto parentForOp = user->getParentOfType<scf::ForOp>();
                if (parentForOp == forOp && isWriteToAllocation(user, tensor))
                    return use;
            }
        }
        return operand;
    }

    // Examples:
    // simple lifetime:
    // {
    //  write(a) <- first use       ┐
    // ...                          | lifetime
    //  read(a) <- last use         ┘
    // }
    // nested recursive lifetime:
    // write(a) <- first use      ┐
    // for(...) {                 |
    //   read(a) <- last use      | lifetime (because recursive effect memory)
    //   ...                      |
    //   yield                    ┘
    // }
    Operation* findEndLifeOp() const
    {
        if (!getBeginLifeOp() || !lastUse)
            return nullptr;

        auto* lastOp = lastUse->getOwner();
        Block* commonBlock = di->findNearestCommonDominator(getBeginLifeOp()->getBlock(), lastOp->getBlock());

        Operation* lastUseParentOp = nullptr;
        if (auto blockArg = llvm::dyn_cast<BlockArgument>(lastUse->get()))
            lastUseParentOp = blockArg.getOwner()->getParentOp();

        auto process = [&](Operation* op) {
            if (auto forOp = dyn_cast<scf::ForOp>(op)) {
                if (lastUseParentOp != forOp)
                    lastOp = forOp.getBody()->getTerminator();
            } else if (auto whileOp = dyn_cast<scf::WhileOp>(op))
                lastOp = whileOp.getBody()->getTerminator();
        };

        auto* op = lastOp;
        process(op);
        while (op->getBlock() != commonBlock) {
            op = op->getParentOp();
            process(op);
        }
        return lastOp;
    }

    // Special case when current tensor is last used as initial value for a for-loop op
    // and other tensor is used as yielded value in the same for-loop op, i.e. it is a
    // setting value for the loop's iteration argument after first iteration.
    // In this case init value buffer may be reused for yielded value.
    bool isLastUseInitValueFor(const LifetimeInfo& lti) const
    {
        auto blockArg = llvm::dyn_cast<BlockArgument>(lastUse->get());
        bool noUseAfterTheLoop = lastUse->getOwner() == getEndLifeOp();
        bool isOtherTensorYielded = lti.firstUse->getOwner() != lti.getBeginLifeOp();
        return blockArg && noUseAfterTheLoop && isOtherTensorYielded &&
               blockArg.getOwner()->getParentOp() == lti.getBeginLifeOp();
    }

public:
    LifetimeInfo(TensorOp tensorOp, DominanceInfo& dinfo) : tensor(tensorOp), di(&dinfo)
    {
        SmallVector<OpOperand*> uses = collectAllUses(tensor);
        llvm::stable_sort(uses, [&](OpOperand* lhso, OpOperand* rhso) {
            return ascendc::opPrecedes(lhso->getOwner(), rhso->getOwner(), *di);
        });
        llvm::erase_if(uses, [](OpOperand* opnd) {
            return opnd->getOwner()->getParentOfType<ascvf::VFGroupOp>() ||
                   opnd->getOwner()->getParentOfType<ascvf2::VFGroupOp>();
        });
        beginLifeOp = uses.front()->getOwner();
        firstUse = findFirstUse(uses);
        lastUse = uses.back();
        endLifeOp = findEndLifeOp();
    }

    TensorOp getTensorOp() const { return tensor; }
    Operation* getBeginLifeOp() const { return beginLifeOp; }
    Operation* getEndLifeOp() const { return endLifeOp; }

    bool comesAfter(const LifetimeInfo& lti) const
    {
        return ascendc::opPrecedes(lti.getBeginLifeOp(), getBeginLifeOp(), *di);
    }

    bool diesAfter(const LifetimeInfo& lti) const
    {
        return ascendc::opPrecedes(lti.getEndLifeOp(), getEndLifeOp(), *di);
    }

    bool livesAfter(const LifetimeInfo& lti) const
    {
        if (lti.isLastUseInitValueFor(*this))
            return ascendc::opPrecedes(lti.lastUse->getOwner(), firstUse->getOwner(), *di);
        return ascendc::opPrecedes(lti.getEndLifeOp(), getBeginLifeOp(), *di);
    }

    Operation* getEndBorderOp(const LifetimeInfo& lti) const
    {
        if (isLastUseInitValueFor(lti))
            return lastUse->getOwner() == lti.firstUse->getOwner() ? lastUse->getOwner() : nullptr;
        return getEndLifeOp() == lti.getBeginLifeOp() ? getEndLifeOp() : nullptr;
    }

    bool intersect(const LifetimeInfo& lti) const
    {
        return !getEndBorderOp(lti) && !lti.getEndBorderOp(*this) && !livesAfter(lti) && !lti.livesAfter(*this);
    }

    void dump() const
    {
        llvm::dbgs() << "tensor: ";
        getTensorOp()->dump();
        llvm::dbgs() << "beginLife: ";
        if (getBeginLifeOp())
            getBeginLifeOp()->dump();
        else
            llvm::dbgs() << "-";
        llvm::dbgs() << "firstUse: ";
        if (firstUse && firstUse->getOwner())
            firstUse->getOwner()->dump();
        else
            llvm::dbgs() << "-";
        llvm::dbgs() << "lastUse: ";
        if (lastUse && lastUse->getOwner())
            lastUse->getOwner()->dump();
        else
            llvm::dbgs() << "-";
        llvm::dbgs() << "endLife: ";
        if (getEndLifeOp())
            getEndLifeOp()->dump();
        else
            llvm::dbgs() << "-";
    }
};

using TensorLifeTimes = SmallVector<LifetimeInfo>;

// Returns the actual allocation size matching AllocateTensor's sizing rules:
// cube-block-aligned for A1/A2/B2, raw byte size for VECCALC/CO1.
int64_t getAllocationSize(TensorOp op)
{
    auto shapedType = cast<ShapedType>(op.getType());
    auto pos = op.getPosition();
    if (pos == ascendc::TPosition::A1 || pos == ascendc::TPosition::B1 || pos == ascendc::TPosition::A2 ||
        pos == ascendc::TPosition::B2 || pos == ascendc::TPosition::CO1)
        return ascendc::getTypeSizeCubeBlockAlign(shapedType, pos);
    return ascendc::getTypeSize(op.getType());
}

bool isTensorGreaterOrEqual(TensorOp lhs, TensorOp rhs) { return getAllocationSize(lhs) >= getAllocationSize(rhs); }

bool isReusablePosition(ascendc::TPosition pos)
{
    // VECIN, VECOUT also reusable but for the same unroll factor
    return pos == ascendc::TPosition::VECCALC || pos == ascendc::TPosition::A1 || pos == ascendc::TPosition::B1 ||
           pos == ascendc::TPosition::C1 || pos == ascendc::TPosition::A2 || pos == ascendc::TPosition::B2 ||
           pos == ascendc::TPosition::CO1;
}

bool isReusable(TensorOp op) { return isReusablePosition(op.getPosition()) && op.getType().hasStaticShape(); }

TensorSet collectCrossGroupTensors(func::FuncOp funcOp)
{
    TensorSet crossGroup;
    funcOp.walk([&](ascendc::DataCopyOp copyOp) {
        auto direction = copyOp.getDirection();
        if (!direction)
            return;
        auto [src, dst] = *direction;
        bool isUBToL1 =
            src == ascendc::TPosition::VECCALC && (dst == ascendc::TPosition::A1 || dst == ascendc::TPosition::B1);
        bool isL0CToUB = src == ascendc::TPosition::CO1 && dst == ascendc::TPosition::VECCALC;
        if (isUBToL1 || isL0CToUB)
            if (auto root = ascendc::getAllocationRoot(copyOp.getDst()))
                crossGroup.insert(root);
    });
    return crossGroup;
}

std::optional<int64_t> getReuseGroup(Operation* op)
{
    if (auto iter = op->getAttrOfType<IntegerAttr>(ascendc::attr::reuseGroup))
        return iter.getValue().getSExtValue();
    return std::nullopt;
}

void markForErase(TensorOp op) { op->setAttr(eraseMeAttr, UnitAttr::get(op.getContext())); }

bool hasShareLoopAncestor(Operation* lhs, Operation* rhs)
{
    constexpr int nestedLevel = 2;
    std::unordered_set<Operation*> lhsLoops, rhsLoops;
    std::vector<Operation*> results;
    scf::ForOp forOp = lhs->getParentOfType<scf::ForOp>();
    for (int i = nestedLevel; i > 0 && forOp; --i) {
        lhsLoops.insert(forOp);
        forOp = forOp->getParentOfType<scf::ForOp>();
    }
    forOp = rhs->getParentOfType<scf::ForOp>();
    for (int i = nestedLevel; i > 0 && forOp; --i) {
        rhsLoops.insert(forOp);
        forOp = forOp->getParentOfType<scf::ForOp>();
    }
    std::set_intersection(
        lhsLoops.begin(), lhsLoops.end(), rhsLoops.begin(), rhsLoops.end(), std::back_inserter(results));
    return !results.empty();
}

bool isReadFromAllocation(Operation* op, TensorOp root)
{
    if (auto srcOp = dyn_cast<ascendc::OpWithSrc>(op))
        for (Value src : srcOp.getSrcTensors()) {
            if (auto blockArg = llvm::dyn_cast<BlockArgument>(src))
                if (auto forOp = dyn_cast<scf::ForOp>(blockArg.getOwner()->getParentOp()))
                    src = forOp.getInitArgs()[blockArg.getArgNumber() - 1];
            auto srcRoot = ascendc::getAllocationRoot(src);
            if (srcRoot && srcRoot == root)
                return true;
        }
    return false;
}

bool canReuse(const LifetimeInfo& topTensorLTI, const LifetimeInfo& bottomTensorLTI)
{
    LLVM_DEBUG(llvm::dbgs() << "Can reuse?: " << bottomTensorLTI.getTensorOp() << "\n");
    const auto* topInfo = &topTensorLTI;
    const auto* bottomInfo = &bottomTensorLTI;
    if (topTensorLTI.comesAfter(bottomTensorLTI) ||
        !bottomTensorLTI.comesAfter(topTensorLTI) && topTensorLTI.diesAfter(bottomTensorLTI)) {
        std::swap(topInfo, bottomInfo);
    }
    TensorOp top = topInfo->getTensorOp();
    TensorOp bottom = bottomInfo->getTensorOp();
    bool isTopInOut = top.getInput() || top.getOutput();
    auto iter1 = getReuseGroup(top);
    bool isBottomInOut = bottom.getInput() || bottom.getOutput();
    auto iter2 = getReuseGroup(bottom);
    if (hasShareLoopAncestor(topInfo->getBeginLifeOp(), bottomInfo->getBeginLifeOp()) &&
        (iter1 && iter2 && iter1 != iter2 && (isTopInOut || isBottomInOut))) {
        LLVM_DEBUG(llvm::dbgs() << "reject: in or out" << "\n");
        return false;
    }
    if (auto* borderOp = topInfo->getEndBorderOp(*bottomInfo)) {
        // Only allow same-op reuse for operations marked with OpWithReusableSrc.
        // Operations like BroadcastOp that read sources multiple times are not marked
        // and will be rejected here.
        auto reuse = dyn_cast<ascendc::OpWithReusableSrc>(borderOp);
        if (!reuse) {
            LLVM_DEBUG(llvm::dbgs() << "  reject: operation not marked with OpWithReusableSrcInterface\n");
            return false;
        }
        SmallVector<OpOperand*> topOpnds, bottomOpnds;
        for (OpOperand& operand : borderOp->getOpOperands()) {
            auto root = ascendc::getAllocationRoot(operand.get());
            if (root == top)
                topOpnds.push_back(&operand);
            else if (root == bottom)
                bottomOpnds.push_back(&operand);
        }
        // A branch or select can hide the allocation behind a merged value.
        // Without both operands we cannot verify that the operation permits in-place reuse.
        if (topOpnds.empty() || bottomOpnds.empty())
            return false;
        for (auto* topOpnd : topOpnds) {
            for (auto* bottomOpnd : bottomOpnds) {
                if (!reuse.canReuse(*topOpnd, *bottomOpnd)) {
                    LLVM_DEBUG(llvm::dbgs() << "  reject: cannot reuse inside op\n");
                    return false;
                }
            }
        }
    }
    // Strict intersection without intersect borders
    if (topInfo->intersect(*bottomInfo)) {
        LLVM_DEBUG(llvm::dbgs() << "  reject: strict lifetime overlap\n");
        return false;
    }
    return true;
}

auto getConflictedTensors(const LifetimeInfo& tensorLTI, ArrayRef<LifetimeInfo>& tensorsLifeTimes)
{
    SmallVector<TensorOp> conflicted;
    TensorOp tensor = tensorLTI.getTensorOp();
    for (const auto& otherTensorLTI : tensorsLifeTimes) {
        TensorOp otherTensor = otherTensorLTI.getTensorOp();
        if (tensor != otherTensor && !canReuse(tensorLTI, otherTensorLTI))
            conflicted.emplace_back(otherTensor);
    }
    return conflicted;
};

auto getColorsSet(const ColorMap& colors, ArrayRef<TensorOp> allTensors)
{
    ColorSet neighbors;
    for (TensorOp tensor : allTensors) {
        if (auto it = colors.find(tensor); it != colors.end())
            neighbors.insert(it->second);
    }
    return neighbors;
}

Color getFirstFree(const ColorSet& colors)
{
    int freeColor = 0;
    while (colors.count(freeColor)) {
        ++freeColor;
    }
    return freeColor;
}

void processTensorList(ArrayRef<LifetimeInfo> tensorsLifeTimes, DominanceInfo& di)
{
    ColorMap colors;
    LLVM_DEBUG(llvm::dbgs() << "Processing tensor list with " << tensorsLifeTimes.size() << " tensors\n");
    for (const auto& tensorLTI : tensorsLifeTimes) {
        TensorOp topTensor = tensorLTI.getTensorOp();
        LLVM_DEBUG(llvm::dbgs() << "Trying to color: " << topTensor << "\n");
        Color freeColor = getFirstFree(getColorsSet(colors, getConflictedTensors(tensorLTI, tensorsLifeTimes)));
        LLVM_DEBUG(llvm::dbgs() << "Set Color: " << freeColor << "\n");
        colors.insert({topTensor, freeColor});
    }

    SmallVector<std::pair<TensorOp, Color>> colorVec;
    int64_t colorSize = -1;
    for (auto pa : colors) {
        colorVec.push_back(pa);
        colorSize = std::max(colorSize, pa.second + 1);
    }

    llvm::sort(colorVec, [&](const std::pair<TensorOp, Color>& x, const std::pair<TensorOp, Color>& y) {
        return ascendc::opPrecedes(x.first, y.first, di);
    });

    SmallVector<SmallVector<TensorOp>> tensorGroups; // for stability
    tensorGroups.resize(colorSize);
    for (auto& [tensor, color] : colorVec) {
        tensorGroups[color].push_back(tensor);
    }

    for (int color = 0; color < colorSize; ++color) {
        auto& tensors = tensorGroups[color];
        TensorOp bigger = tensors[0];
        Block* block = bigger->getBlock();
        for (auto tensor : tensors) {
            block = di.findNearestCommonDominator(block, tensor->getBlock());
            if (isTensorGreaterOrEqual(tensor, bigger)) {
                bigger = tensor;
            }
        }
        bigger->moveBefore(block, block->begin());
        for (auto reused : tensors) {
            if (reused == bigger)
                continue;
            OpBuilder builder(reused);
            builder.setInsertionPointAfter(reused);
            auto castOp =
                builder.create<ascendc::LocalTensorReinterpretCastOp>(reused->getLoc(), reused.getType(), bigger);
            reused->replaceAllUsesWith(castOp);
            markForErase(reused);
        }
    }
}

bool areMutuallyExclusiveIfBranches(Operation* a, Operation* b)
{
    DenseMap<Operation*, bool> aIfSides;
    for (Operation* cur = a; cur != nullptr; cur = cur->getParentOp()) {
        if (auto ifOp = dyn_cast_or_null<scf::IfOp>(cur->getParentOp())) {
            bool inThen = (cur->getParentRegion() == &ifOp.getThenRegion());
            aIfSides[ifOp.getOperation()] = inThen;
        }
    }
    for (Operation* cur = b; cur != nullptr; cur = cur->getParentOp()) {
        if (auto ifOp = dyn_cast_or_null<scf::IfOp>(cur->getParentOp())) {
            auto it = aIfSides.find(ifOp.getOperation());
            if (it != aIfSides.end()) {
                bool inThen = (cur->getParentRegion() == &ifOp.getThenRegion());
                if (inThen != it->second)
                    return true;
            }
        }
    }
    return false;
}

Operation* getNearestEnclosingLoop(Operation* op)
{
    for (Operation* cur = op->getParentOp(); cur != nullptr; cur = cur->getParentOp()) {
        if (isa<scf::ForOp, scf::WhileOp>(cur))
            return cur;
    }
    return nullptr;
}

void collectDirectAndViewUses(Value val, SmallVectorImpl<OpOperand*>& uses)
{
    for (OpOperand& use : val.getUses()) {
        Operation* owner = use.getOwner();
        if (isa<CastOpInterface>(owner) || isa<ascendc::LocalTensorSubIndexOp>(owner))
            collectDirectAndViewUses(owner->getResult(0), uses);
        else
            uses.push_back(&use);
    }
}

// A hoisted select may keep the old buffer only on the path on which no update runs.
// Ordering the select before the copy says nothing about readers of its result.
bool selectsUnmodifiedBranch(OpOperand& use, Operation* mutationPoint)
{
    auto select = cast<arith::SelectOp>(use.getOwner());
    for (auto* op = mutationPoint; op; op = op->getParentOp()) {
        auto branch = dyn_cast_or_null<scf::IfOp>(op->getParentOp());
        if (branch && branch.getCondition() == select.getCondition()) {
            bool updatesThen = op->getParentRegion() == &branch.getThenRegion();
            return use.getOperandNumber() == (updatesThen ? 2U : 1U);
        }
    }
    return false;
}

bool canMutateValueInPlace(Value val, Operation* mutationPoint, DominanceInfo& di)
{
    Operation* loop = getNearestEnclosingLoop(mutationPoint);
    auto blockArg = dyn_cast<BlockArgument>(val);
    if (blockArg) {
        if (!loop || !isa<scf::ForOp>(loop) || blockArg.getOwner()->getParentOp() != loop ||
            blockArg.getArgNumber() == 0)
            return false;
    } else {
        auto alloc = val.getDefiningOp<TensorOp>();
        // A captured value can be read again on the next iteration.
        if (!alloc || alloc.getPosition() != ascendc::TPosition::VECCALC || getNearestEnclosingLoop(alloc) != loop)
            return false;
    }

    SmallVector<OpOperand*> uses;
    collectDirectAndViewUses(val, uses);
    bool seenMutation = false;
    for (OpOperand* use : uses) {
        Operation* user = use->getOwner();
        if (user == mutationPoint) {
            // Two iter_args initialized from the same allocation must stay independent.
            if (seenMutation)
                return false;
            seenMutation = true;
            continue;
        }
        if (areMutuallyExclusiveIfBranches(user, mutationPoint))
            continue;
        if (isa<arith::SelectOp>(user) && selectsUnmodifiedBranch(*use, mutationPoint))
            continue;
        // Values escaping through an earlier region or select may still have readers.
        if (isa<arith::SelectOp, scf::YieldOp, scf::ForOp, scf::WhileOp, ascendc::YieldOp>(user) ||
            user->isAncestor(mutationPoint) || !ascendc::opPrecedes(user, mutationPoint, di))
            return false;
    }
    if (!blockArg)
        return true;
    Value initArg = cast<scf::ForOp>(loop).getTiedLoopInit(blockArg)->get();
    return canMutateValueInPlace(initArg, loop, di);
}

bool yieldsOnlyToSlot(Value val, scf::ForOp forOp, std::optional<unsigned> expectedSlot)
{
    SmallVector<Value> worklist{val};
    DenseSet<Value> visited;
    while (!worklist.empty()) {
        Value cur = worklist.pop_back_val();
        if (!visited.insert(cur).second)
            continue;
        for (OpOperand& use : cur.getUses()) {
            Operation* owner = use.getOwner();
            if (isa<CastOpInterface, ascendc::LocalTensorSubIndexOp, arith::SelectOp>(owner)) {
                worklist.push_back(owner->getResult(0));
            } else if (auto yieldOp = dyn_cast<scf::YieldOp>(owner)) {
                Operation* parent = yieldOp->getParentOp();
                if (parent == forOp.getOperation()) {
                    if (use.getOperandNumber() != expectedSlot)
                        return false;
                } else if (auto ifOp = dyn_cast<scf::IfOp>(parent)) {
                    worklist.push_back(ifOp.getResult(use.getOperandNumber()));
                } else {
                    return false;
                }
            } else if (isa<scf::ForOp, scf::WhileOp, ascendc::YieldOp>(owner)) {
                return false;
            }
        }
    }
    return true;
}

// On every iteration, the incoming value must still refer to this slot's private
// buffer. A select or if that can supply an external buffer invalidates the proof.
bool hasPrivateBackedge(scf::ForOp loop, BlockArgument arg, Value updated)
{
    unsigned slot = arg.getArgNumber() - 1;
    if (!yieldsOnlyToSlot(arg, loop, slot) || !yieldsOnlyToSlot(updated, loop, slot))
        return false;
    SmallVector<Value> worklist{loop.getBody()->getTerminator()->getOperand(slot)};
    DenseSet<Value> visited;
    while (!worklist.empty()) {
        Value value = worklist.pop_back_val();
        if (value == arg || value == updated || !visited.insert(value).second)
            continue;
        if (auto select = value.getDefiningOp<arith::SelectOp>()) {
            worklist.push_back(select.getTrueValue());
            worklist.push_back(select.getFalseValue());
        } else if (auto branch = value.getDefiningOp<scf::IfOp>()) {
            unsigned index = cast<OpResult>(value).getResultNumber();
            worklist.push_back(branch.thenYield().getOperand(index));
            worklist.push_back(branch.elseYield().getOperand(index));
        } else {
            return false;
        }
    }
    return true;
}

bool areSelectUsesAfterCopy(arith::SelectOp selOp, Operation* copyOp, Operation* mutLoop, DominanceInfo& di)
{
    if (getNearestEnclosingLoop(selOp) != mutLoop)
        return false;
    Operation* copyAnchor = selOp->getBlock()->findAncestorOpInBlock(*copyOp);
    if (!copyAnchor)
        return false;
    SmallVector<Value> worklist{selOp.getResult()};
    DenseSet<Value> visited;
    while (!worklist.empty()) {
        Value cur = worklist.pop_back_val();
        if (!visited.insert(cur).second)
            continue;
        for (OpOperand& use : cur.getUses()) {
            Operation* owner = use.getOwner();
            if (isa<CastOpInterface, ascendc::LocalTensorSubIndexOp, arith::SelectOp>(owner)) {
                worklist.push_back(owner->getResult(0));
                continue;
            }
            if (auto yieldOp = dyn_cast<scf::YieldOp>(owner)) {
                Operation* parent = yieldOp->getParentOp();
                if (parent == mutLoop)
                    continue;
                if (auto ifOp = dyn_cast<scf::IfOp>(parent)) {
                    worklist.push_back(ifOp.getResult(use.getOperandNumber()));
                    continue;
                }
            }
            if (mutLoop && !mutLoop->isAncestor(owner))
                return false;
            if (!ascendc::opPrecedes(copyAnchor, owner, di))
                return false;
        }
    }
    return true;
}

bool simplifyTrivialScfResults(func::FuncOp funcOp)
{
    bool changed = false;
    SmallVector<arith::SelectOp> deadSelects;
    funcOp.walk([&](arith::SelectOp selOp) {
        if (selOp.getTrueValue() == selOp.getFalseValue())
            deadSelects.push_back(selOp);
    });
    for (arith::SelectOp selOp : deadSelects) {
        if (!selOp)
            continue;
        selOp.getResult().replaceAllUsesWith(selOp.getTrueValue());
        selOp.erase();
        changed = true;
    }
    funcOp.walk([&](scf::IfOp ifOp) {
        if (ifOp.getNumResults() == 0 || !ifOp.elseBlock())
            return;
        auto thenYield = ifOp.thenYield();
        auto elseYield = ifOp.elseYield();
        for (unsigned i = 0; i < ifOp.getNumResults(); ++i) {
            Value res = ifOp.getResult(i);
            if (!res.use_empty() && thenYield.getOperand(i) == elseYield.getOperand(i)) {
                res.replaceAllUsesWith(thenYield.getOperand(i));
                changed = true;
            }
        }
    });
    funcOp.walk([&](scf::ForOp forOp) {
        if (forOp.getNumResults() == 0)
            return;
        auto yieldOp = cast<scf::YieldOp>(forOp.getBody()->getTerminator());
        for (unsigned i = 0; i < forOp.getNumResults(); ++i) {
            Value iterArg = forOp.getRegionIterArg(i);
            Value initArg = forOp.getInitArgs()[i];
            if (yieldOp.getOperand(i) == iterArg) {
                Value res = forOp.getResult(i);
                if (!res.use_empty()) {
                    res.replaceAllUsesWith(initArg);
                    changed = true;
                }
                if (!iterArg.use_empty()) {
                    SmallVector<OpOperand*> toReplace;
                    for (OpOperand& use : iterArg.getUses()) {
                        if (use.getOwner() != yieldOp.getOperation())
                            toReplace.push_back(&use);
                    }
                    for (OpOperand* u : toReplace) {
                        u->set(initArg);
                        changed = true;
                    }
                }
            }
        }
    });
    return changed;
}

bool isFullUbToUbCopy(ascendc::DataCopyL2Op copyOp)
{
    if (auto dir = copyOp.getDirection();
        dir && (dir->first != ascendc::TPosition::VECCALC || dir->second != ascendc::TPosition::VECCALC))
        return false;
    auto dstType = dyn_cast<ascendc::LocalTensorType>(copyOp.getDst().getType());
    auto srcType = dyn_cast<ascendc::LocalTensorType>(copyOp.getSrc().getType());
    if (!dstType || !srcType || dstType != srcType || !dstType.hasStaticShape())
        return false;
    APInt countVal;
    if (!matchPattern(copyOp.getCalCount(), m_ConstantInt(&countVal)))
        return false;
    int64_t elemSize = ascendc::getElementTypeSize(dstType);
    if (elemSize <= 0 || elemSize > ascendc::ubBlockSize)
        return false;
    int64_t elemsPerBlock = ascendc::ubBlockSize / elemSize;
    int64_t alignedElems = static_cast<int64_t>(llvm::alignTo(dstType.getNumElements(), elemsPerBlock));
    int64_t count = countVal.getSExtValue();
    return count == dstType.getNumElements() || count == alignedElems;
}

void coalesceInplaceCopies(func::FuncOp funcOp, DominanceInfo& di)
{
    bool progress = true;
    while (progress) {
        progress = false;
        SmallVector<ascendc::DataCopyL2Op> candidates;
        funcOp.walk<WalkOrder::PreOrder>([&](ascendc::DataCopyL2Op copyOp) {
            if (isFullUbToUbCopy(copyOp))
                candidates.push_back(copyOp);
        });
        for (ascendc::DataCopyL2Op copyOp : candidates) {
            if (!copyOp)
                continue;
            Value dstVal = copyOp.getDst();
            Value srcVal = copyOp.getSrc();
            if (dstVal.getType() != srcVal.getType() || dstVal == srcVal)
                continue;
            // Replacing even an unused view requires its new operand to dominate it.
            if (llvm::any_of(dstVal.getUsers(), [&](Operation* user) { return !di.dominates(srcVal, user); }))
                continue;
            auto dstAlloc = dstVal.getDefiningOp<TensorOp>();
            if (!dstAlloc || dstAlloc.getPosition() != ascendc::TPosition::VECCALC)
                continue;
            if (dstAlloc.getLoc()->findInstanceOf<FusedLocWith<asctile::BufferAttr>>())
                continue;
            auto srcRoot = ascendc::getAllocationRoot(srcVal);
            if (srcRoot && srcRoot.getLoc()->findInstanceOf<FusedLocWith<asctile::BufferAttr>>())
                continue;
            Operation* mutLoop = getNearestEnclosingLoop(copyOp);
            SmallVector<OpOperand*> dstUses;
            collectDirectAndViewUses(dstAlloc, dstUses);
            bool dstSafe = true;
            for (OpOperand* u : dstUses) {
                Operation* user = u->getOwner();
                if (user == copyOp.getOperation())
                    continue;
                if (auto selOp = dyn_cast<arith::SelectOp>(user)) {
                    if (areSelectUsesAfterCopy(selOp, copyOp, mutLoop, di))
                        continue;
                    dstSafe = false;
                    break;
                }
                if ((mutLoop && !mutLoop->isAncestor(user)) || !di.dominates(copyOp.getOperation(), user)) {
                    dstSafe = false;
                    break;
                }
            }
            if (!dstSafe)
                continue;
            if (!canMutateValueInPlace(srcVal, copyOp, di))
                continue;
            if (mutLoop) {
                auto loop = dyn_cast<scf::ForOp>(mutLoop);
                if (!loop)
                    continue;
                if (auto arg = dyn_cast<BlockArgument>(srcVal)) {
                    if (!hasPrivateBackedge(loop, arg, dstVal))
                        continue;
                } else if (!yieldsOnlyToSlot(dstVal, loop, std::nullopt)) {
                    // Reloading a local source must not overwrite a previous iteration's result.
                    continue;
                }
            }
            if (srcRoot) {
                if (dstAlloc.getInput())
                    srcRoot.setInput(true);
                if (dstAlloc.getOutput())
                    srcRoot.setOutput(true);
            }
            copyOp.erase();
            dstAlloc->replaceAllUsesWith(ValueRange{srcVal});
            dstAlloc.erase();
            progress = true;
            (void)simplifyTrivialScfResults(funcOp);
            break;
        }
    }
}

void elideSelfCopies(func::FuncOp funcOp)
{
    SmallVector<ascendc::DataCopyL2Op> toErase;
    funcOp.walk([&](ascendc::DataCopyL2Op copyOp) {
        if (!isFullUbToUbCopy(copyOp))
            return;
        Value dst = copyOp.getDst();
        Value src = copyOp.getSrc();
        // Allocation roots forget subindex offsets and the current value of an iter_arg.
        // Only reinterpretations are guaranteed to preserve the start address.
        auto stripCasts = [](Value value) {
            while (auto view = value.getDefiningOp<ascendc::LocalTensorReinterpretCastOp>())
                value = view.getIn();
            return value;
        };
        if (dst.getType() == src.getType() && stripCasts(dst) == stripCasts(src))
            toErase.push_back(copyOp);
    });
    for (auto copyOp : toErase)
        copyOp.erase();
}

struct ReuseTensorAllocationPass : public ascendc::impl::ReuseTensorAllocationBase<ReuseTensorAllocationPass> {
    void runOnOperation() override
    {
        func::FuncOp funcOp = getOperation();
        DominanceInfo di(funcOp);
        coalesceInplaceCopies(funcOp, di);

        std::map<ascendc::TPosition, TensorLifeTimes> tensorsByPos;
        TensorSet crossGroup = collectCrossGroupTensors(funcOp);
        funcOp.walk<WalkOrder::PreOrder>([&](TensorOp tensor) {
            if (tensor.getLoc()->findInstanceOf<FusedLocWith<asctile::BufferAttr>>())
                return;
            if (crossGroup.count(tensor)) {
                LLVM_DEBUG(llvm::dbgs() << "tensor: ");
                LLVM_DEBUG(tensor->dump());
                LLVM_DEBUG(llvm::dbgs() << "  reject: cross-group transfer tensor\n");
                return;
            }
            if (!tensor->getUsers().empty() && isReusable(tensor))
                tensorsByPos[tensor.getPosition()].emplace_back(tensor, di);
        });

        for (auto& [position, tensorLifeTimes] : tensorsByPos) {
            // Tensors are sorted in bigger first order to exclude situations like one of two non-intersecting big
            // tensors are colored differently when only one of them intersects with small tensor and small tensor
            // is colored before both big ones.
            // Second sorting criteria is not significant and is used only for stable sorting.
            llvm::stable_sort(tensorLifeTimes, [&](const LifetimeInfo& lhs, const LifetimeInfo& rhs) {
                auto lhsSize = getAllocationSize(lhs.getTensorOp());
                auto rhsSize = getAllocationSize(rhs.getTensorOp());
                if (lhsSize != rhsSize)
                    return lhsSize > rhsSize;
                return lhs.diesAfter(rhs);
            });

            LLVM_DEBUG(llvm::dbgs() << "Lifetimes:\n");
            for (auto& lt : tensorLifeTimes) {
                LLVM_DEBUG(lt.dump());
            }

            processTensorList(tensorLifeTimes, di);
        }
        elideSelfCopies(funcOp);
        funcOp.walk([](TensorOp op) {
            if (op->hasAttr(eraseMeAttr))
                op.erase();
        });
        funcOp.walk([](Operation* op) { op->removeAttr(ascendc::attr::reuseGroup); });
    }
};

} // namespace

std::unique_ptr<Pass> mlir::ascendc::createReuseTensorAllocationPass()
{
    return std::make_unique<ReuseTensorAllocationPass>();
}
