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

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

namespace mlir {
namespace ascvf2 {
#define GEN_PASS_DEF_PROMOTEMEMTOREG
#include "asctile/Dialect/AscVF2/Transforms/Passes.h.inc"
} // namespace ascvf2
} // namespace mlir

using namespace mlir;

namespace {

struct PendingWrite {
    vector::TransferWriteOp operation;
    ascvf2::TransferDescriptor descriptor;
};

using PendingWrites = DenseMap<Value, SmallVector<PendingWrite, 4>>;

// Vector values use either a packed or an unpacked register lane layout.
enum class LaneLayout {
    Packed,
    Unpacked,
};

struct CastLayouts {
    LaneLayout input;
    LaneLayout result;
};

FailureOr<CastLayouts> getCastLayouts(ascvf2::CastOp castOp)
{
    auto inputType = cast<VectorType>(castOp.getOperand().getType());
    auto resultType = cast<VectorType>(castOp.getResult().getType());
    FailureOr<unsigned> srcSize = ascvf2::getElementSizeInBytes(inputType.getElementType());
    FailureOr<unsigned> dstSize = ascvf2::getElementSizeInBytes(resultType.getElementType());
    if (failed(srcSize) || failed(dstSize))
        return failure();
    if (*srcSize == *dstSize)
        return CastLayouts{LaneLayout::Packed, LaneLayout::Packed};
    if (*srcSize <= 2 && *dstSize == 2 * *srcSize)
        return CastLayouts{LaneLayout::Unpacked, LaneLayout::Packed};
    if (*dstSize <= 2 && *srcSize == 2 * *dstSize)
        return CastLayouts{LaneLayout::Packed, LaneLayout::Unpacked};
    return failure();
}

FailureOr<LaneLayout> getProducedLayout(Value value)
{
    if (!value)
        return failure();
    Operation* producer = value.getDefiningOp();
    if (auto maskOp = dyn_cast_if_present<vector::MaskOp>(producer)) {
        producer = ascvf2::getMaskedOperation(maskOp);
        if (!producer)
            return failure();
    }
    if (auto castOp = dyn_cast_if_present<ascvf2::CastOp>(producer)) {
        FailureOr<CastLayouts> layouts = getCastLayouts(castOp);
        if (failed(layouts))
            return failure();
        return layouts->result;
    }
    if (!isa<VectorType>(value.getType()))
        return failure();
    if (auto read = dyn_cast_if_present<vector::TransferReadOp>(producer);
        read && read->hasAttr(ascvf2::loadUnpackAttr))
        return LaneLayout::Unpacked;
    return LaneLayout::Packed;
}

FailureOr<LaneLayout> getRequiredLayout(vector::TransferReadOp read)
{
    LaneLayout required = LaneLayout::Packed;
    bool first = true;
    for (Operation* user : read->getUsers()) {
        Operation* consumer = user;
        if (auto maskOp = dyn_cast<vector::MaskOp>(consumer))
            consumer = ascvf2::getMaskedOperation(maskOp);
        LaneLayout needed = LaneLayout::Packed;
        if (auto castOp = dyn_cast_if_present<ascvf2::CastOp>(consumer)) {
            FailureOr<CastLayouts> layouts = getCastLayouts(castOp);
            if (failed(layouts))
                return failure();
            needed = layouts->input;
        } else if (auto write = dyn_cast_if_present<vector::TransferWriteOp>(consumer);
                   write && write->hasAttr(ascvf2::storePackAttr)) {
            needed = LaneLayout::Unpacked;
        }
        if (first) {
            required = needed;
            first = false;
        } else if (required != needed) {
            return failure();
        }
    }
    return required;
}

bool hasMatchingLayout(Value produced, vector::TransferReadOp read)
{
    if (isa_and_nonnull<vector::BroadcastOp>(produced.getDefiningOp()))
        return true;
    // Bit masks have no unpacked register variant; exact descriptor matching is sufficient for forwarding.
    auto producedType = dyn_cast<VectorType>(produced.getType());
    auto readType = read.getVectorType();
    if (producedType && producedType.getElementType().isInteger(1) && readType.getElementType().isInteger(1))
        return true;
    FailureOr<LaneLayout> producedLayout = getProducedLayout(produced);
    FailureOr<LaneLayout> requiredLayout = getRequiredLayout(read);
    return succeeded(producedLayout) && succeeded(requiredLayout) && *producedLayout == *requiredLayout;
}

void handleRead(
    vector::TransferReadOp operation, const ascvf2::TransferDescriptor& descriptor, PendingWrites& writes,
    IRRewriter& rewriter)
{
    auto rootWrites = writes.find(descriptor.root);
    if (rootWrites == writes.end())
        return;

    PendingWrite* exactWrite = nullptr;
    for (PendingWrite& write : rootWrites->second) {
        if (write.descriptor.matches(descriptor))
            exactWrite = &write;
    }
    if (!exactWrite) {
        for (PendingWrite& write : rootWrites->second) {
            auto writeType = dyn_cast<VectorType>(write.operation.getVector().getType());
            auto readType = operation.getVectorType();
            if (!writeType || writeType.getRank() != 1 || writeType.getDimSize(0) != 1 || readType.getRank() != 1 ||
                readType.getDimSize(0) <= 1 || writeType.getElementType() != readType.getElementType() ||
                write.descriptor.mask || descriptor.mask || write.descriptor.indices.empty() ||
                write.descriptor.indices.size() != descriptor.indices.size() ||
                !llvm::equal(write.descriptor.indices, descriptor.indices) ||
                !llvm::equal(write.descriptor.inBounds, descriptor.inBounds))
                continue;

            unsigned rank = descriptor.indices.size();
            AffineMap readMap = operation.getPermutationMap();
            if (readMap.getNumResults() != 1 || !isa<AffineConstantExpr>(readMap.getResult(0)) ||
                cast<AffineConstantExpr>(readMap.getResult(0)).getValue() != 0 ||
                write.descriptor.permutationMap !=
                    AffineMap::get(rank, 0, getAffineDimExpr(rank - 1, operation.getContext())))
                continue;

            rewriter.setInsertionPoint(operation);
            auto broadcast =
                rewriter.create<vector::BroadcastOp>(operation.getLoc(), readType, write.operation.getVector());
            rewriter.replaceOp(operation, broadcast.getResult());
            return;
        }
        return;
    }
    // If masks diverge in the future, inactive-lane values will require a
    // vector select rather than direct SSA forwarding.
    if (!hasMatchingLayout(exactWrite->operation.getVector(), operation))
        return;
    rewriter.replaceOp(operation, exactWrite->operation.getVector());
}

void invalidateAll(PendingWrites& writes) { writes.clear(); }

bool hasNoDirectMemoryEffect(Operation* operation)
{
    if (auto memoryEffectOp = dyn_cast<MemoryEffectOpInterface>(operation))
        return memoryEffectOp.hasNoEffect();
    return operation->hasTrait<OpTrait::HasRecursiveMemoryEffects>();
}

void promoteBlock(Block* block, PendingWrites writes, IRRewriter& rewriter)
{
    SmallVector<Operation*, 16> operations;
    for (Operation& operation : *block)
        operations.push_back(&operation);

    for (Operation* operation : operations) {
        if (operation->getBlock() != block)
            continue;

        if (auto read = dyn_cast<vector::TransferReadOp>(operation)) {
            auto descriptor = ascvf2::getTransferDescriptor(operation);
            if (!descriptor) {
                invalidateAll(writes);
                continue;
            }
            handleRead(read, *descriptor, writes, rewriter);
            continue;
        }
        if (auto write = dyn_cast<vector::TransferWriteOp>(operation)) {
            auto descriptor = ascvf2::getTransferDescriptor(operation);
            if (!descriptor) {
                invalidateAll(writes);
                continue;
            }
            writes[descriptor->root].clear();
            writes[descriptor->root].push_back(PendingWrite{write, *descriptor});
            continue;
        }

        if (!operation->getRegions().empty()) {
            PendingWrites regionWrites;
            if (!isa<ascvf2::BarrierOp>(operation) && hasNoDirectMemoryEffect(operation))
                regionWrites = writes;
            for (Region& region : operation->getRegions()) {
                for (Block& nestedBlock : region)
                    promoteBlock(&nestedBlock, regionWrites, rewriter);
            }
            invalidateAll(writes);
            continue;
        }
    }
}

struct PromoteMemToRegPass : public ascvf2::impl::PromoteMemToRegBase<PromoteMemToRegPass> {
    void runOnOperation() override
    {
        func::FuncOp func = getOperation();
        if (!func->getAttr(ascvf2::vectorFuncAttr))
            return;

        IRRewriter rewriter(&getContext());
        for (Block& block : func.getBody())
            promoteBlock(&block, PendingWrites{}, rewriter);
    }
};

} // namespace

std::unique_ptr<Pass> mlir::ascvf2::createPromoteMemToRegPass() { return std::make_unique<PromoteMemToRegPass>(); }
