/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "asctile/Dialect/AscVF2/Utils/Utils.h"

#include "asctile/Dialect/AscTile/IR/AscTile.h"
#include "asctile/Dialect/AscVF2/IR/AscVF2.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/TypeSwitch.h"

#include <climits>

namespace mlir {
namespace ascvf2 {

namespace {

std::optional<ReductionInfo> getSupportedReductionInfo(
    asctile::ReduceKind kind, Value operand, asctile::LocalTensorType inputType, asctile::LocalTensorType resultType,
    ReductionMode mode)
{
    if ((kind != asctile::ReduceKind::Sum && kind != asctile::ReduceKind::Max && kind != asctile::ReduceKind::Min) ||
        inputType.getLoc() != asctile::TensorLocation::UB || resultType.getLoc() != asctile::TensorLocation::UB ||
        inputType.getElementType() != resultType.getElementType())
        return std::nullopt;
    return ReductionInfo{kind, operand, inputType, resultType, mode};
}

bool isSupportedBroadcastOperation(Operation* op)
{
    auto broadcastOp = dyn_cast<asctile::BroadcastOp>(op);
    if (!broadcastOp)
        return false;
    auto sourceType = dyn_cast<asctile::LocalTensorType>(broadcastOp.getOperand().getType());
    auto resultType = dyn_cast<asctile::LocalTensorType>(broadcastOp.getResult().getType());
    if (!sourceType || !resultType || sourceType.getRank() > resultType.getRank() ||
        sourceType.getLoc() != asctile::TensorLocation::UB || resultType.getLoc() != asctile::TensorLocation::UB ||
        sourceType.getElementType() != resultType.getElementType())
        return false;
    if (sourceType.getNumElements() == 1)
        return true;
    // A row broadcast replicates a single leading row over the destination rows; the last axis matches and the
    // destination has more than one row to replicate over.
    if (sourceType.getRank() == resultType.getRank() && sourceType.getRank() >= 2 &&
        sourceType.getShape().back() == resultType.getShape().back() &&
        llvm::all_of(sourceType.getShape().drop_back(), [](int64_t dimension) { return dimension == 1; }) &&
        llvm::all_of(resultType.getShape().drop_back(), [](int64_t dimension) { return dimension > 1; }))
        return true;
    if (sourceType.getShape().back() != 1)
        return false;
    unsigned resultOffset = resultType.getRank() - sourceType.getRank();
    return llvm::all_of(
        llvm::zip(sourceType.getShape().drop_back(), resultType.getShape().drop_front(resultOffset)),
        [](auto dimensions) { return std::get<0>(dimensions) == std::get<1>(dimensions); });
}

// Vectorized compare results are i1 tensors whose packed mask chunks are written and read back through UB memory.
// A chunk covers whole bytes, so the last axis must be a multiple of the byte size. The compare is vectorized on its
// own, with no requirements on the operations that produce its operands or consume its mask.
bool isVectorizedCompareOperation(Operation* op)
{
    auto resultType = dyn_cast<asctile::LocalTensorType>(op->getResult(0).getType());
    if (!resultType || !resultType.getElementType().isInteger(1) || resultType.getLoc() != asctile::TensorLocation::UB)
        return false;
    if (auto cmpFOp = dyn_cast<arith::CmpFOp>(op)) {
        switch (cmpFOp.getPredicate()) {
            case arith::CmpFPredicate::OEQ:
            case arith::CmpFPredicate::ONE:
            case arith::CmpFPredicate::OLT:
            case arith::CmpFPredicate::OLE:
            case arith::CmpFPredicate::OGT:
            case arith::CmpFPredicate::OGE:
                break;
            default:
                return false;
        }
    }
    if (auto cmpIOp = dyn_cast<arith::CmpIOp>(op)) {
        switch (cmpIOp.getPredicate()) {
            case arith::CmpIPredicate::eq:
            case arith::CmpIPredicate::ne:
            case arith::CmpIPredicate::slt:
            case arith::CmpIPredicate::sle:
            case arith::CmpIPredicate::sgt:
            case arith::CmpIPredicate::sge:
                break;
            default:
                return false;
        }
    }
    return true;
}

// A vectorized select reads the i1 condition as packed mask chunks from UB memory and selects between the arm
// chunks. The select is vectorized on its own, with no requirements on the compare that produces its condition.
bool isVectorizedSelectOperation(arith::SelectOp selectOp)
{
    auto resultType = dyn_cast<asctile::LocalTensorType>(selectOp.getType());
    if (!resultType || resultType.getElementType().isInteger(1) || resultType.getLoc() != asctile::TensorLocation::UB)
        return false;
    auto conditionType = dyn_cast<asctile::LocalTensorType>(selectOp.getCondition().getType());
    if (!conditionType || conditionType.getLoc() != asctile::TensorLocation::UB ||
        conditionType.getShape() != resultType.getShape())
        return false;
    return llvm::all_of(ValueRange{selectOp.getTrueValue(), selectOp.getFalseValue()}, [&](Value value) {
        if (auto tensorType = dyn_cast<asctile::LocalTensorType>(value.getType()))
            return tensorType.getLoc() == asctile::TensorLocation::UB && tensorType.getShape() == resultType.getShape();
        return value.getType().isIntOrFloat() && value.getType() == resultType.getElementType();
    });
}

} // namespace

FailureOr<unsigned> getElementSizeInBytes(Type type)
{
    if (!type.isIntOrFloat())
        return failure();
    unsigned bitWidth = type.getIntOrFloatBitWidth();
    if (bitWidth == 0 || bitWidth % CHAR_BIT != 0)
        return failure();
    return bitWidth / CHAR_BIT;
}

FailureOr<unsigned> getVFVectorWidth(Operation* operation, Type elementType)
{
    constexpr unsigned defaultVectorBytes = 256;
    unsigned vectorBytes = defaultVectorBytes;
    if (auto module = operation->getParentOfType<ModuleOp>()) {
        auto attribute = module->getAttrOfType<IntegerAttr>("asc.vf_vec_len");
        if (attribute && attribute.getValue().isStrictlyPositive())
            vectorBytes = static_cast<unsigned>(attribute.getValue().getZExtValue());
    }
    auto elementSize = getElementSizeInBytes(elementType);
    if (failed(elementSize) || *elementSize == 0 || vectorBytes % *elementSize != 0)
        return failure();
    return vectorBytes / *elementSize;
}

bool isSupportedElementwiseOperation(Operation* op)
{
    return llvm::TypeSwitch<Operation*, bool>(op)
        .Case<
            arith::AddFOp, arith::AddIOp, arith::SubFOp, arith::SubIOp, arith::MulFOp, arith::MulIOp, arith::DivFOp,
            arith::DivSIOp, arith::MaximumFOp, arith::MinimumFOp, arith::MaxNumFOp, arith::MinNumFOp, arith::MaxSIOp,
            arith::MinSIOp, arith::AndIOp, arith::OrIOp, arith::NegFOp, math::AbsFOp, math::AbsIOp, math::ExpOp,
            math::LogOp, math::SqrtOp, asctile::ArangeOp, asctile::AddSOp, asctile::SubSOp, asctile::MulSOp,
            asctile::DivSOp, asctile::MinSOp, asctile::MaxSOp, asctile::ShLSOp, asctile::ShRSOp, asctile::LeakyReluOp,
            asctile::ReluOp, asctile::BitwiseNotOp, asctile::CastOp, asctile::FusedAbsSubOp, asctile::FusedExpSubOp>(
            [](auto) { return true; })
        .Default([](auto) { return false; });
}

Operation* getMaskedOperation(vector::MaskOp maskOp)
{
    Block* block = maskOp.getMaskBlock();
    if (block->getOperations().size() <= 1)
        return nullptr;
    return &block->front();
}

FailureOr<unsigned> getCastSlotSize(CastOp castOp)
{
    FailureOr<unsigned> srcSize =
        getElementSizeInBytes(cast<VectorType>(castOp.getOperand().getType()).getElementType());
    FailureOr<unsigned> dstSize =
        getElementSizeInBytes(cast<VectorType>(castOp.getResult().getType()).getElementType());
    if (failed(srcSize) || failed(dstSize))
        return failure();
    return std::max(*srcSize, *dstSize);
}

bool isSupportedCastTypePair(Type srcType, Type dstType)
{
    if (srcType == dstType)
        return false;
    if (dstType.isF16())
        return srcType.isF32() || srcType.isBF16() || srcType.isInteger(8) || srcType.isInteger(16);
    if (dstType.isF32())
        return srcType.isF16() || srcType.isBF16() || srcType.isInteger(16) || srcType.isInteger(32);
    if (dstType.isBF16())
        return srcType.isF32() || srcType.isF16();
    if (dstType.isInteger(8))
        return srcType.isF16();
    if (dstType.isInteger(16))
        return srcType.isF32() || srcType.isF16() || srcType.isInteger(8) || srcType.isInteger(32);
    if (dstType.isInteger(32))
        return srcType.isF32() || srcType.isF16() || srcType.isBF16() || srcType.isInteger(16);
    return false;
}

bool isVectorizableGroupOperation(Operation* op)
{
    if (getSupportedReductionInfo(op))
        return true;
    if (isSupportedBroadcastOperation(op))
        return isPure(op);
    if (auto selectOp = dyn_cast<arith::SelectOp>(op))
        return isVectorizedSelectOperation(selectOp);
    if (isa<asctile::CmpSOp, arith::CmpFOp, arith::CmpIOp>(op))
        return isVectorizedCompareOperation(op);
    if (!isSupportedElementwiseOperation(op) || !isPure(op) || op->getNumResults() != 1 || op->getNumOperands() == 0)
        return false;
    auto resultType = dyn_cast<asctile::LocalTensorType>(op->getResult(0).getType());
    if (!resultType || resultType.getLoc() != asctile::TensorLocation::UB)
        return false;
    if (auto castOp = dyn_cast<asctile::CastOp>(op)) {
        auto inputType = dyn_cast<asctile::LocalTensorType>(castOp.getIn().getType());
        if (!inputType || inputType.getLoc() != asctile::TensorLocation::UB || !inputType.hasStaticShape() ||
            inputType.getRank() == 0 || inputType.getShape() != resultType.getShape())
            return false;
        return isSupportedCastTypePair(inputType.getElementType(), resultType.getElementType());
    }
    return llvm::all_of(op->getOperands(), [&](Value operand) {
        if (auto operandType = dyn_cast<asctile::LocalTensorType>(operand.getType()))
            return operandType == resultType;
        return operand.getType().isIntOrFloat() && operand.getType() == resultType.getElementType();
    });
}

MemRefType getUBBufferType(asctile::LocalTensorType tensorType)
{
    auto layout = AffineMap::getMultiDimIdentityMap(tensorType.getRank(), tensorType.getContext());
    auto memorySpace =
        Builder(tensorType.getContext()).getI64IntegerAttr(static_cast<int64_t>(asctile::TensorLocation::UB));
    return MemRefType::get(tensorType.getShape(), tensorType.getElementType(), layout, memorySpace);
}

std::optional<Value> resolveTensorAliasRoot(Value value)
{
    while (Operation* operation = value.getDefiningOp()) {
        if (auto toBuffer = dyn_cast<ToBufferOp>(operation)) {
            value = toBuffer.getTensor();
            continue;
        }
        if (auto toTensor = dyn_cast<ToTensorOp>(operation)) {
            value = toTensor.getBuffer();
            continue;
        }
        if (auto reinterpret = dyn_cast<memref::ReinterpretCastOp>(operation)) {
            value = reinterpret.getSource();
            continue;
        }
        if (isa<memref::AllocaOp>(operation) || isa<asctile::LocalTensorType>(value.getType()))
            return value;
        return std::nullopt;
    }
    return value;
}

std::optional<TransferDescriptor> getTransferDescriptor(Operation* operation)
{
    auto read = dyn_cast<vector::TransferReadOp>(operation);
    auto write = dyn_cast<vector::TransferWriteOp>(operation);
    if (!read && !write)
        return std::nullopt;
    if ((read && read.hasOutOfBoundsDim()) || (write && write.hasOutOfBoundsDim()))
        return std::nullopt;

    std::optional<Value> root =
        resolveTensorAliasRoot(read ? ascvf2::getTransferBase(read) : ascvf2::getTransferBase(write));
    if (!root)
        return std::nullopt;

    TransferDescriptor descriptor;
    descriptor.root = *root;
    descriptor.vectorType = read ? read.getVectorType() : write.getVectorType();
    ValueRange indices = read ? read.getIndices() : write.getIndices();
    descriptor.indices.append(indices.begin(), indices.end());
    descriptor.permutationMap = read ? read.getPermutationMap() : write.getPermutationMap();
    ArrayAttr inBounds = read ? read.getInBounds() : write.getInBounds();
    descriptor.inBounds.append(inBounds.begin(), inBounds.end());
    descriptor.mask = read ? read.getMask() : write.getMask();
    return descriptor;
}

std::optional<ReductionInfo> getSupportedReductionInfo(Operation* operation)
{
    if (auto reduceOp = dyn_cast<asctile::ReduceOp>(operation)) {
        auto inputType = dyn_cast<asctile::LocalTensorType>(reduceOp.getOperand().getType());
        auto resultType = dyn_cast<asctile::LocalTensorType>(reduceOp.getResult().getType());
        assert(inputType && resultType && reduceOp.getDims().size() == 1);
        auto dimension = dyn_cast<IntegerAttr>(reduceOp.getDims()[0]);
        assert(dimension && dimension.getInt() == inputType.getRank() - 1);

        SmallVector<int64_t> keepDimsShape{inputType.getShape()};
        keepDimsShape.back() = 1;
        if (resultType.getShape() != ArrayRef<int64_t>{keepDimsShape} &&
            resultType.getShape() != inputType.getShape().drop_back())
            return std::nullopt;
        return getSupportedReductionInfo(
            reduceOp.getKind(), reduceOp.getOperand(), inputType, resultType, ReductionMode::FinalAxis);
    }
    if (auto reduceOp = dyn_cast<asctile::ReduceAs1dOp>(operation)) {
        auto inputType = dyn_cast<asctile::LocalTensorType>(reduceOp.getOperand().getType());
        auto resultType = dyn_cast<asctile::LocalTensorType>(reduceOp.getResult().getType());
        assert(inputType && resultType && resultType.getNumElements() == 1);
        return getSupportedReductionInfo(
            reduceOp.getKind(), reduceOp.getOperand(), inputType, resultType, ReductionMode::AllElements);
    }
    return std::nullopt;
}

} // namespace ascvf2
} // namespace mlir
