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

#include "ascir/Dialect/Asc/Utils/Constants.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "llvm/ADT/TypeSwitch.h"

#include <limits>
#include <numeric>

namespace mlir {
namespace ascvf2 {
#define GEN_PASS_DEF_MARKTRANSFERALIGNMENT
#include "asctile/Dialect/AscVF2/Transforms/Passes.h.inc"
} // namespace ascvf2
} // namespace mlir

using namespace mlir;

namespace {

// A transfer is aligned when its accessed address is a multiple of the 32-byte AscendC UB block size.
constexpr int64_t kAlignmentBytes = ascendc::ubBlockSize;
// Divisibility of a value with no provable divisor.
constexpr int64_t kUnknownDivisibility = 1;
// Divisibility of the constant zero: zero is a multiple of every alignment.
constexpr int64_t kInfiniteDivisibility = std::numeric_limits<int64_t>::max();

// Returns the divisibility of an absolute value: zero is infinitely divisible and INT64_MIN has no safe magnitude.
int64_t magnitudeDivisibility(int64_t value)
{
    if (value == 0)
        return kInfiniteDivisibility;
    if (value == std::numeric_limits<int64_t>::min())
        return kUnknownDivisibility;
    return std::abs(value);
}

// Returns the divisibility of a sum of two values: each is a multiple of the common divisor of their divisibilities.
int64_t commonDivisibility(int64_t lhs, int64_t rhs)
{
    if (lhs == kInfiniteDivisibility)
        return rhs;
    if (rhs == kInfiniteDivisibility)
        return lhs;
    return std::gcd(lhs, rhs);
}

// Returns the divisibility of a product of two values; a zero factor makes the product infinitely divisible.
int64_t multiplyDivisibility(int64_t lhs, int64_t rhs)
{
    if (lhs == kInfiniteDivisibility || rhs == kInfiniteDivisibility || lhs == 0 || rhs == 0)
        return kInfiniteDivisibility;
    if (lhs > kInfiniteDivisibility / rhs)
        return std::max(lhs, rhs);
    return lhs * rhs;
}

// Returns the largest divisor d such that the index value is a multiple of d.
int64_t getIndexDivisibility(Value index)
{
    if (auto constant = getConstantIntValue(index))
        return magnitudeDivisibility(*constant);
    Operation* definingOperation = index.getDefiningOp();
    if (definingOperation) {
        return llvm::TypeSwitch<Operation*, int64_t>(definingOperation)
            .Case<arith::AddIOp, arith::SubIOp>([](auto operation) {
                return commonDivisibility(
                    getIndexDivisibility(operation.getLhs()), getIndexDivisibility(operation.getRhs()));
            })
            .Case<arith::MulIOp>([](auto operation) {
                return multiplyDivisibility(
                    getIndexDivisibility(operation.getLhs()), getIndexDivisibility(operation.getRhs()));
            })
            .Default(kUnknownDivisibility);
    }
    // Loop induction variables with constant bounds are multiples of gcd(lower bound, step).
    auto argument = dyn_cast<BlockArgument>(index);
    if (!argument || argument.getArgNumber() != 0)
        return kUnknownDivisibility;
    Operation* owner = argument.getOwner()->getParentOp();
    if (auto forOp = dyn_cast<scf::ForOp>(owner)) {
        auto lowerBound = getConstantIntValue(forOp.getLowerBound());
        auto step = getConstantIntValue(forOp.getStep());
        if (!lowerBound || !step)
            return kUnknownDivisibility;
        return commonDivisibility(magnitudeDivisibility(*lowerBound), magnitudeDivisibility(*step));
    }
    if (auto forOp = dyn_cast<affine::AffineForOp>(owner)) {
        if (!forOp.hasConstantLowerBound())
            return kUnknownDivisibility;
        return commonDivisibility(
            magnitudeDivisibility(forOp.getConstantLowerBound()), magnitudeDivisibility(forOp.getStepAsInt()));
    }
    return kUnknownDivisibility;
}

bool isUBMemorySpace(Attribute memorySpace)
{
    auto integerSpace = dyn_cast_or_null<IntegerAttr>(memorySpace);
    return integerSpace && integerSpace.getInt() == static_cast<int64_t>(asctile::TensorLocation::UB);
}

bool isUBBuffer(Value buffer)
{
    if (auto memrefType = dyn_cast<MemRefType>(buffer.getType()))
        return isUBMemorySpace(memrefType.getMemorySpace());
    if (auto tensorType = dyn_cast<asctile::LocalTensorType>(buffer.getType()))
        return tensorType.getLoc() == asctile::TensorLocation::UB;
    return false;
}

// Returns the guaranteed alignment in bytes of the aligned base pointer of the buffer value. The AscendC UB
// allocator places buffers at 32-byte block boundaries, allocations and globals carry their explicit alignment
// attribute or the ABI alignment of the element type, and casts do not change the aligned base pointer.
int64_t getBasePointerAlignment(Value buffer, const DataLayout& dataLayout)
{
    Operation* definingOperation = buffer.getDefiningOp();
    if (definingOperation) {
        int64_t alignment =
            llvm::TypeSwitch<Operation*, int64_t>(definingOperation)
                .Case<memref::AllocOp, memref::AllocaOp>([&](auto allocation) {
                    if (isUBBuffer(allocation.getMemref()))
                        return static_cast<int64_t>(ascendc::ubBlockSize);
                    if (auto attribute = allocation.getAlignment())
                        return static_cast<int64_t>(*attribute);
                    return static_cast<int64_t>(dataLayout.getTypeABIAlignment(
                        cast<MemRefType>(allocation.getMemref().getType()).getElementType()));
                })
                .Case<memref::GetGlobalOp>([&](memref::GetGlobalOp getGlobal) {
                    auto global =
                        SymbolTable::lookupNearestSymbolFrom<memref::GlobalOp>(getGlobal, getGlobal.getNameAttr());
                    if (!global)
                        return kUnknownDivisibility;
                    if (auto attribute = global.getAlignment())
                        return static_cast<int64_t>(*attribute);
                    return static_cast<int64_t>(dataLayout.getTypeABIAlignment(global.getType().getElementType()));
                })
                .Case<memref::CastOp>(
                    [&](auto castOp) { return getBasePointerAlignment(castOp.getSource(), dataLayout); })
                .Case<memref::ReinterpretCastOp>(
                    [&](auto castOp) { return getBasePointerAlignment(castOp.getSource(), dataLayout); })
                .Case<ascvf2::ToBufferOp>(
                    [&](auto toBuffer) { return getBasePointerAlignment(toBuffer.getTensor(), dataLayout); })
                .Default(kUnknownDivisibility);
        if (alignment != kUnknownDivisibility)
            return alignment;
    }
    return isUBBuffer(buffer) ? static_cast<int64_t>(ascendc::ubBlockSize) : kUnknownDivisibility;
}

// Returns the divisibility of the byte offset that the transfer indices add to the aligned base pointer.
FailureOr<int64_t> getOffsetDivisibility(MemRefType sourceType, ValueRange indices)
{
    auto elementSize = ascvf2::getElementSizeInBytes(sourceType.getElementType());
    if (failed(elementSize))
        return failure();
    SmallVector<int64_t> strides;
    int64_t offset;
    if (failed(sourceType.getStridesAndOffset(strides, offset)))
        return failure();
    if (offset == ShapedType::kDynamic || indices.size() != strides.size())
        return failure();
    int64_t divisibility = magnitudeDivisibility(offset);
    for (auto [index, stride] : llvm::zip_equal(indices, strides)) {
        if (stride == ShapedType::kDynamic)
            return failure();
        divisibility = commonDivisibility(
            divisibility, multiplyDivisibility(getIndexDivisibility(index), magnitudeDivisibility(stride)));
    }
    return multiplyDivisibility(divisibility, static_cast<int64_t>(*elementSize));
}

// Marks the transfer when its accessed address cannot be proven to be a multiple of the 32-byte AscendC UB block size.
void markUnaligned(Operation* operation, Value source, ValueRange indices, const DataLayout& dataLayout)
{
    auto sourceType = dyn_cast<MemRefType>(source.getType());
    if (!sourceType)
        return;
    auto offsetDivisibility = getOffsetDivisibility(sourceType, indices);
    if (failed(offsetDivisibility))
        return;
    int64_t addressDivisibility = commonDivisibility(getBasePointerAlignment(source, dataLayout), *offsetDivisibility);
    if (addressDivisibility % kAlignmentBytes != 0)
        operation->setAttr(ascvf2::unalignAttr, UnitAttr::get(operation->getContext()));
}

struct MarkTransferAlignmentPass : public ascvf2::impl::MarkTransferAlignmentBase<MarkTransferAlignmentPass> {
    void runOnOperation() override
    {
        func::FuncOp func = getOperation();
        if (!func->getAttr(ascvf2::vectorFuncAttr))
            return;
        DataLayout dataLayout = DataLayout::closest(func.getOperation());
        func->walk([&](vector::TransferReadOp readOp) {
            markUnaligned(readOp, readOp.getBase(), readOp.getIndices(), dataLayout);
        });
        func->walk([&](vector::TransferWriteOp writeOp) {
            markUnaligned(writeOp, writeOp.getBase(), writeOp.getIndices(), dataLayout);
        });
    }
};

} // namespace

std::unique_ptr<Pass> mlir::ascvf2::createMarkTransferAlignmentPass()
{
    return std::make_unique<MarkTransferAlignmentPass>();
}
