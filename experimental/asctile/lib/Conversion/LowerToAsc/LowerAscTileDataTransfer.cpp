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
#include "asctile/Dialect/AscTile/IR/AscTile.h"
#include "asctile/Dialect/AscTile/Utils/Attributes.h"
#include "asctile/Dialect/AscTile/Utils/Utils.h"
#include "asctile/Dialect/AscendC/Utils/Attributes.h"

#include "ascir/Dialect/Asc/IR/Asc.h"
#include "ascir/Dialect/Asc/Utils/Constants.h"
#include "ascir/Dialect/Asc/Utils/Utils.h"
#include "ascir/Dialect/EmitAsc/IR/EmitAsc.h"
#include "ascir/Dialect/EmitAsc/Utils/InitStructBuilder.h"
#include "ascir/Dialect/Utils/ConstantOpBuilder.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/EmitC/IR/EmitC.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Pass/Pass.h"

#include "Common.h"

namespace mlir {
namespace asclower {
#define GEN_PASS_DEF_LOWERASCTILEDATATRANSFER
#include "asctile/Conversion/LowerToAsc/Passes.h.inc"
} // namespace asclower
} // namespace mlir

using namespace mlir;
using namespace mlir::asclower;

namespace {

constexpr int64_t fractalNum = 2;

Value linearizeOffset(OpBuilder& builder, Location loc, ArrayRef<Value> tensorShape, ValueRange offsets)
{
    ascir::ConstantOpBuilder consts(builder);
    assert(offsets.size() == tensorShape.size() && "must be one offset for each dimension");
    Value linearOffset = consts.i32(0);
    Value stride = consts.i32(1);
    for (size_t i = tensorShape.size(); i-- > 0;) {
        Value next = builder.create<arith::MulIOp>(loc, offsets[i], stride);
        linearOffset = builder.create<arith::AddIOp>(loc, linearOffset, next);
        stride = builder.create<arith::MulIOp>(loc, tensorShape[i], stride);
    }
    return linearOffset;
}

SmallVector<Value> getStaticShape(OpBuilder& builder, ShapedType type)
{
    ascir::ConstantOpBuilder consts(builder);
    SmallVector<Value> shape;
    for (auto dim : type.getShape())
        shape.push_back(consts.i32(dim));
    return shape;
}

struct TensorInfo {
    SmallVector<Value> shape;
    Value tensor;
    ascendc::BaseTensorType type;
};

template <typename T>
SmallVector<T> applyPermute(const SmallVectorImpl<T>& input, ArrayRef<int64_t> permute)
{
    SmallVector<T> result;
    for (auto i : permute) {
        result.push_back(input[i]);
    }
    return result;
}

template <typename T, typename C>
SmallVector<T> reversePermute(const C& input, ArrayRef<int64_t> permute)
{
    assert(input.size() == permute.size());
    SmallVector<T> result;
    result.assign(permute.size(), T{});
    for (size_t i = 0; i < permute.size(); ++i) {
        result[permute[i]] = static_cast<T>(input[i]);
    }
    return result;
}

SmallVector<Value> getStrides(
    ConvertRewriter& rewriter, Location loc, ascir::ConstantOpBuilder& consts, ValueRange shape)
{
    SmallVector<Value> result;
    result.assign(shape.size(), Value{});
    Value stride = consts.i32(1);
    for (size_t i = shape.size() - 1; i + 1 >= 1; --i) {
        result[i] = stride;
        if (i > 0) {
            stride = rewriter.create<arith::MulIOp>(loc, stride, shape[i]);
        }
    }
    return result;
}

SmallVector<int64_t> getStrides(ArrayRef<int64_t> shape)
{
    SmallVector<int64_t> result;
    result.assign(shape.size(), 0);
    int64_t stride = 1;
    for (size_t i = shape.size() - 1; i + 1 >= 1; --i) {
        result[i] = stride;
        stride *= shape[i];
    }
    return result;
}

TensorInfo prepareTensorInfo(ConvertRewriter& rewriter, Location loc, Value base, ValueRange offsets = {})
{
    auto tensorOp = asctile::searchDefiningOp<
        asctile::TensorOp, UnrealizedConversionCastOp, ascendc::GlobalTensorReinterpretCastOp, arith::BitcastOp>(base);
    assert(tensorOp && "can't find root asctile.tensor op");
    SmallVector<Value> shape = asctile::getTensorShape(rewriter, *tensorOp);
    Value tensor = rewriter.getRemappedValue(base);
    auto type = cast<ascendc::BaseTensorType>(tensor.getType());
    if (!offsets.empty()) {
        Value linearOffset = linearizeOffset(rewriter, loc, shape, offsets);
        tensor = rewriter.create<ascendc::GlobalTensorSubIndexOp>(loc, type, tensor, linearOffset);
        assert(
            type.getElementType().getIntOrFloatBitWidth() ==
            tensorOp->getType().getElementType().getIntOrFloatBitWidth());
    }
    return {shape, tensor, type};
}

std::optional<ascendc::QuantMode> getQuantizeMode(
    ascendc::BaseTensorType srcType, ascendc::BaseTensorType dstType, ConvertRewriter& rewriter)
{
    auto srcElType = srcType.getElementType();
    auto dstElType = dstType.getElementType();
    auto floatType = rewriter.getF32Type();
    auto halfType = rewriter.getF16Type();
    auto int32Type = rewriter.getIntegerType(32);
    auto int8Type = rewriter.getIntegerType(8);
    auto uint8Type = rewriter.getIntegerType(8, false);
    if (srcElType == floatType && dstElType == floatType) {
        return ascendc::QuantMode::NoQuant;
    }
    if (srcElType == floatType && dstElType == halfType) {
        return ascendc::QuantMode::F322F16;
    }
    if (srcElType == floatType && dstElType == rewriter.getBF16Type()) {
        return ascendc::QuantMode::F322BF16;
    }
    if (srcElType == int32Type && dstElType == halfType) {
        return ascendc::QuantMode::DEQF16;
    }
    if (srcElType == floatType && (dstElType == int8Type || dstElType == uint8Type)) {
        return ascendc::QuantMode::QF322B8_PRE;
    }
    if (srcElType == int32Type && (dstElType == int8Type || dstElType == uint8Type)) {
        return ascendc::QuantMode::REQ8;
    }
    // TODO: Add support for VDEQF16, VQF322B8_PRE, VREQ8
    return std::nullopt;
}

// Clamp the transfer extent along `dim` to both the remaining GM range and the local tile bound.
// A tile starting at a negative offset is outside GM and transfers zero elements.
Value calculateCopyCount(
    ConvertRewriter& rewriter, Location loc, int64_t tileSize, ValueRange gmShape, ValueRange offsets,
    ValueRange realShape, size_t dim)
{
    ascir::ConstantOpBuilder consts(rewriter);
    Value zero = consts.i32(0);
    Value offset = rewriter.getRemappedValue(offsets[dim]);
    Value nonNegative = rewriter.createOrFold<arith::CmpIOp>(loc, arith::CmpIPredicate::sge, offset, zero);
    // Treat negative offsets as the end of the axis before subtracting, including INT_MIN.
    Value safeOffset = rewriter.createOrFold<arith::SelectOp>(loc, nonNegative, offset, gmShape[dim]);
    Value remaining = rewriter.createOrFold<arith::SubIOp>(loc, gmShape[dim], safeOffset);
    Value extent = rewriter.createOrFold<arith::MinSIOp>(loc, remaining, consts.i32(tileSize));
    if (!realShape.empty())
        extent = rewriter.createOrFold<arith::MinSIOp>(loc, extent, rewriter.getRemappedValue(realShape[dim]));
    return rewriter.createOrFold<arith::MaxSIOp>(loc, zero, extent);
}

Value calculateCopyCount(
    ConvertRewriter& rewriter, Location loc, ArrayRef<int64_t> localShape, ValueRange gmShape, ValueRange offsets,
    ValueRange realShape, size_t dim)
{
    return calculateCopyCount(rewriter, loc, localShape[dim], gmShape, offsets, realShape, dim);
}

void setCopyDirection(ascendc::DataCopyOp op, Value src, Value dst)
{
    auto srcPos = ascendc::TPosition::GM;
    auto dstPos = ascendc::TPosition::GM;
    if (auto tensor = src.getDefiningOp<ascendc::LocalTensorAutoOp>())
        srcPos = tensor.getPosition();
    if (auto tensor = dst.getDefiningOp<ascendc::LocalTensorAutoOp>())
        dstPos = tensor.getPosition();
    op.setDirection(srcPos, dstPos);
}

void setCopyDirection(ascendc::DataCopyOp op) { setCopyDirection(op, op.getSrc(), op.getDst()); }

struct ConvertLoadToUB : ConvertOp<asctile::LoadOp> {
    using ConvertOp::ConvertOp;
    using ConvertOp::createTensorOp;

    LogicalResult matchAndRewrite(asctile::LoadOp op, ConvertRewriter& rewriter) const override
    {
        auto opType = op.getType();
        auto dstLoc = opType.getLoc();
        if (dstLoc != asctile::TensorLocation::UB || op->hasAttr(asctile::attr::transposeDims))
            return failure();
        auto loc = op.getLoc();
        auto offsets = op.getOffsets();
        TensorInfo srcInfo = prepareTensorInfo(rewriter, loc, op.getBase(), offsets);
        auto dst = createTensorOp(rewriter, loc, opType, locationToPosition(dstLoc)).getResult();
        auto dstType = dst.getType();
        auto dstShape = dstType.getShape();
        ascir::ConstantOpBuilder consts(rewriter);
        auto const0 = consts.i32(0);
        auto const1 = consts.i32(1);
        auto padValue = rewriter.getRemappedValue(op.getPadValue());
        auto typeSizeValue = consts.i32(ascendc::getElementTypeSize(dstType));
        Value dstLastDim = consts.i32(dstShape.back());
        Value srcLastDim = srcInfo.shape.back();
        Value tailElementsLastDim = rewriter.create<arith::SubIOp>(loc, srcLastDim, offsets.back());
        auto tailNegCond = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, tailElementsLastDim, const0);
        Value tailElements = rewriter.create<arith::SelectOp>(loc, tailNegCond, const0, tailElementsLastDim);
        Value minTailElements = rewriter.create<arith::MinSIOp>(loc, dstLastDim, tailElements);
        Value blockLen, srcStrideElements;
        auto realShape = op.getRealShape();
        auto hasRealShape = !realShape.empty();
        if (hasRealShape) {
            Value realLastDim = rewriter.getRemappedValue(realShape.back());
            Value realTailElements = rewriter.create<arith::MinSIOp>(loc, realLastDim, tailElements);
            blockLen = rewriter.create<arith::MulIOp>(loc, realTailElements, typeSizeValue);
            srcStrideElements = rewriter.create<arith::SubIOp>(loc, srcLastDim, realTailElements);
        } else {
            blockLen = rewriter.create<arith::MulIOp>(loc, minTailElements, typeSizeValue);
            srcStrideElements = rewriter.create<arith::SubIOp>(loc, srcLastDim, minTailElements);
        }
        auto ubBlockSizeValue = consts.i32(ascendc::ubBlockSize);
        auto blockLenRemainder = rewriter.create<arith::RemSIOp>(loc, blockLen, ubBlockSizeValue);
        auto remainderIsZero = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, blockLenRemainder, const0);
        auto rightPadBytes = rewriter.create<arith::SelectOp>(
            loc, remainderIsZero, const0, rewriter.create<arith::SubIOp>(loc, ubBlockSizeValue, blockLenRemainder));
        auto alignedBlockSize = rewriter.create<arith::AddIOp>(loc, blockLen, rightPadBytes);
        auto rowSizeBytes = rewriter.create<arith::MulIOp>(loc, dstLastDim, typeSizeValue);
        if (hasRealShape) {
            auto hasGap =
                rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt, rowSizeBytes, alignedBlockSize);
            auto ifHasGap = rewriter.create<scf::IfOp>(loc, hasGap, false);
            ConvertRewriter::InsertionGuard guard(rewriter);
            rewriter.setInsertionPointToStart(ifHasGap.thenBlock());
            rewriter.create<ascendc::DuplicateL2Op>(loc, dst, padValue, const0);
        }
        Value blockCount = const1;
        if (dstShape.size() > 1) {
            // innerRows = max(0, min(srcRows, dstRows + offsetRows) - offsetRows)
            // If realShape is provided, further limit innerRows to realShape[0]
            auto srcRows = srcInfo.shape[0];
            auto dstRows = consts.i32(dstShape[0]);
            auto offsetRows = offsets[0];
            auto endPos = rewriter.create<arith::AddIOp>(loc, dstRows, offsetRows);
            auto clampedEnd = rewriter.create<arith::MinSIOp>(loc, srcRows, endPos);
            auto rowCount = rewriter.create<arith::SubIOp>(loc, clampedEnd, offsetRows);
            Value innerRows = rewriter.create<arith::MaxSIOp>(loc, const0, rowCount);
            if (!realShape.empty()) {
                Value realRows = rewriter.getRemappedValue(realShape[0]);
                innerRows = rewriter.create<arith::MinSIOp>(loc, innerRows, realRows);
            }
            blockCount = innerRows;
            if (hasRealShape) {
                auto padRows = rewriter.create<arith::SubIOp>(loc, dstRows, innerRows);
                auto padRowsIsPositive =
                    rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt, padRows, const0);
                auto ifPadRows = rewriter.create<scf::IfOp>(loc, padRowsIsPositive, false);
                ConvertRewriter::InsertionGuard guard(rewriter);
                rewriter.setInsertionPointToStart(ifPadRows.thenBlock());
                auto dstCols = consts.i32(dstShape.back());
                auto padOffset = rewriter.create<arith::MulIOp>(loc, innerRows, dstCols);
                auto padTensor = rewriter.create<ascendc::LocalTensorSubIndexOp>(loc, dstType, dst, padOffset);
                auto padCalCount = rewriter.create<arith::MulIOp>(loc, padRows, dstCols);
                auto dupOp = rewriter.create<ascendc::DuplicateL2Op>(loc, padTensor, padValue, padCalCount);
                dupOp->setAttr(ascendc::attr::calCountSet, rewriter.getUnitAttr());
            }
        }
        auto srcStride = rewriter.create<arith::MulIOp>(loc, srcStrideElements, typeSizeValue);
        auto rightPadElements = rewriter.create<arith::DivSIOp>(loc, rightPadBytes, typeSizeValue);
        auto dstStrideBytes = rewriter.create<arith::SubIOp>(loc, rowSizeBytes, alignedBlockSize);
        auto dstStrideDataBlocks = rewriter.create<arith::DivSIOp>(loc, dstStrideBytes, ubBlockSizeValue);
        auto ui32Type = rewriter.getIntegerType(32, false);
        auto extParams = rewriter.create<ascendc::ConstructOp>(
            loc, rewriter.getType<ascendc::DataCopyExtParamsType>(),
            ValueRange{blockCount, blockLen, srcStride, dstStrideDataBlocks, const0},
            rewriter.getTypeArrayAttr({rewriter.getIntegerType(16, false), ui32Type, ui32Type, ui32Type, ui32Type}));
        auto padExtParams = rewriter.create<ascendc::ConstructOp>(
            loc, rewriter.getType<ascendc::DataCopyPadExtParamsType>(getElementTypeOrSelf(dstType)),
            ValueRange{const1, const0, rightPadElements, padValue},
            rewriter.getTypeArrayAttr(
                {rewriter.getI32Type(), rewriter.getI32Type(), rewriter.getIntegerType(8, false), padValue.getType()}));
        auto copyOp = rewriter.create<ascendc::DataCopyPadExtL0Op>(loc, dst, srcInfo.tensor, extParams, padExtParams);
        setCopyDirection(copyOp);
        rewriter.replaceOp(op, dst);
        return success();
    }
};

struct ConvertLoadToUBWithTranspose : ConvertOp<asctile::LoadOp> {
    using ConvertOp::ConvertOp;
    using ConvertOp::createTensorOp;

    static void createTilePadding(
        ConvertRewriter& rewriter, Location loc, Value value, ValueRange copyCount, ArrayRef<int64_t> tensorShape,
        Value padValue)
    {
        ascir::ConstantOpBuilder consts(rewriter);
        auto const0 = consts.i32(0);
        Value needDuplicateFull = consts.i1(false);
        for (size_t i = copyCount.size() - 1; i + 1 > 1; --i) {
            Value padCount = rewriter.create<arith::SubIOp>(loc, consts.i32(tensorShape[i]), copyCount[i]);
            Value needPadding = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt, padCount, const0);
            needDuplicateFull = rewriter.create<arith::OrIOp>(loc, needDuplicateFull, needPadding);
        }
        Value firstDimPadding = rewriter.create<arith::SubIOp>(loc, consts.i32(tensorShape.front()), copyCount.front());
        Value needDuplicateLast =
            rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt, firstDimPadding, const0);
        auto ifDuplicateFullOp = rewriter.create<scf::IfOp>(loc, needDuplicateFull, true);
        {
            ConvertRewriter::InsertionGuard guard(rewriter);
            rewriter.setInsertionPointToStart(ifDuplicateFullOp.thenBlock());
            rewriter.create<ascendc::DuplicateL2Op>(loc, value, padValue, const0);
        }
        {
            ConvertRewriter::InsertionGuard guard(rewriter);
            rewriter.setInsertionPointToStart(ifDuplicateFullOp.elseBlock());
            auto ifDuplicateLast = rewriter.create<scf::IfOp>(loc, needDuplicateLast, false);
            {
                ConvertRewriter::InsertionGuard guard(rewriter);
                rewriter.setInsertionPointToStart(ifDuplicateLast.thenBlock());
                auto strides = getStrides(tensorShape);
                Value firstDimStride = consts.i32(strides.front());
                Value padOffset = rewriter.create<arith::MulIOp>(loc, firstDimStride, copyCount.front());
                auto padTensor =
                    rewriter.create<ascendc::LocalTensorSubIndexOp>(loc, value.getType(), value, padOffset);
                auto padCalCount = rewriter.create<arith::MulIOp>(loc, firstDimStride, firstDimPadding);
                auto dupOp = rewriter.create<ascendc::DuplicateL2Op>(loc, padTensor, padValue, padCalCount);
                dupOp->setAttr(ascendc::attr::calCountSet, rewriter.getUnitAttr());
            }
        }
    }

    LogicalResult matchAndRewrite(asctile::LoadOp op, ConvertRewriter& rewriter) const override
    {
        auto opType = op.getType();
        auto dstLoc = opType.getLoc();
        if (dstLoc != asctile::TensorLocation::UB)
            return failure();
        auto transposeAttrs = op->getAttrOfType<DenseI32ArrayAttr>(asctile::attr::transposeDims);
        if (!transposeAttrs)
            return failure();
        auto loc = op.getLoc();
        TensorInfo srcInfo = prepareTensorInfo(rewriter, loc, op.getBase(), op.getOffsets());
        auto dst = createTensorOp(rewriter, loc, opType, locationToPosition(dstLoc)).getResult();
        auto dstShape = dst.getType().getShape();
        ascir::ConstantOpBuilder consts(rewriter);
        auto const1 = consts.i32(1);
        auto padValue = rewriter.getRemappedValue(op.getPadValue());
        SmallVector<int64_t> dimsOrder{static_cast<ArrayRef<int32_t>>(transposeAttrs)};
        auto dimCount = dimsOrder.size();

        SmallVector<int64_t> readShape = reversePermute<int64_t>(dstShape, dimsOrder);
        SmallVector<Value> copyCount;
        for (size_t i = 0; i < dimCount; ++i) {
            copyCount.push_back(
                calculateCopyCount(rewriter, loc, readShape, srcInfo.shape, op.getOffsets(), op.getRealShape(), i));
        }
        SmallVector<Value> srcStrides = getStrides(rewriter, loc, consts, srcInfo.shape);
        SmallVector<int32_t> dstStrides = reversePermute<int32_t>(getStrides(dstShape), dimsOrder);
        SmallVector<int32_t> padLeft(dimCount, 0);
        SmallVector<int32_t> padRight(dimCount, 0);

        if (!op.getRealShape().empty()) {
            createTilePadding(rewriter, loc, dst, applyPermute(copyCount, dimsOrder), dstShape, padValue);
        }
        auto paramsType = rewriter.getType<ascendc::NdDmaParamsType>(srcInfo.type.getElementType(), dimCount);
        auto params = rewriter.create<ascendc::NdDmaParamsOp>(
            loc, paramsType, dimCount, padValue, copyCount, srcStrides, rewriter.getI32ArrayAttr(dstStrides),
            rewriter.getI32ArrayAttr(padLeft), rewriter.getI32ArrayAttr(padRight));
        auto copyOp = rewriter.create<ascendc::DataCopyNdDmaOp>(loc, dst, srcInfo.tensor, params.getResult(), dimCount);
        setCopyDirection(copyOp);
        rewriter.replaceOp(op, dst);
        return success();
    }
};

struct ConvertLoadToL1 : ConvertOp<asctile::LoadOp> {
    using ConvertOp::ConvertOp;
    using ConvertOp::createTensorOp;

    LogicalResult matchAndRewrite(asctile::LoadOp op, ConvertRewriter& rewriter) const override
    {
        auto opType = op.getType();
        auto dstLoc = opType.getLoc();
        if (dstLoc != asctile::TensorLocation::L1 || op->hasAttr(asctile::attr::loadScale))
            return failure();
        auto loc = op.getLoc();
        auto dstShape = opType.getShape();
        ascir::ConstantOpBuilder consts(rewriter);
        auto const0 = consts.i32(0);
        auto const1 = consts.i32(1);
        if (op->hasAttrOfType<UnitAttr>(asctile::attr::isBias)) {
            if (dstShape.size() != 1)
                return op.emitError() << "L1 load must be 1D for bias";
            TensorInfo srcInfo = prepareTensorInfo(rewriter, loc, op.getBase(), op.getOffsets());
            auto dst = createTensorOp(rewriter, loc, opType).getResult();
            auto calCount = consts.i32(dstShape[0]);
            auto copyOp = rewriter.create<ascendc::DataCopyL2Op>(loc, dst, srcInfo.tensor, calCount);
            setCopyDirection(copyOp);
            rewriter.replaceOp(op, dst);
            return success();
        }
        if (dstShape.size() != 2 || op.getBase().getType().getRank() != 2 || op.getOffsets().size() != 2)
            return op.emitOpError("L1 matrix load requires a 2D tile, a 2D global tensor and two offsets");
        auto ui16Type = rewriter.getIntegerType(16, false);
        auto ui32Type = rewriter.getIntegerType(32, false);
        auto ui64Type = rewriter.getIntegerType(64, false);
        auto argTypes = rewriter.getTypeArrayAttr(
            TypeRange{ui16Type, ui16Type, ui32Type, ui64Type, ui32Type, ui16Type, ui16Type, ui64Type});
        bool isMatrixA = op->hasAttr(asctile::attr::isMatrixA);
        bool isTransposeAL1 = op->hasAttrOfType<UnitAttr>(asctile::attr::transposeAL1);
        bool isTransposeBL1 = op->hasAttrOfType<UnitAttr>(asctile::attr::transposeBL1);
        bool isL1Transpose = isTransposeAL1 || isTransposeBL1;
        TensorInfo srcInfo = prepareTensorInfo(rewriter, loc, op.getBase());
        auto offsets = op.getOffsets();
        auto realShape = op.getRealShape();
        Value nValue =
            calculateCopyCount(rewriter, loc, dstShape[isL1Transpose ? 1 : 0], srcInfo.shape, offsets, realShape, 0);
        Value dValue =
            calculateCopyCount(rewriter, loc, dstShape[isL1Transpose ? 0 : 1], srcInfo.shape, offsets, realShape, 1);
        auto elemType = opType.getElementType();
        auto elementSize = ascendc::getElementTypeSize(opType);
        if (elementSize != 1 && elementSize != 2 && elementSize != 4)
            return op.emitOpError("L1 matrix load only supports 8-bit, 16-bit and 32-bit element types");
        // CANN C310 Fill only handles 16-bit and 32-bit types; widen 8-bit block fills to ui16.
        Type fillElemType = elementSize == 1 ? ui16Type : elemType;
        auto constArgTypes = rewriter.getTypeArrayAttr(TypeRange{ui16Type, ui16Type, ui16Type, fillElemType});
        int64_t cubeKBlockSize = ascendc::cubeKBlockBytes / elementSize;
        auto c0Size = consts.i32(cubeKBlockSize);
        bool isDn2Nz = isMatrixA && isTransposeAL1;
        Value padVal = op.getPadValue() ? rewriter.getRemappedValue(op.getPadValue()) : Value();
        bool isZeroPad = !padVal || matchPattern(padVal, m_AnyZeroFloat()) || matchPattern(padVal, m_Zero());
        // ND/DN-to-NZ zeroes the unused lanes of a partial C0 block. Fill can only write whole blocks.
        if (!realShape.empty() && !isZeroPad) {
            APInt innerDim;
            if (!matchPattern(isDn2Nz ? nValue : dValue, m_ConstantInt(&innerDim)) ||
                innerDim.getSExtValue() % cubeKBlockSize != 0)
                return op.emitError()
                       << "non-zero pad_value for L1 load requires a statically known inner extent aligned to "
                       << cubeKBlockSize << " elements after GM clipping";
        }
        Value fillVal = const0;
        if (!realShape.empty() && !isZeroPad) {
            if (elementSize == 1) {
                Value byteVal = padVal;
                if (!byteVal.getType().isSignlessInteger(8))
                    byteVal = rewriter.createOrFold<arith::BitcastOp>(loc, rewriter.getI8Type(), byteVal);
                Value lo = rewriter.createOrFold<arith::ExtUIOp>(loc, rewriter.getI32Type(), byteVal);
                Value hi = rewriter.createOrFold<arith::ShLIOp>(loc, lo, consts.i32(8));
                fillVal = rewriter.createOrFold<arith::OrIOp>(loc, lo, hi);
            } else {
                fillVal = padVal;
            }
        }
        int64_t nzRows = isTransposeBL1 ? dstShape[1] : dstShape[0];
        int64_t nzCols = isTransposeBL1 ? dstShape[0] : dstShape[1];
        int64_t nzTotalRows =
            (nzRows == 1 && isMatrixA) ? 1 : static_cast<int64_t>(llvm::alignTo(nzRows, ascendc::cubeBlockSize));
        int64_t nzTotalColBlocks = llvm::divideCeilSigned(nzCols, cubeKBlockSize);
        Value nzValidRows = isDn2Nz ? dValue : nValue;
        Value nzValidCols = isDn2Nz ? nValue : dValue;
        // A transposed B remains in GM order in L1. Account for different row and C0 alignment.
        auto dstType = cast<ascendc::LocalTensorType>(typeConverter->convertType(opType));
        auto pos = locationToPosition(dstLoc);
        TypedValue<ascendc::LocalTensorType> dst;
        if (isTransposeBL1 && nzTotalRows * nzTotalColBlocks * ascendc::cubeKBlockBytes >
                                  ascendc::getTypeSizeCubeBlockAlign(dstType, pos)) {
            auto physical = createTensorOp(rewriter, loc, {nzRows, nzCols}, elemType, pos);
            dst = rewriter.create<ascendc::LocalTensorReinterpretCastOp>(loc, dstType, physical).getResult();
        } else {
            dst = createTensorOp(rewriter, loc, opType).getResult();
        }
        Value hasRows = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt, nValue, const0);
        Value hasCols = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt, dValue, const0);
        Value hasCopy = rewriter.create<arith::AndIOp>(loc, hasRows, hasCols);
        auto copyIf = rewriter.create<scf::IfOp>(loc, hasCopy);
        {
            ConvertRewriter::InsertionGuard guard(rewriter);
            rewriter.setInsertionPointToStart(copyIf.thenBlock());
            auto linearOffset = linearizeOffset(rewriter, loc, srcInfo.shape, offsets);
            srcInfo.tensor =
                rewriter.create<ascendc::GlobalTensorSubIndexOp>(loc, srcInfo.type, srcInfo.tensor, linearOffset);
            auto dstNzC0Stride = consts.i32(static_cast<int32_t>(nzTotalRows));
            if (isDn2Nz) {
                auto dn2NzParams = rewriter.create<ascendc::ConstructOp>(
                    loc, rewriter.getType<ascendc::Dn2NzParamsType>(),
                    ValueRange{const1, dValue, nValue, const0, srcInfo.shape[1], dstNzC0Stride, const1, const0},
                    argTypes);
                auto copyOp = rewriter.create<ascendc::DataCopyL2Op>(loc, dst, srcInfo.tensor, dn2NzParams);
                copyOp.setDirection(ascendc::TPosition::GM, pos);
            } else {
                constexpr int64_t maxSrcDValue = 65535;
                auto needsLoop = rewriter.create<arith::CmpIOp>(
                    loc, arith::CmpIPredicate::sgt, srcInfo.shape[1], consts.i32(maxSrcDValue));
                auto ifOp = rewriter.create<scf::IfOp>(loc, needsLoop, /*withElseRegion=*/true);
                {
                    ConvertRewriter::InsertionGuard loopGuard(rewriter);
                    rewriter.setInsertionPointToStart(ifOp.thenBlock());
                    auto dstType = dst.getType();
                    auto forOp = rewriter.create<scf::ForOp>(loc, const0, nValue, const1);
                    rewriter.setInsertionPointToStart(forOp.getBody());
                    auto rowIdx = forOp.getInductionVar();
                    auto srcRowOffset = rewriter.create<arith::MulIOp>(loc, rowIdx, srcInfo.shape[1]);
                    auto srcTensorWithOffset = rewriter.create<ascendc::GlobalTensorSubIndexOp>(
                        loc, srcInfo.type, srcInfo.tensor, srcRowOffset);
                    auto dstRowOffset = rewriter.create<arith::MulIOp>(loc, rowIdx, c0Size);
                    auto dstTensorWithOffset =
                        rewriter.create<ascendc::LocalTensorSubIndexOp>(loc, dstType, dst, dstRowOffset);
                    auto nd2NzParams = rewriter.create<ascendc::ConstructOp>(
                        loc, rewriter.getType<ascendc::Nd2NzParamsType>(),
                        ValueRange{const1, const1, dValue, const0, dValue, dstNzC0Stride, const1, const0}, argTypes);
                    auto copyOp = rewriter.create<ascendc::DataCopyL2Op>(
                        loc, dstTensorWithOffset, srcTensorWithOffset, nd2NzParams);
                    copyOp.setDirection(ascendc::TPosition::GM, pos);
                }
                {
                    ConvertRewriter::InsertionGuard elseGuard(rewriter);
                    rewriter.setInsertionPointToStart(ifOp.elseBlock());
                    auto nd2NzParams = rewriter.create<ascendc::ConstructOp>(
                        loc, rewriter.getType<ascendc::Nd2NzParamsType>(),
                        ValueRange{const1, nValue, dValue, const0, srcInfo.shape[1], dstNzC0Stride, const1, const0},
                        argTypes);
                    auto copyOp = rewriter.create<ascendc::DataCopyL2Op>(loc, dst, srcInfo.tensor, nd2NzParams);
                    copyOp.setDirection(ascendc::TPosition::GM, pos);
                }
            }
        }
        // With no transfer, the column fill covers the entire tile.
        Value copiedCols = rewriter.create<arith::SelectOp>(loc, hasCopy, nzValidCols, const0);
        auto nzValidColBlocks = rewriter.create<arith::CeilDivSIOp>(loc, copiedCols, c0Size);
        auto rowPadCount =
            rewriter.create<arith::SubIOp>(loc, consts.i32(static_cast<int32_t>(nzTotalRows)), nzValidRows);
        auto needsRowPad = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt, rowPadCount, const0);
        auto emitL1Fill = [&](Value padTensor, Value repeatTimes, Value blockNum, Value dstGap) {
            if (elementSize == 1) {
                auto fillType = cast<ascendc::LocalTensorType>(padTensor.getType()).cloneWith(std::nullopt, ui16Type);
                padTensor = rewriter.create<ascendc::LocalTensorReinterpretCastOp>(loc, fillType, padTensor);
            }
            Type actualFillType = cast<ascendc::LocalTensorType>(padTensor.getType()).getElementType();
            assert(
                (actualFillType.isBF16() || actualFillType.isF16() || actualFillType.isInteger(16) ||
                 actualFillType.isF32() || actualFillType.isInteger(32)) &&
                "C310 FillOp only supports bf16, f16, 16-bit integers, f32, and 32-bit integers");
            auto params = rewriter.create<ascendc::ConstructOp>(
                loc, rewriter.getType<ascendc::InitConstValueParamsType>(),
                ValueRange{repeatTimes, blockNum, dstGap, fillVal}, constArgTypes);
            rewriter.create<ascendc::FillOp>(loc, padTensor, params.getResult());
        };
        auto rowPadIf = rewriter.create<scf::IfOp>(loc, rewriter.create<arith::AndIOp>(loc, hasCopy, needsRowPad));
        {
            ConvertRewriter::InsertionGuard padGuard(rewriter);
            rewriter.setInsertionPointToStart(rowPadIf.thenBlock());
            auto rowOffset = rewriter.create<arith::MulIOp>(loc, nzValidRows, c0Size);
            auto padTensor = rewriter.create<ascendc::LocalTensorSubIndexOp>(loc, dst.getType(), dst, rowOffset);
            emitL1Fill(padTensor, nzValidColBlocks, rowPadCount, nzValidRows);
        }
        auto colPadBlocks =
            rewriter.create<arith::SubIOp>(loc, consts.i32(static_cast<int32_t>(nzTotalColBlocks)), nzValidColBlocks);
        auto needsColPad = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt, colPadBlocks, const0);
        auto colPadIf = rewriter.create<scf::IfOp>(loc, needsColPad);
        {
            ConvertRewriter::InsertionGuard padGuard(rewriter);
            rewriter.setInsertionPointToStart(colPadIf.thenBlock());
            auto colOffset = rewriter.create<arith::MulIOp>(
                loc, nzValidColBlocks, consts.i32(static_cast<int32_t>(nzTotalRows * cubeKBlockSize)));
            auto blockNum =
                rewriter.create<arith::MulIOp>(loc, colPadBlocks, consts.i32(static_cast<int32_t>(nzTotalRows)));
            auto padTensor = rewriter.create<ascendc::LocalTensorSubIndexOp>(loc, dst.getType(), dst, colOffset);
            emitL1Fill(padTensor, const1, blockNum, const0);
        }
        rewriter.replaceOp(op, dst);
        return success();
    }
};

struct ConvertStore : ConvertOp<asctile::StoreOp> {
    using ConvertOp::ConvertOp;
    using ConvertOp::createTensorOp;

    static bool needLoopMode(ArrayRef<int64_t> shape)
    {
        for (size_t dim = 0; dim + 2 < shape.size(); ++dim) {
            if (shape[dim] > 1)
                return true;
        }
        return false;
    }
    static bool checkShape(ArrayRef<int64_t> shape)
    {
        for (size_t dim = 0; dim + 4 < shape.size(); ++dim) {
            if (shape[dim] > 1)
                return false;
        }
        return true;
    }
    static SmallVector<Value> makeLoopModeValues(
        ConvertRewriter& rewriter, Location loc, ascir::ConstantOpBuilder& consts, ValueRange dstShape,
        ArrayRef<int64_t> srcShape, Value typeSize, ValueRange offsets, ValueRange realShape)
    {
        Value loop1Size =
            calculateCopyCount(rewriter, loc, srcShape, dstShape, offsets, realShape, srcShape.size() - 3);
        Value loop2Size =
            srcShape.size() == 3 ?
                consts.i32(1) :
                calculateCopyCount(rewriter, loc, srcShape, dstShape, offsets, realShape, srcShape.size() - 4);
        Value dim0SrcStride = rewriter.create<arith::MulIOp>(loc, consts.i32(srcShape[srcShape.size() - 1]), typeSize);
        Value dim1SrcStride =
            rewriter.create<arith::MulIOp>(loc, dim0SrcStride, consts.i32(srcShape[srcShape.size() - 2]));
        Value dim2SrcStride =
            rewriter.create<arith::MulIOp>(loc, dim1SrcStride, consts.i32(srcShape[srcShape.size() - 3]));

        Value dim0DstStride = rewriter.create<arith::MulIOp>(loc, dstShape[dstShape.size() - 1], typeSize);
        Value dim1DstStride = rewriter.create<arith::MulIOp>(loc, dim0DstStride, dstShape[dstShape.size() - 2]);
        Value dim2DstStride = rewriter.create<arith::MulIOp>(loc, dim1DstStride, dstShape[dstShape.size() - 3]);
        return SmallVector<Value>{loop1Size, loop2Size, dim1SrcStride, dim1DstStride, dim2SrcStride, dim2DstStride};
    }

    LogicalResult matchAndRewrite(asctile::StoreOp op, ConvertRewriter& rewriter) const override
    {
        auto value = op.getValue();
        assert(value.getType().getLoc() == asctile::TensorLocation::UB && "tensor must be located in UB");
        Value src = rewriter.getRemappedValue(value);
        auto srcType = cast<ascendc::BaseTensorType>(src.getType());
        SmallVector<Value> srcShape = getStaticShape(rewriter, srcType);
        if (op->hasAttrOfType<DenseI32ArrayAttr>(asctile::attr::transposeDims))
            return failure();
        if (!checkShape(srcType.getShape()))
            return op.emitError("Store tensors with dim > 4 not implemented");
        auto loc = op.getLoc();
        auto offsets = op.getOffsets();
        ascir::ConstantOpBuilder consts(rewriter);
        TensorInfo dstInfo = prepareTensorInfo(rewriter, loc, op.getBase(), offsets);
        auto const0 = consts.i32(0);
        auto ui32Type = rewriter.getIntegerType(32, false);
        auto ui64Type = rewriter.getIntegerType(64, false);
        Value typeSize = consts.i32(ascendc::getElementTypeSize(srcType));
        Value srcLastDim = srcShape.back();
        Value dstLastDim = dstInfo.shape.back();
        Value tailElementsLastDim = rewriter.create<arith::SubIOp>(loc, dstLastDim, offsets.back());
        auto tailNegCond = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, tailElementsLastDim, const0);
        Value tailElements = rewriter.create<arith::SelectOp>(loc, tailNegCond, const0, tailElementsLastDim);
        Value minTailElements;
        auto realShape = op.getRealShape();
        if (realShape.empty()) {
            minTailElements = rewriter.create<arith::MinSIOp>(loc, srcLastDim, tailElements);
        } else {
            Value realLastDim = realShape.back();
            minTailElements = rewriter.create<arith::MinSIOp>(loc, realLastDim, tailElements);
        }
        Value blockLen = rewriter.create<arith::MulIOp>(loc, minTailElements, typeSize);
        Value srcStrideElements = rewriter.create<arith::SubIOp>(loc, srcLastDim, minTailElements);
        Value dstStrideElements = rewriter.create<arith::SubIOp>(loc, dstLastDim, minTailElements);
        Value blockCount = consts.i32(1);
        if (srcShape.size() > 1) {
            blockCount = calculateCopyCount(
                rewriter, loc, srcType.getShape(), dstInfo.shape, offsets, realShape, srcShape.size() - 2);
        }
        Value dataBlockSize = consts.i32(ascendc::ubBlockSize);
        Value srcStrideBytes = rewriter.create<arith::MulIOp>(loc, srcStrideElements, typeSize);
        Value srcStride = rewriter.create<arith::DivSIOp>(loc, srcStrideBytes, dataBlockSize);
        Value dstStride = rewriter.create<arith::MulIOp>(loc, dstStrideElements, typeSize);

        bool multiDim = needLoopMode(srcType.getShape());
        if (multiDim) {
            auto params = makeLoopModeValues(
                rewriter, loc, consts, dstInfo.shape, srcType.getShape(), typeSize, SmallVector<Value>{offsets},
                SmallVector<Value>{realShape});
            auto paramsOp = rewriter.create<ascendc::ConstructOp>(
                loc, rewriter.getType<ascendc::LoopModeParamsType>(), params,
                rewriter.getTypeArrayAttr({ui32Type, ui32Type, ui64Type, ui64Type, ui64Type, ui64Type}));
            auto setParamsOp =
                rewriter.create<ascendc::SetLoopModeParaOp>(loc, paramsOp, ascendc::DataCopyMVType::UB_TO_OUT);
        }
        auto dataCopyExtParams = rewriter.create<ascendc::ConstructOp>(
            loc, rewriter.getType<ascendc::DataCopyExtParamsType>(),
            ValueRange{blockCount, blockLen, srcStride, dstStride, const0},
            rewriter.getTypeArrayAttr({rewriter.getIntegerType(16, false), ui32Type, ui32Type, ui32Type, ui32Type}));
        auto copyOp =
            rewriter.replaceOpWithNewOp<ascendc::DataCopyPadExtL2Op>(op, dstInfo.tensor, src, dataCopyExtParams);
        copyOp.setDirection(ascendc::TPosition::VECCALC, ascendc::TPosition::GM);
        if (multiDim) {
            rewriter.create<ascendc::ResetLoopModeParaOp>(loc, ascendc::DataCopyMVType::UB_TO_OUT);
        }
        return success();
    }
};

struct ConvertStoreWithTranspose : ConvertOp<asctile::StoreOp> {
    using ConvertOp::ConvertOp;
    using ConvertOp::createTensorOp;
    // Do transpose to copy_out in GM. Works only for 3d/4d tensor if last dim unchanged by permute

    LogicalResult matchAndRewrite(asctile::StoreOp op, ConvertRewriter& rewriter) const override
    {
        auto loc = op.getLoc();
        auto offsets = op.getOffsets();
        auto value = op.getValue();
        TensorInfo dstInfo = prepareTensorInfo(rewriter, loc, op.getBase(), offsets);
        Value src = rewriter.getRemappedValue(value);
        auto srcType = cast<ascendc::BaseTensorType>(src.getType());
        assert(value.getType().getLoc() == asctile::TensorLocation::UB && "tensor must be located in UB");
        ascir::ConstantOpBuilder consts(rewriter);
        SmallVector<int64_t> srcShape{srcType.getShape()};

        if (srcType.getShape().size() != 3 && srcType.getShape().size() != 4)
            return failure();
        if (!op->hasAttrOfType<DenseI32ArrayAttr>(asctile::attr::transposeDims))
            return failure();
        auto transposeAttrs = op->getAttrOfType<DenseI32ArrayAttr>(asctile::attr::transposeDims);
        assert(transposeAttrs.size() == srcShape.size());
        SmallVector<int64_t> dimsOrder{transposeAttrs.asArrayRef()};
        assert(transposeAttrs[transposeAttrs.size() - 1] == transposeAttrs.size() - 1);
        auto const0 = consts.i32(0);
        Value typeSize = consts.i32(ascendc::getElementTypeSize(srcType));

        SmallVector<Value> copyCount;
        SmallVector<Value> dstShapeRev = reversePermute<Value>(dstInfo.shape, dimsOrder);
        SmallVector<Value> offsetsRev = reversePermute<Value>(ValueRange{offsets}, dimsOrder);
        SmallVector<Value> realShapeRev =
            op.getRealShape().empty() ? SmallVector<Value>{} : reversePermute<Value>(op.getRealShape(), dimsOrder);
        SmallVector<Value> dstStrides =
            reversePermute<Value>(getStrides(rewriter, loc, consts, dstInfo.shape), dimsOrder);
        SmallVector<int64_t> srcStrides = getStrides(srcShape);
        for (size_t i = 0; i < srcShape.size(); ++i) {
            copyCount.push_back(calculateCopyCount(rewriter, loc, srcShape, dstShapeRev, offsetsRev, realShapeRev, i));
        }

        auto ui32Type = rewriter.getIntegerType(32, false);
        Value blockSize = consts.i32(ascendc::ubBlockSize);
        Value blockCount = copyCount[copyCount.size() - 2];
        Value blockLen = copyCount.back();

        blockLen = rewriter.create<arith::MulIOp>(loc, blockLen, typeSize);
        Value innerSrcStride = consts.i32(srcShape.back());
        innerSrcStride = rewriter.create<arith::SubIOp>(loc, innerSrcStride, copyCount.back());
        innerSrcStride = rewriter.create<arith::MulIOp>(loc, innerSrcStride, typeSize);
        innerSrcStride = rewriter.create<arith::DivSIOp>(loc, innerSrcStride, blockSize);
        Value innerDstStride = dstStrides[dstStrides.size() - 2];
        innerDstStride = rewriter.create<arith::SubIOp>(loc, innerDstStride, copyCount.back());
        innerDstStride = rewriter.create<arith::MulIOp>(loc, innerDstStride, typeSize);

        size_t secondDim = srcShape.size() - 3;
        Value dim0SrcStride = rewriter.create<arith::MulIOp>(loc, consts.i32(srcStrides[secondDim]), typeSize);
        Value dim0DstStride = rewriter.create<arith::MulIOp>(loc, dstStrides[secondDim], typeSize);
        Value dim0CopyCount = copyCount[secondDim];
        Value dim1SrcStride;
        Value dim1DstStride;
        Value dim1CopyCount;
        if (srcShape.size() == 4) {
            size_t firstDim = srcShape.size() - 4;
            dim1SrcStride = rewriter.create<arith::MulIOp>(loc, consts.i32(srcStrides[firstDim]), typeSize);
            dim1DstStride = rewriter.create<arith::MulIOp>(loc, dstStrides[firstDim], typeSize);
            dim1CopyCount = copyCount[firstDim];
        } else {
            dim1SrcStride = blockSize;
            dim1DstStride = blockSize;
            dim1CopyCount = consts.i32(1);
        }
        auto ui64Type = rewriter.getIntegerType(64, false);
        auto params = rewriter.create<ascendc::ConstructOp>(
            loc, rewriter.getType<ascendc::LoopModeParamsType>(),
            ValueRange{dim0CopyCount, dim1CopyCount, dim0SrcStride, dim0DstStride, dim1SrcStride, dim1DstStride},
            rewriter.getTypeArrayAttr({ui32Type, ui32Type, ui64Type, ui64Type, ui64Type, ui64Type}));
        auto setParamsOp = rewriter.create<ascendc::SetLoopModeParaOp>(loc, params, ascendc::DataCopyMVType::UB_TO_OUT);
        auto dataCopyExtParams = rewriter.create<ascendc::ConstructOp>(
            loc, rewriter.getType<ascendc::DataCopyExtParamsType>(),
            ValueRange{blockCount, blockLen, innerSrcStride, innerDstStride, const0},
            rewriter.getTypeArrayAttr({rewriter.getIntegerType(16, false), ui32Type, ui32Type, ui32Type, ui32Type}));
        auto copyOp =
            rewriter.replaceOpWithNewOp<ascendc::DataCopyPadExtL2Op>(op, dstInfo.tensor, src, dataCopyExtParams);
        copyOp.setDirection(ascendc::TPosition::VECCALC, ascendc::TPosition::GM);
        rewriter.create<ascendc::ResetLoopModeParaOp>(loc, ascendc::DataCopyMVType::UB_TO_OUT);
        return success();
    }
};

struct ConvertStoreFixpipe : ConvertOp<asctile::StoreFixpipeOp> {
    using ConvertOp::ConvertOp;
    using ConvertOp::createTensorOp;

    LogicalResult matchAndRewrite(asctile::StoreFixpipeOp op, ConvertRewriter& rewriter) const override
    {
        auto loc = op.getLoc();
        auto offsets = op.getOffsets();
        auto value = op.getValue();
        TensorInfo dstInfo = prepareTensorInfo(rewriter, loc, op.getBase());
        Value src = rewriter.getRemappedValue(value);
        auto srcType = cast<ascendc::BaseTensorType>(src.getType());
        assert(value.getType().getLoc() == asctile::TensorLocation::L0C && "tensor must be located in L0C");
        ascir::ConstantOpBuilder consts(rewriter);
        auto srcShape = srcType.getShape();
        auto const0 = consts.i32(0);
        auto const1 = consts.i32(1);
        Value nSize = calculateCopyCount(rewriter, loc, srcShape, dstInfo.shape, offsets, op.getRealShape(), 1);
        Value mSize = calculateCopyCount(rewriter, loc, srcShape, dstInfo.shape, offsets, op.getRealShape(), 0);
        auto srcStride = static_cast<int32_t>(llvm::alignTo<ascendc::cubeBlockSize>(srcType.getShape()[0]));
        std::optional<ascendc::QuantMode> quantModeEnum;
        if (op.getQuantize()) {
            quantModeEnum = getQuantizeMode(srcType, dstInfo.type, rewriter);
            if (!quantModeEnum) {
                return op.emitError() << "Unsupported quant mode from " << srcType.getElementType() << " to "
                                      << dstInfo.type.getElementType();
            }
        }
        Value hasM = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt, mSize, const0);
        Value hasN = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt, nSize, const0);
        Value hasStore = rewriter.create<arith::AndIOp>(loc, hasM, hasN);
        auto storeIf = rewriter.create<scf::IfOp>(loc, hasStore);
        {
            ConvertRewriter::InsertionGuard guard(rewriter);
            rewriter.setInsertionPointToStart(storeIf.thenBlock());
            auto linearOffset = linearizeOffset(rewriter, loc, dstInfo.shape, offsets);
            dstInfo.tensor =
                rewriter.create<ascendc::GlobalTensorSubIndexOp>(loc, dstInfo.type, dstInfo.tensor, linearOffset);
            auto paramsBuilder = emitasc::InitStructBuilder(rewriter.getType<ascendc::FixpipeParamsV220Type>())
                                     .addField("nSize", nSize)
                                     .addField("mSize", mSize)
                                     .addField("srcStride", consts.i32(srcStride))
                                     .addField("dstStride", dstInfo.shape[1]);
            if (op.getRelu())
                paramsBuilder.addField("reluEn", const1);
            if (quantModeEnum) {
                auto quantMode = rewriter.create<ascendc::ConstructOp>(
                    loc, rewriter.getType<ascendc::QuantModesType>(),
                    ValueRange{consts.i32(static_cast<int32_t>(*quantModeEnum))},
                    rewriter.getTypeArrayAttr(rewriter.getType<ascendc::QuantModesType>()), true, true);
                paramsBuilder.addField("quantPre", quantMode);
            }
            Value params = paramsBuilder.create(rewriter, loc);
            Value layout = rewriter.create<ascendc::ConstructOp>(
                loc, rewriter.getType<ascendc::CO2LayoutType>(),
                ValueRange{consts.i32(static_cast<int32_t>(ascendc::CO2Layout::ROW_MAJOR))}, ArrayAttr{}, true, true);
            auto fixPipeConfig = rewriter.create<ascendc::ConstructOp>(
                loc, rewriter.getType<ascendc::FixpipeConfigType>(), ValueRange{layout}, ArrayAttr{}, true, true);
            auto copyOp = rewriter.create<ascendc::FixpipeOp>(loc, dstInfo.tensor, src, params, fixPipeConfig);
            copyOp.setDirection(ascendc::TPosition::CO1, ascendc::TPosition::GM);
        }
        rewriter.eraseOp(op);
        return success();
    }
};

struct ConvertCopyFixpipe : ConvertOp<asctile::CopyFixpipeOp> {
    using ConvertOp::ConvertOp;
    using ConvertOp::createTensorOp;

    LogicalResult matchAndRewrite(asctile::CopyFixpipeOp op, ConvertRewriter& rewriter) const override
    {
        auto base = op.getResult();
        auto loc = op.getLoc();
        auto value = op.getBase();
        Value src = rewriter.getRemappedValue(value);
        Value dst = createTensorOp(rewriter, loc, op.getType());
        auto srcType = cast<ascendc::BaseTensorType>(src.getType());
        assert(value.getType().getLoc() == asctile::TensorLocation::L0C && "tensor must be located in L0C.");
        auto dstType = cast<ascendc::BaseTensorType>(dst.getType());
        auto dstLoc = op.getType().getLoc();
        bool isToUB = dstLoc == asctile::TensorLocation::UB;
        assert((isToUB || dstLoc == asctile::TensorLocation::L1) && "dst should be in L1 or UB");
        assert((isToUB || dstType.getElementType() != rewriter.getF32Type()) && "dst type in L1 shouldn't be float32");
        ascir::ConstantOpBuilder consts(rewriter);
        SmallVector<Value> srcShape = getStaticShape(rewriter, srcType);
        SmallVector<Value> dstShape = getStaticShape(rewriter, dstType);
        auto const1 = consts.i32(1);
        Value linearOffset = linearizeOffset(rewriter, loc, dstShape, op.getOffsets());
        src = rewriter.create<ascendc::LocalTensorSubIndexOp>(loc, srcType, src, linearOffset);
        auto co2Layout = isToUB ? ascendc::CO2Layout::ROW_MAJOR : ascendc::CO2Layout::NZ;
        Value srcStride, dstStride;
        if (isToUB) {
            srcStride = consts.i32(static_cast<int32_t>(llvm::alignTo<ascendc::cubeBlockSize>(srcType.getShape()[0])));
            dstStride = dstShape[1];
        } else {
            srcStride = srcShape[0];
            dstStride = rewriter.create<arith::MulIOp>(
                loc, srcShape[0], consts.i32(ascendc::cubeKBlockBytes / ascendc::getElementTypeSize(op.getType())));
        }
        auto paramsBuilder = emitasc::InitStructBuilder(
                                 ascendc::FixpipeParamsC310Type::get(
                                     op.getContext(), ascendc::CO2LayoutAttr::get(op.getContext(), co2Layout)))
                                 .addField("nSize", srcShape[1])
                                 .addField("mSize", srcShape[0])
                                 .addField("srcStride", srcStride)
                                 .addField("dstStride", dstStride);
        if (op.getRelu())
            paramsBuilder.addField("reluEn", const1);
        if (op.getQuantize()) {
            auto mode = getQuantizeMode(srcType, dstType, rewriter);
            if (!mode) {
                return op.emitError() << "Unsupported quant mode from " << srcType.getElementType() << " to "
                                      << dstType.getElementType();
            }
            auto quantMode = rewriter.create<ascendc::ConstructOp>(
                loc, rewriter.getType<ascendc::QuantModesType>(), ValueRange{consts.i32(static_cast<int32_t>(*mode))},
                rewriter.getTypeArrayAttr(rewriter.getType<ascendc::QuantModesType>()), true, true);
            paramsBuilder.addField("quantPre", quantMode);
        }
        if (auto maybeSplit = op.getDistrib()) {
            asctile::DistribMode split = *maybeSplit;
            char dualDstCtl = 0;
            if (split == asctile::DistribMode::JoinByM || split == asctile::DistribMode::JoinByN)
                return op.emitError() << "Unsupported distribute mode JoinByM or JoinByN";
            if (split == asctile::DistribMode::SplitByM)
                dualDstCtl = 1;
            else if (split == asctile::DistribMode::SplitByN)
                dualDstCtl = 2;
            if (dualDstCtl != 0 && (op.getRelu() || op.getQuantize()))
                return op.emitOpError("cannot have relu/quantize and dual destination enabled at the same time");
            paramsBuilder.addField("dualDstCtl", consts.i8(dualDstCtl));
            if (split == asctile::DistribMode::FullVec0)
                paramsBuilder.addField("subBlockId", consts.i1(false));
            else if (split == asctile::DistribMode::FullVec1)
                paramsBuilder.addField("subBlockId", consts.i1(true));
        }
        Value params = paramsBuilder.create(rewriter, loc);
        Value layout = rewriter.create<ascendc::ConstructOp>(
            loc, rewriter.getType<ascendc::CO2LayoutType>(), ValueRange{consts.i32(static_cast<int32_t>(co2Layout))},
            ArrayAttr{}, true, true);
        Value fixPipeConfig = rewriter.create<ascendc::ConstructOp>(
            loc, rewriter.getType<ascendc::FixpipeConfigType>(), ValueRange{layout, consts.i1(isToUB)}, ArrayAttr{},
            true, true);
        auto copyOp = rewriter.create<ascendc::FixpipeOp>(loc, dst, src, params, fixPipeConfig);
        copyOp.setDirection(ascendc::TPosition::CO1, locationToPosition(dstLoc));
        rewriter.replaceOp(op, dst);
        return success();
    }
};

Value buildLoadData2DV2Params(
    OpBuilder& builder, Location loc, ascir::ConstantOpBuilder& consts, bool isTensorA, bool isTransposeAL0,
    bool isTransposeBL0, bool isTransposeBL1, int64_t cubeKBlockSize, ArrayRef<int64_t> srcShape,
    ArrayRef<int64_t> dstShape)
{
    int64_t mStep, kStep, srcStride, dstStride;
    bool ifTranspose;
    bool isTransposeB = isTransposeBL0 || isTransposeBL1;
    if ((isTensorA && !isTransposeAL0) || (!isTensorA && isTransposeB)) {
        auto mAlignL0 = llvm::alignTo(isTransposeB ? dstShape[1] : dstShape[0], ascendc::cubeBlockSize);
        auto mAlignL1 = llvm::alignTo(isTransposeBL1 ? srcShape[1] : srcShape[0], ascendc::cubeBlockSize);
        auto kAlignL1 = llvm::alignTo(isTransposeB ? dstShape[0] : dstShape[1], cubeKBlockSize);
        mStep = llvm::divideCeilSigned(mAlignL0, ascendc::cubeBlockSize);
        kStep = llvm::divideCeilSigned(kAlignL1, cubeKBlockSize);
        srcStride = llvm::divideCeilSigned(mAlignL1, ascendc::cubeBlockSize);
        dstStride = llvm::divideCeilSigned(mAlignL0, ascendc::cubeBlockSize);
        ifTranspose = false;
    } else {
        auto mAlignL1 = llvm::alignTo(isTransposeAL0 ? dstShape[0] : dstShape[1], ascendc::cubeBlockSize);
        auto kaAlignL0 = llvm::alignTo(isTransposeAL0 ? dstShape[1] : dstShape[0], ascendc::cubeBlockSize);
        auto kaAlignL1 = llvm::alignTo(srcShape[0], ascendc::cubeBlockSize);
        mStep = llvm::divideCeilSigned(kaAlignL0, ascendc::cubeBlockSize);
        kStep = llvm::divideCeilSigned(mAlignL1, cubeKBlockSize);
        srcStride = llvm::divideCeilSigned(kaAlignL1, ascendc::cubeBlockSize);
        dstStride = llvm::divideCeilSigned(mAlignL1, ascendc::cubeBlockSize);
        ifTranspose = true;
    }
    auto paramsType = builder.getType<ascendc::LoadData2DParamsV2Type>();
    return emitasc::InitStructBuilder(paramsType)
        .addField("mStep", consts.i32(mStep))
        .addField("kStep", consts.i32(kStep))
        .addField("srcStride", consts.i32(srcStride))
        .addField("dstStride", consts.i32(dstStride))
        .addField("ifTranspose", consts.i1(ifTranspose))
        .create(builder, loc);
}

struct ConvertCopyUBToUB : ConvertOp<asctile::CopyOp> {
    using ConvertOp::ConvertOp;
    using ConvertOp::createTensorOp;

    LogicalResult matchAndRewrite(asctile::CopyOp op, ConvertRewriter& rewriter) const override
    {
        auto opType = op.getType();
        if (opType.getLoc() != asctile::TensorLocation::UB)
            return failure();
        auto baseType = op.getBase().getType();
        if (baseType.getLoc() != asctile::TensorLocation::UB)
            return failure();
        auto loc = op.getLoc();
        Value src = rewriter.getRemappedValue(op.getBase());
        auto srcType = cast<ascendc::BaseTensorType>(src.getType());
        Value dst = createTensorOp(rewriter, loc, opType).getResult();
        Value linearOffset = linearizeOffset(rewriter, loc, getStaticShape(rewriter, srcType), op.getOffsets());
        src = rewriter.create<ascendc::LocalTensorSubIndexOp>(loc, srcType, src, linearOffset);
        ascir::ConstantOpBuilder consts(rewriter);
        auto dstType = cast<ascendc::BaseTensorType>(dst.getType());
        SmallVector<int64_t> srcShape{srcType.getShape()};
        SmallVector<int64_t> dstShape{dstType.getShape()};
        int64_t colCount = dstShape.back();
        int64_t rowCount = calCount(dst) / colCount;
        if (dstShape.size() == 1 || srcShape.back() == colCount) {
            auto copyOp = rewriter.create<ascendc::DataCopyL2Op>(loc, dst, src, consts.i32(rowCount * colCount));
            copyOp.setDirection(ascendc::TPosition::VECCALC, ascendc::TPosition::VECCALC);
        } else {
            int64_t elemSize = ascendc::getElementTypeSize(dstType);
            int64_t blockLen = llvm::divideCeilSigned(colCount * elemSize, ascendc::ubBlockSize);
            int64_t srcStride = llvm::divideCeilSigned(srcShape.back() * elemSize, ascendc::ubBlockSize) - blockLen;
            auto dataCopyParams = rewriter.create<ascendc::ConstructOp>(
                loc, rewriter.getType<ascendc::DataCopyParamsType>(),
                ValueRange{consts.i32(rowCount), consts.i32(blockLen), consts.i32(srcStride), consts.i32(0)});
            auto copyOp = rewriter.create<ascendc::DataCopyL2Op>(loc, dst, src, dataCopyParams);
            copyOp.setDirection(ascendc::TPosition::VECCALC, ascendc::TPosition::VECCALC);
        }
        rewriter.replaceOp(op, dst);
        return success();
    }
};

struct ConvertCopyUBToL1 : ConvertOp<asctile::CopyOp> {
    using ConvertOp::ConvertOp;
    using ConvertOp::createTensorOp;

    LogicalResult matchAndRewrite(asctile::CopyOp op, ConvertRewriter& rewriter) const override
    {
        auto opType = op.getType();
        auto dstPos = opType.getLoc();
        if (dstPos != asctile::TensorLocation::L1)
            return failure();
        auto loc = op.getLoc();
        auto base = op.getBase();
        auto srcLoc = base.getType().getLoc();
        if (srcLoc != asctile::TensorLocation::UB)
            return op.emitError("L1 destination requires UB source");
        Value src = rewriter.getRemappedValue(base);
        auto srcType = src.getType();
        auto srcShape = base.getType().getShape();
        if (srcShape.size() != 2)
            return op.emitOpError("only supports 2D tensor");
        auto offsets = op.getOffsets();
        ascir::ConstantOpBuilder consts(rewriter);
        auto dst = createTensorOp(rewriter, loc, opType, locationToPosition(dstPos)).getResult();
        auto srcTensorType = cast<ascendc::BaseTensorType>(srcType);
        auto elemType = srcTensorType.getElementType();
        int64_t elementSize = ascendc::getElementTypeSize(srcTensorType);
        auto dstShape = opType.getShape();
        int64_t height = dstShape[0];
        int64_t width = dstShape[1];
        int64_t srcWidth = srcShape[1];
        auto cubeKBlockSize = static_cast<int64_t>(ascendc::cubeKBlockBytes) / elementSize;
        auto colBlocks = width / cubeKBlockSize;
        auto srcColBlocks = srcWidth / cubeKBlockSize;
        auto heightAligned =
            srcShape[0] > 1 ? static_cast<int64_t>(llvm::alignTo(height, ascendc::cubeBlockSize)) : height;
        auto totalElements = heightAligned * width;
        auto const0 = consts.i32(0);
        auto const1 = consts.i32(1);
        bool dualVector = false;
        if (auto attr = ascendc::getModule(op)->getAttrOfType<IntegerAttr>(ascendc::attr::cvRatio))
            dualVector = attr.getValue().getSExtValue() == 2;
        auto distrib = op.getDistrib();
        bool joinByN = distrib && *distrib == asctile::DistribMode::JoinByN;
        bool directToL1 = dualVector && !offsets.empty() && !distrib;
        bool shapeSplitVecByN = directToL1 && srcShape[0] == height && srcWidth * 2 == width;
        Value colShift = const0;
        Value rowOffsetElements = const0;
        Value colBlockShiftElements = const0;
        Value fullVecGuard;
        int64_t copyCount = height;
        int64_t loopColBlocks = colBlocks;
        if (distrib) {
            if (!dualVector)
                return op.emitOpError(
                    "'distrib' argument for UB to L1 copies is only supported in dual-vector kernels (cv_ratio=2)");
            if (*distrib == asctile::DistribMode::SplitByM || *distrib == asctile::DistribMode::SplitByN) {
                return op.emitOpError("SplitVecByM and SplitVecByN modes are not supported when copying from UB to L1");
            }
            Value subBlockIdx = rewriter.create<ascendc::GetSubBlockIdxOp>(loc, rewriter.getI32Type());
            Value rowOffset = offsets.empty() ? const0 : rewriter.getRemappedValue(offsets[0]);
            Value colOffset = offsets.size() > 1 ? rewriter.getRemappedValue(offsets[1]) : const0;
            if (*distrib == asctile::DistribMode::JoinByM) {
                Value slotRows = rewriter.create<arith::MulIOp>(loc, consts.i32(height / 2), subBlockIdx);
                Value dstRow = rewriter.create<arith::AddIOp>(loc, slotRows, rowOffset);
                rowOffsetElements = rewriter.create<arith::MulIOp>(loc, dstRow, consts.i32(cubeKBlockSize));
                colShift = colOffset;
            } else if (*distrib == asctile::DistribMode::JoinByN) {
                Value slotBlocks =
                    rewriter.create<arith::MulIOp>(loc, consts.i32(width / 2 / cubeKBlockSize), subBlockIdx);
                Value colBlockOffset = rewriter.create<arith::DivSIOp>(loc, colOffset, consts.i32(cubeKBlockSize));
                Value dstBlock = rewriter.create<arith::AddIOp>(loc, slotBlocks, colBlockOffset);
                colBlockShiftElements =
                    rewriter.create<arith::MulIOp>(loc, dstBlock, consts.i32(heightAligned * cubeKBlockSize));
                rowOffsetElements = rewriter.create<arith::MulIOp>(loc, rowOffset, consts.i32(cubeKBlockSize));
                loopColBlocks = srcColBlocks;
            } else {
                fullVecGuard = rewriter.create<arith::CmpIOp>(
                    loc, arith::CmpIPredicate::eq, subBlockIdx,
                    consts.i32(*distrib == asctile::DistribMode::FullVec0 ? 0 : 1));
                rowOffsetElements = rewriter.create<arith::MulIOp>(loc, rowOffset, consts.i32(cubeKBlockSize));
                colShift = colOffset;
            }
            copyCount = srcShape[0];
        } else if (shapeSplitVecByN) {
            Value colOffset = offsets.size() > 1 ? rewriter.getRemappedValue(offsets[1]) : const0;
            Value colBlockOffset = rewriter.create<arith::DivSIOp>(loc, colOffset, consts.i32(cubeKBlockSize));
            colBlockShiftElements =
                rewriter.create<arith::MulIOp>(loc, colBlockOffset, consts.i32(heightAligned * cubeKBlockSize));
            copyCount = srcShape[0];
            loopColBlocks = srcColBlocks;
        } else if (directToL1) {
            Value rowOffset = rewriter.getRemappedValue(offsets[0]);
            rowOffsetElements = rewriter.create<arith::MulIOp>(loc, rowOffset, consts.i32(cubeKBlockSize));
            colShift = offsets.size() > 1 ? rewriter.getRemappedValue(offsets[1]) : const0;
            copyCount = srcShape[0];
        } else if (!offsets.empty()) {
            Value linearOffset = linearizeOffset(rewriter, loc, getStaticShape(rewriter, srcTensorType), offsets);
            src = rewriter.create<ascendc::LocalTensorSubIndexOp>(loc, srcTensorType, src, linearOffset);
        }
        auto dstTensorType = cast<ascendc::BaseTensorType>(dst.getType());
        auto dataCopyParams = rewriter.create<ascendc::ConstructOp>(
            loc, rewriter.getType<ascendc::DataCopyParamsType>(),
            ValueRange{consts.i32(copyCount), const1, consts.i32(srcColBlocks - 1), const0});
        scf::IfOp guardIf;
        if (fullVecGuard) {
            guardIf = rewriter.create<scf::IfOp>(loc, fullVecGuard, false);
            rewriter.setInsertionPointToStart(guardIf.thenBlock());
        }
        auto forOp = rewriter.create<scf::ForOp>(loc, const0, consts.i32(loopColBlocks), const1);
        {
            ConvertRewriter::InsertionGuard guard(rewriter);
            rewriter.setInsertionPointToStart(forOp.getBody());
            auto colIdx = forOp.getInductionVar();
            auto srcColOffset = rewriter.create<arith::MulIOp>(loc, colIdx, consts.i32(cubeKBlockSize));
            auto srcOffset = rewriter.create<arith::AddIOp>(loc, srcColOffset, colShift);
            auto srcView = rewriter.create<ascendc::LocalTensorSubIndexOp>(loc, srcTensorType, src, srcOffset);
            auto blockOffset = rewriter.create<arith::MulIOp>(loc, colIdx, consts.i32(heightAligned * cubeKBlockSize));
            Value dstOffset = rewriter.create<arith::AddIOp>(loc, blockOffset, rowOffsetElements);
            if (joinByN || shapeSplitVecByN)
                dstOffset = rewriter.create<arith::AddIOp>(loc, dstOffset, colBlockShiftElements);
            auto dstView = rewriter.create<ascendc::LocalTensorSubIndexOp>(loc, dstTensorType, dst, dstOffset);
            auto innerCopyOp = rewriter.create<ascendc::DataCopyL2Op>(loc, dstView, srcView, dataCopyParams);
            innerCopyOp.setDirection(ascendc::TPosition::VECCALC, ascendc::TPosition::A1);
        }
        rewriter.setInsertionPointAfter(forOp);
        if (fullVecGuard)
            rewriter.setInsertionPointAfter(guardIf);
        rewriter.replaceOp(op, dst);
        return success();
    }
};

struct ConvertCopyL1ToBT : ConvertOp<asctile::CopyOp> {
    using ConvertOp::ConvertOp;
    using ConvertOp::createTensorOp;

    LogicalResult matchAndRewrite(asctile::CopyOp op, ConvertRewriter& rewriter) const override
    {
        auto opType = op.getType();
        auto dstPos = opType.getLoc();
        if (dstPos != asctile::TensorLocation::BT)
            return failure();
        auto loc = op.getLoc();
        auto base = op.getBase();
        auto srcLoc = base.getType().getLoc();
        if (srcLoc != asctile::TensorLocation::L1) {
            op.emitError() << "BT destination requires L1 source for bias copy";
            return failure();
        }
        Value src = rewriter.getRemappedValue(base);
        auto srcType = src.getType();
        auto srcShape = base.getType().getShape();
        if (srcShape.size() != 1)
            return op.emitError() << "bias must have 1D shape";
        auto offsets = op.getOffsets();
        ascir::ConstantOpBuilder consts(rewriter);
        auto dst = createTensorOp(rewriter, loc, opType).getResult();
        auto dstShape = opType.getShape();
        if (!offsets.empty())
            src = rewriter.create<ascendc::LocalTensorSubIndexOp>(loc, srcType, src, offsets[0]);
        int64_t typeSize = ascendc::getElementTypeSize(base.getType());
        int64_t blockLen = (dstShape[0] * typeSize) / ascendc::cubeKBlockBytes;
        auto dataCopyParams = rewriter.create<ascendc::ConstructOp>(
            loc, rewriter.getType<ascendc::DataCopyParamsType>(),
            ValueRange{consts.i32(1), consts.i32(blockLen), consts.i32(0), consts.i32(0)});
        auto copyOp = rewriter.create<ascendc::DataCopyL0Op>(loc, dst, src, dataCopyParams);
        setCopyDirection(copyOp);
        rewriter.replaceOp(op, dst);
        return success();
    }
};

struct ConvertCopyL1ToL0 : ConvertOp<asctile::CopyOp> {
    using ConvertOp::ConvertOp;
    using ConvertOp::createTensorOp;

    LogicalResult matchAndRewrite(asctile::CopyOp op, ConvertRewriter& rewriter) const override
    {
        auto opType = op.getType();
        auto dstPos = opType.getLoc();
        if (dstPos != asctile::TensorLocation::L0A && dstPos != asctile::TensorLocation::L0B)
            return failure();
        auto loc = op.getLoc();
        auto base = op.getBase();
        Value src = rewriter.getRemappedValue(base);
        auto srcType = src.getType();
        auto srcShape = base.getType().getShape();
        auto offsets = op.getOffsets();
        ascir::ConstantOpBuilder consts(rewriter);
        assert(srcShape.size() == 2 && "supported only tensorShape with 2 dims");
        assert(offsets.size() == srcShape.size() && "must be one offset for each dimension");
        auto dst = createTensorOp(rewriter, loc, opType).getResult();
        auto dstType = dst.getType();
        auto dstShape = dstType.getShape();
        bool isTensorA = dstPos == asctile::TensorLocation::L0A;
        bool isTransposeAL0 = op->hasAttrOfType<UnitAttr>(asctile::attr::transposeAL0);
        bool isTransposeBL0 = op->hasAttrOfType<UnitAttr>(asctile::attr::transposeBL0);
        bool isTransposeBL1 = op->hasAttrOfType<UnitAttr>(asctile::attr::transposeBL1);
        bool isFloat32 = isa<Float32Type>(opType.getElementType());
        const int64_t cubeKBlockSize = ascendc::cubeKBlockBytes / ascendc::getElementTypeSize(opType);
        int64_t dstNzC0StrideElements = (srcShape[0] > 1 || !isTensorA) ?
                                            static_cast<int64_t>(llvm::alignTo(
                                                isTransposeBL1 ? srcShape[1] : srcShape[0], ascendc::cubeBlockSize)) :
                                            1;
        Value colOffset = rewriter.create<arith::MulIOp>(
            loc, consts.i32(dstNzC0StrideElements), isTransposeBL1 ? offsets[0] : offsets[1]);
        Value rowOffset =
            rewriter.create<arith::MulIOp>(loc, isTransposeBL1 ? offsets[1] : offsets[0], consts.i32(cubeKBlockSize));
        Value linearOffset = rewriter.create<arith::AddIOp>(loc, colOffset, rowOffset);
        src = rewriter.create<ascendc::LocalTensorSubIndexOp>(loc, srcType, src, linearOffset);
        Value params = buildLoadData2DV2Params(
            rewriter, loc, consts, isTensorA, isTransposeAL0, isTransposeBL0, isTransposeBL1, cubeKBlockSize, srcShape,
            dstShape);
        auto copyOp = rewriter.create<ascendc::LoadDataL0V2Op>(loc, dst, src, params);
        setCopyDirection(copyOp);
        rewriter.replaceOp(op, dst);
        return success();
    }
};

struct ConvertCopyL1ToL0MxScale : ConvertOp<asctile::CopyScaleOp> {
    using ConvertOp::ConvertOp;
    using ConvertOp::createTensorOp;
    static constexpr int scaleElementsK = 64;
    static constexpr int scaleElementsM = 16;

    static Value castTensor(OpBuilder& builder, Value value, Type elType)
    {
        auto tensorType = dyn_cast<ascendc::LocalTensorType>(value.getType());
        if (!tensorType)
            return value;
        auto newType = tensorType.cloneWith(std::nullopt, elType);
        auto op = builder.create<ascendc::LocalTensorReinterpretCastOp>(value.getLoc(), newType, value);
        return op;
    }

    static llvm::SmallVector<int64_t> getRequiredScale(llvm::ArrayRef<int64_t> dstShape, bool isMatrixA)
    {
        int64_t width = scaleElementsK;
        int64_t height = scaleElementsM;
        if (isMatrixA) {
            // dstShape MxK, scale MxK
            return llvm::SmallVector<int64_t>{
                (int64_t)llvm::alignTo(dstShape[0], height) / height,
                (int64_t)llvm::alignTo(dstShape[1], width) / width};
        }
        // dstShape KxN, scale NxK
        return llvm::SmallVector<int64_t>{
            static_cast<int64_t>(llvm::alignTo(dstShape[1], height) / height),
            static_cast<int64_t>(llvm::alignTo(dstShape[0], width) / width)};
    }

    LogicalResult matchAndRewrite(asctile::CopyScaleOp op, ConvertRewriter& rewriter) const override
    {
        auto opType = op.getType();
        auto dstPos = opType.getLoc();
        if (dstPos != asctile::TensorLocation::L0A && dstPos != asctile::TensorLocation::L0B)
            return op.emitError("CopyScaleOp destination not in L0");
        auto loc = op.getLoc();
        auto base = op.getBase();
        Value src = rewriter.getRemappedValue(base);
        Type targetType;
        Type elementType = dyn_cast<ascendc::BaseTensorType>(src.getType()).getElementType();
        if (isa<Float8E5M2Type>(elementType))
            targetType = rewriter.getType<ascendc::MxFloat8E5M2Type>();
        else if (isa<Float8E4M3FNType>(elementType))
            targetType = rewriter.getType<ascendc::MxFloat8E4M3Type>();
        else
            llvm_unreachable("unexpected type");
        auto srcType = src.getType();
        auto srcShape = base.getType().getShape();
        auto offsets = op.getOffsets();
        auto scaleOffsets = op.getScaleOffsets();
        auto scaleShape = op.getScale().getType().getShape();
        ascir::ConstantOpBuilder consts(rewriter);
        assert(scaleShape.size() == 4 && scaleOffsets.size() == 4 && "must be one offset for each scale dimension");
        assert(srcShape.size() == 2 && offsets.size() == 2 && "must be one offset for each dimension");
        auto offsetLast = getConstantIntValue(scaleOffsets[3]);
        auto offsetPrev = getConstantIntValue(scaleOffsets[2]);
        if (!offsetLast || !offsetPrev || (*offsetLast) != 0 || (*offsetPrev) != 0) {
            return op.emitError("Non-zero offsets not supported for packed scale matrix");
        }

        auto dst = createTensorOp(rewriter, loc, opType);
        auto dst2 = castTensor(rewriter, dst, targetType);
        auto dstShape = dst.getType().getShape();
        bool isTensorA = dstPos == asctile::TensorLocation::L0A;
        bool isTransposeAL0 = op->hasAttrOfType<UnitAttr>(asctile::attr::transposeAL0);
        bool isTransposeBL0 = op->hasAttrOfType<UnitAttr>(asctile::attr::transposeBL0);
        bool isTransposeBL1 = op->hasAttrOfType<UnitAttr>(asctile::attr::transposeBL1);
        if (isTransposeAL0 || isTransposeBL0)
            return op.emitError("Scale not support transpose");

        const int64_t cubeKBlockSize = ascendc::cubeKBlockBytes / ascendc::getElementTypeSize(opType);
        int64_t dstNzC0StrideElements = (srcShape[0] > 1 || !isTensorA) ?
                                            static_cast<int64_t>(llvm::alignTo(
                                                isTransposeBL1 ? srcShape[1] : srcShape[0], ascendc::cubeBlockSize)) :
                                            1;
        Value colOffset = rewriter.create<arith::MulIOp>(
            loc, consts.i32(dstNzC0StrideElements), isTransposeBL1 ? offsets[0] : offsets[1]);
        Value rowOffset =
            rewriter.create<arith::MulIOp>(loc, isTransposeBL1 ? offsets[1] : offsets[0], consts.i32(cubeKBlockSize));
        Value linearOffset = rewriter.create<arith::AddIOp>(loc, colOffset, rowOffset);
        Value readTensor = rewriter.create<ascendc::LocalTensorSubIndexOp>(loc, srcType, src, linearOffset);

        Value params = buildLoadData2DV2Params(
            rewriter, loc, consts, isTensorA, isTransposeAL0, isTransposeBL0, isTransposeBL1, cubeKBlockSize, srcShape,
            dstShape);

        auto dstScaleShape = getRequiredScale(dstShape, isTensorA);
        SmallVector<Value> srcScaleShape{consts.i32(scaleShape[0]), consts.i32(scaleShape[1])};
        Value blocksCount0 =
            calculateCopyCount(rewriter, loc, dstScaleShape, srcScaleShape, scaleOffsets, ValueRange{}, 0);
        Value blocksCount1 =
            calculateCopyCount(rewriter, loc, dstScaleShape, srcScaleShape, scaleOffsets, ValueRange{}, 1);
        auto loadDataMxParamsType = rewriter.getType<ascendc::LoadData2DMxParamsType>();
        Value loadMxParams = emitasc::InitStructBuilder(loadDataMxParamsType)
                                 .addField("xStartPosition", scaleOffsets[0])
                                 .addField("yStartPosition", scaleOffsets[1])
                                 .addField("xStep", blocksCount0)
                                 .addField("yStep", blocksCount1)
                                 .addField("srcStride", srcScaleShape[1])
                                 .addField("dstStride", consts.i32(dstScaleShape[1]))
                                 .create(rewriter, loc);
        Value scale = rewriter.getRemappedValue(op.getScale());
        scale = castTensor(rewriter, scale, rewriter.getType<Float8E8M0FNUType>());
        auto copyOp = rewriter.create<ascendc::LoadDataL0MxOp>(loc, dst2, readTensor, scale, params, loadMxParams);
        setCopyDirection(copyOp, src, dst);
        rewriter.replaceOp(op, dst);
        return success();
    }
};

struct ConvertLoadToL1MxScale : ConvertOp<asctile::LoadOp> {
    using ConvertOp::ConvertOp;
    using ConvertOp::createTensorOp;

    static constexpr uint16_t float8e8m0fnFill = 0x7F7F;

    LogicalResult matchAndRewrite(asctile::LoadOp op, ConvertRewriter& rewriter) const override
    {
        auto opType = op.getType();
        auto dstPos = opType.getLoc();

        if (!op->hasAttrOfType<UnitAttr>(asctile::attr::loadScale) || dstPos != asctile::TensorLocation::L1)
            return failure();

        auto loc = op.getLoc();
        auto elementSize = ascendc::getElementTypeSize(opType);
        if (elementSize != 1)
            return op.emitError("Only 1 byte types supported");
        auto offsets = op.getOffsets();
        bool transposeAL1 = op->hasAttrOfType<UnitAttr>(asctile::attr::transposeAL1);
        bool transposeBL1 = op->hasAttrOfType<UnitAttr>(asctile::attr::transposeBL1);
        ascir::ConstantOpBuilder consts(rewriter);
        auto ui16Type = rewriter.getIntegerType(16, false);
        auto i8Type = rewriter.getIntegerType(8);

        auto dst = createTensorOp(rewriter, loc, opType, locationToPosition(dstPos));
        dst.setAlignment(ascendc::cubeKBlockBytes);
        auto dstShape = dst.getType().getShape();
        TensorInfo srcInfo = prepareTensorInfo(rewriter, loc, op.getBase(), op.getOffsets());

        if (srcInfo.shape.size() != 4)
            return failure();
        auto blockWidth = getConstantIntValue(srcInfo.shape[3]);
        auto blockHeight = getConstantIntValue(srcInfo.shape[2]);
        if (!blockWidth || !blockHeight || *blockWidth * (*blockHeight) != ascendc::ubBlockSize) {
            return op.emitError("Expecting specific gm tensor shape [W,H,16,2]");
        }
        if (offsets.size() != srcInfo.shape.size() || offsets.size() != dstShape.size()) {
            return op.emitError("Offsets not match input/output tensors size");
        }
        auto offsetLast = getConstantIntValue(offsets[3]);
        auto offsetPrev = getConstantIntValue(offsets[2]);

        if (!offsetLast || !offsetPrev || (*offsetLast) != 0 || (*offsetPrev) != 0) {
            return op.emitError("Non-zero offsets not supported for packed scale matrix");
        }
        Value yCount = calculateCopyCount(rewriter, loc, dstShape, srcInfo.shape, offsets, op.getRealShape(), 0);
        Value xCount = calculateCopyCount(rewriter, loc, dstShape, srcInfo.shape, offsets, op.getRealShape(), 1);

        Value isLessX = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, xCount, consts.i32(dstShape[1]));
        Value isLessY = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, yCount, consts.i32(dstShape[0]));
        Value needPadding = rewriter.create<arith::OrIOp>(loc, isLessX, isLessY);
        auto ifFill = rewriter.create<scf::IfOp>(loc, needPadding);
        {
            ConvertRewriter::InsertionGuard guard(rewriter);
            rewriter.setInsertionPointToStart(ifFill.thenBlock());
            Value dataSize = consts.i32(dstShape[0] * dstShape[1]);

            // Workaround: AscendC::Fill<uint8_t> have no effect
            Value fillValue = consts.i32(float8e8m0fnFill);
            auto constArgTypes = rewriter.getTypeArrayAttr(TypeRange{ui16Type, ui16Type, ui16Type, ui16Type});
            auto params = rewriter.create<ascendc::ConstructOp>(
                loc, rewriter.getType<ascendc::InitConstValueParamsType>(),
                ValueRange{consts.i32(1), dataSize, consts.i32(0), fillValue}, constArgTypes);

            auto targetType = dst.getType().cloneWith(std::nullopt, ui16Type);
            auto fillTensor = rewriter.create<ascendc::LocalTensorReinterpretCastOp>(loc, targetType, dst);
            rewriter.create<ascendc::FillOp>(loc, fillTensor, params.getResult());
        }
        Value srcGap = rewriter.create<arith::SubIOp>(loc, srcInfo.shape[1], xCount);
        Value dstGap = rewriter.create<arith::SubIOp>(loc, consts.i32(dstShape[1]), xCount);
        auto copyTypes = rewriter.getTypeArrayAttr(TypeRange{ui16Type, ui16Type, ui16Type, ui16Type});
        auto dataCopyParams = rewriter.create<ascendc::ConstructOp>(
            loc, rewriter.getType<ascendc::DataCopyParamsType>(), ValueRange{yCount, xCount, srcGap, dstGap},
            copyTypes);
        auto copyOp = rewriter.create<ascendc::DataCopyL2Op>(loc, dst, srcInfo.tensor, dataCopyParams);
        copyOp.setDirection(ascendc::TPosition::GM, ascendc::TPosition::A1);
        rewriter.replaceOp(op, dst);
        return success();
    }
};

struct ConvertGetValue : ConvertOp<asctile::GetValueOp> {
    using ConvertOp::ConvertOp;
    using ConvertOp::createTensorOp;

    LogicalResult matchAndRewrite(asctile::GetValueOp op, ConvertRewriter& rewriter) const override
    {
        auto base = op.getBase();
        auto loc = op.getLoc();
        auto tensorOp = base.getDefiningOp<asctile::TensorOp>();
        assert(tensorOp && "tensor must be created by asctile.tensor op");
        SmallVector<Value> srcShape = asctile::getTensorShape(rewriter, tensorOp);
        Value linearOffset = linearizeOffset(rewriter, loc, srcShape, op.getOffsets());
        Value src = rewriter.getRemappedValue(base);
        rewriter.replaceOpWithNewOp<ascendc::GlobalTensorGetValueOp>(op, op.getType(), src, linearOffset);
        return success();
    }
};

struct ConvertSetValue : ConvertOp<asctile::SetValueOp> {
    using ConvertOp::ConvertOp;
    using ConvertOp::createTensorOp;

    LogicalResult matchAndRewrite(asctile::SetValueOp op, ConvertRewriter& rewriter) const override
    {
        auto base = op.getBase();
        auto loc = op.getLoc();
        Value src = rewriter.getRemappedValue(op.getValue());
        if (auto srcType = dyn_cast<ascendc::LocalTensorType>(src.getType())) {
            ascir::ConstantOpBuilder consts(rewriter);
            src = rewriter.create<ascendc::LocalTensorGetValueOp>(loc, srcType.getElementType(), src, consts.i64(0));
        }
        auto tensorOp = base.getDefiningOp<asctile::TensorOp>();
        assert(tensorOp && "tensor must be created by asctile.tensor op");
        SmallVector<Value> dstShape = asctile::getTensorShape(rewriter, tensorOp);
        Value linearOffset = linearizeOffset(rewriter, loc, dstShape, op.getOffsets());
        Value dst = rewriter.getRemappedValue(base);
        Value offset = rewriter.create<emitc::CastOp>(loc, rewriter.getIntegerType(64, false), linearOffset);
        rewriter.replaceOpWithNewOp<ascendc::GlobalTensorSetValueOp>(op, dst, offset, src);
        return success();
    }
};

struct ConvertGather : ConvertOp<asctile::GatherOp> {
    using ConvertOp::ConvertOp;
    using ConvertOp::createTensorOp;

    LogicalResult matchAndRewrite(asctile::GatherOp op, ConvertRewriter& rewriter) const override
    {
        auto loc = op.getLoc();
        auto src = op.getSrc();
        auto srcShape = src.getType().getShape();
        auto indexShape = op.getIndex().getType().getShape();
        auto resultShape = op.getType().getShape();
        auto i32Type = rewriter.getIntegerType(32);
        auto ui32Type = rewriter.getIntegerType(32, false);
        ascir::ConstantOpBuilder consts(rewriter);
        auto const0 = consts.i32(0);
        auto const1 = consts.i32(1);
        size_t dim = static_cast<size_t>(op.getDim());
        size_t elementsPerBlock = ascendc::ubBlockSize / ascendc::getElementTypeSize(src.getType());
        auto elementSize = ascendc::getElementTypeSize(op.getType());
        auto elementType = src.getType().getElementType();
        auto indexType = op.getIndex().getType().getElementType();

        if (dim >= srcShape.size())
            return op.emitOpError("'dim' is incompatible with 'src' tensor rank");
        if (indexShape.size() != 1)
            return op.emitError("'index' has rank != 1");
        if (resultShape.back() * elementSize % ascendc::ubBlockSize != 0)
            return op.emitError("'result' inner dimension not aligned to block size");

        auto elementsCount = op.getType().getNumElements();
        auto result = createTensorOp(rewriter, loc, elementsCount, elementType).getResult();
        auto indexTensor = rewriter.getRemappedValue(op.getIndex());
        auto srcTensor = rewriter.getRemappedValue(src);

        SmallVector<Value> offsets{op.getOffsets()};
        offsets.insert(offsets.end(), srcShape.size() - offsets.size(), const0);
        auto srcInfo = prepareTensorInfo(rewriter, loc, src, offsets);

        auto ubStrides = getStrides(resultShape);
        auto gmStrides = getStrides(srcShape.drop_front(dim));

        Value dstStride = consts.i32(ubStrides.front()); // Stride in elements between writes to ub
        Value srcStride = consts.i32(gmStrides.front()); // Stride in elements between reads from gm

        int64_t blockLen = srcShape.back() * elementSize;         // Size of last dimension in bytes
        int64_t blockCount = gmStrides.front() / srcShape.back(); // Size of dimensions from dim+1 except last
        size_t padElements = (elementsPerBlock - srcShape.back() % elementsPerBlock) % elementsPerBlock;
        Value padValue;
        if (op.getPadValue()) {
            padValue = rewriter.getRemappedValue(op.getPadValue());
        } else {
            if (auto intType = dyn_cast<IntegerType>(elementType)) {
                padValue = consts.create(intType, 0);
            } else if (auto floatType = dyn_cast<FloatType>(elementType)) {
                padValue = consts.create(floatType, 0.0);
            } else {
                return op.emitOpError("doesn't support element type") << elementType;
            }
        }
        assert((blockLen + padElements * elementSize) % ascendc::ubBlockSize == 0);
        Value repeatsCount = op.getNumIndices() ? rewriter.create<arith::MinSIOp>(
                                                      loc, op.getNumIndices(), consts.i32(indexShape.front())) :
                                                  consts.i32(indexShape.front());
        Value maxIndex = rewriter.create<arith::SubIOp>(loc, srcInfo.shape[dim], op.getOffsets().back());
        auto forOp = rewriter.create<scf::ForOp>(loc, const0, repeatsCount, const1);
        {
            ConvertRewriter::InsertionGuard guard(rewriter);
            rewriter.setInsertionPointToStart(forOp.getBody());
            auto stepIndex = forOp.getInductionVar();
            Value indexValue = rewriter.create<ascendc::LocalTensorGetValueOp>(loc, indexType, indexTensor, stepIndex);
            if (auto typeSize = ascendc::getTypeSize(indexValue.getType()); typeSize < 4)
                indexValue = rewriter.create<arith::ExtSIOp>(loc, i32Type, indexValue);
            else if (typeSize > 4)
                indexValue = rewriter.create<arith::TruncIOp>(loc, i32Type, indexValue);
            Value valueInBounds = consts.i1(true);
            if (op.getCheckBounds()) {
                auto check1 = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge, indexValue, const0);
                auto check2 = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, indexValue, maxIndex);
                valueInBounds = rewriter.create<arith::AndIOp>(loc, check1, check2);
            }

            auto writeOffset = rewriter.create<arith::MulIOp>(loc, stepIndex, dstStride);
            auto writeTensor =
                rewriter.create<ascendc::LocalTensorSubIndexOp>(loc, result.getType(), result, writeOffset);
            auto ifIndexValid = rewriter.create<scf::IfOp>(loc, valueInBounds, true);
            {
                ConvertRewriter::InsertionGuard guard(rewriter);
                rewriter.setInsertionPointToStart(ifIndexValid.thenBlock());
                auto readOffset = rewriter.create<arith::MulIOp>(loc, indexValue, srcStride);
                auto readTensor =
                    rewriter.create<ascendc::GlobalTensorSubIndexOp>(loc, srcInfo.type, srcInfo.tensor, readOffset);

                auto dataCopyExtParams = rewriter.create<ascendc::ConstructOp>(
                    loc, rewriter.getType<ascendc::DataCopyExtParamsType>(),
                    ValueRange{consts.i32(blockCount), consts.i32(blockLen), const0, const0, const0},
                    rewriter.getTypeArrayAttr(
                        {rewriter.getIntegerType(16, false), ui32Type, ui32Type, ui32Type, ui32Type}));
                auto dataCopyPadExtParams = rewriter.create<ascendc::ConstructOp>(
                    loc, rewriter.getType<ascendc::DataCopyPadExtParamsType>(padValue.getType()),
                    ValueRange{const1, const0, consts.i32(static_cast<int64_t>(padElements)), padValue},
                    rewriter.getTypeArrayAttr(
                        {i32Type, i32Type, rewriter.getIntegerType(8, false), padValue.getType()}));
                auto copyOp = rewriter.create<ascendc::DataCopyPadExtL0Op>(
                    loc, writeTensor, readTensor, dataCopyExtParams, dataCopyPadExtParams);
                copyOp.setDirection(ascendc::TPosition::GM, ascendc::TPosition::VECCALC);
            }
            {
                ConvertRewriter::InsertionGuard guard(rewriter);
                rewriter.setInsertionPointToStart(ifIndexValid.elseBlock());
                auto fillOp = rewriter.create<ascendc::DuplicateL2Op>(loc, writeTensor, padValue, dstStride);
                fillOp->setAttr(ascendc::attr::calCountSet, rewriter.getUnitAttr());
            }
        }
        rewriter.setInsertionPointAfter(forOp);
        rewriter.replaceOp(op, result);
        return success();
    }
};

struct ConvertScatter : ConvertOp<asctile::ScatterOp> {
    using ConvertOp::ConvertOp;
    using ConvertOp::createTensorOp;

    LogicalResult matchAndRewrite(asctile::ScatterOp op, ConvertRewriter& rewriter) const override
    {
        auto loc = op.getLoc();
        auto dstType = op.getDst().getType();
        auto dstShape = dstType.getShape();
        auto indexShape = op.getIndex().getType().getShape();
        auto srcShape = op.getSrc().getType().getShape();
        auto i32Type = rewriter.getIntegerType(32);
        auto ui32Type = rewriter.getIntegerType(32, false);
        ascir::ConstantOpBuilder consts(rewriter);
        auto const0 = consts.i32(0);
        auto const1 = consts.i32(1);
        size_t dim = static_cast<size_t>(op.getDim());
        size_t elementsPerBlock = ascendc::ubBlockSize / ascendc::getElementTypeSize(dstType);
        auto elementSize = ascendc::getElementTypeSize(dstType);
        auto elementType = dstType.getElementType();
        auto indexType = op.getIndex().getType().getElementType();

        if (dim >= dstShape.size())
            return op.emitError("'dim' ") << dim << " out of 'operand' rank " << dstShape.size();
        if (indexShape.size() != 1)
            return op.emitError("'index' has rank != 1");
        if (srcShape.size() != dstShape.size() - dim)
            return op.emitError("'src' has rank of ") << srcShape.size() << " but should be " << dstShape.size() - dim;
        if (op.getSrc().getType().getElementType() != dstType.getElementType())
            return op.emitError("'base' and 'src' mismatch types: ")
                   << op.getSrc().getType().getElementType() << " and " << dstType.getElementType();
        if (indexShape.front() > srcShape.front())
            return op.emitError("'src' and 'index' shape mismatch");

        auto indexTensor = rewriter.getRemappedValue(op.getIndex());
        auto srcTensor = rewriter.getRemappedValue(op.getSrc());

        SmallVector<Value> offsets{op.getOffsets()};
        offsets.insert(offsets.end(), dstShape.size() - offsets.size(), const0);
        auto dstInfo = prepareTensorInfo(rewriter, loc, op.getDst(), offsets);

        auto ubStrides = getStrides(srcShape);
        auto gmStrides = getStrides(dstShape.drop_front(dim));

        Value srcStride = consts.i32(ubStrides.front()); // Stride in elements between writes to ub
        Value dstStride = consts.i32(gmStrides.front()); // Stride in elements between reads from gm

        int64_t blockLen = std::min(dstShape.back(), srcShape.back()) * elementSize; // Size of last dimension in bytes
        int64_t blockCount = gmStrides.front() / dstShape.back(); // Size of dimensions from dim+1 except last

        Value repeatsCount = op.getNumIndices() ? rewriter.create<arith::MinSIOp>(
                                                      loc, op.getNumIndices(), consts.i32(indexShape.front())) :
                                                  consts.i32(indexShape.front());
        Value maxIndex = rewriter.create<arith::SubIOp>(loc, dstInfo.shape[dim], op.getOffsets().back());
        auto forOp = rewriter.create<scf::ForOp>(loc, const0, repeatsCount, const1);
        {
            ConvertRewriter::InsertionGuard guard(rewriter);
            rewriter.setInsertionPointToStart(forOp.getBody());
            auto stepIndex = forOp.getInductionVar();
            Value indexValue = rewriter.create<ascendc::LocalTensorGetValueOp>(loc, indexType, indexTensor, stepIndex);
            if (auto typeSize = ascendc::getTypeSize(indexValue.getType()); typeSize < 4)
                indexValue = rewriter.create<arith::ExtSIOp>(loc, i32Type, indexValue);
            else if (typeSize > 4)
                indexValue = rewriter.create<arith::TruncIOp>(loc, i32Type, indexValue);
            Value valueInBounds = consts.i1(true);
            if (op.getCheckBounds()) {
                auto check1 = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge, indexValue, const0);
                auto check2 = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, indexValue, maxIndex);
                valueInBounds = rewriter.create<arith::AndIOp>(loc, check1, check2);
            }

            auto srcOffset = rewriter.create<arith::MulIOp>(loc, stepIndex, srcStride);
            auto readTensor =
                rewriter.create<ascendc::LocalTensorSubIndexOp>(loc, srcTensor.getType(), srcTensor, srcOffset);
            auto ifIndexValid = rewriter.create<scf::IfOp>(loc, valueInBounds, false);
            {
                ConvertRewriter::InsertionGuard guard(rewriter);
                rewriter.setInsertionPointToStart(ifIndexValid.thenBlock());
                auto writeOffset = rewriter.create<arith::MulIOp>(loc, indexValue, dstStride);
                auto writeTensor =
                    rewriter.create<ascendc::GlobalTensorSubIndexOp>(loc, dstInfo.type, dstInfo.tensor, writeOffset);
                auto dataCopyExtParams = rewriter.create<ascendc::ConstructOp>(
                    loc, rewriter.getType<ascendc::DataCopyExtParamsType>(),
                    ValueRange{consts.i32(blockCount), consts.i32(blockLen), const0, const0, const0},
                    rewriter.getTypeArrayAttr(
                        {rewriter.getIntegerType(16, false), ui32Type, ui32Type, ui32Type, ui32Type}));
                auto copyOp =
                    rewriter.create<ascendc::DataCopyPadExtL2Op>(loc, writeTensor, readTensor, dataCopyExtParams);
                copyOp.setDirection(ascendc::TPosition::VECCALC, ascendc::TPosition::GM);
            }
        }
        rewriter.eraseOp(op);
        rewriter.setInsertionPointAfter(forOp);
        return success();
    }
};

struct ConvertReindex : ConvertOp<asctile::ReindexOp> {
    using ConvertOp::ConvertOp;
    using ConvertOp::createTensorOp;

    LogicalResult matchAndRewrite(asctile::ReindexOp op, ConvertRewriter& rewriter) const override
    {
        auto loc = op.getLoc();
        Value src = rewriter.getRemappedValue(op.getSrc());
        Value indexTensor = rewriter.getRemappedValue(op.getIndex());
        auto indexType = op.getIndex().getType();
        auto indexElementType = indexType.getElementType();
        int64_t indexCount = indexType.getNumElements();
        auto indexShape = indexType.getShape();
        ascir::ConstantOpBuilder consts(rewriter);
        auto const0 = consts.i32(0);
        auto const1 = consts.i32(1);
        auto i32Type = rewriter.getI32Type();
        Value result = createTensorOp(rewriter, loc, op.getType()).getResult();
        auto elemSize = ascendc::getElementTypeSize(op.getSrc().getType());
        Value int32Index;
        if (indexElementType.getIntOrFloatBitWidth() == 32) {
            int32Index = indexTensor;
        } else {
            auto int32Tensor = createTensorOp(rewriter, loc, indexShape, i32Type);
            rewriter.create<ascendc::CastL2Op>(
                loc, int32Tensor, indexTensor, ascendc::RoundMode::CAST_NONE, consts.i64(indexCount));
            int32Index = int32Tensor.getResult();
        }
        Value byteOffsetTensor;
        if (elemSize == 1) {
            byteOffsetTensor = int32Index;
        } else {
            auto byteOffsetOp = createTensorOp(rewriter, loc, indexShape, i32Type);
            rewriter.create<ascendc::MulsL2Op>(
                loc, byteOffsetOp, int32Index, consts.i32(static_cast<int32_t>(elemSize)), consts.i64(indexCount));
            byteOffsetTensor = byteOffsetOp.getResult();
        }
        auto uint32Type = IntegerType::get(rewriter.getContext(), 32, IntegerType::Unsigned);
        auto uint32LocalType = ascendc::LocalTensorType::get(indexShape, uint32Type);
        Value uint32OffsetTensor =
            rewriter.create<ascendc::LocalTensorReinterpretCastOp>(loc, uint32LocalType, byteOffsetTensor).getResult();
        rewriter.create<ascendc::GatherL2Op>(loc, result, src, uint32OffsetTensor, const0, consts.i64(indexCount));
        rewriter.replaceOp(op, result);
        return success();
    }
};

struct LowerAscTileDataTransferPass
    : public asclower::impl::LowerAscTileDataTransferBase<LowerAscTileDataTransferPass> {
    void runOnOperation() override
    {
        TensorTypeConverter converter;
        MLIRContext* context = &getContext();
        ConversionTarget target(*context);
        target.addIllegalOp<
            //
            asctile::LoadOp, asctile::StoreOp, asctile::CopyOp, asctile::StoreFixpipeOp, asctile::GetValueOp,
            asctile::SetValueOp, asctile::CopyFixpipeOp, asctile::GatherOp, asctile::ScatterOp, asctile::ReindexOp,
            asctile::CopyScaleOp
            //
            >();
        target.addLegalDialect<
            ascendc::AscendCDialect, arith::ArithDialect, emitasc::EmitAscDialect, emitc::EmitCDialect,
            scf::SCFDialect>();
        target.addLegalOp<UnrealizedConversionCastOp>();
        RewritePatternSet patterns(context);
        patterns.insert<
            //
            ConvertLoadToUB, ConvertLoadToUBWithTranspose, ConvertLoadToL1, ConvertStore, ConvertStoreFixpipe,
            ConvertCopyL1ToL0, ConvertCopyUBToUB, ConvertCopyUBToL1, ConvertCopyL1ToBT, ConvertGetValue,
            ConvertSetValue, ConvertCopyFixpipe, ConvertStoreWithTranspose, ConvertGather, ConvertScatter,
            ConvertReindex, ConvertCopyL1ToL0MxScale, ConvertLoadToL1MxScale
            //
            >(converter, context);
        auto op = getOperation();
        if (applyPartialConversion(op, target, std::move(patterns)).failed())
            signalPassFailure();
        op.walk([this](ascendc::DataCopyOp op) {
            if (!op.getDirection()) {
                op.emitOpError("doesn't have a direction set");
                signalPassFailure();
            }
        });
    }
};

} // namespace

std::unique_ptr<Pass> mlir::asclower::createLowerAscTileDataTransferPass()
{
    return std::make_unique<LowerAscTileDataTransferPass>();
}
