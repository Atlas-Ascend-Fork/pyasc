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
#include "asctile/Dialect/AscVF2/IR/AscVF2.h"
#include "asctile/Dialect/AscVF2/Transforms/Passes.h"
#include "asctile/Dialect/AscVF2/Utils/Utils.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/Config/llvm-config.h"

namespace mlir {
namespace ascvf2 {
#define GEN_PASS_DEF_VECTORIZE
#include "asctile/Dialect/AscVF2/Transforms/Passes.h.inc"
} // namespace ascvf2
} // namespace mlir

using namespace mlir;

namespace {

struct VFInfo {
    Operation* operation;

    FailureOr<unsigned> getVectorWidth(Type elementType) const
    {
        return ascvf2::getVFVectorWidth(operation, elementType);
    }
};

struct ChunkContext {
    SmallVector<Value> indices;
    AffineMap transferMap;
    ArrayAttr inBounds;
    Value mask;
    affine::AffineForOp chunkLoop;
};

class RewriterAdaptor {
    ConversionPatternRewriter& rewriter;

public:
    explicit RewriterAdaptor(ConversionPatternRewriter& rewriter) : rewriter(rewriter) {}

    ConversionPatternRewriter& operator*() { return rewriter; }
    ConversionPatternRewriter* operator->() { return &rewriter; }

    Value createBuffer(Value tensor)
    {
        auto tensorType = cast<asctile::LocalTensorType>(tensor.getType());
        return rewriter.create<ascvf2::ToBufferOp>(tensor.getLoc(), ascvf2::getUBBufferType(tensorType), tensor);
    }

    Value createTensor(Operation* op, Value buffer, asctile::LocalTensorType type)
    {
        auto result =
            asctile::LocalTensorType::get(type.getShape(), type.getElementType(), asctile::TensorLocation::UB);
        return rewriter.create<ascvf2::ToTensorOp>(op->getLoc(), result, buffer);
    }

    Value createDestination(Operation* op, asctile::LocalTensorType type)
    {
        return rewriter.create<memref::AllocaOp>(op->getLoc(), ascvf2::getUBBufferType(type));
    }

    ChunkContext createChunkContext(
        Operation* op, asctile::LocalTensorType resultType, unsigned vecWidth, unsigned hwWidth,
        ValueRange iterArgs = {})
    {
        ChunkContext context;
        for (int64_t dimension : resultType.getShape().drop_back()) {
            auto loop = rewriter.create<affine::AffineForOp>(op->getLoc(), 0, dimension, 1);
            rewriter.setInsertionPointToStart(loop.getBody());
            context.indices.push_back(loop.getInductionVar());
        }
        context.chunkLoop =
            rewriter.create<affine::AffineForOp>(op->getLoc(), 0, resultType.getShape().back(), vecWidth, iterArgs);
        context.indices.push_back(context.chunkLoop.getInductionVar());
        rewriter.setInsertionPointToStart(context.chunkLoop.getBody());
        int64_t chunkSize = resultType.getShape().back();
        if (chunkSize % hwWidth != 0) {
            AffineExpr remainingExpr = chunkSize - rewriter.getAffineDimExpr(0);
            Value remaining = affine::makeComposedAffineApply(
                rewriter, op->getLoc(), AffineMap::get(1, 0, remainingExpr, op->getContext()),
                ArrayRef<OpFoldResult>{context.chunkLoop.getInductionVar()});
            context.mask = rewriter.create<vector::CreateMaskOp>(
                op->getLoc(), VectorType::get({vecWidth}, rewriter.getI1Type()), ArrayRef<OpFoldResult>{remaining});
        }
        context.transferMap = AffineMap::get(
            resultType.getRank(), 0, rewriter.getAffineDimExpr(resultType.getRank() - 1), op->getContext());
        context.inBounds = rewriter.getBoolArrayAttr({true});
        return context;
    }

    Operation* createMaskedOp(Operation* op, ValueRange operands, VectorType vectorType, Value mask)
    {
        std::string vectorOpName = op->getName().getStringRef().str();
        if (op->getDialect()->getNamespace() == "asctile") {
            StringRef mnemonic = op->getName().getStringRef().drop_front(strlen("asctile."));
            vectorOpName = mnemonic == "bitwise_not" ? "ascvf2.not" : ("ascvf2." + mnemonic.str());
        }
        OperationState state(op->getLoc(), vectorOpName);
        state.addOperands(operands);
        state.addTypes(TypeRange{vectorType});
        state.addAttributes(op->getAttrs());
        Operation* vectorOperation = rewriter.create(state);
        if (mask)
            return vector::maskOperation(rewriter, vectorOperation, mask);
        return vectorOperation;
    }

    void createWrite(Operation* op, Value vectorResult, Value dstBuf, const ChunkContext& context)
    {
        rewriter.create<vector::TransferWriteOp>(
            op->getLoc(), vectorResult, dstBuf, context.indices, AffineMapAttr::get(context.transferMap), context.mask,
            context.inBounds);
    }
};

unsigned getChunkWidth(asctile::LocalTensorType type, unsigned hwWidth)
{
    unsigned width = std::min(hwWidth, static_cast<unsigned>(type.getShape().back()));
    // There is no 64-bit first-element store distribution, so keep single-element i64 chains on a masked two-lane
    // store.
    if (type.getElementType().isInteger(64) && width == 1 && hwWidth > 1)
        return 2;
    return width;
}

struct ConvertElementwise : public ConversionPattern {
    ConvertElementwise(TypeConverter& typeConverter, MLIRContext* context, const VFInfo& vfInfo)
        : ConversionPattern(typeConverter, Pattern::MatchAnyOpTypeTag(), PatternBenefit(1), context), vfInfo(vfInfo)
    {}

    LogicalResult matchAndRewrite(Operation* op, ArrayRef<Value>, ConversionPatternRewriter& rewriter) const override
    {
        if (isa<asctile::BroadcastOp, asctile::ReduceOp, asctile::ReduceAs1dOp, asctile::ArangeOp, asctile::CastOp>(op))
            return failure();
        if (isa<asctile::CmpSOp, arith::CmpFOp, arith::CmpIOp, arith::SelectOp>(op))
            return failure();
        if (!ascvf2::isVectorizableGroupOperation(op))
            return failure();
        RewriterAdaptor adaptor(rewriter);
        adaptor->setInsertionPoint(op);
        auto resultType = cast<asctile::LocalTensorType>(op->getResult(0).getType());
        if (resultType.getRank() == 0)
            return op->emitOpError("cannot vectorize a zero-ranked tensor");
        auto hwWidth = vfInfo.getVectorWidth(resultType.getElementType());
        if (failed(hwWidth) || *hwWidth == 0)
            return op->emitError("cannot derive a non-zero vector width for the operation element type");
        auto vecWidth = getChunkWidth(resultType, *hwWidth);
        auto vectorType = VectorType::get({vecWidth}, resultType.getElementType());
        Value dstBuf = adaptor.createDestination(op, resultType);
        SmallVector<Value, 4> operandValues;
        operandValues.reserve(op->getNumOperands());
        for (Value operand : op->getOperands()) {
            Value value = rewriter.getRemappedValue(operand);
            if (isa<asctile::LocalTensorType>(value.getType()))
                value = adaptor.createBuffer(value);
            operandValues.push_back(value);
        }
        ChunkContext context = adaptor.createChunkContext(op, resultType, vecWidth, *hwWidth);
        Value padding =
            adaptor->create<arith::ConstantOp>(op->getLoc(), adaptor->getZeroAttr(resultType.getElementType()));
        SmallVector<Value, 4> vectorOperands;
        vectorOperands.reserve(operandValues.size());
        for (Value value : operandValues) {
            if (isa<MemRefType>(value.getType())) {
                value = adaptor->create<vector::TransferReadOp>(
                    op->getLoc(), vectorType, value, context.indices, context.transferMap, padding, context.mask,
                    context.inBounds);
            }
            vectorOperands.push_back(value);
        }
        Operation* maskedOp = adaptor.createMaskedOp(op, vectorOperands, vectorType, context.mask);
        adaptor.createWrite(op, maskedOp->getResult(0), dstBuf, context);
        adaptor->setInsertionPoint(op);
        Value result = adaptor.createTensor(op, dstBuf, resultType);
        rewriter.replaceOp(op, result);
        return success();
    }

private:
    const VFInfo& vfInfo;
};

bool isUnitStep(Value value)
{
    auto constant = value.getDefiningOp<arith::ConstantOp>();
    if (!constant)
        return false;
    if (auto attr = dyn_cast<IntegerAttr>(constant.getValue()))
        return attr.getValue().isOne();
    if (auto attr = dyn_cast<FloatAttr>(constant.getValue()))
        return attr.getValue().isExactlyValue(1.0);
    return false;
}

struct ConvertArange : public OpConversionPattern<asctile::ArangeOp> {
    using OpConversionPattern<asctile::ArangeOp>::OpAdaptor;

    ConvertArange(TypeConverter& typeConverter, MLIRContext* context, const VFInfo& vfInfo)
        : OpConversionPattern<asctile::ArangeOp>(typeConverter, context), vfInfo(vfInfo)
    {}

    LogicalResult matchAndRewrite(asctile::ArangeOp op, OpAdaptor, ConversionPatternRewriter& rewriter) const override
    {
        if (!ascvf2::isVectorizableGroupOperation(op))
            return failure();
        RewriterAdaptor adaptor(rewriter);
        adaptor->setInsertionPoint(op);
        auto resultType = op.getType();
        Type elementType = resultType.getElementType();
        auto hwWidth = vfInfo.getVectorWidth(elementType);
        if (failed(hwWidth) || *hwWidth == 0)
            return op->emitError("cannot derive a non-zero vector width for the arange element type");
        unsigned vecWidth = getChunkWidth(resultType, *hwWidth);
        auto vectorType = VectorType::get({vecWidth}, elementType);
        Value dstBuf = adaptor.createDestination(op, resultType);
        Value start = rewriter.getRemappedValue(op.getStart());
        Value step = rewriter.getRemappedValue(op.getStep());
        Location loc = op.getLoc();
        bool unitStep = isUnitStep(op.getStep());

        // Keep the chunk base and lane indices separate so floating-point rounding is never accumulated across chunks.
        TypedAttr zeroAttr = rewriter.getZeroAttr(elementType);
        Value zero = rewriter.create<arith::ConstantOp>(loc, zeroAttr);
        Value laneIota = rewriter.create<ascvf2::ArangeOp>(loc, vectorType, zero);
        Value initial = rewriter.create<arith::ConstantOp>(loc, SplatElementsAttr::get(vectorType, zeroAttr));
        TypedAttr widthAttr;
        if (isa<FloatType>(elementType))
            widthAttr = rewriter.getFloatAttr(elementType, vecWidth);
        else
            widthAttr = rewriter.getIntegerAttr(elementType, vecWidth);
        Value width = rewriter.create<arith::ConstantOp>(loc, widthAttr);

        ChunkContext context = adaptor.createChunkContext(op, resultType, vecWidth, *hwWidth, ValueRange{initial});
        Value currentBase = context.chunkLoop.getRegionIterArgs().front();
        Value currentIota;
        if (isa<FloatType>(elementType))
            currentIota = rewriter.create<arith::AddFOp>(loc, currentBase, laneIota);
        else
            currentIota = rewriter.create<arith::AddIOp>(loc, currentBase, laneIota);
        Value current;
        if (unitStep) {
            current = rewriter.create<ascvf2::AddSOp>(loc, vectorType, currentIota, start);
        } else {
            Value scaled = rewriter.create<ascvf2::MulSOp>(loc, vectorType, currentIota, step);
            current = rewriter.create<ascvf2::AddSOp>(loc, vectorType, scaled, start);
        }
        adaptor.createWrite(op, current, dstBuf, context);
        Value nextBase = rewriter.create<ascvf2::AddSOp>(loc, vectorType, currentBase, width);
        rewriter.create<affine::AffineYieldOp>(loc, ValueRange{nextBase});

        adaptor->setInsertionPoint(op);
        Value result = adaptor.createTensor(op, dstBuf, resultType);
        rewriter.replaceOp(op, result);
        return success();
    }

private:
    const VFInfo& vfInfo;
};

struct ConvertCast : public OpConversionPattern<asctile::CastOp> {
    using OpConversionPattern<asctile::CastOp>::OpConversionPattern;
    using typename OpConversionPattern<asctile::CastOp>::OpAdaptor;

    ConvertCast(TypeConverter& typeConverter, MLIRContext* context, const VFInfo& vfInfo)
        : OpConversionPattern<asctile::CastOp>(typeConverter, context), vfInfo(vfInfo)
    {}

    LogicalResult matchAndRewrite(asctile::CastOp op, OpAdaptor, ConversionPatternRewriter& rewriter) const override
    {
        RewriterAdaptor adaptor(rewriter);
        adaptor->setInsertionPoint(op);
        auto resultType = cast<asctile::LocalTensorType>(op.getResult().getType());
        auto inputType = cast<asctile::LocalTensorType>(op.getIn().getType());
        if (resultType.getRank() == 0)
            return op->emitOpError("cannot vectorize a zero-ranked tensor");
        auto srcVectorWidth = vfInfo.getVectorWidth(inputType.getElementType());
        auto dstVectorWidth = vfInfo.getVectorWidth(resultType.getElementType());
        if (failed(srcVectorWidth) || failed(dstVectorWidth) || *srcVectorWidth == 0 || *dstVectorWidth == 0)
            return op->emitError("cannot derive a non-zero vector width for the cast element types");
        unsigned hwWidth = std::min(*srcVectorWidth, *dstVectorWidth);
        auto vecWidth = std::min(hwWidth, static_cast<unsigned>(resultType.getShape().back()));

        auto srcVectorType = VectorType::get({vecWidth}, inputType.getElementType());
        auto dstVectorType = VectorType::get({vecWidth}, resultType.getElementType());
        Value dstBuf = adaptor.createDestination(op, resultType);
        Value sourceTensor = rewriter.getRemappedValue(op.getIn());
        Value srcBuf = adaptor.createBuffer(sourceTensor);
        ChunkContext context = adaptor.createChunkContext(op, resultType, vecWidth, hwWidth);
        Value padding =
            adaptor->create<arith::ConstantOp>(op->getLoc(), adaptor->getZeroAttr(inputType.getElementType()));
        Value srcVector = adaptor->create<vector::TransferReadOp>(
            op->getLoc(), srcVectorType, srcBuf, context.indices, context.transferMap, padding, context.mask,
            context.inBounds);
        Operation* castOperation =
            adaptor->create<ascvf2::CastOp>(op->getLoc(), dstVectorType, srcVector, op.getRoundMode());
        if (context.mask)
            castOperation = vector::maskOperation(rewriter, castOperation, context.mask);
        adaptor.createWrite(op, castOperation->getResult(0), dstBuf, context);
        adaptor->setInsertionPoint(op);
        Value result = adaptor.createTensor(op, dstBuf, resultType);
        rewriter.replaceOp(op, result);
        return success();
    }

private:
    const VFInfo& vfInfo;
};

struct ConvertBroadcast : public OpConversionPattern<asctile::BroadcastOp> {
    using OpConversionPattern<asctile::BroadcastOp>::OpConversionPattern;
    using typename OpConversionPattern<asctile::BroadcastOp>::OpAdaptor;

    ConvertBroadcast(TypeConverter& typeConverter, MLIRContext* context, const VFInfo& vfInfo)
        : OpConversionPattern<asctile::BroadcastOp>(typeConverter, context), vfInfo(vfInfo)
    {}

    LogicalResult matchAndRewrite(
        asctile::BroadcastOp op, OpAdaptor, ConversionPatternRewriter& rewriter) const override
    {
        if (!ascvf2::isVectorizableGroupOperation(op))
            return failure();
        RewriterAdaptor adaptor(rewriter);
        adaptor->setInsertionPoint(op);
        auto resultType = cast<asctile::LocalTensorType>(op.getResult().getType());
        auto sourceType = cast<asctile::LocalTensorType>(op.getOperand().getType());
        auto hwWidth = vfInfo.getVectorWidth(resultType.getElementType());
        if (failed(hwWidth) || *hwWidth == 0)
            return op->emitError("cannot derive a non-zero vector width for the broadcast element type");
        bool scalarSource = sourceType.getNumElements() == 1;
        auto vecWidth = std::min(*hwWidth, static_cast<unsigned>(resultType.getShape().back()));

        auto vectorType = VectorType::get({vecWidth}, resultType.getElementType());
        Value dstBuf = adaptor.createDestination(op, resultType);
        Value sourceTensor = rewriter.getRemappedValue(op.getOperand());
        Value srcBuf = adaptor.createBuffer(sourceTensor);
        ChunkContext context = adaptor.createChunkContext(op, resultType, vecWidth, *hwWidth);
        Value padding =
            adaptor->create<arith::ConstantOp>(op.getLoc(), adaptor->getZeroAttr(resultType.getElementType()));

        if (scalarSource) {
            SmallVector<Value> sourceIndices(
                sourceType.getRank(), adaptor->create<arith::ConstantIndexOp>(op->getLoc(), 0));
            AffineMap broadcastMap = AffineMap::get(sourceType.getRank(), 0, getAffineConstantExpr(0, op.getContext()));
            Value broadcastVector = rewriter.create<vector::TransferReadOp>(
                op->getLoc(), vectorType, srcBuf, sourceIndices, AffineMapAttr::get(broadcastMap), padding, Value{},
                context.inBounds);
            adaptor.createWrite(op, broadcastVector, dstBuf, context);

            adaptor->setInsertionPoint(op);
            Value result = adaptor.createTensor(op, dstBuf, resultType);
            rewriter.replaceOp(op, result);
            return success();
        }

        // A row broadcast copies the same source row chunk into every destination row, so each chunk is a plain
        // read and write without a scalar duplication step.
        bool rowBroadcast =
            sourceType.getRank() == resultType.getRank() && sourceType.getRank() >= 2 &&
            sourceType.getShape().back() == resultType.getShape().back() &&
            llvm::all_of(sourceType.getShape().drop_back(), [](int64_t dimension) { return dimension == 1; });
        if (rowBroadcast) {
            SmallVector<Value> sourceIndices(
                sourceType.getRank() - 1, adaptor->create<arith::ConstantIndexOp>(op->getLoc(), 0));
            sourceIndices.push_back(context.indices.back());
            Value rowVector = rewriter.create<vector::TransferReadOp>(
                op->getLoc(), vectorType, srcBuf, sourceIndices, context.transferMap, padding, context.mask,
                context.inBounds);
            adaptor.createWrite(op, rowVector, dstBuf, context);

            adaptor->setInsertionPoint(op);
            Value result = adaptor.createTensor(op, dstBuf, resultType);
            rewriter.replaceOp(op, result);
            return success();
        }

        auto scalarVectorType = VectorType::get({1}, resultType.getElementType());
        SmallVector<Value> sourceIndices;
        unsigned resultOffset = resultType.getRank() - sourceType.getRank();
        for (size_t dimension = 0; dimension < sourceType.getRank() - 1; ++dimension)
            sourceIndices.push_back(context.indices[resultOffset + dimension]);
        sourceIndices.push_back(adaptor->create<arith::ConstantIndexOp>(op.getLoc(), 0));
        AffineMap sourceMap = AffineMap::get(
            sourceType.getRank(), 0, rewriter.getAffineDimExpr(sourceType.getRank() - 1), op.getContext());
        Value scalarVector = rewriter.create<vector::TransferReadOp>(
            op.getLoc(), scalarVectorType, srcBuf, sourceIndices, sourceMap, padding, Value{}, context.inBounds);
        Value broadcastVector = rewriter.create<vector::BroadcastOp>(op.getLoc(), vectorType, scalarVector);
        adaptor.createWrite(op, broadcastVector, dstBuf, context);

        adaptor->setInsertionPoint(op);
        Value result = adaptor.createTensor(op, dstBuf, resultType);
        rewriter.replaceOp(op, result);
        return success();
    }

private:
    const VFInfo& vfInfo;
};

std::optional<arith::CmpFPredicate> getCmpFPredicate(asctile::CompareMode mode)
{
    switch (mode) {
        case asctile::CompareMode::EQ:
            return arith::CmpFPredicate::OEQ;
        case asctile::CompareMode::NE:
            return arith::CmpFPredicate::ONE;
        case asctile::CompareMode::LT:
            return arith::CmpFPredicate::OLT;
        case asctile::CompareMode::LE:
            return arith::CmpFPredicate::OLE;
        case asctile::CompareMode::GT:
            return arith::CmpFPredicate::OGT;
        case asctile::CompareMode::GE:
            return arith::CmpFPredicate::OGE;
    }
    return std::nullopt;
}

std::optional<arith::CmpIPredicate> getCmpIPredicate(asctile::CompareMode mode)
{
    switch (mode) {
        case asctile::CompareMode::EQ:
            return arith::CmpIPredicate::eq;
        case asctile::CompareMode::NE:
            return arith::CmpIPredicate::ne;
        case asctile::CompareMode::LT:
            return arith::CmpIPredicate::slt;
        case asctile::CompareMode::LE:
            return arith::CmpIPredicate::sle;
        case asctile::CompareMode::GT:
            return arith::CmpIPredicate::sgt;
        case asctile::CompareMode::GE:
            return arith::CmpIPredicate::sge;
    }
    return std::nullopt;
}

Value createVectorCompare(Operation* compare, ArrayRef<Value> operands, ConversionPatternRewriter& rewriter)
{
    Location loc = compare->getLoc();
    if (auto cmpSOp = dyn_cast<asctile::CmpSOp>(compare)) {
        if (isa<FloatType>(cmpSOp.getBase().getType().getElementType())) {
            auto predicate = getCmpFPredicate(cmpSOp.getCmpMode());
            return predicate ? rewriter.create<arith::CmpFOp>(loc, *predicate, operands[0], operands[1]) : Value{};
        }
        auto predicate = getCmpIPredicate(cmpSOp.getCmpMode());
        return predicate ? rewriter.create<arith::CmpIOp>(loc, *predicate, operands[0], operands[1]) : Value{};
    }
    if (auto cmpFOp = dyn_cast<arith::CmpFOp>(compare))
        return rewriter.create<arith::CmpFOp>(loc, cmpFOp.getPredicate(), operands[0], operands[1]);
    auto cmpIOp = cast<arith::CmpIOp>(compare);
    return rewriter.create<arith::CmpIOp>(loc, cmpIOp.getPredicate(), operands[0], operands[1]);
}

// Resolves an operand into a chunk source: tensor operands become UB buffers, scalars are kept.
Value resolveChunkSource(RewriterAdaptor& adaptor, ConversionPatternRewriter& rewriter, Value operand)
{
    Value value = rewriter.getRemappedValue(operand);
    if (isa<asctile::LocalTensorType>(value.getType()))
        value = adaptor.createBuffer(value);
    return value;
}

// Materializes a loop-body chunk for a resolved source: buffered tensors are read as masked vector chunks, scalars
// are broadcast to the chunk width.
Value createChunk(
    RewriterAdaptor& adaptor, ConversionPatternRewriter& rewriter, Operation* op, Value source,
    const ChunkContext& context, unsigned vecWidth)
{
    Location loc = op->getLoc();
    bool buffered = isa<MemRefType>(source.getType());
    Type elementType = buffered ? cast<MemRefType>(source.getType()).getElementType() : source.getType();
    auto chunkType = VectorType::get({vecWidth}, elementType);
    if (!buffered)
        return rewriter.create<vector::BroadcastOp>(loc, chunkType, source);
    Value padding = adaptor->create<arith::ConstantOp>(loc, adaptor->getZeroAttr(elementType));
    return adaptor->create<vector::TransferReadOp>(
        loc, chunkType, source, context.indices, context.transferMap, padding, context.mask, context.inBounds);
}

// Vectorizes a compare on its own: the chunk loop computes the vector comparison and writes the resulting mask chunk
// straight into the packed i1 destination buffer, mirroring a compare that targets a hardware mask register.
LogicalResult vectorizeCompare(Operation* compare, const VFInfo& vfInfo, ConversionPatternRewriter& rewriter)
{
    RewriterAdaptor adaptor(rewriter);
    adaptor->setInsertionPoint(compare);
    auto resultType = cast<asctile::LocalTensorType>(compare->getResult(0).getType());
    Type elementType;
    for (Value operand : compare->getOperands()) {
        if (auto tensorType = dyn_cast<asctile::LocalTensorType>(operand.getType()))
            elementType = tensorType.getElementType();
    }
    if (!elementType)
        return compare->emitOpError("compare has no tensor operand to derive the vector width from");
    auto hwWidth = vfInfo.getVectorWidth(elementType);
    if (failed(hwWidth) || *hwWidth == 0)
        return compare->emitError("cannot derive a non-zero vector width for the compare element type");
    auto vecWidth = std::min(*hwWidth, static_cast<unsigned>(resultType.getShape().back()));

    Value dstBuf = adaptor.createDestination(compare, resultType);
    SmallVector<Value> sources;
    sources.reserve(compare->getNumOperands());
    for (Value operand : compare->getOperands())
        sources.push_back(resolveChunkSource(adaptor, rewriter, operand));
    ChunkContext context = adaptor.createChunkContext(compare, resultType, vecWidth, *hwWidth);
    SmallVector<Value> chunks;
    chunks.reserve(sources.size());
    for (Value source : sources)
        chunks.push_back(createChunk(adaptor, rewriter, compare, source, context, vecWidth));
    Value mask = createVectorCompare(compare, chunks, rewriter);
    if (!mask)
        return failure();
    adaptor.createWrite(compare, mask, dstBuf, context);
    adaptor->setInsertionPoint(compare);
    Value result = adaptor.createTensor(compare, dstBuf, resultType);
    rewriter.replaceOp(compare, result);
    return success();
}

// Vectorizes a select on its own: the chunk loop reads the i1 condition as a mask chunk, selects between the arm
// chunks, and writes the result, mirroring a select that consumes a hardware mask register.
LogicalResult vectorizeSelect(arith::SelectOp op, const VFInfo& vfInfo, ConversionPatternRewriter& rewriter)
{
    RewriterAdaptor adaptor(rewriter);
    adaptor->setInsertionPoint(op);
    auto resultType = cast<asctile::LocalTensorType>(op.getType());
    auto hwWidth = vfInfo.getVectorWidth(resultType.getElementType());
    if (failed(hwWidth) || *hwWidth == 0)
        return op->emitError("cannot derive a non-zero vector width for the select element type");
    auto vecWidth = std::min(*hwWidth, static_cast<unsigned>(resultType.getShape().back()));
    auto vectorType = VectorType::get({vecWidth}, resultType.getElementType());

    Value dstBuf = adaptor.createDestination(op, resultType);
    SmallVector<Value> sources;
    sources.reserve(op->getNumOperands());
    for (Value operand : op->getOperands())
        sources.push_back(resolveChunkSource(adaptor, rewriter, operand));
    ChunkContext context = adaptor.createChunkContext(op, resultType, vecWidth, *hwWidth);
    Value condition = createChunk(adaptor, rewriter, op, sources[0], context, vecWidth);
    Value trueValue = createChunk(adaptor, rewriter, op, sources[1], context, vecWidth);
    Value falseValue = createChunk(adaptor, rewriter, op, sources[2], context, vecWidth);
    Value selected = rewriter.create<arith::SelectOp>(op->getLoc(), vectorType, condition, trueValue, falseValue);
    adaptor.createWrite(op, selected, dstBuf, context);
    adaptor->setInsertionPoint(op);
    Value result = adaptor.createTensor(op, dstBuf, resultType);
    rewriter.replaceOp(op, result);
    return success();
}

// The compare is vectorized on its own and the select consumes the produced mask tensor through UB memory, without
// requirements on the operations around them.
struct ConvertCompare : public ConversionPattern {
    ConvertCompare(TypeConverter& typeConverter, MLIRContext* context, const VFInfo& vfInfo)
        : ConversionPattern(typeConverter, MatchAnyOpTypeTag{}, PatternBenefit(1), context), vfInfo(vfInfo)
    {}

    LogicalResult matchAndRewrite(Operation* op, ArrayRef<Value>, ConversionPatternRewriter& rewriter) const override
    {
        if (!isa<asctile::CmpSOp, arith::CmpFOp, arith::CmpIOp>(op))
            return failure();
        if (!ascvf2::isVectorizableGroupOperation(op))
            return failure();
        return vectorizeCompare(op, vfInfo, rewriter);
    }

private:
    const VFInfo& vfInfo;
};

struct ConvertSelect : public OpConversionPattern<arith::SelectOp> {
    using OpConversionPattern<arith::SelectOp>::OpConversionPattern;
    using OpAdaptor = typename OpConversionPattern<arith::SelectOp>::OpAdaptor;

    ConvertSelect(TypeConverter& typeConverter, MLIRContext* context, const VFInfo& vfInfo)
        : OpConversionPattern<arith::SelectOp>(typeConverter, context), vfInfo(vfInfo)
    {}

    LogicalResult matchAndRewrite(arith::SelectOp op, OpAdaptor, ConversionPatternRewriter& rewriter) const override
    {
        if (!ascvf2::isVectorizableGroupOperation(op))
            return failure();
        return vectorizeSelect(op, vfInfo, rewriter);
    }

private:
    const VFInfo& vfInfo;
};

Attribute getNeutral(asctile::ReduceKind kind, Type elementType)
{
    if (elementType.isF32() || elementType.isF16()) {
        llvm::APFloat value =
            llvm::APFloat::getZero(elementType.isF32() ? llvm::APFloat::IEEEsingle() : llvm::APFloat::IEEEhalf());
        if (kind == asctile::ReduceKind::Max)
            value = llvm::APFloat::getInf(value.getSemantics(), true);
        else if (kind == asctile::ReduceKind::Min)
            value = llvm::APFloat::getInf(value.getSemantics(), false);
        return FloatAttr::get(elementType, value);
    }
    if (elementType.isInteger(32)) {
        llvm::APInt value = llvm::APInt::getZero(32);
        if (kind == asctile::ReduceKind::Max)
            value = llvm::APInt::getSignedMinValue(32);
        else if (kind == asctile::ReduceKind::Min)
            value = llvm::APInt::getSignedMaxValue(32);
        return IntegerAttr::get(elementType, value);
    }
    return {};
}

Operation* createAcc(OpBuilder& builder, Location loc, asctile::ReduceKind kind, Value acc, Value value)
{
    auto vector = cast<VectorType>(acc.getType());
    auto elementType = vector.getElementType();
    if (elementType.isF32() || elementType.isF16()) {
        if (kind == asctile::ReduceKind::Max)
            return builder.create<arith::MaximumFOp>(loc, vector, acc, value);
        if (kind == asctile::ReduceKind::Min)
            return builder.create<arith::MinimumFOp>(loc, vector, acc, value);
        return builder.create<arith::AddFOp>(loc, vector, acc, value);
    }
    if (elementType.isInteger(32)) {
        if (kind == asctile::ReduceKind::Max)
            return builder.create<arith::MaxSIOp>(loc, vector, acc, value);
        if (kind == asctile::ReduceKind::Min)
            return builder.create<arith::MinSIOp>(loc, vector, acc, value);
        return builder.create<arith::AddIOp>(loc, vector, acc, value);
    }
    return nullptr;
}

Value createChunkAcc(
    Operation* op, const ascvf2::ReductionInfo& reduction, Value srcBuf, Value padding, VectorType vectorType,
    unsigned hwWidth, Value accumulator, ArrayRef<Value> leadingIndices, ConversionPatternRewriter& rewriter)
{
    Location loc = op->getLoc();
    const auto& inputType = reduction.inputType;
    auto chunkLoop = rewriter.create<affine::AffineForOp>(
        loc, 0, inputType.getShape().back(), vectorType.getDimSize(0), ValueRange{accumulator});
    rewriter.setInsertionPointToStart(chunkLoop.getBody());
    Value chunk = chunkLoop.getInductionVar();
    Value mask;
    if (inputType.getShape().back() % hwWidth != 0) {
        AffineExpr remainingExpr = inputType.getShape().back() - rewriter.getAffineDimExpr(0);
        Value remaining = affine::makeComposedAffineApply(
            rewriter, loc, AffineMap::get(1, 0, remainingExpr, op->getContext()), ArrayRef<OpFoldResult>{chunk});
        mask = rewriter.create<vector::CreateMaskOp>(
            loc, VectorType::get({vectorType.getDimSize(0)}, rewriter.getI1Type()), ArrayRef<OpFoldResult>{remaining});
    }
    SmallVector<Value> readIndices(leadingIndices.begin(), leadingIndices.end());
    readIndices.push_back(chunk);
    AffineMap readMap =
        AffineMap::get(inputType.getRank(), 0, rewriter.getAffineDimExpr(inputType.getRank() - 1), op->getContext());
    Value value = rewriter.create<vector::TransferReadOp>(
        loc, vectorType, srcBuf, readIndices, readMap, padding, mask, rewriter.getBoolArrayAttr({true}));
    Operation* accOp = createAcc(rewriter, loc, reduction.kind, chunkLoop.getRegionIterArgs()[0], value);
    Operation* maskedAcc =
        mask ? vector::maskOperation(rewriter, accOp, mask, chunkLoop.getRegionIterArgs()[0]) : accOp;
    rewriter.create<affine::AffineYieldOp>(loc, ValueRange{maskedAcc->getResult(0)});
    rewriter.setInsertionPointAfter(chunkLoop);
    return chunkLoop.getResult(0);
}

Value createReduced(
    Operation* op, const ascvf2::ReductionInfo& reduction, Value acc, ConversionPatternRewriter& rewriter)
{
    auto reducedType = VectorType::get({1}, reduction.inputType.getElementType());
    return rewriter.create<ascvf2::ReduceOp>(
        op->getLoc(), reducedType, acc, rewriter.getI32ArrayAttr({0}),
        asctile::ReduceKindAttr::get(rewriter.getContext(), reduction.kind));
}

Value vectorizeReduce(
    Operation* op, const ascvf2::ReductionInfo& reduction, const VFInfo& vfInfo, ConversionPatternRewriter& rewriter)
{
    RewriterAdaptor adaptor(rewriter);
    adaptor->setInsertionPoint(op);
    Location loc = op->getLoc();
    const auto& inputType = reduction.inputType;
    auto hwWidth = vfInfo.getVectorWidth(inputType.getElementType());
    Attribute neutral = getNeutral(reduction.kind, inputType.getElementType());
    assert(succeeded(hwWidth) && *hwWidth != 0 && neutral);
    bool reduceAllElements = reduction.mode == ascvf2::ReductionMode::AllElements;
    auto vecWidth = std::min(*hwWidth, static_cast<unsigned>(inputType.getShape().back()));

    auto vectorType = VectorType::get({vecWidth}, inputType.getElementType());
    Value sourceTensor = rewriter.getRemappedValue(reduction.operand);
    Value srcBuf = adaptor.createBuffer(sourceTensor);
    Value dstBuf = adaptor.createDestination(op, reduction.resultType);
    Value padding = adaptor->create<arith::ConstantOp>(loc, cast<TypedAttr>(neutral));
    Value acc = adaptor->create<arith::ConstantOp>(loc, SplatElementsAttr::get(vectorType, neutral));

    SmallVector<affine::AffineForOp> leadingLoops;
    SmallVector<Value> leadingIndices;
    for (int64_t dimension : inputType.getShape().drop_back()) {
        auto loop = rewriter.create<affine::AffineForOp>(
            loc, 0, dimension, 1, reduceAllElements ? ValueRange{acc} : ValueRange{});
        rewriter.setInsertionPointToStart(loop.getBody());
        leadingLoops.push_back(loop);
        leadingIndices.push_back(loop.getInductionVar());
        if (reduceAllElements)
            acc = loop.getRegionIterArgs()[0];
    }

    Value chunkAcc =
        createChunkAcc(op, reduction, srcBuf, padding, vectorType, *hwWidth, acc, leadingIndices, rewriter);

    if (reduceAllElements) {
        for (auto loop : llvm::reverse(leadingLoops)) {
            rewriter.create<affine::AffineYieldOp>(loc, ValueRange{chunkAcc});
            rewriter.setInsertionPointAfter(loop);
            chunkAcc = loop.getResult(0);
        }
    }

    Value reduced = createReduced(op, reduction, chunkAcc, rewriter);
    if (reduceAllElements) {
        auto resultType = reduction.resultType;
        AffineMap writeMap = AffineMap::get(
            resultType.getRank(), 0, rewriter.getAffineDimExpr(resultType.getRank() - 1), op->getContext());
        SmallVector<Value> writeIndices(resultType.getRank(), rewriter.create<arith::ConstantIndexOp>(loc, 0));
        rewriter.create<vector::TransferWriteOp>(
            loc, reduced, dstBuf, writeIndices, AffineMapAttr::get(writeMap), rewriter.getBoolArrayAttr({true}));
    } else {
        auto resultType = reduction.resultType;
        AffineMap writeMap = AffineMap::get(
            resultType.getRank(), 0, rewriter.getAffineDimExpr(resultType.getRank() - 1), op->getContext());
        SmallVector<Value> writeIndices(leadingIndices.begin(), leadingIndices.end());
        if (resultType.getRank() == inputType.getRank())
            writeIndices.push_back(rewriter.create<arith::ConstantIndexOp>(loc, 0));
        rewriter.create<vector::TransferWriteOp>(
            loc, reduced, dstBuf, writeIndices, AffineMapAttr::get(writeMap), rewriter.getBoolArrayAttr({true}));
    }

    adaptor->setInsertionPoint(op);
    return adaptor.createTensor(op, dstBuf, reduction.resultType);
}

template <typename OpT>
struct ConvertReduction : public OpConversionPattern<OpT> {
    using OpConversionPattern<OpT>::OpConversionPattern;
    using typename OpConversionPattern<OpT>::OpAdaptor;

    ConvertReduction(TypeConverter& typeConverter, MLIRContext* context, const VFInfo& vfInfo)
        : OpConversionPattern<OpT>(typeConverter, context), vfInfo(vfInfo)
    {}

    LogicalResult matchAndRewrite(OpT op, OpAdaptor, ConversionPatternRewriter& rewriter) const override
    {
        auto reduction = ascvf2::getSupportedReductionInfo(op);
        if (!reduction)
            return failure();
        Value result = vectorizeReduce(op, *reduction, vfInfo, rewriter);
        rewriter.replaceOp(op, result);
        return success();
    }

private:
    const VFInfo& vfInfo;
};

struct VectorizePass : public ascvf2::impl::VectorizeBase<VectorizePass> {
    void runOnOperation() override
    {
        func::FuncOp func = getOperation();
        if (!func->getAttr(ascvf2::vectorFuncAttr))
            return;

        TypeConverter typeConverter;
        typeConverter.addConversion([](Type type) { return std::optional<Type>{type}; });
        auto materialize = [](OpBuilder& builder, Type type, ValueRange inputs, Location loc) -> Value {
            return builder.create<UnrealizedConversionCastOp>(loc, type, inputs).getResult(0);
        };
        typeConverter.addSourceMaterialization(materialize);
        typeConverter.addTargetMaterialization(materialize);
#if LLVM_VERSION_MAJOR < 22
        typeConverter.addArgumentMaterialization(materialize);
#endif
        VFInfo vfInfo{func};
        MLIRContext* context = func.getContext();
        ConversionTarget target(*context);
        target.addLegalDialect<
            affine::AffineDialect, memref::MemRefDialect, tensor::TensorDialect, vector::VectorDialect,
            ascvf2::AscVF2Dialect>();
        target.addLegalDialect<func::FuncDialect>();
        target.addLegalOp<UnrealizedConversionCastOp>();
        target.addDynamicallyLegalOp<asctile::ArangeOp>(
            [](asctile::ArangeOp op) { return !ascvf2::isVectorizableGroupOperation(op); });
        target.addDynamicallyLegalDialect<arith::ArithDialect, math::MathDialect>(
            [](Operation* op) { return !ascvf2::isVectorizableGroupOperation(op); });
        RewritePatternSet patterns(context);
        patterns.add<ConvertBroadcast>(typeConverter, context, vfInfo);
        patterns.add<ConvertArange>(typeConverter, context, vfInfo);
        patterns.add<ConvertCast>(typeConverter, context, vfInfo);
        patterns.add<ConvertElementwise>(typeConverter, context, vfInfo);
        patterns.add<ConvertCompare, ConvertSelect>(typeConverter, context, vfInfo);
        patterns.add<ConvertReduction<asctile::ReduceOp>, ConvertReduction<asctile::ReduceAs1dOp>>(
            typeConverter, context, vfInfo);
        if (failed(applyPartialConversion(func, target, std::move(patterns)))) {
            signalPassFailure();
            return;
        }
    }
};

} // namespace

std::unique_ptr<Pass> mlir::ascvf2::createVectorizePass() { return std::make_unique<VectorizePass>(); }
