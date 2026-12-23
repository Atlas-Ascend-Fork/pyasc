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
#include "asctile/Dialect/AscTile/Utils/RoundMode.h"
#include "asctile/Dialect/AscVF2/IR/AscVF2.h"
#include "asctile/Dialect/AscVF2/Transforms/Passes.h"
#include "asctile/Dialect/AscVF2/Utils/RegTypeConverter.h"
#include "asctile/Dialect/AscVF2/Utils/Utils.h"

#include "ascir/Dialect/Asc/IR/Asc.h"
#include "ascir/Dialect/EmitAsc/IR/EmitAsc.h"
#include "ascir/Support/MLIRCompat.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/Transforms/Patterns.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/TypeSwitch.h"

#include <optional>
#include <utility>

namespace mlir {
namespace ascvf2 {
#define GEN_PASS_DEF_LOWERTOREG2
#include "asctile/Dialect/AscVF2/Transforms/Passes.h.inc"
} // namespace ascvf2
} // namespace mlir

using namespace mlir;

namespace {

enum : unsigned { AnyPatterns = 1, ReductionPatterns = 10 };

// The unaligned load API supports element sizes of up to 4 bytes and the unaligned store API up to 8 bytes.
constexpr unsigned unalignedLoadMaxBytes = 4;
constexpr unsigned unalignedStoreMaxBytes = 8;

// The mask register store writes the mask bits of a full hardware vector in one chunk: (register bits / element
// bits / 8) bytes per chunk, 8 bytes for 32-bit types, 16 bytes for 16-bit types and 32 bytes for 8-bit types.
constexpr unsigned kMaskStoreMaxBytes = 32;

unsigned getMaskStoreUnit(unsigned elementBytes) { return kMaskStoreMaxBytes / elementBytes; }

// The mask register store uses a b32 pointer view for 32-bit element types and a b16 view otherwise.
unsigned getMaskStoreViewWidth(unsigned elementBytes) { return elementBytes >= 4 ? 32 : 16; }

// Computes the byte address of a mask chunk following the AscVF layout: leading axes are addressed one byte per
// element and the last axis is bit-packed, so the chunk starting at element offset starts at byte lastOffset / 8.
Value createMaskByteOffset(ConversionPatternRewriter& rewriter, Location loc, MemRefType sourceType, Value flatOffset)
{
    Value lastOffset = rewriter.create<arith::RemSIOp>(
        loc, flatOffset, rewriter.create<arith::ConstantIndexOp>(loc, sourceType.getShape().back()));
    Value leadingOffset = rewriter.create<arith::SubIOp>(loc, flatOffset, lastOffset);
    Value packedOffset = rewriter.create<arith::DivSIOp>(
        loc, lastOffset, rewriter.create<arith::ConstantIndexOp>(loc, ascvf2::RegTypeConverter::maskPackSize));
    return rewriter.create<arith::AddIOp>(loc, leadingOffset, packedOffset);
}

ascendc::CMPMODE getCmpMode(arith::CmpFPredicate predicate)
{
    switch (predicate) {
        case arith::CmpFPredicate::OEQ:
            return ascendc::CMPMODE::EQ;
        case arith::CmpFPredicate::ONE:
            return ascendc::CMPMODE::NE;
        case arith::CmpFPredicate::OLT:
            return ascendc::CMPMODE::LT;
        case arith::CmpFPredicate::OLE:
            return ascendc::CMPMODE::LE;
        case arith::CmpFPredicate::OGT:
            return ascendc::CMPMODE::GT;
        case arith::CmpFPredicate::OGE:
            return ascendc::CMPMODE::GE;
        default:
            llvm_unreachable("unexpected arith::CmpFPredicate");
    }
}

ascendc::CMPMODE getCmpMode(arith::CmpIPredicate predicate)
{
    switch (predicate) {
        case arith::CmpIPredicate::eq:
            return ascendc::CMPMODE::EQ;
        case arith::CmpIPredicate::ne:
            return ascendc::CMPMODE::NE;
        case arith::CmpIPredicate::slt:
            return ascendc::CMPMODE::LT;
        case arith::CmpIPredicate::sle:
            return ascendc::CMPMODE::LE;
        case arith::CmpIPredicate::sgt:
            return ascendc::CMPMODE::GT;
        case arith::CmpIPredicate::sge:
            return ascendc::CMPMODE::GE;
        default:
            llvm_unreachable("unexpected arith::CmpIPredicate");
    }
}

inline Value createRegTensor(ConversionPatternRewriter& rewriter, Location loc, Type elementType)
{
    return rewriter.create<ascendc::RegTensorOp>(loc, ascendc::RegTensorType::get(rewriter.getContext(), elementType));
}

FailureOr<Value> createFullMask(ConversionPatternRewriter& rewriter, Operation* operation, VectorType vectorType)
{
    if (vectorType.getRank() != 1 || vectorType.getScalableDims()[0])
        return failure();
    FailureOr<unsigned> hardwareWidth = ascvf2::getVFVectorWidth(operation, vectorType.getElementType());
    if (failed(hardwareWidth) || vectorType.getDimSize(0) > *hardwareWidth)
        return failure();

    return rewriter
        .create<ascvf2::SimpleMaskRegOp>(
            operation->getLoc(), ascendc::MaskRegType::get(vectorType.getElementType()),
            rewriter.getIndexAttr(vectorType.getDimSize(0)))
        .getResult();
}

template <typename SourceOp, bool matchUnmasked = true>
struct ConvertMaskedOp : public ConversionPattern {
    ConvertMaskedOp(const TypeConverter& typeConverter, MLIRContext* context, PatternBenefit benefit = 1)
        : ConversionPattern(typeConverter, MatchAnyOpTypeTag{}, benefit, context)
    {}

    LogicalResult matchAndRewrite(Operation* op, ArrayRef<Value>, ConversionPatternRewriter& rewriter) const override
    {
        if (auto maskOp = dyn_cast<vector::MaskOp>(op)) {
            auto maskedOp = dyn_cast_if_present<SourceOp>(ascvf2::getMaskedOperation(maskOp));
            if (!maskedOp)
                return failure();
            return matchAndRewrite(maskOp, maskedOp, rewriter);
        }
        if constexpr (!matchUnmasked)
            return failure();
        if (auto fullOp = dyn_cast<SourceOp>(op); fullOp && !isa_and_present<vector::MaskOp>(op->getParentOp())) {
            return matchAndRewrite(vector::MaskOp{}, fullOp, rewriter);
        }
        return failure();
    }

    virtual LogicalResult matchAndRewrite(
        vector::MaskOp maskOp, SourceOp maskedOp, ConversionPatternRewriter& rewriter) const = 0;

    FailureOr<Value> getMask(
        vector::MaskOp maskOp, SourceOp maskedOp, VectorType vectorType, ConversionPatternRewriter& rewriter) const
    {
        if (maskOp)
            return rewriter.getRemappedValue(maskOp.getMask());
        return createFullMask(rewriter, maskedOp.getOperation(), vectorType);
    }

    Operation* getReplacedOperation(vector::MaskOp maskOp, SourceOp maskedOp) const
    {
        return maskOp ? maskOp.getOperation() : maskedOp.getOperation();
    }

    Value applyPassthru(
        vector::MaskOp maskOp, Value mask, Value destination, Location loc, ConversionPatternRewriter& rewriter) const
    {
        if (!maskOp || !maskOp.getPassthru())
            return destination;
        Value passthru = rewriter.getRemappedValue(maskOp.getPassthru());
        auto vectorType = dyn_cast<ascendc::RegTensorType>(passthru.getType());
        if (!vectorType)
            return destination;
        Value dest = createRegTensor(rewriter, maskOp.getLoc(), vectorType.getElementType());
        rewriter.create<ascendc::SelectRegOp>(loc, dest, destination, passthru, mask);
        return dest;
    }
};

template <typename SourceOp, typename RegOp>
struct ConvertBinaryOp : public ConvertMaskedOp<SourceOp> {
    using ConvertMaskedOp<SourceOp>::ConvertMaskedOp;
    using ConvertMaskedOp<SourceOp>::applyPassthru;

    LogicalResult matchAndRewrite(
        vector::MaskOp maskOp, SourceOp maskedOp, ConversionPatternRewriter& rewriter) const override
    {
        auto vectorType = dyn_cast<VectorType>(maskedOp.getResult().getType());
        if (!vectorType || vectorType.getRank() != 1)
            return failure();

        Value source0 = rewriter.getRemappedValue(maskedOp.getLhs());
        Value source1 = rewriter.getRemappedValue(maskedOp.getRhs());
        FailureOr<Value> mask = this->getMask(maskOp, maskedOp, vectorType, rewriter);
        if (failed(mask))
            return failure();
        if (!isa<ascendc::RegTensorType>(source0.getType()) || !isa<ascendc::RegTensorType>(source1.getType()) ||
            !isa<ascendc::MaskRegType>(mask->getType()))
            return failure();

        Value destination = createRegTensor(rewriter, maskedOp.getLoc(), vectorType.getElementType());
        rewriter.create<RegOp>(maskedOp.getLoc(), destination, source0, source1, *mask);
        Value result = applyPassthru(maskOp, *mask, destination, maskedOp.getLoc(), rewriter);
        rewriter.replaceOp(this->getReplacedOperation(maskOp, maskedOp), result);
        return success();
    }
};

template <typename SourceOp, typename RegOp>
struct ConvertUnaryOp : public ConvertMaskedOp<SourceOp> {
    using ConvertMaskedOp<SourceOp>::ConvertMaskedOp;
    using ConvertMaskedOp<SourceOp>::applyPassthru;

    LogicalResult matchAndRewrite(
        vector::MaskOp maskOp, SourceOp maskedOp, ConversionPatternRewriter& rewriter) const override
    {
        auto vectorType = dyn_cast<VectorType>(maskedOp.getResult().getType());
        if (!vectorType || vectorType.getRank() != 1)
            return failure();

        Value source = rewriter.getRemappedValue(maskedOp.getOperand());
        FailureOr<Value> mask = this->getMask(maskOp, maskedOp, vectorType, rewriter);
        if (failed(mask) || !isa<ascendc::RegTensorType>(source.getType()) ||
            !isa<ascendc::MaskRegType>(mask->getType()))
            return failure();

        Value destination = createRegTensor(rewriter, maskedOp.getLoc(), vectorType.getElementType());
        rewriter.create<RegOp>(maskedOp.getLoc(), destination, source, *mask);
        Value result = applyPassthru(maskOp, *mask, destination, maskedOp.getLoc(), rewriter);
        rewriter.replaceOp(this->getReplacedOperation(maskOp, maskedOp), result);
        return success();
    }
};

template <typename SourceOp, typename RegOp>
struct ConvertVecScalarOp : public ConvertMaskedOp<SourceOp> {
    using ConvertMaskedOp<SourceOp>::ConvertMaskedOp;
    using ConvertMaskedOp<SourceOp>::applyPassthru;

    LogicalResult matchAndRewrite(
        vector::MaskOp maskOp, SourceOp maskedOp, ConversionPatternRewriter& rewriter) const override
    {
        auto vectorType = dyn_cast<VectorType>(maskedOp.getResult().getType());
        if (!vectorType || vectorType.getRank() != 1)
            return failure();

        Value source = rewriter.getRemappedValue(maskedOp.getBase());
        Value scalar = rewriter.getRemappedValue(maskedOp.getValue());
        FailureOr<Value> mask = this->getMask(maskOp, maskedOp, vectorType, rewriter);
        if (failed(mask))
            return failure();
        if (!isa<ascendc::RegTensorType>(source.getType()) || !scalar.getType().isIntOrFloat() ||
            scalar.getType() != vectorType.getElementType() || !isa<ascendc::MaskRegType>(mask->getType()))
            return failure();

        Value destination = createRegTensor(rewriter, maskedOp.getLoc(), vectorType.getElementType());
        rewriter.create<RegOp>(maskedOp.getLoc(), destination, source, scalar, *mask);
        Value result = applyPassthru(maskOp, *mask, destination, maskedOp.getLoc(), rewriter);
        rewriter.replaceOp(this->getReplacedOperation(maskOp, maskedOp), result);
        return success();
    }
};

template <typename SourceOp, typename RegOp>
struct ConvertVecScalarDupOp : public ConvertMaskedOp<SourceOp> {
    using ConvertMaskedOp<SourceOp>::ConvertMaskedOp;
    using ConvertMaskedOp<SourceOp>::applyPassthru;

    LogicalResult matchAndRewrite(
        vector::MaskOp maskOp, SourceOp maskedOp, ConversionPatternRewriter& rewriter) const override
    {
        auto vectorType = dyn_cast<VectorType>(maskedOp.getResult().getType());
        if (!vectorType || vectorType.getRank() != 1)
            return failure();

        Value source = rewriter.getRemappedValue(maskedOp.getBase());
        Value scalar = rewriter.getRemappedValue(maskedOp.getValue());
        FailureOr<Value> mask = this->getMask(maskOp, maskedOp, vectorType, rewriter);
        if (failed(mask))
            return failure();
        if (!isa<ascendc::RegTensorType>(source.getType()) || !scalar.getType().isIntOrFloat() ||
            scalar.getType() != vectorType.getElementType() || !isa<ascendc::MaskRegType>(mask->getType()))
            return failure();

        Value duplicate = createRegTensor(rewriter, maskedOp.getLoc(), vectorType.getElementType());
        rewriter.create<ascendc::DuplicateRegOp>(maskedOp.getLoc(), duplicate, scalar, *mask);

        Value destination = createRegTensor(rewriter, maskedOp.getLoc(), vectorType.getElementType());
        rewriter.create<RegOp>(maskedOp.getLoc(), destination, source, duplicate, *mask);
        Value result = applyPassthru(maskOp, *mask, destination, maskedOp.getLoc(), rewriter);
        rewriter.replaceOp(this->getReplacedOperation(maskOp, maskedOp), result);
        return success();
    }
};

struct ConvertArange : public ConvertMaskedOp<ascvf2::ArangeOp> {
    using ConvertMaskedOp<ascvf2::ArangeOp>::ConvertMaskedOp;

    LogicalResult matchAndRewrite(
        vector::MaskOp maskOp, ascvf2::ArangeOp maskedOp, ConversionPatternRewriter& rewriter) const override
    {
        auto vectorType = dyn_cast<VectorType>(maskedOp.getResult().getType());
        if (!vectorType || vectorType.getRank() != 1 || vectorType.getScalableDims()[0])
            return failure();

        Value scalar = rewriter.getRemappedValue(maskedOp.getScalar());
        if (!scalar.getType().isIntOrFloat() || scalar.getType() != vectorType.getElementType())
            return failure();

        Value mask = maskOp ? rewriter.getRemappedValue(maskOp.getMask()) : Value{};
        Value destination = createRegTensor(rewriter, maskedOp.getLoc(), vectorType.getElementType());
        rewriter.create<ascendc::ArangeRegOp>(maskedOp.getLoc(), destination, scalar);
        Value result = applyPassthru(maskOp, mask, destination, maskedOp.getLoc(), rewriter);
        rewriter.replaceOp(this->getReplacedOperation(maskOp, maskedOp), result);
        return success();
    }
};
FailureOr<Type> getCastMaskElementType(Type srcType, Type dstType)
{
    FailureOr<unsigned> srcSize = ascvf2::getElementSizeInBytes(srcType);
    FailureOr<unsigned> dstSize = ascvf2::getElementSizeInBytes(dstType);
    if (failed(srcSize) || failed(dstSize))
        return failure();
    return *srcSize > *dstSize ? srcType : dstType;
}

struct ConvertCast : public ConvertMaskedOp<ascvf2::CastOp> {
    using ConvertMaskedOp<ascvf2::CastOp>::ConvertMaskedOp;

    LogicalResult matchAndRewrite(
        vector::MaskOp maskOp, ascvf2::CastOp maskedOp, ConversionPatternRewriter& rewriter) const override
    {
        if (maskOp && maskOp.getPassthru())
            return maskedOp.emitError("cast with a passthru value is not implemented by the register lowering");
        auto srcVectorType = cast<VectorType>(maskedOp.getOperand().getType());
        auto dstVectorType = cast<VectorType>(maskedOp.getResult().getType());
        if (srcVectorType.getRank() != 1)
            return failure();
        Type srcType = srcVectorType.getElementType();
        Type dstType = dstVectorType.getElementType();
        if (!ascvf2::isSupportedCastTypePair(srcType, dstType))
            return maskedOp.emitError("unsupported cast from ") << srcType << " to " << dstType;

        Value source = rewriter.getRemappedValue(maskedOp.getOperand());
        if (!source || !isa<ascendc::RegTensorType>(source.getType()))
            return failure();

        FailureOr<Type> maskElementType = getCastMaskElementType(srcType, dstType);
        if (failed(maskElementType))
            return failure();
        VectorType maskVectorType = VectorType::get(dstVectorType.getShape(), *maskElementType);
        FailureOr<Value> mask = this->getMask(maskOp, maskedOp, maskVectorType, rewriter);
        if (failed(mask) || !isa<ascendc::MaskRegType>(mask->getType()))
            return failure();

        auto roundModeOpt = maskedOp.getRoundMode();
        ascendc::RoundMode roundMode;
        if (roundModeOpt == asctile::RoundMode::Default) {
            roundMode = *asctile::inferCastRoundMode(srcType, dstType);
        } else {
            if (!asctile::isCastRoundModeSupported(roundModeOpt, srcType, dstType)) {
                return maskedOp.emitError() << "round_mode " << asctile::stringifyRoundMode(roundModeOpt)
                                            << " is not supported for cast from " << srcType << " to " << dstType;
            }
            roundMode = asctile::convertRoundMode(roundModeOpt);
        }

        Value destination = createRegTensor(rewriter, maskedOp.getLoc(), dstType);
        rewriter.create<ascendc::CastRegOp>(maskedOp.getLoc(), destination, source, *mask, roundMode);
        rewriter.replaceOp(this->getReplacedOperation(maskOp, maskedOp), destination);
        return success();
    }
};

bool isSupportedMaskedAscVF2Operation(Operation* op)
{
    return isa<
        ascvf2::AddSOp, ascvf2::SubSOp, ascvf2::MulSOp, ascvf2::DivSOp, ascvf2::MinSOp, ascvf2::MaxSOp, ascvf2::ShLSOp,
        ascvf2::ShRSOp, ascvf2::LeakyReluOp, ascvf2::ReluOp, ascvf2::NotOp, ascvf2::ArangeOp, ascvf2::CastOp,
        ascvf2::FusedAbsSubOp, ascvf2::FusedExpSubOp>(op);
}

struct ConvertToBuffer : public OpConversionPattern<ascvf2::ToBufferOp> {
    using OpConversionPattern<ascvf2::ToBufferOp>::OpConversionPattern;
    using typename OpConversionPattern<ascvf2::ToBufferOp>::OpAdaptor;

    LogicalResult matchAndRewrite(
        ascvf2::ToBufferOp op, OpAdaptor adaptor, ConversionPatternRewriter& rewriter) const override
    {
        auto tensorType = dyn_cast<ascendc::LocalTensorType>(adaptor.getTensor().getType());
        auto bufferType = dyn_cast<MemRefType>(op.getResult().getType());
        if (!tensorType || !bufferType)
            return failure();
        rewriter.replaceOpWithNewOp<ascendc::LocalTensorGetPhyAddrV2Op>(op, bufferType, adaptor.getTensor());
        return success();
    }
};

struct ConvertAlloca : public OpConversionPattern<memref::AllocaOp> {
    using OpConversionPattern<memref::AllocaOp>::OpConversionPattern;
    using typename OpConversionPattern<memref::AllocaOp>::OpAdaptor;

    LogicalResult matchAndRewrite(memref::AllocaOp op, OpAdaptor, ConversionPatternRewriter& rewriter) const override
    {
        auto bufferType = dyn_cast<MemRefType>(op.getResult().getType());
        auto memorySpace = bufferType ? dyn_cast<IntegerAttr>(bufferType.getMemorySpace()) : IntegerAttr();
        if (!bufferType || !bufferType.hasStaticShape() || !memorySpace ||
            memorySpace.getValue().getSExtValue() != static_cast<int64_t>(asctile::TensorLocation::UB))
            return failure();

        auto tensorType = ascendc::LocalTensorType::get(bufferType.getShape(), bufferType.getElementType());
        auto tensor = rewriter.create<ascendc::LocalTensorAutoOp>(op.getLoc(), tensorType);
        rewriter.replaceOpWithNewOp<ascendc::LocalTensorGetPhyAddrV2Op>(op, bufferType, tensor);
        return success();
    }
};

struct ConvertToTensor : public OpConversionPattern<ascvf2::ToTensorOp> {
    using OpConversionPattern<ascvf2::ToTensorOp>::OpConversionPattern;
    using typename OpConversionPattern<ascvf2::ToTensorOp>::OpAdaptor;

    LogicalResult matchAndRewrite(
        ascvf2::ToTensorOp op, OpAdaptor adaptor, ConversionPatternRewriter& rewriter) const override
    {
        Type resultType = typeConverter->convertType(op.getResult().getType());
        if (auto phyAddr = adaptor.getBuffer().getDefiningOp<ascendc::LocalTensorGetPhyAddrV2Op>()) {
            Value tensor = phyAddr.getTensor();
            if (tensor.getType() == resultType) {
                rewriter.replaceOp(op, tensor);
                return success();
            }
        }
        Value cast =
            rewriter.create<UnrealizedConversionCastOp>(op.getLoc(), resultType, adaptor.getBuffer()).getResult(0);
        rewriter.replaceOp(op, cast);
        return success();
    }
};

struct ConvertReduce : public OpConversionPattern<ascvf2::ReduceOp> {
    using OpConversionPattern<ascvf2::ReduceOp>::OpConversionPattern;
    using typename OpConversionPattern<ascvf2::ReduceOp>::OpAdaptor;

    LogicalResult matchAndRewrite(
        ascvf2::ReduceOp op, OpAdaptor adaptor, ConversionPatternRewriter& rewriter) const override
    {
        auto vectorType = dyn_cast<VectorType>(op.getInput().getType());
        Value source = adaptor.getInput();
        if (!isa<ascendc::RegTensorType>(source.getType())) {
            auto castOp = source.getDefiningOp<UnrealizedConversionCastOp>();
            source = castOp && castOp.getInputs().size() == 1 &&
                             isa<ascendc::RegTensorType>(castOp.getInputs().front().getType()) ?
                         castOp.getInputs().front() :
                         Value{};
        }
        if (!vectorType || !source)
            return failure();

        Value destination = createRegTensor(rewriter, op.getLoc(), vectorType.getElementType());
        FailureOr<Value> mask = createFullMask(rewriter, op.getOperation(), vectorType);
        if (failed(mask))
            return failure();
        switch (op.getKind()) {
            case asctile::ReduceKind::Sum:
                rewriter.create<ascendc::ReduceSumRegOp>(op.getLoc(), destination, source, *mask);
                break;
            case asctile::ReduceKind::Max:
                rewriter.create<ascendc::ReduceMaxRegOp>(op.getLoc(), destination, source, *mask);
                break;
            case asctile::ReduceKind::Min:
                rewriter.create<ascendc::ReduceMinRegOp>(op.getLoc(), destination, source, *mask);
                break;
            default:
                return failure();
        }
        rewriter.replaceOp(op, destination);
        return success();
    }
};

struct ConvertBarrier : public OpConversionPattern<ascvf2::BarrierOp> {
    using OpConversionPattern<ascvf2::BarrierOp>::OpConversionPattern;

    LogicalResult matchAndRewrite(
        ascvf2::BarrierOp op, typename ascvf2::BarrierOp::Adaptor, ConversionPatternRewriter& rewriter) const override
    {
        rewriter.replaceOpWithNewOp<ascendc::LocalMemBarOp>(
            op, ascendc::MemType::VEC_STORE, ascendc::MemType::VEC_LOAD);
        return success();
    }
};

std::optional<std::pair<Type, Type>> getCastElementTypes(Value value)
{
    while (value) {
        Operation* op = value.getDefiningOp();
        if (!op)
            return std::nullopt;
        if (auto maskOp = dyn_cast<vector::MaskOp>(op)) {
            op = ascvf2::getMaskedOperation(maskOp);
            if (!op)
                return std::nullopt;
        }
        if (auto castOp = dyn_cast<ascvf2::CastOp>(op)) {
            auto inType = dyn_cast<VectorType>(castOp.getOperand().getType());
            auto resultType = dyn_cast<VectorType>(castOp.getResult().getType());
            if (!inType || !resultType)
                return std::nullopt;
            return std::make_pair(inType.getElementType(), resultType.getElementType());
        }
        if (auto regTensorOp = dyn_cast<ascendc::RegTensorOp>(op)) {
            for (OpOperand& use : regTensorOp.getResult().getUses()) {
                auto castRegOp = dyn_cast<ascendc::CastRegOp>(use.getOwner());
                if (!castRegOp || use.getOperandNumber() != 0)
                    continue;
                auto srcType = dyn_cast<ascendc::RegTensorType>(castRegOp.getSrcReg().getType());
                auto dstType = dyn_cast<ascendc::RegTensorType>(castRegOp.getDstReg().getType());
                if (!srcType || !dstType)
                    return std::nullopt;
                return std::make_pair(srcType.getElementType(), dstType.getElementType());
            }
            return std::nullopt;
        }
        if (auto unrealized = dyn_cast<UnrealizedConversionCastOp>(op)) {
            if (unrealized.getInputs().size() != 1)
                return std::nullopt;
            value = unrealized.getInputs().front();
            continue;
        }
        return std::nullopt;
    }
    return std::nullopt;
}

FailureOr<Type> inferMaskElementType(Value mask)
{
    SmallVector<Type, 2> elementTypes;
    Type fallbackType;
    for (OpOperand& use : mask.getUses()) {
        Operation* owner = use.getOwner();
        // Masked loads drop the mask during lowering, so their element type is
        // not binding when the mask is also consumed by a store or a masked op.
        if (isa<vector::TransferReadOp>(owner))
            continue;
        VectorType vectorType =
            TypeSwitch<Operation*, VectorType>(owner)
                .Case<vector::MaskOp>([&](auto maskOp) {
                    Operation* masked = ascvf2::getMaskedOperation(maskOp);
                    if (!masked)
                        return VectorType{};
                    auto vectorType = dyn_cast<VectorType>(masked->getResult(0).getType());
                    if (!vectorType)
                        return VectorType{};
                    if (auto castTypes = getCastElementTypes(masked->getResult(0))) {
                        FailureOr<Type> maskType = getCastMaskElementType(castTypes->first, castTypes->second);
                        if (failed(maskType))
                            return VectorType{};
                        return VectorType::get(vectorType.getShape(), *maskType);
                    }
                    return vectorType;
                })
                .Case<vector::TransferWriteOp>([&](auto write) {
                    if (auto castTypes = getCastElementTypes(write.getVector())) {
                        FailureOr<Type> maskType = getCastMaskElementType(castTypes->first, castTypes->second);
                        if (failed(maskType))
                            return VectorType{};
                        return VectorType::get(write.getVectorType().getShape(), *maskType);
                    }
                    return write.getVectorType();
                })
                .Default(VectorType{});
        if (!vectorType)
            return failure();
        Type elementType = vectorType.getElementType();
        if (!fallbackType)
            fallbackType = elementType;
        if (elementType.isInteger(1))
            continue;
        elementTypes.push_back(elementType);
    }
    if (elementTypes.empty()) {
        for (OpOperand& use : mask.getUses()) {
            auto read = dyn_cast<vector::TransferReadOp>(use.getOwner());
            if (!read)
                continue;
            Type elementType = read.getVectorType().getElementType();
            if (!fallbackType)
                fallbackType = elementType;
            if (!elementType.isInteger(1))
                elementTypes.push_back(elementType);
        }
    }
    if (elementTypes.empty()) {
        if (!fallbackType)
            return failure();
        return fallbackType;
    }
    // A register mask only depends on the element width: it is an element prefix, and the count operand is
    // re-created on every iteration, so a type of the widest required width is equivalent for every user.
    Type widest = elementTypes.front();
    for (Type type : elementTypes)
        if (type.getIntOrFloatBitWidth() > widest.getIntOrFloatBitWidth())
            widest = type;
    return widest;
}

struct ConvertCreateMask : public OpConversionPattern<vector::CreateMaskOp> {
    using OpConversionPattern<vector::CreateMaskOp>::OpConversionPattern;
    using typename OpConversionPattern<vector::CreateMaskOp>::OpAdaptor;

    LogicalResult matchAndRewrite(
        vector::CreateMaskOp op, OpAdaptor adaptor, ConversionPatternRewriter& rewriter) const override
    {
        if (op.getVectorType().getRank() != 1)
            return failure();
        auto elementType = inferMaskElementType(op.getResult());
        if (failed(elementType))
            return failure();

        Value mask = rewriter.create<ascvf2::SimpleMaskRegOp>(
            op.getLoc(), ascendc::MaskRegType::get(*elementType), adaptor.getOperands().front());
        rewriter.replaceOp(op, mask);
        return success();
    }
};

bool isSupportedConstantMask(vector::ConstantMaskOp op)
{
    return op.getVectorType().getRank() == 1 && succeeded(inferMaskElementType(op.getResult()));
}

struct ConvertConstantMask : public OpConversionPattern<vector::ConstantMaskOp> {
    using OpConversionPattern<vector::ConstantMaskOp>::OpConversionPattern;
    using typename OpConversionPattern<vector::ConstantMaskOp>::OpAdaptor;

    LogicalResult matchAndRewrite(
        vector::ConstantMaskOp op, OpAdaptor, ConversionPatternRewriter& rewriter) const override
    {
        if (!isSupportedConstantMask(op))
            return failure();
#if LLVM_VERSION_MAJOR >= 20
        int64_t count = op.getMaskDimSizes()[0];
#else
        int64_t count = cast<IntegerAttr>(op.getMaskDimSizes()[0]).getValue().getSExtValue();
#endif
        auto elementType = inferMaskElementType(op.getResult());
        Value mask = rewriter.create<ascvf2::SimpleMaskRegOp>(
            op.getLoc(), ascendc::MaskRegType::get(*elementType), rewriter.getIndexAttr(count));
        rewriter.replaceOp(op, mask);
        return success();
    }
};

bool isContiguousTransfer(
    Value source, VectorType vectorType, ArrayAttr inBounds, AffineMap permutationMap, ValueRange indices)
{
    auto memrefType = dyn_cast<MemRefType>(source.getType());
    return memrefType && memrefType.hasStaticShape() && memrefType.getLayout().isIdentity() &&
           vectorType.getRank() == 1 && inBounds.size() == 1 && indices.size() == memrefType.getRank() &&
           memrefType.getElementType() == vectorType.getElementType() && permutationMap.isMinorIdentity() &&
           llvm::all_of(inBounds, [](Attribute attr) { return cast<BoolAttr>(attr).getValue(); });
}

bool isBroadcastTransfer(
    vector::TransferReadOp op, Value source, VectorType vectorType, ArrayAttr inBounds, AffineMap permutationMap,
    ValueRange indices)
{
    auto memrefType = dyn_cast<MemRefType>(source.getType());
    if (!memrefType || !memrefType.hasStaticShape() || !memrefType.getLayout().isIdentity() ||
        vectorType.getRank() != 1 || vectorType.getScalableDims()[0] || inBounds.size() != 1 ||
        indices.size() != memrefType.getRank() || memrefType.getElementType() != vectorType.getElementType() ||
        permutationMap.getNumResults() != 1 || !isa<AffineConstantExpr>(permutationMap.getResult(0)) ||
        cast<AffineConstantExpr>(permutationMap.getResult(0)).getValue() != 0)
        return false;
    if (!llvm::all_of(inBounds, [](Attribute attr) { return cast<BoolAttr>(attr).getValue(); }))
        return false;
    FailureOr<unsigned> vectorWidth = ascvf2::getVFVectorWidth(op, vectorType.getElementType());
    return succeeded(vectorWidth) && vectorType.getDimSize(0) > 1 && vectorType.getDimSize(0) <= *vectorWidth;
}

Value getFlatSource(Value source)
{
    auto reinterpret = source.getDefiningOp<memref::ReinterpretCastOp>();
    if (!reinterpret || !reinterpret.getOffsets().empty() || !reinterpret.getSizes().empty() ||
        !reinterpret.getStrides().empty())
        return {};

    auto sourceType = dyn_cast<MemRefType>(reinterpret.getSource().getType());
    auto flatType = dyn_cast<MemRefType>(reinterpret.getResult().getType());
    if (!sourceType || !flatType || !sourceType.hasStaticShape() || !sourceType.getLayout().isIdentity() ||
        flatType.getRank() != 1)
        return {};

    ArrayRef<int64_t> offsets = reinterpret.getStaticOffsets();
    ArrayRef<int64_t> sizes = reinterpret.getStaticSizes();
    ArrayRef<int64_t> strides = reinterpret.getStaticStrides();
    if (offsets.size() != 1 || offsets[0] != 0 || sizes.size() != 1 || strides.size() != 1 || strides[0] != 1 ||
        sizes[0] != sourceType.getNumElements() || flatType.getElementType() != sourceType.getElementType() ||
        flatType.getMemorySpace() != sourceType.getMemorySpace())
        return {};
    return reinterpret.getSource();
}

Value createTransferOffset(
    ConversionPatternRewriter& rewriter, Location location, MemRefType sourceType, ValueRange indices,
    bool isFlatSource)
{
    if (isFlatSource)
        return indices.front();

    Value offset = indices.back();
    int64_t stride = 1;
    for (int64_t dimension = sourceType.getRank() - 2; dimension >= 0; --dimension) {
        stride *= sourceType.getShape()[dimension + 1];
        Value dimensionOffset = rewriter.create<arith::MulIOp>(
            location, indices[dimension], rewriter.create<arith::ConstantIndexOp>(location, stride));
        offset = rewriter.create<arith::AddIOp>(location, offset, dimensionOffset);
    }
    return offset;
}

struct ConvertTransferRead : public OpConversionPattern<vector::TransferReadOp> {
    using OpConversionPattern<vector::TransferReadOp>::OpConversionPattern;

    LogicalResult matchAndRewrite(
        vector::TransferReadOp op, typename vector::TransferReadOp::Adaptor,
        ConversionPatternRewriter& rewriter) const override
    {
        if (op.getVectorType().getElementType().isInteger(1))
            return failure();
        bool contiguous = isContiguousTransfer(
            ascvf2::getTransferBase(op), op.getVectorType(), op.getInBounds(), op.getPermutationMap(), op.getIndices());
        bool broadcast = isBroadcastTransfer(
            op, ascvf2::getTransferBase(op), op.getVectorType(), op.getInBounds(), op.getPermutationMap(),
            op.getIndices());
        if (!contiguous && !broadcast)
            return failure();
        std::optional<ascendc::LoadDist> loadDist;
        bool broadcastLoad = broadcast || op.getVectorType().getNumElements() == 1;
        if (broadcastLoad) {
            FailureOr<unsigned> elementSize = ascvf2::getElementSizeInBytes(op.getVectorType().getElementType());
            if (failed(elementSize))
                return failure();
            switch (*elementSize) {
                case 1:
                    loadDist = ascendc::LoadDist::DIST_BRC_B8;
                    break;
                case 2:
                    loadDist = ascendc::LoadDist::DIST_BRC_B16;
                    break;
                case 4:
                    loadDist = ascendc::LoadDist::DIST_BRC_B32;
                    break;
                default:
                    return failure();
            }
        } else if (op->hasAttr(ascvf2::loadUnpackAttr)) {
            FailureOr<unsigned> elementSize = ascvf2::getElementSizeInBytes(op.getVectorType().getElementType());
            if (failed(elementSize) || *elementSize > 2)
                return failure();
            loadDist = *elementSize == 1 ? ascendc::LoadDist::DIST_UNPACK_B8 : ascendc::LoadDist::DIST_UNPACK_B16;
        } else {
            loadDist = ascendc::LoadDist::DIST_NORM;
        }
        // A contiguous read marked ascvf2.unalign has no provably 32-byte aligned address and uses the unaligned
        // register API.
        bool unaligned = contiguous && !broadcastLoad && op->hasAttr(ascvf2::unalignAttr);
        if (unaligned) {
            FailureOr<unsigned> elementSize = ascvf2::getElementSizeInBytes(op.getVectorType().getElementType());
            if (failed(elementSize) || *elementSize > unalignedLoadMaxBytes)
                return failure();
            FailureOr<unsigned> vectorWidth = ascvf2::getVFVectorWidth(op, op.getVectorType().getElementType());
            if (failed(vectorWidth) || op.getVectorType().getDimSize(0) > *vectorWidth)
                return failure();
        }

        Value destination = createRegTensor(rewriter, op.getLoc(), op.getVectorType().getElementType());
        Value remappedSource = rewriter.getRemappedValue(ascvf2::getTransferBase(op));
        Value flatSource = getFlatSource(remappedSource);
        bool isFlatSource = static_cast<bool>(flatSource);
        Value sourceMemref = flatSource ? rewriter.getRemappedValue(flatSource) : remappedSource;
        Value sourceOffset = createTransferOffset(
            rewriter, op.getLoc(), cast<MemRefType>(sourceMemref.getType()), op.getIndices(), isFlatSource);
        Value sourceAddress = rewriter.create<emitasc::PtrOffsetOp>(
            op.getLoc(), sourceMemref.getType(), sourceMemref, IntegerAttr{}, sourceOffset);
        if (unaligned) {
            Value unalignRegister = rewriter.create<ascendc::UnalignRegOp>(
                op.getLoc(), ascendc::UnalignRegType::get(rewriter.getContext()));
            rewriter.create<ascendc::LoadUnAlignPreOp>(op.getLoc(), unalignRegister, sourceAddress);
            rewriter.create<ascendc::LoadUnAlignOp>(op.getLoc(), destination, unalignRegister, sourceAddress);
        } else {
            rewriter.create<ascendc::DataCopyLoadOp>(op.getLoc(), destination, sourceAddress, *loadDist);
        }
        rewriter.replaceOp(op, destination);
        return success();
    }
};

struct ConvertTransferWrite : public OpConversionPattern<vector::TransferWriteOp> {
    using OpConversionPattern<vector::TransferWriteOp>::OpConversionPattern;

    LogicalResult matchAndRewrite(
        vector::TransferWriteOp op, typename vector::TransferWriteOp::Adaptor,
        ConversionPatternRewriter& rewriter) const override
    {
        if (!isContiguousTransfer(
                ascvf2::getTransferBase(op), op.getVectorType(), op.getInBounds(), op.getPermutationMap(),
                op.getIndices()))
            return failure();
        if (op.getVectorType().getElementType().isInteger(1))
            return failure();
        ascendc::StoreDist dist = ascendc::StoreDist::DIST_NORM;
        if (op.getVectorType().getDimSize(0) == 1) {
            FailureOr<unsigned> elementSize = ascvf2::getElementSizeInBytes(op.getVectorType().getElementType());
            if (failed(elementSize))
                return failure();
            switch (*elementSize) {
                case 1:
                    dist = ascendc::StoreDist::DIST_FIRST_ELEMENT_B8;
                    break;
                case 2:
                    dist = ascendc::StoreDist::DIST_FIRST_ELEMENT_B16;
                    break;
                case 4:
                    dist = ascendc::StoreDist::DIST_FIRST_ELEMENT_B32;
                    break;
                default:
                    return failure();
            }
        } else if (op->hasAttr(ascvf2::storePackAttr)) {
            FailureOr<unsigned> elementSize = ascvf2::getElementSizeInBytes(op.getVectorType().getElementType());
            if (failed(elementSize) || *elementSize > 2)
                return failure();
            dist = *elementSize == 1 ? ascendc::StoreDist::DIST_PACK_B16 : ascendc::StoreDist::DIST_PACK_B32;
        }
        // A store of a whole register marked ascvf2.unalign has no provably 32-byte aligned address and uses the
        // unaligned register API; masked stores keep the aligned API because it is the only one that applies a mask.
        bool unaligned = op.getVectorType().getDimSize(0) > 1 && !op.getMask() && op->hasAttr(ascvf2::unalignAttr);
        if (unaligned) {
            FailureOr<unsigned> elementSize = ascvf2::getElementSizeInBytes(op.getVectorType().getElementType());
            if (failed(elementSize) || *elementSize > unalignedStoreMaxBytes)
                return failure();
            FailureOr<unsigned> vectorWidth = ascvf2::getVFVectorWidth(op, op.getVectorType().getElementType());
            if (failed(vectorWidth) || op.getVectorType().getDimSize(0) > *vectorWidth)
                return failure();
        }
        Value vector = rewriter.getRemappedValue(op.getVector());
        Value remappedSource = rewriter.getRemappedValue(ascvf2::getTransferBase(op));
        Value flatSource = getFlatSource(remappedSource);
        bool isFlatSource = static_cast<bool>(flatSource);
        Value sourceMemref = flatSource ? rewriter.getRemappedValue(flatSource) : remappedSource;
        Type maskElementType = op.getVectorType().getElementType();
        if (auto castTypes = getCastElementTypes(vector)) {
            FailureOr<Type> castMaskElementType = getCastMaskElementType(castTypes->first, castTypes->second);
            if (failed(castMaskElementType))
                return failure();
            maskElementType = *castMaskElementType;
        }
        Value mask;
        if (op.getMask()) {
            mask = rewriter.getRemappedValue(op.getMask());
            if (!isa<ascendc::MaskRegType>(mask.getType()))
                return failure();
        }
        if (!isa<ascendc::RegTensorType>(vector.getType()))
            return failure();

        Value destinationOffset = createTransferOffset(
            rewriter, op.getLoc(), cast<MemRefType>(sourceMemref.getType()), op.getIndices(), isFlatSource);
        if (unaligned) {
            Value destination = rewriter.create<emitasc::PtrOffsetOp>(
                op.getLoc(), sourceMemref.getType(), sourceMemref, IntegerAttr{}, destinationOffset);
            Value unalignRegister = rewriter.create<ascendc::UnalignRegOp>(
                op.getLoc(), ascendc::UnalignRegType::get(rewriter.getContext()));
            rewriter.create<ascendc::StoreUnAlignOp>(op.getLoc(), destination, vector, unalignRegister);
            // The unaligned store keeps the bytes that cross the block boundary in the unaligned register, and the
            // post operation flushes them past the stored vector.
            Value tailOffset = rewriter.create<arith::AddIOp>(
                op.getLoc(), destinationOffset,
                rewriter.create<arith::ConstantIndexOp>(op.getLoc(), op.getVectorType().getDimSize(0)));
            Value tailAddress = rewriter.create<emitasc::PtrOffsetOp>(
                op.getLoc(), sourceMemref.getType(), sourceMemref, IntegerAttr{}, tailOffset);
            rewriter.create<ascendc::StoreUnAlignPostOp>(
                op.getLoc(), tailAddress, unalignRegister, rewriter.create<arith::ConstantIndexOp>(op.getLoc(), 0));
            rewriter.eraseOp(op);
            return success();
        }
        if (!mask) {
            VectorType maskVectorType = VectorType::get(op.getVectorType().getShape(), maskElementType);
            FailureOr<Value> fullMask = createFullMask(rewriter, op.getOperation(), maskVectorType);
            if (failed(fullMask))
                return failure();
            mask = *fullMask;
        }
        if (!isa<ascendc::MaskRegType>(mask.getType()))
            return failure();
        Value destination = rewriter.create<emitasc::PtrOffsetOp>(
            op.getLoc(), sourceMemref.getType(), sourceMemref, IntegerAttr{}, destinationOffset);
        rewriter.create<ascendc::DataCopyStoreOp>(op.getLoc(), destination, vector, mask, dist);
        rewriter.eraseOp(op);
        return success();
    }
};

// TODO: look for select op among users before lowering (e.g. MergeIntoTransfer)
FailureOr<Type> inferMaskSelectType(Value mask)
{
    Type elementType;
    for (OpOperand& use : mask.getUses()) {
        auto selectOp = dyn_cast<arith::SelectOp>(use.getOwner());
        if (!selectOp || selectOp.getCondition() != mask)
            return failure();
        auto selectType = dyn_cast<ShapedType>(selectOp.getType());
        if (!selectType || (selectType.getElementType().getIntOrFloatBitWidth() != 16 &&
                            selectType.getElementType().getIntOrFloatBitWidth() != 32))
            return failure();
        if (elementType && elementType != selectType.getElementType())
            return failure();
        elementType = selectType.getElementType();
    }
    if (!elementType)
        return failure();
    return IntegerType::get(mask.getContext(), elementType.getIntOrFloatBitWidth(), IntegerType::Unsigned);
}

// A masked transfer read loads the bit-packed mask bytes of the chunk and converts them into a mask register.
struct ConvertMaskTransferRead : public OpConversionPattern<vector::TransferReadOp> {
    using OpConversionPattern<vector::TransferReadOp>::OpConversionPattern;

    LogicalResult matchAndRewrite(
        vector::TransferReadOp op, typename vector::TransferReadOp::Adaptor,
        ConversionPatternRewriter& rewriter) const override
    {
        auto vectorType = op.getVectorType();
        if (!vectorType.getElementType().isInteger(1) || vectorType.getRank() != 1)
            return failure();
        if (!isContiguousTransfer(op.getBase(), vectorType, op.getInBounds(), op.getPermutationMap(), op.getIndices()))
            return failure();
        FailureOr<Type> selectType = inferMaskSelectType(op.getResult());
        if (failed(selectType))
            return failure();

        FailureOr<Value> source = rewriter.getRemappedValue(op.getBase());
        if (failed(source))
            return failure();
        auto packedType = cast<MemRefType>((*source).getType());
        Value flatOffset = createTransferOffset(
            rewriter, op.getLoc(), cast<MemRefType>(op.getBase().getType()), op.getIndices(), false);
        Value byteOffset =
            createMaskByteOffset(rewriter, op.getLoc(), cast<MemRefType>(op.getBase().getType()), flatOffset);
        Value sourceAddress =
            rewriter.create<emitasc::PtrOffsetOp>(op.getLoc(), packedType, *source, IntegerAttr{}, byteOffset);
        Value unalignRegister =
            rewriter.create<ascendc::UnalignRegOp>(op.getLoc(), ascendc::UnalignRegType::get(rewriter.getContext()));
        rewriter.create<ascendc::LoadUnAlignPreOp>(op.getLoc(), unalignRegister, sourceAddress);
        Value bytes = createRegTensor(rewriter, op.getLoc(), rewriter.getIntegerType(8, false));
        rewriter.create<ascendc::LoadUnAlignOp>(op.getLoc(), bytes, unalignRegister, sourceAddress);
        Value mask = rewriter.create<ascendc::MaskRegOp>(op.getLoc(), ascendc::MaskRegType::get(rewriter.getContext()));
        // TODO: extend simple_mask_reg op
        rewriter.create<ascendc::MaskGenWithRegTensorOp>(op.getLoc(), mask, bytes, TypeAttr::get(*selectType));
        rewriter.replaceOp(op, mask);
        return success();
    }
};

// A masked transfer write stores the mask register as bit-packed bytes; the unaligned store keeps bytes that cross
// the block boundary in the unaligned register, and the post operation flushes them past the stored chunk.
struct ConvertMaskTransferWrite : public OpConversionPattern<vector::TransferWriteOp> {
    using OpConversionPattern<vector::TransferWriteOp>::OpConversionPattern;

    LogicalResult matchAndRewrite(
        vector::TransferWriteOp op, typename vector::TransferWriteOp::Adaptor,
        ConversionPatternRewriter& rewriter) const override
    {
        auto vectorType = op.getVectorType();
        if (!vectorType.getElementType().isInteger(1) || vectorType.getRank() != 1)
            return failure();
        if (!isContiguousTransfer(op.getBase(), vectorType, op.getInBounds(), op.getPermutationMap(), op.getIndices()))
            return failure();
        Value mask = rewriter.getRemappedValue(op.getVector());
        if (!isa<ascendc::MaskRegType>(mask.getType()))
            return failure();

        FailureOr<Value> source = rewriter.getRemappedValue(op.getBase());
        if (failed(source))
            return failure();
        auto packedType = cast<MemRefType>((*source).getType());
        Value flatOffset = createTransferOffset(
            rewriter, op.getLoc(), cast<MemRefType>(op.getBase().getType()), op.getIndices(), false);
        Value byteOffset =
            createMaskByteOffset(rewriter, op.getLoc(), cast<MemRefType>(op.getBase().getType()), flatOffset);
        // The store writes the mask bits of a full hardware vector in one chunk; the unit and the pointer view
        // follow the element type of the compare that produced the stored mask register.
        auto compare = dyn_cast_or_null<ascendc::CompareRegOp>(mask.getDefiningOp());
        if (!compare)
            return failure();
        auto simpleMask = compare.getMaskReg().getDefiningOp<ascvf2::SimpleMaskRegOp>();
        if (!simpleMask)
            return failure();
        FailureOr<unsigned> elementSize = ascvf2::getElementSizeInBytes(simpleMask.getElementType());
        if (failed(elementSize) || *elementSize == 0 || kMaskStoreMaxBytes % *elementSize != 0)
            return failure();
        unsigned storeUnit = getMaskStoreUnit(*elementSize);
        Value sourceAddress =
            rewriter.create<emitasc::PtrOffsetOp>(op.getLoc(), packedType, *source, IntegerAttr{}, byteOffset);
        auto viewType = MemRefType::get(
            packedType.getShape(), rewriter.getIntegerType(getMaskStoreViewWidth(*elementSize), false),
            packedType.getLayout(), packedType.getMemorySpace());
        Value castedAddress = rewriter.create<emitasc::ReinterpretCastOp>(op.getLoc(), viewType, sourceAddress);
        Value unalignRegister =
            rewriter.create<ascendc::UnalignRegOp>(op.getLoc(), ascendc::UnalignRegType::get(rewriter.getContext()));
        rewriter.create<ascendc::StoreUnAlignOp>(op.getLoc(), castedAddress, mask, unalignRegister);
        Value tailOffset = rewriter.create<arith::AddIOp>(
            op.getLoc(), byteOffset, rewriter.create<arith::ConstantIndexOp>(op.getLoc(), storeUnit));
        Value tailAddress =
            rewriter.create<emitasc::PtrOffsetOp>(op.getLoc(), packedType, *source, IntegerAttr{}, tailOffset);
        rewriter.create<ascendc::StoreUnAlignPostOp>(
            op.getLoc(), tailAddress, unalignRegister, rewriter.create<arith::ConstantIndexOp>(op.getLoc(), 0));
        rewriter.eraseOp(op);
        return success();
    }
};

// A vector compare produces a hardware mask register; a scalar right operand is first duplicated into a register.
template <typename SourceOp>
struct ConvertCompare : public ConvertMaskedOp<SourceOp> {
    using ConvertMaskedOp<SourceOp>::ConvertMaskedOp;

    LogicalResult matchAndRewrite(
        vector::MaskOp maskOp, SourceOp maskedOp, ConversionPatternRewriter& rewriter) const override
    {
        auto vectorType = dyn_cast<VectorType>(maskedOp.getResult().getType());
        if (!vectorType || vectorType.getRank() != 1 || !vectorType.getElementType().isInteger(1))
            return failure();
        Value source0 = rewriter.getRemappedValue(maskedOp.getLhs());
        Value source1 = rewriter.getRemappedValue(maskedOp.getRhs());
        if (!isa<ascendc::RegTensorType>(source0.getType()))
            return failure();
        auto sourceType = cast<ascendc::RegTensorType>(source0.getType()).getElementType();
        if (!isa<ascendc::RegTensorType>(source1.getType()) &&
            (!source1.getType().isIntOrFloat() || source1.getType() != sourceType))
            return failure();
        FailureOr<unsigned> hardwareWidth = ascvf2::getVFVectorWidth(maskedOp, sourceType);
        if (failed(hardwareWidth) || vectorType.getDimSize(0) > *hardwareWidth)
            return failure();

        Value mask = rewriter.create<ascvf2::SimpleMaskRegOp>(
            maskedOp.getLoc(), ascendc::MaskRegType::get(sourceType), rewriter.getIndexAttr(vectorType.getDimSize(0)));
        if (!isa<ascendc::RegTensorType>(source1.getType())) {
            Value duplicate = createRegTensor(rewriter, maskedOp.getLoc(), sourceType);
            rewriter.create<ascendc::DuplicateScalarRegOp>(maskedOp.getLoc(), duplicate, source1);
            source1 = duplicate;
        }
        Value destination =
            rewriter.create<ascendc::MaskRegOp>(maskedOp.getLoc(), ascendc::MaskRegType::get(rewriter.getContext()));
        auto compare = rewriter.create<ascendc::CompareRegOp>(
            maskedOp.getLoc(), destination, source0, source1, mask,
            ascendc::CMPMODEAttr::get(rewriter.getContext(), getCmpMode(maskedOp.getPredicate())));
        rewriter.replaceOp(this->getReplacedOperation(maskOp, maskedOp), destination);
        return success();
    }
};

// A vector select consumes the condition mask register produced by a compare or a packed-bytes mask load.
struct ConvertVectorSelect : public ConvertMaskedOp<arith::SelectOp> {
    using ConvertMaskedOp<arith::SelectOp>::ConvertMaskedOp;
    using ConvertMaskedOp<arith::SelectOp>::applyPassthru;

    LogicalResult matchAndRewrite(
        vector::MaskOp maskOp, arith::SelectOp maskedOp, ConversionPatternRewriter& rewriter) const override
    {
        auto vectorType = dyn_cast<VectorType>(maskedOp.getResult().getType());
        if (!vectorType || vectorType.getRank() != 1 || vectorType.getElementType().isInteger(1))
            return failure();
        Value condition = rewriter.getRemappedValue(maskedOp.getCondition());
        Value source0 = rewriter.getRemappedValue(maskedOp.getTrueValue());
        Value source1 = rewriter.getRemappedValue(maskedOp.getFalseValue());
        if (!isa<ascendc::MaskRegType>(condition.getType()) || !isa<ascendc::RegTensorType>(source0.getType()) ||
            !isa<ascendc::RegTensorType>(source1.getType()))
            return failure();

        Value destination = createRegTensor(rewriter, maskedOp.getLoc(), vectorType.getElementType());
        rewriter.create<ascendc::SelectRegOp>(maskedOp.getLoc(), destination, source0, source1, condition);
        Value result = destination;
        if (maskOp) {
            FailureOr<Value> mask = this->getMask(maskOp, maskedOp, vectorType, rewriter);
            if (failed(mask))
                return failure();
            result = applyPassthru(maskOp, *mask, destination, maskedOp.getLoc(), rewriter);
        }
        rewriter.replaceOp(this->getReplacedOperation(maskOp, maskedOp), result);
        return success();
    }
};

bool isSupportedVectorBroadcast(vector::BroadcastOp op)
{
    auto resultType = op.getResultVectorType();
    if (resultType.getRank() != 1 || resultType.getElementType().isInteger(1))
        return false;
    if (auto sourceType = dyn_cast<VectorType>(op.getSource().getType()))
        return sourceType.getRank() == 1 && sourceType.getDimSize(0) == 1 &&
               sourceType.getElementType() == resultType.getElementType();
    return op.getSource().getType().isIntOrFloat() && op.getSource().getType() == resultType.getElementType();
}

struct ConvertVectorBroadcast : public OpConversionPattern<vector::BroadcastOp> {
    using OpConversionPattern<vector::BroadcastOp>::OpConversionPattern;
    using typename OpConversionPattern<vector::BroadcastOp>::OpAdaptor;

    LogicalResult matchAndRewrite(vector::BroadcastOp op, OpAdaptor, ConversionPatternRewriter& rewriter) const override
    {
        if (!isSupportedVectorBroadcast(op))
            return failure();
        Value source = rewriter.getRemappedValue(op.getSource());
        if (!isa<ascendc::RegTensorType, IntegerType, FloatType>(source.getType()))
            return failure();

        Value destination = createRegTensor(rewriter, op.getLoc(), op.getResultVectorType().getElementType());
        FailureOr<Value> mask = createFullMask(rewriter, op.getOperation(), op.getResultVectorType());
        if (failed(mask))
            return failure();
        rewriter.create<ascendc::DuplicateRegOp>(op.getLoc(), destination, source, *mask);
        rewriter.replaceOp(op, destination);
        return success();
    }
};

bool isSupportedMaskedArithOperation(Operation* op)
{
    return isa<
        arith::AddFOp, arith::AddIOp, arith::SubFOp, arith::SubIOp, arith::MulFOp, arith::MulIOp, arith::MaximumFOp,
        arith::MinimumFOp, arith::MaxNumFOp, arith::MinNumFOp, arith::MaxSIOp, arith::MinSIOp, arith::DivFOp,
        arith::DivSIOp, arith::AndIOp, arith::OrIOp, arith::NegFOp, arith::CmpFOp, arith::CmpIOp, arith::SelectOp>(op);
}

bool isSupportedVectorConstant(arith::ConstantOp op)
{
    auto vectorType = dyn_cast<VectorType>(op.getResult().getType());
    auto splatValue = dyn_cast<SplatElementsAttr>(op.getValue());
    return vectorType && vectorType.getRank() == 1 && !vectorType.getElementType().isInteger(1) && splatValue;
}

struct ConvertVectorConstant : public OpConversionPattern<arith::ConstantOp> {
    using OpConversionPattern<arith::ConstantOp>::OpConversionPattern;
    using typename OpConversionPattern<arith::ConstantOp>::OpAdaptor;

    LogicalResult matchAndRewrite(arith::ConstantOp op, OpAdaptor, ConversionPatternRewriter& rewriter) const override
    {
        if (!isSupportedVectorConstant(op))
            return failure();
        auto vectorType = cast<VectorType>(op.getResult().getType());
        auto scalarValue = cast<SplatElementsAttr>(op.getValue()).getSplatValue<TypedAttr>();
        Value scalar = rewriter.create<arith::ConstantOp>(op.getLoc(), scalarValue);
        Value destination = createRegTensor(rewriter, op.getLoc(), vectorType.getElementType());
        FailureOr<Value> mask = createFullMask(rewriter, op.getOperation(), vectorType);
        if (failed(mask))
            return failure();
        rewriter.create<ascendc::DuplicateRegOp>(op.getLoc(), destination, scalar, *mask);
        rewriter.replaceOp(op, destination);
        return success();
    }
};

struct ResolveMaskRegType : public OpRewritePattern<UnrealizedConversionCastOp> {
    using OpRewritePattern::OpRewritePattern;

    LogicalResult matchAndRewrite(UnrealizedConversionCastOp op, PatternRewriter& rewriter) const override
    {
        if (op->getNumOperands() != 1 || op->getNumResults() != 1)
            return failure();
        auto input = dyn_cast<ascendc::MaskRegType>(op.getOperand(0).getType());
        auto output = dyn_cast<ascendc::MaskRegType>(op.getType(0));
        if (!input || !output || !input.getElementType() || output.getElementType())
            return failure();
        rewriter.replaceOpUsesWithIf(
            op, op.getOperand(0), [](OpOperand& opnd) { return isa<ascendc::RegOp>(opnd.getOwner()); });
        return success();
    }
};

bool isSupportedMaskedMathOperation(Operation* op)
{
    return isa<math::AbsFOp, math::AbsIOp, math::ExpOp, math::LogOp, math::SqrtOp>(op);
}

struct LowerToRegPass : public ascvf2::impl::LowerToReg2Base<LowerToRegPass> {
    void runOnOperation() override
    {
        func::FuncOp func = getOperation();
        if (!func->getAttr(ascvf2::vectorFuncAttr))
            return;
        ascvf2::RegTypeConverter typeConverter;
        MLIRContext* context = &getContext();
        ConversionTarget target(*context);
        target.addLegalDialect<
            ascendc::AscendCDialect, arith::ArithDialect, math::MathDialect, emitasc::EmitAscDialect>();
        target.addDynamicallyLegalOp<
            arith::AddFOp, arith::AddIOp, arith::SubFOp, arith::SubIOp, arith::MulFOp, arith::MulIOp, arith::MaximumFOp,
            arith::MinimumFOp, arith::MaxNumFOp, arith::MinNumFOp, arith::MaxSIOp, arith::MinSIOp, arith::DivFOp,
            arith::DivSIOp, arith::AndIOp, arith::OrIOp, arith::NegFOp, arith::CmpFOp, arith::CmpIOp, arith::SelectOp,
            math::AbsFOp, math::AbsIOp, math::ExpOp, math::LogOp, math::SqrtOp, ascvf2::AddSOp, ascvf2::SubSOp,
            ascvf2::MulSOp, ascvf2::DivSOp, ascvf2::MinSOp, ascvf2::MaxSOp, ascvf2::ShLSOp, ascvf2::ShRSOp,
            ascvf2::LeakyReluOp, ascvf2::ReluOp, ascvf2::NotOp, ascvf2::CastOp, ascvf2::FusedAbsSubOp,
            ascvf2::FusedExpSubOp>([](Operation* op) {
            if (isa_and_present<vector::MaskOp>(op->getParentOp()))
                return true;
            if (!isSupportedMaskedArithOperation(op) && !isSupportedMaskedMathOperation(op) &&
                !isSupportedMaskedAscVF2Operation(op))
                return true;
            auto vectorType = dyn_cast<VectorType>(op->getResult(0).getType());
            return !vectorType || vectorType.getRank() != 1;
        });
        target.addLegalOp<ascvf2::SimpleMaskRegOp, ascvf2::VFGroupOp, ascvf2::YieldOp, UnrealizedConversionCastOp>();
        target.addIllegalOp<ascvf2::ToBufferOp, ascvf2::ToTensorOp>();
        target.addIllegalOp<memref::AllocaOp>();
        target.addDynamicallyLegalOp<vector::MaskOp>([](vector::MaskOp op) {
            Operation* maskedOperation = ascvf2::getMaskedOperation(op);
            return !maskedOperation || (!isSupportedMaskedArithOperation(maskedOperation) &&
                                        !isSupportedMaskedMathOperation(maskedOperation) &&
                                        !isSupportedMaskedAscVF2Operation(maskedOperation));
        });
        target.addDynamicallyLegalOp<ascvf2::ReduceOp>([](ascvf2::ReduceOp) { return false; });
        target.addDynamicallyLegalOp<vector::CreateMaskOp>([](vector::CreateMaskOp op) {
            return op.getOperands().size() != 1 || op.getVectorType().getRank() != 1 ||
                   failed(inferMaskElementType(op.getResult()));
        });
        target.addDynamicallyLegalOp<vector::ConstantMaskOp>(
            [](vector::ConstantMaskOp op) { return !isSupportedConstantMask(op); });
        target.addDynamicallyLegalOp<vector::TransferReadOp>([](vector::TransferReadOp op) {
            return !isContiguousTransfer(
                       ascvf2::getTransferBase(op), op.getVectorType(), op.getInBounds(), op.getPermutationMap(),
                       op.getIndices()) &&
                   !isBroadcastTransfer(
                       op, ascvf2::getTransferBase(op), op.getVectorType(), op.getInBounds(), op.getPermutationMap(),
                       op.getIndices());
        });
        target.addDynamicallyLegalOp<vector::TransferWriteOp>([](vector::TransferWriteOp op) {
            return !isContiguousTransfer(
                ascvf2::getTransferBase(op), op.getVectorType(), op.getInBounds(), op.getPermutationMap(),
                op.getIndices());
        });
        target.addDynamicallyLegalOp<vector::BroadcastOp>(
            [](vector::BroadcastOp op) { return !isSupportedVectorBroadcast(op); });
        target.addDynamicallyLegalOp<arith::ConstantOp>(
            [](arith::ConstantOp op) { return !isSupportedVectorConstant(op); });
        RewritePatternSet patterns(context);
        patterns.add<ConvertReduce>(typeConverter, context, PatternBenefit(ReductionPatterns));
        patterns.add<
            ConvertVecScalarDupOp<ascvf2::AddSOp, ascendc::AddRegOp>,
            ConvertVecScalarDupOp<ascvf2::SubSOp, ascendc::SubRegOp>,
            ConvertVecScalarDupOp<ascvf2::MulSOp, ascendc::MulRegOp>,
            ConvertVecScalarDupOp<ascvf2::DivSOp, ascendc::DivRegOp>,
            ConvertVecScalarDupOp<ascvf2::MinSOp, ascendc::MinRegOp>,
            ConvertVecScalarDupOp<ascvf2::MaxSOp, ascendc::MaxRegOp>,
            ConvertVecScalarOp<ascvf2::ShLSOp, ascendc::ShiftLeftsRegOp>,
            ConvertVecScalarOp<ascvf2::ShRSOp, ascendc::ShiftRightsRegOp>,
            ConvertVecScalarOp<ascvf2::LeakyReluOp, ascendc::LeakyReluRegOp>,
            ConvertUnaryOp<ascvf2::ReluOp, ascendc::ReluRegOp>, ConvertUnaryOp<ascvf2::NotOp, ascendc::NotRegOp>,
            ConvertCast, ConvertToBuffer, ConvertToTensor, ConvertAlloca, ConvertBarrier, ConvertCreateMask,
            ConvertConstantMask, ConvertTransferWrite, ConvertVectorBroadcast, ConvertVectorConstant,
            ConvertBinaryOp<ascvf2::FusedAbsSubOp, ascendc::FusedAbsSubRegOp>,
            ConvertBinaryOp<ascvf2::FusedExpSubOp, ascendc::FusedExpSubRegOp>, ConvertArange, ConvertTransferRead,
            ConvertMaskTransferRead, ConvertMaskTransferWrite, ConvertVectorSelect, ConvertCompare<arith::CmpFOp>,
            ConvertCompare<arith::CmpIOp>, ConvertBinaryOp<arith::AddFOp, ascendc::AddRegOp>,
            ConvertBinaryOp<arith::AddIOp, ascendc::AddRegOp>, ConvertBinaryOp<arith::SubFOp, ascendc::SubRegOp>,
            ConvertBinaryOp<arith::SubIOp, ascendc::SubRegOp>, ConvertBinaryOp<arith::MulFOp, ascendc::MulRegOp>,
            ConvertBinaryOp<arith::MulIOp, ascendc::MulRegOp>, ConvertBinaryOp<arith::DivFOp, ascendc::DivRegOp>,
            ConvertBinaryOp<arith::DivSIOp, ascendc::DivRegOp>, ConvertBinaryOp<arith::MaximumFOp, ascendc::MaxRegOp>,
            ConvertBinaryOp<arith::MinimumFOp, ascendc::MinRegOp>, ConvertBinaryOp<arith::MaxNumFOp, ascendc::MaxRegOp>,
            ConvertBinaryOp<arith::MinNumFOp, ascendc::MinRegOp>, ConvertBinaryOp<arith::MaxSIOp, ascendc::MaxRegOp>,
            ConvertBinaryOp<arith::MinSIOp, ascendc::MinRegOp>, ConvertBinaryOp<arith::AndIOp, ascendc::AndRegOp>,
            ConvertBinaryOp<arith::OrIOp, ascendc::OrRegOp>, ConvertUnaryOp<arith::NegFOp, ascendc::NegRegOp>,
            ConvertUnaryOp<math::AbsFOp, ascendc::AbsRegOp>, ConvertUnaryOp<math::AbsIOp, ascendc::AbsRegOp>,
            ConvertUnaryOp<math::ExpOp, ascendc::ExpRegOp>, ConvertUnaryOp<math::LogOp, ascendc::LnRegOp>,
            ConvertUnaryOp<math::SqrtOp, ascendc::SqrtRegOp>>(typeConverter, context, PatternBenefit(AnyPatterns));
        scf::populateSCFStructuralTypeConversionsAndLegality(typeConverter, patterns, target);
        if (applyPartialConversion(func, target, std::move(patterns)).failed()) {
            signalPassFailure();
            return;
        }
        RewritePatternSet postPatterns(context);
        postPatterns.add<ResolveMaskRegType>(context);
        if (ascir::applyPatternsAndFoldGreedily(func, std::move(postPatterns)).failed())
            signalPassFailure();
    }
};

} // namespace

std::unique_ptr<Pass> mlir::ascvf2::createLowerToRegPass() { return std::make_unique<LowerToRegPass>(); }
