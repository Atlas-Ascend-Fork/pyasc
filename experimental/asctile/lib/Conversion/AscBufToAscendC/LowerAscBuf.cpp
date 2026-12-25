/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "asctile/Conversion/AscBufToAscendC/Passes.h"
#include "asctile/Dialect/AscBuf/IR/AscBuf.h"

#include "ascir/Dialect/Asc/Utils/Utils.h"
#include "ascir/Dialect/Utils/ConstantOpBuilder.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "llvm/ADT/STLExtras.h"

#include "Common.h"

namespace mlir {
namespace ascbuf {
#define GEN_PASS_DEF_LOWERASCBUF
#include "asctile/Conversion/AscBufToAscendC/Passes.h.inc"
} // namespace ascbuf
} // namespace mlir

using namespace mlir;
using namespace mlir::ascbuf;

namespace {

using Kind = ascbuf::ElementwiseKind;

template <Kind kind, typename OpT>
struct ConvertBinaryL2 : ConvertOp<ascbuf::ElementwiseOp> {
    using ConvertOp<ascbuf::ElementwiseOp>::ConvertOp;

    LogicalResult matchAndRewrite(ascbuf::ElementwiseOp op, ConvertRewriter& rewriter) const override
    {
        if (op.getKind() != kind)
            return failure();
        ascir::ConstantOpBuilder consts(rewriter);
        Value dst = rewriter.getRemappedValue(op.getOutputs()[0]);
        Value src0 = rewriter.getRemappedValue(op.getInputs()[0]);
        Value src1 = rewriter.getRemappedValue(op.getInputs()[1]);
        rewriter.create<OpT>(op.getLoc(), dst, src0, src1, consts.i64(calCount(dst)));
        rewriter.eraseOp(op);
        return success();
    }
};

template <Kind kind, typename OpT>
struct ConvertUnaryL2 : ConvertOp<ascbuf::ElementwiseOp> {
    using ConvertOp<ascbuf::ElementwiseOp>::ConvertOp;

    LogicalResult matchAndRewrite(ascbuf::ElementwiseOp op, ConvertRewriter& rewriter) const override
    {
        if (op.getKind() != kind)
            return failure();
        ascir::ConstantOpBuilder consts(rewriter);
        Value dst = rewriter.getRemappedValue(op.getOutputs()[0]);
        Value src = rewriter.getRemappedValue(op.getInputs()[0]);
        rewriter.create<OpT>(op.getLoc(), dst, src, consts.i64(calCount(dst)));
        rewriter.eraseOp(op);
        return success();
    }
};

template <Kind kind, typename OpT>
struct ConvertUnaryMath : ConvertOp<ascbuf::ElementwiseOp> {
    using ConvertOp<ascbuf::ElementwiseOp>::ConvertOp;

    LogicalResult matchAndRewrite(ascbuf::ElementwiseOp op, ConvertRewriter& rewriter) const override
    {
        if (op.getKind() != kind)
            return failure();
        ascir::ConstantOpBuilder consts(rewriter);
        Value dst = rewriter.getRemappedValue(op.getOutputs()[0]);
        Value src = rewriter.getRemappedValue(op.getInputs()[0]);
        Value count = consts.i64(calCount(dst));
        rewriter.create<OpT>(op.getLoc(), dst, src, /*sharedTmpBuffer*/ Value{}, count, consts.i1(false));
        rewriter.eraseOp(op);
        return success();
    }
};

struct ConvertSelect : ConvertOp<ascbuf::ElementwiseOp> {
    using ConvertOp<ascbuf::ElementwiseOp>::ConvertOp;

    LogicalResult matchAndRewrite(ascbuf::ElementwiseOp op, ConvertRewriter& rewriter) const override
    {
        if (op.getKind() != Kind::Select)
            return failure();
        ascir::ConstantOpBuilder consts(rewriter);
        auto loc = op.getLoc();
        Value dst = rewriter.getRemappedValue(op.getOutputs()[0]);
        Value sel = rewriter.getRemappedValue(op.getInputs()[0]);
        I1ReplacementType replType(op.getContext());
        sel = createReCastOp(rewriter, loc, sel, cast<ShapedType>(sel.getType()).getShape(), replType.uiType);
        Value src0 = rewriter.getRemappedValue(op.getInputs()[1]);
        Value src1 = rewriter.getRemappedValue(op.getInputs()[2]);
        rewriter.create<ascendc::SelectL2Op>(
            loc, dst, sel, src0, src1, ascendc::SELMODE::VSEL_TENSOR_TENSOR_MODE, consts.i64(0));
        rewriter.eraseOp(op);
        return success();
    }
};

struct ConvertCompare : ConvertOp<ascbuf::ElementwiseOp> {
    using ConvertOp<ascbuf::ElementwiseOp>::ConvertOp;

    static ascendc::CMPMODE getCmpMode(Kind kind)
    {
        switch (kind) {
            case Kind::CmpEQ:
                return ascendc::CMPMODE::EQ;
            case Kind::CmpNE:
                return ascendc::CMPMODE::NE;
            case Kind::CmpLT:
                return ascendc::CMPMODE::LT;
            case Kind::CmpLE:
                return ascendc::CMPMODE::LE;
            case Kind::CmpGT:
                return ascendc::CMPMODE::GT;
            case Kind::CmpGE:
                return ascendc::CMPMODE::GE;
            default:
                llvm_unreachable("not a compare kind");
        }
    }

    LogicalResult matchAndRewrite(ascbuf::ElementwiseOp op, ConvertRewriter& rewriter) const override
    {
        auto kind = op.getKind();
        if (!llvm::is_contained({Kind::CmpEQ, Kind::CmpNE, Kind::CmpLT, Kind::CmpLE, Kind::CmpGT, Kind::CmpGE}, kind))
            return failure();
        ascir::ConstantOpBuilder consts(rewriter);
        auto loc = op.getLoc();
        Value src0 = rewriter.getRemappedValue(op.getInputs()[0]);
        Value src1 = rewriter.getRemappedValue(op.getInputs()[1]);
        auto srcType = cast<ShapedType>(src0.getType());
        Value zero = consts.i64(0);
        if (isa<IntegerType>(srcType.getElementType()) && !ascendc::isTargetArchC310(op)) {
            unsigned bitWidth = srcType.getElementTypeBitWidth();
            if (bitWidth != 16 && bitWidth != 32)
                return op.emitOpError("can only be lowered with i16 or i32 tensor operands");
            Type castToType = bitWidth == 16 ? rewriter.getF16Type() : rewriter.getF32Type();
            Value src0Casted = rewriter.create<ascendc::LocalTensorAutoOp>(
                loc, ascendc::LocalTensorType::get(srcType.getShape(), castToType));
            Value src1Casted = rewriter.create<ascendc::LocalTensorAutoOp>(
                loc, ascendc::LocalTensorType::get(srcType.getShape(), castToType));
            rewriter.create<ascendc::CastL2Op>(loc, src0Casted, src0, ascendc::RoundMode::CAST_NONE, zero);
            rewriter.create<ascendc::CastL2Op>(loc, src1Casted, src1, ascendc::RoundMode::CAST_NONE, zero);
            src0 = src0Casted;
            src1 = src1Casted;
        }
        Value dst = rewriter.getRemappedValue(op.getOutputs()[0]);
        I1ReplacementType replType(op.getContext());
        dst = createReCastOp(rewriter, loc, dst, cast<ShapedType>(dst.getType()).getShape(), replType.uiType);
        rewriter.create<ascendc::CompareL0Op>(
            loc, dst, src0, src1, getCmpMode(kind), zero, zero,
            rewriter.create<ascendc::ConstructOp>(loc, rewriter.getType<ascendc::BinaryRepeatParamsType>()));
        rewriter.eraseOp(op);
        return success();
    }
};

struct ConvertFill : ConvertOp<ascbuf::FillOp> {
    using ConvertOp<ascbuf::FillOp>::ConvertOp;

    LogicalResult matchAndRewrite(ascbuf::FillOp op, ConvertRewriter& rewriter) const override
    {
        Location loc = op.getLoc();
        auto ifOp = rewriter.create<ascendc::IfAIVOp>(loc, TypeRange{}, ValueRange{});
        rewriter.setInsertionPointToStart(&ifOp.getRegion().emplaceBlock());
        Value output = rewriter.getRemappedValue(op.getOutput());
        Value value = rewriter.getRemappedValue(op.getValue());
        ascir::ConstantOpBuilder consts(rewriter);
        rewriter.create<ascendc::DuplicateL2Op>(loc, output, value, consts.i64(calCount(output)));
        rewriter.eraseOp(op);
        rewriter.create<ascendc::YieldOp>(loc);
        return success();
    }
};

struct ConvertAlloca : ConvertOp<memref::AllocaOp> {
    using ConvertOp<memref::AllocaOp>::ConvertOp;

    LogicalResult matchAndRewrite(memref::AllocaOp op, ConvertRewriter& rewriter) const override
    {
        auto tensorType = typeConverter->convertType<ascendc::LocalTensorType>(op.getType());
        rewriter.replaceOpWithNewOp<ascendc::LocalTensorAutoOp>(op, tensorType);
        return success();
    }
};

struct LowerAscBufPass : public ascbuf::impl::LowerAscBufBase<LowerAscBufPass> {
    void runOnOperation() override
    {
        func::FuncOp funcOp = getOperation();
        BufferTypeConverter converter;
        MLIRContext* context = &getContext();
        ConversionTarget target(*context);
        target.addLegalDialect<ascendc::AscendCDialect, arith::ArithDialect>();
        target.addLegalOp<UnrealizedConversionCastOp>();
        target.addIllegalOp<memref::AllocaOp>();
        target.addIllegalOp<ascbuf::ElementwiseOp, ascbuf::FillOp>();
        RewritePatternSet patterns(context);
        patterns.add<
            //
            ConvertBinaryL2<Kind::Add, ascendc::AddL2Op>, ConvertBinaryL2<Kind::Sub, ascendc::SubL2Op>,
            ConvertBinaryL2<Kind::Mul, ascendc::MulL2Op>, ConvertBinaryL2<Kind::Div, ascendc::DivL2Op>,
            ConvertBinaryL2<Kind::Max, ascendc::MaxL2Op>, ConvertBinaryL2<Kind::Min, ascendc::MinL2Op>,
            ConvertBinaryL2<Kind::And, ascendc::AndL2Op>, ConvertBinaryL2<Kind::Or, ascendc::OrL2Op>,
            ConvertUnaryL2<Kind::Neg, ascendc::NegL2Op>, ConvertUnaryL2<Kind::Abs, ascendc::AbsL2Op>,
            ConvertUnaryL2<Kind::Log, ascendc::LnL2Op>, ConvertUnaryL2<Kind::Exp, ascendc::ExpL2Op>,
            ConvertUnaryL2<Kind::Sqrt, ascendc::SqrtL2Op>, ConvertUnaryL2<Kind::Rsqrt, ascendc::RsqrtL2Op>,
            ConvertUnaryL2<Kind::Reciprocal, ascendc::ReciprocalL2Op>, ConvertUnaryL2<Kind::Not, ascendc::NotL2Op>,
            ConvertUnaryL2<Kind::Relu, ascendc::ReluL2Op>, ConvertUnaryMath<Kind::Erf, ascendc::ErfOp>,
            ConvertUnaryMath<Kind::Asin, ascendc::AsinOp>, ConvertUnaryMath<Kind::Acos, ascendc::AcosOp>,
            ConvertUnaryMath<Kind::Cos, ascendc::CosOp>, ConvertUnaryMath<Kind::Sin, ascendc::SinOp>,
            ConvertUnaryMath<Kind::Tan, ascendc::TanOp>, ConvertUnaryMath<Kind::Sinh, ascendc::SinhOp>,
            ConvertUnaryMath<Kind::Cosh, ascendc::CoshOp>, ConvertUnaryMath<Kind::Tanh, ascendc::TanhOp>,
            ConvertUnaryMath<Kind::Ceil, ascendc::CeilOp>, ConvertUnaryMath<Kind::Floor, ascendc::FloorOp>,
            ConvertUnaryMath<Kind::Round, ascendc::RoundOp>, ConvertUnaryMath<Kind::Log2, ascendc::Log2Op>,
            ConvertSelect, ConvertCompare, ConvertFill, ConvertAlloca
            //
            >(converter, context);
        if (applyPartialConversion(funcOp, target, std::move(patterns)).failed())
            signalPassFailure();
    }
};

} // namespace

std::unique_ptr<Pass> mlir::ascbuf::createLowerAscBufPass() { return std::make_unique<LowerAscBufPass>(); }
