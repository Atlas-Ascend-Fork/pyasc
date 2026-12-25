/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "asctile/Dialect/AscBuf/IR/AscBuf.h"
#include "asctile/Dialect/AscBuf/Transforms/Passes.h"
#include "asctile/Dialect/AscTile/IR/AscTile.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/TypeSwitch.h"

namespace mlir {
namespace ascbuf {
#define GEN_PASS_DEF_TILETOBUF
#include "asctile/Dialect/AscBuf/Transforms/Passes.h.inc"
} // namespace ascbuf
} // namespace mlir

using namespace mlir;

namespace {

Value allocTensor(OpBuilder& builder, Value base)
{
    auto type = cast<asctile::LocalTensorType>(base.getType());
    return builder.create<bufferization::AllocTensorOp>(
        base.getLoc(), type, /*dynamicSizes*/ ValueRange{}, /*copy*/ Value{},
        builder.getAttr<asctile::TensorLocationAttr>(type.getLoc()));
}

struct ConvertLoad : OpConversionPattern<asctile::LoadOp> {
    using OpConversionPattern::OpConversionPattern;

    LogicalResult matchAndRewrite(
        asctile::LoadOp op, asctile::LoadOp::Adaptor, ConversionPatternRewriter& rewriter) const override
    {
        auto output = allocTensor(rewriter, op);
        rewriter.replaceOpWithNewOp<ascbuf::CopyOp>(
            op, op.getType(), op.getBase(), op.getOffsets(), output, ValueRange{});
        return success();
    }
};

struct ConvertStore : OpConversionPattern<asctile::StoreOp> {
    using OpConversionPattern::OpConversionPattern;

    LogicalResult matchAndRewrite(
        asctile::StoreOp op, asctile::StoreOp::Adaptor, ConversionPatternRewriter& rewriter) const override
    {
        rewriter.create<ascbuf::CopyOp>(
            op.getLoc(), op.getBase().getType(), op.getValue(), ValueRange{}, op.getBase(), op.getOffsets());
        rewriter.eraseOp(op);
        return success();
    }
};

struct ConvertCopy : OpConversionPattern<asctile::CopyOp> {
    using OpConversionPattern::OpConversionPattern;

    LogicalResult matchAndRewrite(
        asctile::CopyOp op, asctile::CopyOp::Adaptor, ConversionPatternRewriter& rewriter) const override
    {
        auto output = allocTensor(rewriter, op);
        rewriter.replaceOpWithNewOp<ascbuf::CopyOp>(
            op, op.getType(), op.getBase(), op.getOffsets(), output, ValueRange{});
        return success();
    }
};

struct ConvertElementwise : OpTraitConversionPattern<OpTrait::Elementwise> {
    using OpTraitConversionPattern::OpTraitConversionPattern;

    static std::optional<ascbuf::ElementwiseKind> getElementwiseKind(Operation* op)
    {
        using Kind = ascbuf::ElementwiseKind;
        return TypeSwitch<Operation*, std::optional<Kind>>(op)
            .Case<arith::AddFOp, arith::AddIOp>([](auto) { return Kind::Add; })
            .Case<arith::SubFOp, arith::SubIOp>([](auto) { return Kind::Sub; })
            .Case<arith::MulFOp, arith::MulIOp>([](auto) { return Kind::Mul; })
            .Case<arith::DivFOp, arith::DivSIOp>([](auto) { return Kind::Div; })
            .Case<arith::MaximumFOp, arith::MaxSIOp, arith::MaxNumFOp>([](auto) { return Kind::Max; })
            .Case<arith::MinimumFOp, arith::MinSIOp, arith::MinNumFOp>([](auto) { return Kind::Min; })
            .Case<arith::AndIOp>([](auto) { return Kind::And; })
            .Case<arith::OrIOp>([](auto) { return Kind::Or; })
            .Case<arith::NegFOp>([](auto) { return Kind::Neg; })
            .Case<arith::SelectOp>([](auto) { return Kind::Select; })
            .Case<math::AbsFOp, math::AbsIOp>([](auto) { return Kind::Abs; })
            .Case<math::LogOp>([](auto) { return Kind::Log; })
            .Case<math::ExpOp>([](auto) { return Kind::Exp; })
            .Case<math::SqrtOp>([](auto) { return Kind::Sqrt; })
            .Case<math::RsqrtOp>([](auto) { return Kind::Rsqrt; })
            .Case<math::ErfOp>([](auto) { return Kind::Erf; })
            .Case<math::AsinOp>([](auto) { return Kind::Asin; })
            .Case<math::AcosOp>([](auto) { return Kind::Acos; })
            .Case<math::CosOp>([](auto) { return Kind::Cos; })
            .Case<math::SinOp>([](auto) { return Kind::Sin; })
            .Case<math::TanOp>([](auto) { return Kind::Tan; })
            .Case<math::SinhOp>([](auto) { return Kind::Sinh; })
            .Case<math::CoshOp>([](auto) { return Kind::Cosh; })
            .Case<math::TanhOp>([](auto) { return Kind::Tanh; })
            .Case<math::CeilOp>([](auto) { return Kind::Ceil; })
            .Case<math::FloorOp>([](auto) { return Kind::Floor; })
            .Case<math::RoundOp>([](auto) { return Kind::Round; })
            .Case<math::Log2Op>([](auto) { return Kind::Log2; })
            .Default([](Operation*) { return std::nullopt; });
    }

    LogicalResult matchAndRewrite(Operation* op, ArrayRef<Value>, ConversionPatternRewriter& rewriter) const override
    {
        SmallVector<Value> outputs;
        for (auto result : op->getResults()) {
            auto output = allocTensor(rewriter, result);
            outputs.push_back(output);
        }
        auto kind = getElementwiseKind(op);
        if (!kind)
            return rewriter.notifyMatchFailure(op, "is not bufferizable elementwise operation");
        rewriter.replaceOpWithNewOp<ascbuf::ElementwiseOp>(
            op, op->getResultTypes(), *kind, op->getOperands(), outputs, ValueRange{});
        return success();
    }
};

struct ConvertSplatConstant : OpConversionPattern<arith::ConstantOp> {
    using OpConversionPattern::OpConversionPattern;

    LogicalResult matchAndRewrite(
        arith::ConstantOp op, arith::ConstantOp::Adaptor, ConversionPatternRewriter& rewriter) const override
    {
        auto dense = dyn_cast<DenseElementsAttr>(op.getValue());
        if (!dense || !dense.isSplat())
            return op.emitOpError("is not splat and cannot be converted to a bufferizable form");
        Location loc = op.getLoc();
        Value scalar = rewriter.create<arith::ConstantOp>(loc, dense.getSplatValue<TypedAttr>());
        auto type = cast<asctile::LocalTensorType>(op.getType());
        auto output = rewriter.create<bufferization::AllocTensorOp>(
            loc, type, ValueRange{}, Value{}, rewriter.getAttr<asctile::TensorLocationAttr>(type.getLoc()));
        rewriter.replaceOpWithNewOp<ascbuf::FillOp>(op, type, output, scalar);
        return success();
    }
};

struct TileToBufPass : public ascbuf::impl::TileToBufBase<TileToBufPass> {
    void runOnOperation() override
    {
        auto funcOp = getOperation();
        MLIRContext* context = &getContext();
        ConversionTarget target(*context);
        // Tensor values are not remapped -> no type converter needed
        target.addLegalDialect<ascbuf::AscBufDialect>();
        target.addDynamicallyLegalOp<arith::ConstantOp>(
            [](arith::ConstantOp op) { return !isa<asctile::LocalTensorType>(op.getType()); });
        target.markUnknownOpDynamicallyLegal([](Operation* op) {
            return !op->hasTrait<OpTrait::Elementwise>() || llvm::none_of(op->getResultTypes(), [](Type t) {
                return isa<asctile::LocalTensorType, asctile::GlobalTensorType>(t);
            }) || !ConvertElementwise::getElementwiseKind(op);
        });
        RewritePatternSet patterns(context);
        patterns.add<ConvertElementwise, ConvertSplatConstant>(context); // TODO: ConvertLoad, ConvertStore, ConvertCopy
        if (applyFullConversion(funcOp, target, std::move(patterns)).failed())
            signalPassFailure();
    }
};

} // namespace

std::unique_ptr<Pass> mlir::ascbuf::createTileToBufPass() { return std::make_unique<TileToBufPass>(); }
