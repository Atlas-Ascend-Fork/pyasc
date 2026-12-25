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

#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/TypeRange.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Transforms/DialectConversion.h"

namespace mlir {
namespace ascbuf {
#define GEN_PASS_DEF_BUFFERIZE
#include "asctile/Dialect/AscBuf/Transforms/Passes.h.inc"
} // namespace ascbuf
} // namespace mlir

using namespace mlir;

namespace {

struct ConvertBufferizableOp : OpInterfaceConversionPattern<ascbuf::BufferOp> {
    using OpInterfaceConversionPattern::OpInterfaceConversionPattern;

    LogicalResult matchAndRewrite(
        ascbuf::BufferOp op, ArrayRef<Value>, ConversionPatternRewriter& rewriter) const override
    {
        if (!op.hasPureTensorSemantics())
            return op.emitOpError("is partially converted which may be caused by earlier transformation errors");
        auto newOp = cast<ascbuf::BufferOp>(rewriter.create(
            op.getLoc(), op->getName().getIdentifier(), op->getOperands(), TypeRange{}, op->getAttrs()));
        SmallVector<Value, 4> inputs, outputs, temps;
        if (rewriter.getRemappedValues(newOp.getInputs(), inputs).failed())
            return failure();
        newOp.getInputsMutable().assign(inputs);
        if (rewriter.getRemappedValues(newOp.getOutputs(), outputs).failed())
            return failure();
        newOp.getOutputsMutable().assign(outputs);
        if (rewriter.getRemappedValues(newOp.getTemps(), temps).failed())
            return failure();
        newOp.getTempsMutable().assign(temps);
        rewriter.replaceOp(op, outputs);
        return success();
    }
};

struct ConvertAllocTensor : OpConversionPattern<bufferization::AllocTensorOp> {
    using OpConversionPattern::OpConversionPattern;

    LogicalResult matchAndRewrite(
        bufferization::AllocTensorOp op, bufferization::AllocTensorOp::Adaptor,
        ConversionPatternRewriter& rewriter) const override
    {
        auto type = typeConverter->convertType<MemRefType>(op.getType());
        // TODO: assert type.getMemorySpace() == op.getMemorySpaceAttr()
        rewriter.replaceOpWithNewOp<memref::AllocaOp>(op, type);
        return success();
    }
};

struct ConvertGlobalTensor : OpConversionPattern<asctile::TensorOp> {
    using OpConversionPattern::OpConversionPattern;

    LogicalResult matchAndRewrite(
        asctile::TensorOp op, asctile::TensorOp::Adaptor, ConversionPatternRewriter& rewriter) const override
    {
        auto type = typeConverter->convertType<MemRefType>(op.getType());
        rewriter.replaceOpWithNewOp<ascbuf::GlobalBufferOp>(op, type, op.getBase(), op.getSizes());
        return success();
    }
};

struct BufferizePass : public ascbuf::impl::BufferizeBase<BufferizePass> {
    void runOnOperation() override
    {
        auto funcOp = getOperation();
        TypeConverter typeConverter;
        typeConverter.addConversion([](Type type) { return std::optional<Type>{type}; });
        typeConverter.addConversion([](asctile::LocalTensorType type) {
            return MemRefType::get(type.getShape(), type.getElementType(), AffineMap{}, type.getEncoding());
        });
        typeConverter.addConversion([](asctile::GlobalTensorType type) {
            return MemRefType::get(type.getShape(), type.getElementType(), AffineMap{}, type.getEncoding());
        });
        auto materialize = [](OpBuilder& builder, Type type, ValueRange inputs, Location loc) -> Value {
            return builder.create<UnrealizedConversionCastOp>(loc, type, inputs).getResult(0);
        };
        typeConverter.addSourceMaterialization(materialize);
        typeConverter.addTargetMaterialization(materialize);
        MLIRContext* context = &getContext();
        ConversionTarget target(*context);
        target.addIllegalOp<bufferization::AllocTensorOp>();
        target.markUnknownOpDynamicallyLegal([](Operation* op) {
            auto dps = dyn_cast<ascbuf::BufferOp>(op);
            return !dps || dps.hasPureBufferSemantics();
        });
        RewritePatternSet patterns(context);
        patterns.add<ConvertBufferizableOp, ConvertAllocTensor>(typeConverter, context); // TODO: ConvertGlobalTensor
        if (applyFullConversion(funcOp, target, std::move(patterns)).failed())
            signalPassFailure();
    }
};

} // namespace

std::unique_ptr<Pass> mlir::ascbuf::createBufferizePass() { return std::make_unique<BufferizePass>(); }
