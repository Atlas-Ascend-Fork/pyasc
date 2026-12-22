/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "asctile/Dialect/AscTile/Transforms/Passes.h"
#include "asctile/Dialect/AscTile/Utils/Attributes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/IRMapping.h"
#include "llvm/Config/llvm-config.h"

namespace mlir {
namespace asctile {
#define GEN_PASS_DEF_UNROLLLOOP
#include "asctile/Dialect/AscTile/Transforms/Passes.h.inc"
} // namespace asctile
} // namespace mlir

using namespace mlir;
using namespace mlir::asctile;

namespace {

class Annotator {
    bool enable;
    int64_t loopId = 0;

    void setI64Attr(StringRef name, int64_t value, Operation* op, Builder builder) const
    {
        if (enable)
            op->setAttr(name, builder.getI64IntegerAttr(value));
    }

public:
    explicit Annotator(bool enable) : enable(enable) {}
    ~Annotator() = default;

    void applyLoopId(Operation* op) { setI64Attr(attr::unrolledLoop, loopId++, op, Builder(op)); }

    void operator()(unsigned iter, Operation* op, Builder builder) const
    {
        setI64Attr(attr::unrollIter, static_cast<int64_t>(iter), op, builder);
    }
};

#if LLVM_VERSION_MAJOR < 22
// LLVM 19's SCF unroller assumes index-typed dynamic bounds and cannot
// remap a yield captured from outside the loop. Keep the original IV type.
void unrollLegacyLoop(scf::ForOp loop, int64_t factor, const Annotator& annotate)
{
    Block* body = loop.getBody();
    if (body->without_terminator().empty()) {
        return;
    }

    IRRewriter builder(loop);
    Location loc = loop.getLoc();
    Value lower = loop.getLowerBound(), upper = loop.getUpperBound(), step = loop.getStep();
    auto constant = [&](int64_t value) -> Value {
        return builder.create<arith::ConstantOp>(loc, builder.getIntegerAttr(step.getType(), value));
    };

    // A partial group runs in a separate copy with the original stride.
    Value split = upper;
    Value groupStep;
    if (auto count = constantTripCount(lower, upper, step)) {
        int64_t stride = *getConstantIntValue(step);
        if (int64_t tail = *count % factor) {
            split = constant(*getConstantIntValue(lower) + (*count - tail) * stride);
        }
        groupStep = constant(stride * factor);
    } else {
        Value span = builder.create<arith::SubIOp>(loc, upper, lower);
        Value padding = builder.create<arith::SubIOp>(loc, step, constant(1));
        Value rounded = builder.create<arith::AddIOp>(loc, span, padding);
        Value trips = builder.create<arith::DivUIOp>(loc, rounded, step);
        Value width = constant(factor);
        Value tail = builder.create<arith::RemSIOp>(loc, trips, width);
        Value full = builder.create<arith::SubIOp>(loc, trips, tail);
        Value extent = builder.create<arith::MulIOp>(loc, full, step);
        split = builder.create<arith::AddIOp>(loc, lower, extent);
        groupStep = builder.create<arith::MulIOp>(loc, step, width);
    }
    if (split != upper) {
        builder.setInsertionPointAfter(loop);
        auto tail = cast<scf::ForOp>(builder.clone(*loop));
        tail.setLowerBound(split);
        loop->replaceAllUsesWith(tail.getResults());
        tail.getInitArgsMutable().assign(loop.getResults());
        loop.setUpperBound(split);
        (void)tail.promoteIfSingleIteration(builder);
    }
    loop.setStep(groupStep);

    // Feed each copy's yields into the next copy's region arguments.
    Operation* yield = body->getTerminator();
    SmallVector<Value> outputs(yield->getOperands());
    SmallVector<Operation*> ops;
    for (Operation& op : body->without_terminator()) {
        annotate(0, &op, builder);
        ops.push_back(&op);
    }
    builder.setInsertionPoint(yield);
    Value iv = loop.getInductionVar();
    for (int64_t i = 1; i < factor; ++i) {
        IRMapping mapping;
        mapping.map(loop.getRegionIterArgs(), yield->getOperands());
        if (!iv.use_empty()) {
            Value offset = builder.create<arith::MulIOp>(loc, step, constant(i));
            mapping.map(iv, builder.create<arith::AddIOp>(loc, iv, offset));
        }
        for (Operation* op : ops) {
            annotate(i, builder.clone(*op, mapping), builder);
        }
        for (auto [index, value] : llvm::enumerate(outputs)) {
            yield->setOperand(index, mapping.lookupOrDefault(value));
        }
    }
    (void)loop.promoteIfSingleIteration(builder);
}
#endif

int64_t getUnrollFactor(scf::ForOp loop)
{
    if (auto a = loop->getAttrOfType<IntegerAttr>(attr::unrollFactor))
        return std::max(1L, a.getValue().getSExtValue());
    return 1L;
}

void wrapLoopBeforeUnroll(scf::ForOp loop)
{
    int64_t unrollFactor = getUnrollFactor(loop);
    if (unrollFactor <= 1)
        return;
    OpBuilder builder(loop);
    auto exec = builder.create<scf::ExecuteRegionOp>(loop.getLoc(), loop.getResultTypes());
    exec->setAttr(attr::unrollFactor, builder.getI64IntegerAttr(unrollFactor));
    auto* body = &exec.getRegion().emplaceBlock();
    loop->moveBefore(body, body->end());
    loop->replaceAllUsesWith(exec.getResults());
    builder.setInsertionPointToEnd(body);
    builder.create<scf::YieldOp>(loop.getLoc(), loop.getResults());
}

struct UnrollLoopPass : public asctile::impl::UnrollLoopBase<UnrollLoopPass> {
    UnrollLoopPass(const UnrollLoopOptions& options) : UnrollLoopBase(options) {}

    void runOnOperation() override
    {
        Annotator annotator(annotate);
        auto op = getOperation();
        op.walk(wrapLoopBeforeUnroll);
        op.walk([&](scf::ForOp loop) {
            int64_t unrollFactor = getUnrollFactor(loop);
            loop->removeAttr(attr::unrollFactor);
            if (unrollFactor <= 1)
                return;
            Builder builder(loop);
            for (auto& op : loop.getBody()->without_terminator())
                annotator(unrollFactor, &op, builder);
#if LLVM_VERSION_MAJOR >= 22
            if (failed(mlir::loopUnrollByFactor(loop, unrollFactor, annotator))) {
                signalPassFailure();
            }
#else
            unrollLegacyLoop(loop, unrollFactor, annotator);
#endif
        });
        op.walk([&](scf::ExecuteRegionOp exec) { annotator.applyLoopId(exec); });
    }
};

} // namespace

std::unique_ptr<Pass> mlir::asctile::createUnrollLoopPass(bool annotate)
{
    UnrollLoopOptions options;
    options.annotate = annotate;
    return std::make_unique<UnrollLoopPass>(options);
}
