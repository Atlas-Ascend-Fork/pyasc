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
#include "asctile/Dialect/AscTile/Transforms/Passes.h"

#include "ascir/Support/MLIRCompat.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeRange.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/STLExtras.h"

namespace mlir {
namespace asctile {
#define GEN_PASS_DEF_RESOLVEAUTOLOCATION
#include "asctile/Dialect/AscTile/Transforms/Passes.h.inc"
} // namespace asctile
} // namespace mlir

using namespace mlir;
using namespace mlir::asctile;

namespace {

using TL = TensorLocation;
using LocRange = ArrayRef<TL>;

LocalTensorType withLoc(Type type, TL loc)
{
    using LTType = LocalTensorType;
    auto tensor = cast<LTType>(type);
    return cast<LTType>(LTType::get(tensor.getShape(), tensor.getElementType(), loc));
}

std::optional<TL> getRequiredCopySourceLoc(CopyOp copyOp)
{
    auto dstLoc = copyOp.getType().getLoc();
    if (dstLoc == TL::L0A || dstLoc == TL::L0B || dstLoc == TL::BT)
        return TL::L1;
    if (dstLoc != TL::L1)
        return std::nullopt;
    auto distrib = copyOp.getDistrib();
    if (!distrib || (*distrib != DistribMode::JoinByM && *distrib != DistribMode::JoinByN))
        return std::nullopt;
    return TL::UB;
}

std::optional<TL> findRequiredLoc(Value value)
{
    DenseSet<TL> locs;
    for (auto* user : value.getUsers()) {
        if (auto castOp = dyn_cast<tensor::CastOp>(user)) {
            locs.insert(cast<LocalTensorType>(castOp.getResult().getType()).getLoc());
            continue;
        }
        if (auto copyOp = dyn_cast<CopyOp>(user); copyOp && copyOp.getBase() == value) {
            if (auto loc = getRequiredCopySourceLoc(copyOp)) {
                locs.insert(*loc);
                continue;
            }
        }
        return std::nullopt;
    }
    if (locs.size() != 1)
        return std::nullopt;
    return *locs.begin();
}

std::optional<TL> getSourceLoc(Value value)
{
    auto tensorType = dyn_cast<LocalTensorType>(value.getType());
    if (!tensorType)
        return std::nullopt;
    if (tensorType.getLoc() != TL::Auto)
        return tensorType.getLoc();
    Operation* definingOp = value.getDefiningOp();
    if (!definingOp)
        return std::nullopt;
    if (auto castOp = dyn_cast<tensor::CastOp>(definingOp))
        return getSourceLoc(castOp.getOperand());
    if (auto ifOp = dyn_cast<scf::IfOp>(definingOp)) {
        auto result = dyn_cast<OpResult>(value);
        if (!result)
            return std::nullopt;
        unsigned idx = result.getResultNumber();
        auto thenLoc = getSourceLoc(ifOp.thenYield().getOperand(idx));
        auto elseLoc = ifOp.elseBlock() ? getSourceLoc(ifOp.elseYield().getOperand(idx)) : std::nullopt;
        if (thenLoc && elseLoc)
            return (*thenLoc == *elseLoc) ? thenLoc : std::nullopt;
        return thenLoc ? thenLoc : elseLoc;
    }
    auto concatOp = dyn_cast<tensor::ConcatOp>(definingOp);
    if (!concatOp)
        return std::nullopt;
    std::optional<TL> sourceLoc;
    for (auto operand : concatOp.getOperands()) {
        auto operandLoc = getSourceLoc(operand);
        if (!operandLoc || (sourceLoc && *sourceLoc != *operandLoc))
            return std::nullopt;
        sourceLoc = operandLoc;
    }
    return sourceLoc;
}

LogicalResult acceptResultLoc(PatternRewriter& rewriter, OpResult result, LocRange allowedLocs = {})
{
    auto oldType = dyn_cast<LocalTensorType>(result.getType());
    if (!oldType || oldType.getLoc() != TL::Auto)
        return failure();
    if (auto loc = findRequiredLoc(result)) {
        if (!allowedLocs.empty() && !llvm::is_contained(allowedLocs, *loc))
            return failure();
        rewriter.modifyOpInPlace(result.getOwner(), [&] { result.setType(withLoc(oldType, *loc)); });
        return success();
    }
    return failure();
}

LogicalResult acceptOperandLoc(PatternRewriter& rewriter, OpOperand* opnd, LocRange allowedLocs = {})
{
    auto oldType = dyn_cast<LocalTensorType>(opnd->get().getType());
    if (!oldType || oldType.getLoc() != TL::Auto)
        return failure();
    auto castOp = opnd->get().getDefiningOp<tensor::CastOp>();
    if (!castOp)
        return failure();
    Value tensor = castOp.getOperand();
    if (!allowedLocs.empty() && !llvm::is_contained(allowedLocs, cast<LocalTensorType>(tensor.getType()).getLoc()))
        return failure();
    rewriter.modifyOpInPlace(opnd->getOwner(), [&] { opnd->assign(tensor); });
    return success();
}

void handleYieldOperands(PatternRewriter& rewriter, MutableArrayRef<OpOperand> operands, TypeRange resultTypes)
{
    for (auto& opnd : operands) {
        (void)acceptOperandLoc(rewriter, &opnd);
        auto newType = resultTypes[opnd.getOperandNumber()];
        Value oldValue = opnd.get();
        if (oldValue.getType() == newType)
            continue;
        rewriter.setInsertionPoint(opnd.getOwner());
        Value newValue = rewriter.create<tensor::CastOp>(oldValue.getLoc(), newType, oldValue);
        rewriter.modifyOpInPlace(opnd.getOwner(), [&] { opnd.set(newValue); });
    }
}

template <typename... OpTypes>
struct RequireSameLoc : RewritePattern {
    SmallVector<TL, 4> allowedLocs;
    TL defaultLoc;

    RequireSameLoc(MLIRContext* context, LocRange allowedLocs, TL defaultLoc, PatternBenefit benefit = 1)
        : RewritePattern(MatchAnyOpTypeTag{}, benefit, context), allowedLocs(allowedLocs), defaultLoc(defaultLoc)
    {}

    static LocalTensorType getNewType(Value value, TL loc)
    {
        if (loc == TL::Auto)
            return {};
        auto oldType = dyn_cast<LocalTensorType>(value.getType());
        if (!oldType || oldType.getLoc() == loc)
            return {};
        return withLoc(oldType, loc);
    }

    LogicalResult matchAndRewrite(Operation* op, PatternRewriter& rewriter) const override
    {
        if (!isa<OpTypes...>(op))
            return failure();
        bool modified = false;
        rewriter.startOpModification(op);
        auto requiredLoc = defaultLoc;
        SmallVector<Type, 8> types(op->getOperandTypes());
        llvm::copy(op->getResultTypes(), std::back_inserter(types));
        for (auto& opnd : op->getOpOperands()) {
            auto sourceLoc = getSourceLoc(opnd.get());
            if (!sourceLoc || (!allowedLocs.empty() && !llvm::is_contained(allowedLocs, *sourceLoc)))
                continue;
            requiredLoc = *sourceLoc;
            break;
        }
        for (auto type : types) {
            auto tensor = dyn_cast<LocalTensorType>(type);
            if (!tensor || tensor.getLoc() == TL::Auto)
                continue;
            if (allowedLocs.empty() || llvm::is_contained(allowedLocs, tensor.getLoc())) {
                requiredLoc = tensor.getLoc();
                break;
            }
        }
        for (auto& opnd : op->getOpOperands()) {
            auto newType = getNewType(opnd.get(), requiredLoc);
            if (!newType)
                continue;
            Value newOpnd = rewriter.create<tensor::CastOp>(op->getLoc(), newType, opnd.get());
            opnd.set(newOpnd);
            modified = true;
        }
        rewriter.setInsertionPointAfter(op);
        for (auto result : op->getResults()) {
            auto newType = getNewType(result, requiredLoc);
            if (!newType)
                continue;
            auto castOp = rewriter.create<tensor::CastOp>(op->getLoc(), result.getType(), result);
            result.setType(newType);
            rewriter.replaceAllUsesExcept(result, castOp.getResult(), castOp);
            modified = true;
        }
        if (modified)
            rewriter.finalizeOpModification(op);
        else
            rewriter.cancelOpModification(op);
        return success(modified);
    }
};

template <typename OpT, OpOperand& (OpT::*operandAccessor)(), TL... allowedLocs>
struct AcceptSameLoc : OpRewritePattern<OpT> {
    using OpRewritePattern<OpT>::OpRewritePattern;

    LogicalResult matchAndRewrite(OpT op, PatternRewriter& rewriter) const override
    {
        SmallVector<TL> locs{allowedLocs...};
        OpOperand& opnd = (op.*operandAccessor)();
        auto opndLoc = [&opnd]() { return cast<LocalTensorType>(opnd.get().getType()).getLoc(); };
        auto oldType = op.getType();
        TL resultLoc = oldType.getLoc();
        if (TL curOpndLoc = opndLoc(); curOpndLoc == TL::Auto) {
            if (resultLoc != TL::Auto) {
                assert(curOpndLoc == TL::Auto && "operand tensor location must not be resolved yet");
                auto newType = withLoc(opnd.get().getType(), resultLoc);
                Value newOpnd = rewriter.create<tensor::CastOp>(op.getLoc(), newType, opnd.get());
                rewriter.modifyOpInPlace(op, [&] { opnd.set(newOpnd); });
                return success();
            }
            if (acceptOperandLoc(rewriter, &opnd, locs).failed())
                return acceptResultLoc(rewriter, op->getResult(0), locs);
        } else if (resultLoc != TL::Auto) {
            return failure();
        }
        rewriter.modifyOpInPlace(op, [&] {
            auto newType = withLoc(op.getType(), opndLoc());
            op.getResult().setType(newType);
        });
        rewriter.setInsertionPointAfter(op);
        auto castOp = rewriter.create<tensor::CastOp>(op.getLoc(), oldType, op.getResult());
        rewriter.replaceAllUsesExcept(op.getResult(), castOp.getResult(), castOp);
        return success();
    }
};

using AcceptCastLoc = AcceptSameLoc<CastOp, &CastOp::getInMutable, TL::UB, TL::L0C>;
using AcceptReluLoc = AcceptSameLoc<ReluOp, &ReluOp::getOperandMutable, TL::UB, TL::L0C>;
using AcceptReshapeLoc = AcceptSameLoc<ReshapeOp, &ReshapeOp::getInMutable>;
using AcceptTransposeLoc =
    AcceptSameLoc<TransposeOp, &TransposeOp::getOperandMutable, TL::UB, TL::L1, TL::L0A, TL::L0B>;
using AcceptBindScaleArg1Loc = AcceptSameLoc<BindScaleOp, &BindScaleOp::getBaseMutable, TL::L0A, TL::L0B>;
using AcceptBindScaleArg2Loc = AcceptSameLoc<BindScaleOp, &BindScaleOp::getScaleMutable, TL::L0A, TL::L0B>;

template <typename OpT, OpOperand& (OpT::*... operandAccessors)()>
struct Traits {
    using Op = OpT;

    static void populateOperands(OpT op, SmallVectorImpl<OpOperand*>& operands)
    {
        (operands.push_back(&(op.*operandAccessors)()), ...);
    }
};

template <typename Traits, unsigned... resultIndices>
struct AcceptAnyLoc : OpRewritePattern<typename Traits::Op> {
    using OpT = typename Traits::Op;
    using OpRewritePattern<OpT>::OpRewritePattern;

    void populateOperands(OpT op, SmallVectorImpl<OpOperand*>& operands) const
    {
        Traits::populateOperands(op, operands);
    }

    void populateResults(OpT op, SmallVectorImpl<OpResult>& results) const
    {
        (results.push_back(op->getOpResult(resultIndices)), ...);
    }

    LogicalResult matchAndRewrite(OpT op, PatternRewriter& rewriter) const override
    {
        auto matchResult = failure();
        SmallVector<OpOperand*, 2> operands;
        populateOperands(op, operands);
        for (auto* opnd : operands)
            if (acceptOperandLoc(rewriter, opnd).succeeded())
                matchResult = success();
        SmallVector<OpResult, 2> results;
        populateResults(op, results);
        for (auto result : results)
            if (acceptResultLoc(rewriter, result).succeeded())
                matchResult = success();
        return matchResult;
    }
};

using AcceptLoadLoc = AcceptAnyLoc<Traits<LoadOp>, 0>;
using AcceptEmptyLoc = AcceptAnyLoc<Traits<tensor::EmptyOp>, 0>;
using AcceptCopyLoc = AcceptAnyLoc<Traits<CopyOp, &CopyOp::getBaseMutable>, 0>;
using AcceptSetValueLoc = AcceptAnyLoc<Traits<SetValueOp, &SetValueOp::getValueMutable>>;
using AcceptDumpTensorLoc = AcceptAnyLoc<Traits<DumpTensorOp, &DumpTensorOp::getTensorMutable>>;

struct AcceptStoreLoc : OpRewritePattern<StoreOp> {
    using OpRewritePattern<StoreOp>::OpRewritePattern;

    LogicalResult matchAndRewrite(StoreOp op, PatternRewriter& rewriter) const override
    {
        return acceptOperandLoc(rewriter, &op.getValueMutable(), LocRange{TL::UB, TL::L0C});
    }
};

struct AcceptForLoc : OpRewritePattern<scf::ForOp> {
    using OpRewritePattern::OpRewritePattern;

    LogicalResult matchAndRewrite(scf::ForOp op, PatternRewriter& rewriter) const override
    {
        SmallVector<OpOperand*, 4> initArgs;
        for (auto& arg : op.getInitArgsMutable())
            if (auto tensor = dyn_cast<LocalTensorType>(arg.get().getType()))
                if (tensor.getLoc() == TL::Auto)
                    initArgs.push_back(&arg);
        if (initArgs.empty())
            return failure();
        bool changed = false;
        for (auto* initArg : initArgs) {
            auto blockArg = op.getTiedLoopRegionIterArg(initArg);
            auto* yielded = op.getTiedLoopYieldedValue(blockArg);
            auto loc = findRequiredLoc(blockArg);
            if (!loc) {
                auto initLoc = getSourceLoc(initArg->get());
                auto yieldLoc = getSourceLoc(yielded->get());
                if (initLoc && yieldLoc) {
                    if (*initLoc == *yieldLoc)
                        loc = initLoc;
                } else if (initLoc) {
                    loc = initLoc;
                } else if (yieldLoc) {
                    loc = yieldLoc;
                } else {
                    loc = findRequiredLoc(op.getTiedLoopResult(blockArg));
                }
            }
            if (!loc)
                continue;
            auto newType = withLoc(blockArg.getType(), *loc);
            rewriter.setInsertionPoint(op);
            Value newInit = rewriter.create<tensor::CastOp>(initArg->get().getLoc(), newType, initArg->get());
            rewriter.setInsertionPoint(op.getBody()->getTerminator());
            Value newYield = rewriter.create<tensor::CastOp>(yielded->get().getLoc(), newType, yielded->get());
            rewriter.startOpModification(op);
            op.getTiedLoopResult(blockArg).setType(newType);
            initArg->set(newInit);
            blockArg.setType(newType);
            yielded->set(newYield);
            rewriter.finalizeOpModification(op);
            changed = true;
        }
        return success(changed);
    }
};

struct AcceptIfLoc : OpRewritePattern<scf::IfOp> {
    using OpRewritePattern::OpRewritePattern;

    static void handleOperands(PatternRewriter& rewriter, MutableArrayRef<OpOperand> operands, TypeRange resultTypes)
    {
        for (auto& opnd : operands) {
            (void)acceptOperandLoc(rewriter, &opnd);
            auto newType = resultTypes[opnd.getOperandNumber()];
            Value oldValue = opnd.get();
            if (oldValue.getType() == newType)
                continue;
            rewriter.setInsertionPoint(opnd.getOwner());
            Value newValue = rewriter.create<tensor::CastOp>(oldValue.getLoc(), newType, oldValue);
            rewriter.modifyOpInPlace(opnd.getOwner(), [&] { opnd.set(newValue); });
        }
    }

    LogicalResult matchAndRewrite(scf::IfOp op, PatternRewriter& rewriter) const override
    {
        if (op.getNumResults() == 0)
            return failure();
        SmallVector<Type> oldTypes(op->getResultTypes());
        for (auto result : op->getOpResults())
            (void)acceptResultLoc(rewriter, result);
        if (oldTypes == op->getResultTypes())
            return failure();
        handleYieldOperands(rewriter, op.thenYield()->getOpOperands(), op->getResultTypes());
        if (op.elseBlock())
            handleYieldOperands(rewriter, op.elseYield()->getOpOperands(), op->getResultTypes());
        return success();
    }
};

struct AcceptCVStrategyLoc : OpRewritePattern<CVStrategyOp> {
    using OpRewritePattern::OpRewritePattern;

    LogicalResult matchAndRewrite(CVStrategyOp op, PatternRewriter& rewriter) const override
    {
        if (op.getNumResults() == 0)
            return failure();
        SmallVector<Type> oldTypes(op->getResultTypes());
        for (auto result : op->getOpResults())
            (void)acceptResultLoc(rewriter, result);
        if (oldTypes == op->getResultTypes())
            return failure();
        handleYieldOperands(rewriter, op.getBody()->getTerminator()->getOpOperands(), op->getResultTypes());
        return success();
    }
};

struct AcceptInlineLoc : OpRewritePattern<InlineOp> {
    using OpRewritePattern::OpRewritePattern;

    LogicalResult matchAndRewrite(InlineOp op, PatternRewriter& rewriter) const override
    {
        auto matchResult = failure();
        for (auto& opnd : op.getArgsMutable())
            if (acceptOperandLoc(rewriter, &opnd).succeeded())
                matchResult = success();
        return matchResult;
    }
};

struct AcceptUnrealizedConversionCastLoc : OpRewritePattern<UnrealizedConversionCastOp> {
    using OpRewritePattern::OpRewritePattern;

    LogicalResult matchAndRewrite(UnrealizedConversionCastOp op, PatternRewriter& rewriter) const override
    {
        if (op->getNumOperands() != 1)
            return failure();
        return acceptOperandLoc(rewriter, &op->getOpOperand(0));
    }
};

struct ReconcileTensorCast : OpRewritePattern<tensor::CastOp> {
    using OpRewritePattern::OpRewritePattern;

    LogicalResult matchAndRewrite(tensor::CastOp op, PatternRewriter& rewriter) const override
    {
        Value origin = op.getOperand();
        while (auto castOp = origin.getDefiningOp<tensor::CastOp>())
            origin = castOp.getOperand();
        if (origin == op.getOperand())
            return failure();
        if (origin.getType() == op.getType())
            rewriter.replaceOp(op, origin);
        else
            rewriter.replaceOpWithNewOp<tensor::CastOp>(op, op.getType(), origin);
        return success();
    }
};

void populateCommon(RewritePatternSet& patterns, PatternBenefit benefit = 1)
{
    auto* context = patterns.getContext();
    patterns.add<
        AcceptCopyLoc, AcceptSetValueLoc, AcceptDumpTensorLoc, AcceptForLoc, AcceptIfLoc, AcceptCVStrategyLoc,
        AcceptInlineLoc, AcceptUnrealizedConversionCastLoc, ReconcileTensorCast>(context, benefit);
}

void populateFirstStage(RewritePatternSet& patterns)
{
    auto* context = patterns.getContext();
    populateCommon(patterns);
    patterns.add<
        AcceptLoadLoc, AcceptEmptyLoc, AcceptStoreLoc, AcceptCastLoc, AcceptReluLoc, AcceptReshapeLoc,
        AcceptTransposeLoc, AcceptBindScaleArg1Loc, AcceptBindScaleArg2Loc>(context);
}

void populateSecondStage(RewritePatternSet& patterns)
{
    enum : unsigned { LowBenefit = 1, HighBenefit = 10 };
    auto* context = patterns.getContext();
    populateCommon(patterns, LowBenefit);
    patterns.add<RequireSameLoc<LoadOp, tensor::EmptyOp>>(context, LocRange{}, TL::UB, LowBenefit)
        .add<RequireSameLoc<StoreOp>>(context, LocRange{TL::UB, TL::L0C}, TL::UB, LowBenefit)
        .add<RequireSameLoc<CastOp, ReluOp>>(context, LocRange{TL::UB, TL::L0C}, TL::UB, HighBenefit)
        .add<RequireSameLoc<tensor::ConcatOp>>(context, LocRange{TL::UB, TL::L0C}, TL::UB, HighBenefit)
        .add<RequireSameLoc<ReshapeOp>>(context, LocRange{}, TL::UB, HighBenefit)
        .add<RequireSameLoc<InsertSliceOp>>(context, LocRange{TL::UB}, TL::UB, HighBenefit)
        .add<RequireSameLoc<TransposeOp>>(context, LocRange{TL::UB, TL::L1, TL::L0A, TL::L0B}, TL::UB, HighBenefit);
}

struct ResolveAutoLocationPass : public asctile::impl::ResolveAutoLocationBase<ResolveAutoLocationPass> {
    void runOnOperation() override
    {
        func::FuncOp funcOp = getOperation();
        MLIRContext* context = &getContext();
        for (auto populate : {populateFirstStage, populateSecondStage}) {
            RewritePatternSet patterns(context);
            populate(patterns);
            if (ascir::applyPatternsAndFoldGreedily(funcOp, std::move(patterns)).failed()) {
                signalPassFailure();
                return;
            }
        }
    }
};

} // namespace

std::unique_ptr<Pass> mlir::asctile::createResolveAutoLocationPass()
{
    return std::make_unique<ResolveAutoLocationPass>();
}
