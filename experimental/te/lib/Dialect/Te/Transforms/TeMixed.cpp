/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ascir/Dialect/Asc/IR/Asc.h"
#include "ascir/Support/MLIRCompat.h"
#include "ascir/Dialect/EmitAsc/IR/EmitAsc.h"
#include "te/Dialect/Te/IR/Te.h"
#include "te/Dialect/Te/IR/TeRouteTable.h"
#include "te/Dialect/Te/Transforms/BufferSchedule.h"
#include "te/Dialect/Te/Transforms/Passes.h"
#include "te/Dialect/Te/Utils/FrameLayout.h"
#include "te/Dialect/Te/Utils/LayoutAlgebra.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/EmitC/IR/EmitC.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <limits>

namespace mlir::te {
#define GEN_PASS_DEF_TELOWERMIXED
#include "te/Dialect/Te/Transforms/Passes.h.inc"
} // namespace mlir::te

using namespace mlir;
using namespace mlir::te;

namespace {
constexpr StringLiteral protocol = "cube_vector_epilogue_v1";

bool staticLeaves(IntTupleAttr attr, SmallVectorImpl<int64_t>& out)
{
    if (auto leaf = dyn_cast<IntAttr>(attr.getValue())) {
        if (!leaf.getStaticFlag())
            return false;
        out.push_back(leaf.getValue());
        return true;
    }
    for (Attribute child : cast<ArrayAttr>(attr.getValue()))
        if (!staticLeaves(cast<IntTupleAttr>(child), out))
            return false;
    return true;
}

LogicalResult resolveLocalTensor(Value value, LayoutAttr& layout, int64_t& offset, Operation* anchor)
{
    auto tensor = value.getDefiningOp<MakeTensorOp>();
    if (!tensor)
        return anchor->emitOpError("publish requires direct local tensor views");
    auto pointer = tensor.getPtr().getDefiningOp<MakeLocalPointerOp>();
    if (!pointer || pointer.getArgs().size() != 1)
        return anchor->emitOpError("publish requires a static local byte offset");
    auto constant = getConstantIntValue(pointer.getArgs()[0]);
    if (!constant || *constant < 0 || *constant > std::numeric_limits<int32_t>::max() || *constant % 32)
        return anchor->emitOpError("publish local byte offsets must fit nonnegative i32 and be 32-byte aligned");
    offset = *constant;
    layout = cast<te::TensorType>(value.getType()).getLayout();
    if (auto frame = tensor.getLayout().getDefiningOp<MakeFrameLayoutOp>()) {
        if (frame.getDims().size() != 2)
            return anchor->emitOpError("publish requires static two-dimensional frame dimensions");
        auto m = getConstantIntValue(frame.getDims()[0]);
        auto n = getConstantIntValue(frame.getDims()[1]);
        if (!m || !n || *m <= 0 || *n <= 0)
            return anchor->emitOpError("publish requires positive static frame dimensions");
        layout =
            materializeFrameLayout(anchor->getContext(), layout.getPattern().getValue(), *m, *n, layout.getTrait());
    }
    return success();
}

bool isND(LayoutAttr layout, int64_t rows, int64_t columns)
{
    auto pattern = layout.getPattern().getValue();
    if (pattern != LayoutPattern::ND && pattern != LayoutPattern::ND_EXT)
        return false;
    SmallVector<int64_t> shape, stride;
    if (!staticLeaves(layout.getShape(), shape) || !staticLeaves(layout.getStride(), stride) ||
        shape.size() != stride.size())
        return false;
    SmallVector<int64_t> denseShape, denseStride;
    for (auto [extent, step] : llvm::zip(shape, stride)) {
        if (extent == 1)
            continue;
        denseShape.push_back(extent);
        denseStride.push_back(step);
    }
    return denseShape == SmallVector<int64_t>{rows, columns} && denseStride == SmallVector<int64_t>{columns, 1};
}

LogicalResult checkPublish(PublishOp publish)
{
    auto dst = cast<te::TensorType>(publish.getDst().getType());
    auto src = cast<te::TensorType>(publish.getSrc().getType());
    if (!dst.getElemTy().isF32() || !src.getElemTy().isF32() || dst.getEngine().getValue() != AddressSpace::UB ||
        (src.getEngine().getValue() != AddressSpace::L0C && src.getEngine().getValue() != AddressSpace::L1))
        return publish.emitOpError("supports f32 L0C/L1 to f32 UB only");
    LayoutAttr dstLayout, srcLayout;
    int64_t dstOffset = 0, srcOffset = 0;
    if (failed(resolveLocalTensor(publish.getDst(), dstLayout, dstOffset, publish)) ||
        failed(resolveLocalTensor(publish.getSrc(), srcLayout, srcOffset, publish)))
        return failure();
    if (!isND(dstLayout, 16, 32))
        return publish.emitOpError("requires a dense row-major 16x32 UB destination per AIV");
    if (src.getEngine().getValue() == AddressSpace::L1) {
        if (!isND(srcLayout, 32, 32))
            return publish.emitOpError("requires a dense row-major 32x32 L1 source");
    } else {
        auto canonical = materializeFrameLayout(publish.getContext(), LayoutPattern::L0C, 32, 32, srcLayout.getTrait());
        if (srcLayout.getPattern().getValue() != LayoutPattern::L0C || srcLayout.getShape() != canonical.getShape() ||
            srcLayout.getStride() != canonical.getStride())
            return publish.emitOpError("requires a canonical 32x32 L0C source layout");
    }
    return success();
}

bool uniformScalar(Value value)
{
    if (getConstantIntValue(value))
        return true;
    if (auto argument = dyn_cast<BlockArgument>(value)) {
        Operation* owner = argument.getOwner()->getParentOp();
        if (isa<func::FuncOp>(owner))
            return true;
        return isa<scf::ForOp>(owner) && argument.getArgNumber() == 0;
    }
    auto* producer = value.getDefiningOp();
    return producer && producer->getName().getDialectNamespace() == "arith" &&
           llvm::all_of(producer->getOperands(), uniformScalar);
}

// ``asc::te::sync_pipe`` takes a ``pipe_t`` enumerator. The trace materializes
// one as an EmitC opaque constant, so the selector is a string constant rather
// than an MLIR enum value.
StringRef pipeSelector(Value value)
{
    auto constant = value.getDefiningOp<emitc::ConstantOp>();
    if (!constant)
        return {};
    auto type = dyn_cast<emitc::OpaqueType>(constant.getResult().getType());
    if (!type || type.getValue() != "pipe_t")
        return {};
    auto attr = dyn_cast<emitc::OpaqueAttr>(constant.getValue());
    return attr ? attr.getValue() : StringRef();
}

// Each participant may only fence the pipelines it actually issues work on.
// ``PIPE_ALL`` is the cross-pipeline fence that keeps a cross-pipeline
// dependency intact, so it stays legal on both sides; ``PIPE_S`` is never a
// sync_pipe selector, and a same-pipeline fence (V on AIC, FIX on AIV) would
// name a pipeline the participant does not run.
bool allowedPipeSelector(StringRef selector, bool cube)
{
    static constexpr StringLiteral cubeSelectors[] = {
        "pipe_t::PIPE_ALL", "pipe_t::PIPE_FIX", "pipe_t::PIPE_M", "pipe_t::PIPE_MTE1", "pipe_t::PIPE_MTE2"};
    static constexpr StringLiteral vectorSelectors[] = {
        "pipe_t::PIPE_ALL", "pipe_t::PIPE_MTE2", "pipe_t::PIPE_MTE3", "pipe_t::PIPE_V"};
    ArrayRef<StringLiteral> selectors = cube ? ArrayRef<StringLiteral>(cubeSelectors) : vectorSelectors;
    return llvm::is_contained(selectors, selector);
}

// A ``sync_pipe`` call of the exact shape the trace emits: no template
// arguments, no result, one selector operand. The selector itself is checked
// against the participant that owns the call.
bool isSyncPipeCall(Operation* op)
{
    auto call = dyn_cast<emitasc::CallOpaqueOp>(op);
    return call && call.getCallee() == "sync_pipe" && !call.getTemplateArgs() && call->getNumResults() == 0 &&
           call->getNumOperands() == 1;
}

struct EventCall {
    emitasc::CallOpaqueOp call;
    StringRef source;
    StringRef destination;
};

bool supportedEventPair(StringRef source, StringRef destination)
{
    if (source == "PIPE_S")
        return llvm::is_contained(ArrayRef<StringLiteral>{"PIPE_MTE2", "PIPE_MTE3", "PIPE_FIX", "PIPE_V"}, destination);
    if (source == "PIPE_M")
        return llvm::is_contained(ArrayRef<StringLiteral>{"PIPE_MTE1", "PIPE_MTE2", "PIPE_FIX"}, destination);
    if (source == "PIPE_MTE1")
        return llvm::is_contained(ArrayRef<StringLiteral>{"PIPE_M", "PIPE_MTE2", "PIPE_MTE3", "PIPE_FIX"}, destination);
    if (source == "PIPE_MTE2")
        return llvm::is_contained(
            ArrayRef<StringLiteral>{"PIPE_S", "PIPE_M", "PIPE_MTE1", "PIPE_MTE3", "PIPE_FIX", "PIPE_V"}, destination);
    if (source == "PIPE_MTE3")
        return llvm::is_contained(
            ArrayRef<StringLiteral>{"PIPE_S", "PIPE_MTE1", "PIPE_MTE2", "PIPE_FIX", "PIPE_V"}, destination);
    if (source == "PIPE_FIX")
        return llvm::is_contained(
            ArrayRef<StringLiteral>{"PIPE_S", "PIPE_M", "PIPE_MTE1", "PIPE_MTE2", "PIPE_MTE3"}, destination);
    if (source == "PIPE_V")
        return llvm::is_contained(ArrayRef<StringLiteral>{"PIPE_S", "PIPE_MTE2", "PIPE_MTE3"}, destination);
    return false;
}

std::optional<EventCall> parseEventCall(Operation* op)
{
    auto call = dyn_cast<emitasc::CallOpaqueOp>(op);
    if (!call || call.getTemplateArgs() || call->getNumResults() != 0 || call->getNumOperands() != 1)
        return std::nullopt;
    StringRef callee = call.getCallee();
    StringRef prefix;
    static constexpr StringLiteral prefixes[] = {"PyAscTeEventNotify<", "PyAscTeEventWait<"};
    for (StringLiteral candidate : prefixes) {
        if (callee.starts_with(candidate)) {
            prefix = candidate;
            break;
        }
    }
    if (prefix.empty() || !callee.ends_with(">"))
        return std::nullopt;
    StringRef args = callee.drop_front(prefix.size()).drop_back();
    auto pair = args.split(", ");
    if (pair.second.empty() || !pair.first.starts_with("pipe_t::") || !pair.second.starts_with("pipe_t::"))
        return std::nullopt;
    return EventCall{call, pair.first.drop_front(8), pair.second.drop_front(8)};
}

bool eventPipeParticipant(StringRef pipe, bool cube)
{
    if (cube)
        return llvm::is_contained(
            ArrayRef<StringLiteral>{"PIPE_S", "PIPE_M", "PIPE_MTE1", "PIPE_MTE2", "PIPE_MTE3", "PIPE_FIX"}, pipe);
    return llvm::is_contained(ArrayRef<StringLiteral>{"PIPE_S", "PIPE_V", "PIPE_MTE2", "PIPE_MTE3"}, pipe);
}

// Native replacement for ``GetSubBlockIdx``; reads a special register and is
// therefore only exposed to the AIV consumers.
bool isSubBlockIdCall(Operation* op)
{
    auto call = dyn_cast<emitasc::CallOpaqueOp>(op);
    return call && call.getCallee() == "asc::te::get_sub_block_id" && !call.getTemplateArgs() &&
           call->getNumOperands() == 0 && call->getNumResults() == 1 && call->getResult(0).getType().isInteger(64);
}

LogicalResult checkPipeSelector(Operation* op, Value selector, StringRef required, bool cube)
{
    StringRef value = pipeSelector(selector);
    if (value.empty())
        return op->emitOpError("only a pipe_t selector for asc::te::sync_pipe is supported in a MIX region");
    if (!allowedPipeSelector(value, cube))
        return op->emitOpError() << "pipe selector " << value << " is not valid in the " << required
                                 << " MIX participant";
    return success();
}

LogicalResult checkRegion(Region& region, bool cube)
{
    StringRef required = cube ? "AIC" : "AIV";
    for (Operation& op : region.front().without_terminator()) {
        if (op.getNumRegions())
            return op.emitOpError("MIX participant regions cannot contain nested loops, conditionals, or stages");
        if (isa<PublishOp>(op)) {
            if (!cube)
                return op.emitOpError("publish is only valid in the cube participant");
            continue;
        }
        if (isa<CopyOp, CopyAsyncOp>(op)) {
            auto atom = cast<CopyAtomType>(op.getOperand(0).getType());
            auto route = lookupCopyRoute(atom.getArch().getValue(), atom.getTrait().getKind().getValue());
            if (!route || route->issueDomain != required ||
                !llvm::is_contained(route->domainTargets, StringRef("3510")))
                return op.emitOpError("copy issue domain does not match the MIX participant");
            if ((cube && (route->dstEngine == AddressSpace::UB || route->srcEngine == AddressSpace::L0C)) ||
                (!cube && route->dstEngine == AddressSpace::L1))
                return op.emitOpError("cross-core copies and L0C drains must use the stage publish protocol");
            continue;
        }
        if (isa<MmadOp, MmadAsyncOp>(op)) {
            if (!cube)
                return op.emitOpError("mmad requires the cube participant");
            continue;
        }
        if (isa<AddOp, MulOp, SubOp, DivOp, MaxOp, MinOp>(op)) {
            if (cube)
                return op.emitOpError("vector arithmetic requires the vector participant");
            continue;
        }
        if (isa<WaitOp, JoinOp>(op)) {
            for (Value token : op.getOperands()) {
                auto resource = cast<AsyncTokenType>(token.getType()).getResource().getValue();
                bool legal = cube ? (resource == TokenResource::CUBE || resource == TokenResource::FIX ||
                                     resource == TokenResource::MTE1 || resource == TokenResource::MTE2) :
                                    (resource == TokenResource::V || resource == TokenResource::MTE2 ||
                                     resource == TokenResource::MTE3);
                if (!legal)
                    return op.emitOpError("completion token resource does not match the MIX participant");
            }
            continue;
        }
        if (auto event = parseEventCall(&op)) {
            if (!supportedEventPair(event->source, event->destination))
                return op.emitOpError("source/destination pair is not a legal dav-3510 pipeline event");
            if (!eventPipeParticipant(event->source, cube) || !eventPipeParticipant(event->destination, cube))
                return op.emitOpError("pipeline event does not match the " + required + " MIX participant");
            continue;
        }
        if (isa<emitc::ConstantOp>(op)) {
            if (op.getNumResults() != 1)
                return op.emitOpError("only a pipe_t selector for asc::te::sync_pipe is supported in a MIX region");
            if (failed(checkPipeSelector(&op, op.getResult(0), required, cube)))
                return failure();
            continue;
        }
        if (isSyncPipeCall(&op)) {
            // The fence only exists to carry a dependency into this
            // participant's own pipelines (or to fence them all), so the
            // selector is validated against the participant, not globally.
            if (failed(checkPipeSelector(&op, op.getOperand(0), required, cube)))
                return failure();
            continue;
        }
        if (isSubBlockIdCall(&op)) {
            if (cube)
                return op.emitOpError("sub-block index is only exposed to the AIV consumers");
            continue;
        }
        if ((op.getName().getDialectNamespace() == "te" || op.getName().getDialectNamespace() == "arith") &&
            isMemoryEffectFree(&op))
            continue;
        return op.emitOpError("operation is not supported inside the bounded MIX protocol");
    }
    return success();
}

LogicalResult checkStage(MixedTileOp stage)
{
    if (stage.getProtocol() != protocol || stage.getReadyFlag() < 0 || stage.getReadyFlag() > 15 ||
        stage.getReleaseFlag() < 0 || stage.getReleaseFlag() > 15 || stage.getAckFlag() < 0 ||
        stage.getAckFlag() > 15 || stage.getReadyFlag() == stage.getReleaseFlag() ||
        stage.getReadyFlag() == stage.getAckFlag() || stage.getReleaseFlag() == stage.getAckFlag())
        return stage.emitOpError("requires cube_vector_epilogue_v1 and distinct ready/release/ack flags in [0, 15]");
    for (Operation* parent = stage->getParentOp(); parent && !isa<ModuleOp>(parent); parent = parent->getParentOp()) {
        if (auto loop = dyn_cast<scf::ForOp>(parent)) {
            if (!loop.getInitArgs().empty() || !uniformScalar(loop.getLowerBound()) ||
                !uniformScalar(loop.getUpperBound()) || !uniformScalar(loop.getStep()))
                return stage.emitOpError("outer MIX loops must have uniform scalar bounds and no iter_args");
        } else if (!isa<func::FuncOp>(parent)) {
            return stage.emitOpError("MIX stages must execute uniformly in a function or uniform scf.for");
        }
    }
    if (!llvm::hasSingleElement(stage.getCube()) || !llvm::hasSingleElement(stage.getVector()) ||
        stage.getCube().front().empty() || stage.getVector().front().empty() ||
        !isa<te::YieldOp>(stage.getCube().front().back()) || !isa<te::YieldOp>(stage.getVector().front().back()))
        return stage.emitOpError("both MIX regions require one block ending in te.yield");
    if (stage.getCube().front().getNumArguments() || stage.getVector().front().getNumArguments())
        return stage.emitOpError("MIX participant regions cannot have block arguments");
    PublishOp publish;
    for (Operation& op : stage.getCube().front().without_terminator()) {
        if (auto next = dyn_cast<PublishOp>(op)) {
            if (publish)
                return stage.emitOpError("requires exactly one publish");
            publish = next;
        }
    }
    if (!publish || publish->getNextNode() != &stage.getCube().front().back())
        return stage.emitOpError("cube participant must end with exactly one publish");
    if (failed(checkPublish(publish)) || failed(checkRegion(stage.getCube(), true)) ||
        failed(checkRegion(stage.getVector(), false)))
        return failure();
    return success();
}

Operation* guard(OpBuilder& builder, Location loc, StringRef name)
{
    OperationState state(loc, name);
    state.addRegion();
    Operation* op = builder.create(state);
    op->getRegion(0).push_back(new Block());
    return op;
}

void call(OpBuilder& builder, Location loc, StringRef name, ArrayRef<uint64_t> flags, ValueRange operands = {})
{
    SmallVector<Attribute> attrs;
    for (uint64_t flag : flags)
        attrs.push_back(builder.getI64IntegerAttr(static_cast<int64_t>(flag)));
    auto args = builder.getArrayAttr(attrs);
    ascir::createOp<emitasc::CallOpaqueOp>(builder, loc, TypeRange{}, name, args, operands);
}

void terminate(OpBuilder& builder, Location loc)
{
    OperationState state(loc, "ascendc.yield");
    builder.create(state);
}

void lowerStage(MixedTileOp stage)
{
    OpBuilder builder(stage);
    Location loc = stage.getLoc();
    Operation* cube = guard(builder, loc, "ascendc.if_aic");
    Block* cubeBlock = &cube->getRegion(0).front();
    auto publish = cast<PublishOp>(stage.getCube().front().getTerminator()->getPrevNode());
    Value dst = publish.getDst(), src = publish.getSrc();
    bool l0c = cast<te::TensorType>(src.getType()).getEngine().getValue() == AddressSpace::L0C;
    auto [first, last] = inferHandoff(stage, dst);
    publish.erase();
    stage.getCube().front().getTerminator()->erase();
    while (!stage.getCube().front().empty())
        stage.getCube().front().front().moveBefore(cubeBlock, cubeBlock->end());
    builder.setInsertionPointToEnd(cubeBlock);
    call(builder, loc, l0c ? "PyAscTeMixedPublishL0C" : "PyAscTeMixedPublishL1", {stage.getReadyFlag()}, {dst, src});
    terminate(builder, loc);

    builder.setInsertionPoint(stage);
    Operation* vector = guard(builder, loc, "ascendc.if_aiv");
    Block* vectorBlock = &vector->getRegion(0).front();
    builder.setInsertionPointToEnd(vectorBlock);
    if (!first)
        call(builder, loc, "PyAscTeMixedAcquire", {stage.getReadyFlag()});
    stage.getVector().front().getTerminator()->erase();
    while (!stage.getVector().front().empty())
        stage.getVector().front().front().moveBefore(vectorBlock, vectorBlock->end());
    builder.setInsertionPointToEnd(vectorBlock);
    if (first) {
        builder.setInsertionPoint(first);
        call(builder, loc, "PyAscTeMixedAcquire", {stage.getReadyFlag()});
        builder.setInsertionPointAfter(last);
    }
    call(builder, loc, "PyAscTeMixedRelease", {stage.getReleaseFlag(), stage.getAckFlag()});
    if (last) {
        bool tail = last->getNextNode() != &vectorBlock->back();
        builder.setInsertionPointToEnd(vectorBlock);
        // The suffix can overlap the next producer but may use local slots
        // again on the following iteration. Drain it before the backedge.
        if (tail) {
            auto type = emitc::OpaqueType::get(builder.getContext(), "pipe_t");
            auto attr = emitc::OpaqueAttr::get(builder.getContext(), "pipe_t::PIPE_ALL");
            auto selector = ascir::createOp<emitc::ConstantOp>(builder, loc, type, attr);
            ascir::createOp<emitasc::CallOpaqueOp>(
                builder, loc, TypeRange{}, "sync_pipe", ArrayAttr(), ValueRange{selector});
        }
    }
    terminate(builder, loc);

    builder.setInsertionPoint(stage);
    Operation* drain = guard(builder, loc, "ascendc.if_aic");
    builder.setInsertionPointToEnd(&drain->getRegion(0).front());
    call(builder, loc, "PyAscTeMixedDrain", {stage.getReleaseFlag(), stage.getAckFlag()});
    terminate(builder, loc);
    stage.erase();
}

struct TeLowerMixedPass : public mlir::te::impl::TeLowerMixedBase<TeLowerMixedPass> {
    void runOnOperation() override
    {
        if (failed(lowerPipeline(getOperation(), target))) {
            signalPassFailure();
            return;
        }
        SmallVector<MixedTileOp> stages;
        getOperation().walk([&](MixedTileOp stage) { stages.push_back(stage); });
        bool invalid = false;
        getOperation().walk([&](PublishOp op) {
            if (!op->getParentOfType<MixedTileOp>()) {
                op.emitOpError("publish must be owned by a MIX stage");
                invalid = true;
            }
        });
        if (invalid) {
            signalPassFailure();
            return;
        }
        if (stages.empty())
            return;
        getOperation().walk([&](Operation* op) {
            if (op->getParentOfType<MixedTileOp>())
                return;
            // ``sync_pipe`` is the native fence a cross-pipeline wait lowers to.
            // Outside a participant it would order an unguarded pipeline, which
            // the bounded protocol does not model, so it is rejected like any
            // other hardware action.
            if (isa<CopyOp, CopyAsyncOp, MmadOp, MmadAsyncOp, AddOp, MulOp, SubOp, DivOp, MaxOp, MinOp, WaitOp, JoinOp>(
                    op) ||
                isSyncPipeCall(op) || parseEventCall(op)) {
                op->emitOpError("hardware actions in a bounded MIX kernel must be inside participant regions");
                invalid = true;
            }
        });
        if (invalid) {
            signalPassFailure();
            return;
        }
        if (target != "3510") {
            getOperation().emitError("bounded MIX requires explicit target=3510");
            signalPassFailure();
            return;
        }
        for (MixedTileOp stage : stages)
            if (failed(checkStage(stage))) {
                signalPassFailure();
                return;
            }
        getOperation()->setAttr("asc.te_mixed_protocol", StringAttr::get(&getContext(), protocol));
        for (MixedTileOp stage : stages)
            lowerStage(stage);
    }
};
} // namespace

std::unique_ptr<Pass> mlir::te::createTeLowerMixedPass() { return std::make_unique<TeLowerMixedPass>(); }
