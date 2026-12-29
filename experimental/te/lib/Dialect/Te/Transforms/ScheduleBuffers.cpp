/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Schedule while TE views, routes and read/write effects are still available.
// All indices below refer to issued actions, not source statements.
#include "ascir/Dialect/EmitAsc/IR/EmitAsc.h"
#include "ascir/Support/MLIRCompat.h"
#include "te/Dialect/Te/IR/TeRouteTable.h"
#include "te/Dialect/Te/Transforms/BufferSchedule.h"
#include "te/Dialect/Te/Transforms/Passes.h"
#include "te/Dialect/Te/Utils/FrameLayout.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/STLExtras.h"

#include <array>
#include <limits>
#include <optional>

namespace mlir::te {
#define GEN_PASS_DEF_TESCHEDULEBUFFERS
#include "te/Dialect/Te/Transforms/Passes.h.inc"
} // namespace mlir::te

using namespace mlir;
using namespace mlir::te;

namespace {

enum Pipe : unsigned { Load, Stage, Matrix, Fix, Vector, Store, Count };
constexpr StringLiteral names[] = {"PIPE_MTE2", "PIPE_MTE1", "PIPE_M", "PIPE_FIX", "PIPE_V", "PIPE_MTE3"};
constexpr int64_t limit = std::numeric_limits<int32_t>::max();

// Unknown local extents alias the whole address space. Global allocations alias
// by default, even when different SSA slice expressions describe them.
struct Access {
    AddressSpace space;
    bool write;
    Value root;
    int64_t begin = 0;
    int64_t end = limit;

    bool overlaps(const Access& other) const
    {
        if (space != other.space)
            return false;
        if (space == AddressSpace::GM)
            return !root || !other.root || root == other.root;
        return begin < other.end && other.begin < end;
    }
};

bool leaves(IntTupleAttr tuple, SmallVectorImpl<int64_t>& out)
{
    if (auto leaf = dyn_cast<IntAttr>(tuple.getValue())) {
        if (!leaf.getStaticFlag())
            return false;
        out.push_back(leaf.getValue());
        return true;
    }
    for (auto child : cast<ArrayAttr>(tuple.getValue()))
        if (!leaves(cast<IntTupleAttr>(child), out))
            return false;
    return true;
}

Access footprint(Value v, bool write, bool noalias)
{
    auto type = cast<te::TensorType>(v.getType());
    Access unknown{type.getEngine().getValue(), write};
    if (unknown.space == AddressSpace::GM) {
        if (!noalias)
            return unknown;
        while (auto slice = v.getDefiningOp<SliceOp>())
            v = slice.getSrc();
        if (auto tensor = v.getDefiningOp<MakeTensorOp>()) {
            auto ptr = tensor.getPtr().getDefiningOp<MakePointerOp>();
            if (ptr && !ptr.getArgs().empty()) {
                auto arg = dyn_cast<BlockArgument>(ptr.getArgs().front());
                if (arg && isa<func::FuncOp>(arg.getOwner()->getParentOp()))
                    unknown.root = arg;
            }
        }
        return unknown;
    }
    auto tensor = v.getDefiningOp<MakeTensorOp>();
    if (!tensor || !type.getElemTy().isIntOrFloat())
        return unknown;
    auto ptr = tensor.getPtr().getDefiningOp<MakeLocalPointerOp>();
    if (!ptr || ptr.getArgs().size() != 1)
        return unknown;
    auto offset = getConstantIntValue(ptr.getArgs().front());
    if (!offset || *offset < 0 || *offset >= limit)
        return unknown;
    LayoutAttr layout = type.getLayout();
    if (auto frame = tensor.getLayout().getDefiningOp<MakeFrameLayoutOp>()) {
        if (frame.getDims().size() != 2)
            return unknown;
        auto m = getConstantIntValue(frame.getDims()[0]);
        auto n = getConstantIntValue(frame.getDims()[1]);
        if (!m || !n || *m < 1 || *n < 1 || *m > limit / *n)
            return unknown;
        layout = materializeFrameLayout(v.getContext(), layout.getPattern().getValue(), *m, *n, layout.getTrait());
    }
    SmallVector<int64_t> shape, stride;
    if (!leaves(layout.getShape(), shape) || !leaves(layout.getStride(), stride) || shape.size() != stride.size() ||
        shape.empty())
        return unknown;
    int64_t span = 1;
    for (auto [n, step] : llvm::zip(shape, stride)) {
        if (n <= 0 || step < 0 || (step && n - 1 > (limit - span) / step))
            return unknown;
        span += (n - 1) * step;
    }
    int64_t bits = type.getElemTy().getIntOrFloatBitWidth();
    if (!bits || bits % 8 || span > (limit - *offset - 31) / (bits / 8))
        return unknown;
    // Round out to DMA granularity, including the last incomplete line.
    return {unknown.space, write, {}, *offset / 32 * 32, (*offset + span * (bits / 8) + 31) / 32 * 32};
}

struct Action {
    Operation* op;
    Pipe pipe;
    SmallVector<Access, 4> accesses;

    bool conflicts(const Action& other) const
    {
        for (const Access& a : accesses)
            for (const Access& b : other.accesses)
                if ((a.write || b.write) && a.overlaps(b))
                    return true;
        return false;
    }

    bool fill() const
    {
        return pipe == Load && op->getNumOperands() == 3 && accesses.front().space != AddressSpace::GM &&
               accesses[1].space == AddressSpace::GM;
    }
};

LogicalResult classify(Action& action, bool noalias)
{
    Operation* op = action.op;
    auto record = [&](Value v, bool write) { action.accesses.push_back(footprint(v, write, noalias)); };
    if (auto copy = dyn_cast<CopyOp>(op)) {
        auto atom = cast<CopyAtomType>(copy.getAtom().getType());
        const auto* route = lookupCopyRoute(atom.getArch().getValue(), atom.getTrait().getKind().getValue());
        if (!route || !copy.getQuant().empty())
            return op->emitError("automatic scheduling requires an ordinary whole-tensor copy");
        switch (atom.getArch().getValue()) {
            case CopyArch::GM2L1:
            case CopyArch::GM2UB:
            case CopyArch::L12L0A:
            case CopyArch::L12L0B:
            case CopyArch::L0C2GM:
            case CopyArch::UB2GM:
                break;
            default:
                return op->emitError("unmodelled transfer route in automatic scheduling");
        }
        switch (route->resource) {
            case TokenResource::MTE2:
                action.pipe = Load;
                break;
            case TokenResource::MTE1:
                action.pipe = Stage;
                break;
            case TokenResource::MTE3:
                action.pipe = Store;
                break;
            case TokenResource::FIX:
                action.pipe = Fix;
                break;
            default:
                return op->emitError("unknown transfer pipe");
        }
        record(copy.getDst(), true);
        record(copy.getSrc(), false);
        return success();
    }
    if (auto mma = dyn_cast<MmadOp>(op)) {
        action.pipe = Matrix;
        // Treat the accumulator as read/write even for an initializing product.
        record(mma.getC(), true);
        record(mma.getC(), false);
        record(mma.getA(), false);
        record(mma.getB(), false);
        if (mma.getBias())
            record(mma.getBias(), false);
        return success();
    }
    // Vector operations declare effects through ODS. No list of mathematical
    // operators is needed, including operations with multiple destinations.
    auto iface = dyn_cast<MemoryEffectOpInterface>(op);
    if (!iface || op->getName().getDialectNamespace() != "te" || op->getNumResults())
        return op->emitError(
            "automatic scheduling cannot mix unknown actions, async tokens or explicit synchronization");
    SmallVector<MemoryEffects::EffectInstance> effects;
    iface.getEffects(effects);
    for (const auto& effect : effects) {
        Value v = effect.getValue();
        if (!v || !isa<te::TensorType>(v.getType()) ||
            cast<te::TensorType>(v.getType()).getEngine().getValue() != AddressSpace::UB ||
            !isa<MemoryEffects::Read, MemoryEffects::Write>(effect.getEffect()))
            return op->emitError("expected a typed UB read/write effect");
        record(v, isa<MemoryEffects::Write>(effect.getEffect()));
    }
    if (action.accesses.empty())
        return op->emitError("missing memory effects");
    action.pipe = Vector;
    return success();
}

// A repeated load can survive any number of readers. Either a source write
// or a clobber of even part of the destination kills the reaching definition.
bool invalidates(const Action& fill, const Action& other)
{
    return llvm::any_of(other.accesses, [&](const Access& a) {
        return a.write && (a.overlaps(fill.accesses[0]) || a.overlaps(fill.accesses[1]));
    });
}

void reuseFills(SmallVectorImpl<Action>& actions)
{
    for (unsigned i = 0; i < actions.size(); ++i) {
        if (!actions[i].fill())
            continue;
        for (unsigned j = i; j > 0; --j) {
            const auto& previous = actions[j - 1];
            if (previous.fill() && llvm::equal(actions[i].op->getOperands(), previous.op->getOperands())) {
                actions[i].op->erase();
                actions.erase(actions.begin() + i);
                --i;
                break;
            }
            if (invalidates(actions[i], previous))
                break;
        }
    }
}

// A nonempty, straight-line loop may have a loop-invariant GM input. Require
// dominance of all operands and exclude any aliasing writes over the whole loop.
void liftFills(SmallVectorImpl<Action>& actions, scf::ForOp loop)
{
    auto lo = getConstantIntValue(loop.getLowerBound());
    auto hi = getConstantIntValue(loop.getUpperBound());
    auto step = getConstantIntValue(loop.getStep());
    if (!lo || !hi || !step || *lo >= *hi || *step <= 0)
        return;
    auto canLift = [&](const Action& candidate) {
        if (!candidate.fill() ||
            !llvm::all_of(candidate.op->getOperands(), [&](Value v) { return loop.isDefinedOutsideOfLoop(v); }))
            return false;
        for (const auto& a : actions) {
            if (a.op == candidate.op)
                continue;
            if (invalidates(candidate, a) || (a.op->isBeforeInBlock(candidate.op) && candidate.conflicts(a)))
                return false;
        }
        return true;
    };
    SmallVector<Operation*> lifted;
    for (const auto& candidate : actions)
        if (canLift(candidate))
            lifted.push_back(candidate.op);
    for (auto* op : lifted)
        op->moveBefore(loop);
    llvm::erase_if(actions, [&](const Action& a) { return llvm::is_contained(lifted, a.op); });
}

// Interleave independent tiles. Move only DMA reads, never crossing their SSA
// definitions, another load on that pipe, or any RAW, WAR or WAW edge.
void interleave(SmallVectorImpl<Action>& actions)
{
    for (unsigned i = 1; i < actions.size(); ++i) {
        if (!actions[i].fill())
            continue;
        unsigned j = i;
        while (j) {
            const auto& prev = actions[j - 1];
            if (prev.pipe == Load || prev.conflicts(actions[i]))
                break;
            if (llvm::any_of(actions[i].op->getOperands(), [&](Value v) {
                    Operation* def = v.getDefiningOp();
                    return def && def->getBlock() == prev.op->getBlock() && !def->isBeforeInBlock(prev.op);
                }))
                break;
            --j;
        }
        if (i != j) {
            actions[i].op->moveBefore(actions[j].op);
            std::rotate(actions.begin() + j, actions.begin() + i, actions.begin() + i + 1);
        }
    }
}

void fenceAfter(Operation* op)
{
    OpBuilder b(op);
    b.setInsertionPointAfter(op);
    auto loc = op->getLoc();
    auto type = emitc::OpaqueType::get(b.getContext(), "pipe_t");
    auto attr = emitc::OpaqueAttr::get(b.getContext(), "pipe_t::PIPE_ALL");
    auto selector = ascir::createOp<emitc::ConstantOp>(b, loc, type, attr);
    ascir::createOp<emitasc::CallOpaqueOp>(b, loc, TypeRange{}, "sync_pipe", ArrayAttr(), ValueRange{selector});
}

void issue(Operation* op, bool notify, Pipe from, Pipe to, unsigned id)
{
    OpBuilder b(op);
    if (notify)
        b.setInsertionPointAfter(op);
    auto loc = op->getLoc();
    auto index = ascir::createOp<arith::ConstantIntOp>(b, loc, id, 32);
    const auto name = (Twine("PyAscTeEvent") + (notify ? "Notify" : "Wait") + "<pipe_t::" + names[from] +
                       ", pipe_t::" + names[to] + ">")
                          .str();
    ascir::createOp<emitasc::CallOpaqueOp>(b, loc, TypeRange{}, name, ArrayAttr(), ValueRange{index});
}

// For each destination pipe, track the latest action known complete on every
// source pipe. A consumed event imports the producer's own dependencies.
// Reverse order chooses the last relevant reader for an overwrite.
LogicalResult synchronize(ArrayRef<Action> actions, bool sink)
{
    using Clock = std::array<unsigned, Count>;
    std::array<Clock, Count> known{};
    SmallVector<Clock> history;
    struct Edge {
        unsigned producer, consumer;
        Pipe to;
    };
    SmallVector<Edge> edges;
    for (unsigned j = 0; j < actions.size(); ++j) {
        const Action& cur = actions[j];
        auto& clock = known[cur.pipe];
        for (unsigned k = j; k > 0; --k) {
            const Action& prev = actions[k - 1];
            if (clock[prev.pipe] >= k || !prev.conflicts(cur))
                continue;
            edges.push_back({k - 1, sink ? j : k, cur.pipe});
            for (unsigned p = 0; p < Count; ++p)
                clock[p] = std::max(clock[p], history[k - 1][p]);
        }
        clock[cur.pipe] = j + 1;
        history.push_back(clock);
    }
    // Two IDs can be shared only after the earlier wait has issued. Events
    // on different ordered pipe pairs have separate hardware namespaces.
    llvm::stable_sort(edges, [](const Edge& a, const Edge& b) { return a.producer < b.producer; });
    unsigned busy[Count][Count][8] = {};
    for (auto e : edges) {
        const auto& a = actions[e.producer];
        const auto& b = actions[e.consumer];
        // Eager waits target the consumer's pipe even when issued earlier.
        Pipe to = e.to;
        unsigned id = 0;
        while (id < 8 && busy[a.pipe][to][id] > e.producer)
            ++id;
        if (id == 8)
            return a.op->emitError("more than eight concurrent events for this pipeline pair");
        busy[a.pipe][to][id] = e.consumer;
        issue(a.op, true, a.pipe, to, id);
        issue(b.op, false, a.pipe, to, id);
    }
    return success();
}

bool transparent(Operation* op)
{
    if (auto call = dyn_cast<emitasc::CallOpaqueOp>(op))
        return call.getCallee() == "PyAscTeBlockIdx" || call.getCallee() == "asc::te::get_sub_block_id" ||
               call.getCallee() == "asc::te::get_block_idx" || call.getCallee() == "init_soc_state";
    StringRef dialect = op->getName().getDialectNamespace();
    return (dialect == "arith" || dialect == "te" || dialect == "index") && isMemoryEffectFree(op);
}

// Strip-mine a provably single-job loop. No live-in or live-out UB state is
// permitted. Every independently renamed view must be a full, dense tile.
// The prefetch scheduler and lifetime analysis see ordinary SSA actions after
// cloning. A failed proof leaves the original loop intact.
void pairJobs(scf::ForOp loop)
{
    auto fn = loop->getParentOfType<func::FuncOp>();
    if (!fn || loop->getParentOp() != fn.getOperation() || !loop.getInitArgs().empty() ||
        !loop.getInductionVar().getType().isIndex() || !llvm::hasSingleElement(fn.getBody()))
        return;
    for (Operation& op : fn.getBody().front().without_terminator())
        if (&op != loop.getOperation() && (op.getNumRegions() || !transparent(&op)))
            return;
    auto lo = getConstantIntValue(loop.getLowerBound());
    auto hi = getConstantIntValue(loop.getUpperBound());
    auto step = getConstantIntValue(loop.getStep());
    if (!lo || !hi || !step || *lo < 0 || *hi <= *lo || *hi >= limit || *step != 1 || (*hi - *lo) % 2)
        return;

    SmallVector<Value> views;
    SmallVector<Access> bounds;
    SmallVector<Operation*> actions, descriptors;
    SmallVector<Access> sources;
    std::optional<Access> store;
    int64_t high = 0;
    for (Operation& op : loop.getBody()->without_terminator()) {
        if (op.getNumRegions())
            return;
        if (transparent(&op)) {
            if (!isMemoryEffectFree(&op))
                return;
            descriptors.push_back(&op);
            continue;
        }
        auto copy = dyn_cast<CopyOp>(op);
        if (copy) {
            if (!copy.getQuant().empty())
                return;
            auto arch = cast<CopyAtomType>(copy.getAtom().getType()).getArch().getValue();
            if (arch == CopyArch::GM2UB)
                sources.push_back(footprint(copy.getSrc(), false, true));
            else if (arch == CopyArch::UB2GM && !store)
                store = footprint(copy.getDst(), true, true);
            else
                return;
        } else if (!isa<AddOp, SubOp, MulOp, DivOp, MinOp, MaxOp, NegOp, ReluOp, ExpOp, LnOp, AbsOp>(op)) {
            // Only total writes. A masked write may require the old value.
            return;
        }
        actions.push_back(&op);
        for (Value v : op.getOperands()) {
            auto ty = dyn_cast<te::TensorType>(v.getType());
            if (!ty || ty.getEngine().getValue() == AddressSpace::GM || llvm::is_contained(views, v))
                continue;
            auto tensor = v.getDefiningOp<MakeTensorOp>();
            if (!tensor || !loop.isDefinedOutsideOfLoop(v) || ty.getEngine().getValue() != AddressSpace::UB ||
                ty.getLayout().getPattern().getValue() != LayoutPattern::ND_EXT ||
                !tensor.getLayout().getDefiningOp<MakeFrameLayoutOp>())
                return;
            // The first occurrence must define all bytes, without reading them.
            if (copy) {
                if (copy.getDst() != v)
                    return;
            } else if (op.getOperand(0) != v || llvm::is_contained(op.getOperands().drop_front(), v)) {
                return;
            }
            Access area = footprint(v, true, true);
            auto ptr = tensor.getPtr().getDefiningOp<MakeLocalPointerOp>();
            if (area.end == limit || !ptr || !ptr.getArgs().front().getType().isInteger(32) ||
                getConstantIntValue(ptr.getArgs().front()) != area.begin ||
                llvm::any_of(bounds, [&](const Access& a) { return a.overlaps(area); }))
                return;
            bounds.push_back(area);
            high = std::max(high, area.end);
            views.push_back(v);
        }
    }
    if (!store || sources.empty() || high == 0 || high * 2 > 248 * 1024 ||
        llvm::any_of(sources, [&](const Access& a) { return store->overlaps(a); }))
        return;

    OpBuilder b(loop);
    Location loc = loop.getLoc();
    IRMapping mapping;
    for (auto [view, area] : llvm::zip(views, bounds)) {
        auto tensor = view.getDefiningOp<MakeTensorOp>();
        auto ptr = tensor.getPtr().getDefiningOp<MakeLocalPointerOp>();
        auto addr = ascir::createOp<arith::ConstantIntOp>(b, loc, area.begin + high, 32);
        Operation* nextPtr = b.clone(*ptr);
        nextPtr->setOperand(0, addr);
        Operation* next = b.clone(*tensor);
        next->setOperand(0, nextPtr->getResult(0));
        mapping.map(view, next->getResult(0));
    }
    loop.setStep(ascir::createOp<arith::ConstantIndexOp>(b, loc, 2));
    b.setInsertionPointToStart(loop.getBody());
    auto one = ascir::createOp<arith::ConstantIndexOp>(b, loc, 1);
    auto second = ascir::createOp<arith::AddIOp>(b, loc, loop.getInductionVar(), one);
    mapping.map(loop.getInductionVar(), second.getResult());
    // Actions do not produce SSA values. The address computations for the
    // second job can therefore precede all the first job's memory operations.
    for (Operation* descriptor : descriptors)
        b.clone(*descriptor, mapping);
    b.setInsertionPoint(loop.getBody()->getTerminator());
    for (Operation* action : actions)
        b.clone(*action, mapping);
}

struct TeScheduleBuffersPass : te::impl::TeScheduleBuffersBase<TeScheduleBuffersPass> {
    LogicalResult schedule(Block* block)
    {
        SmallVector<Action, 8> actions;
        auto stage = dyn_cast<MixedTileOp>(block->getParentOp());
        auto loop = dyn_cast<scf::ForOp>(block->getParentOp());
        bool leaf = llvm::none_of(*block, [](Operation& op) { return op.getNumRegions() != 0; });
        auto finish = [&](bool boundary) -> LogicalResult {
            if (actions.empty())
                return success();
            if (reuse) {
                reuseFills(actions);
                if (loop && leaf)
                    liftFills(actions, loop);
            }
            if (actions.empty())
                return success();
            if (prefetch)
                interleave(actions);
            if (serial) {
                for (const auto& action : actions)
                    fenceAfter(action.op);
            } else {
                if (failed(synchronize(actions, sink)))
                    return failure();
                // MixedPublish and MixedRelease already drain the issuing core.
                if (boundary && !stage)
                    fenceAfter(actions.back().op);
            }
            actions.clear();
            return success();
        };
        for (Operation& op : llvm::make_early_inc_range(*block)) {
            if (isa<scf::ForOp, scf::IfOp, MixedTileOp, PublishOp>(op) || op.hasTrait<OpTrait::IsTerminator>()) {
                if (failed(finish(true)))
                    return failure();
            } else if (!transparent(&op)) {
                Action action{&op, Load, {}};
                if (failed(classify(action, noalias)))
                    return failure();
                actions.push_back(std::move(action));
            }
        }
        return finish(true);
    }

    void runOnOperation() override
    {
        if (target != "3510" || (serial && (sink || reuse || handoff || prefetch || pair))) {
            getOperation().emitError("expected target=3510 and either serial or event scheduling");
            signalPassFailure();
            return;
        }
        if (ringPages) {
            if (!noalias || serial || handoff || prefetch) {
                getOperation().emitError("use a disjoint pipelined region with directed synchronization");
                signalPassFailure();
                return;
            }
            if (failed(schedulePipeline(getOperation(), {ringPages, sink, pair, reuse, shareFirst, shareSecond})))
                signalPassFailure();
            return;
        }
        if (shareFirst || shareSecond) {
            getOperation().emitError("RHS sharing requires a pipelined reduction");
            signalPassFailure();
            return;
        }
        if (pair && noalias)
            getOperation().walk([](scf::ForOp loop) { pairJobs(loop); });
        SmallVector<Block*> blocks;
        SmallVector<MixedTileOp> mixed;
        getOperation().walk<WalkOrder::PostOrder>([&](Block* block) {
            if (isa<func::FuncOp, MixedTileOp, scf::ForOp, scf::IfOp>(block->getParentOp()))
                blocks.push_back(block);
        });
        getOperation().walk([&](MixedTileOp stage) { mixed.push_back(stage); });
        for (auto* block : blocks)
            if (failed(schedule(block))) {
                signalPassFailure();
                return;
            }
        if (handoff && noalias && mixed.size() == 1)
            mixed.front()->setAttr("te.infer_handoff", UnitAttr::get(&getContext()));
    }
};
} // namespace

std::unique_ptr<Pass> mlir::te::createTeScheduleBuffersPass() { return std::make_unique<TeScheduleBuffersPass>(); }

std::pair<Operation*, Operation*> mlir::te::inferHandoff(MixedTileOp stage, Value slot)
{
    if (!stage->hasAttr("te.infer_handoff"))
        return {};
    const Access published = footprint(slot, true, false);
    SmallVector<Access> inputs;
    for (auto copy : stage.getCube().front().getOps<CopyOp>()) {
        if (cast<te::TensorType>(copy.getSrc().getType()).getEngine().getValue() == AddressSpace::GM)
            inputs.push_back(footprint(copy.getSrc(), false, true));
    }
    Operation* first = nullptr;
    Operation* last = nullptr;
    for (Operation& op : stage.getVector().front().without_terminator()) {
        if (isa<CopyAsyncOp, WaitOp, JoinOp>(op))
            return {};
        for (Value v : op.getOperands()) {
            if (!isa<te::TensorType>(v.getType()))
                continue;
            auto use = footprint(v, false, true);
            // A delayed GM store must not race the following Cube iteration.
            if (auto copy = dyn_cast<CopyOp>(op);
                copy && v == copy.getDst() && llvm::any_of(inputs, [&](const Access& a) { return a.overlaps(use); }))
                return {};
            if (published.overlaps(use)) {
                if (!first)
                    first = &op;
                last = &op;
            }
        }
    }
    return {first, last};
}
