/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "te/Dialect/Te/Transforms/BufferSchedule.h"
#include "ascir/Dialect/Asc/IR/Asc.h"
#include "ascir/Dialect/EmitAsc/IR/EmitAsc.h"
#include "ascir/Support/MLIRCompat.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/EmitC/IR/EmitC.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Support/Format.h"

#include <array>
#include <cmath>
#include <optional>

using namespace mlir;
using namespace mlir::te;
namespace {

// An edge U -> V with distance d orders U[i] before V[i+d]. A nonpositive
// simple cycle stalls the FIFO streams. Subtract one from every edge after
// scaling all distances by N+1. Negative cycles now include zero-distance ones.
struct Dependences {
    struct Edge {
        int from, to, distance;
    };
    SmallVector<Edge> edges;
    bool progress(int n) const
    {
        std::array<int, 4> d{};
        for (int step = 0; step < n; ++step) {
            bool changed = false;
            for (auto [a, b, delta] : edges) {
                int cost = d[a] + (n + 1) * delta - 1;
                if (cost < d[b]) {
                    d[b] = cost;
                    changed = true;
                }
            }
            if (!changed)
                return true;
        }
        return false;
    }
};

struct Ring {
    int slots, width;
    int page(int job, int i) const { return ((job * width + i) % slots + slots) % slots; }
    int distance() const { return slots / width; }
    int wait(int count) const
    {
        // The return covers a worst-case full predecessor. A shorter job
        // must consume its credit as well, to preserve FIFO phase.
        for (int j = 0; j < count; ++j)
            for (int i = 0; i < width; ++i)
                if (page(0, j) == page(-distance(), i))
                    return j;
        return 0;
    }
};

enum class Life { Job, Row, Pair };
struct Fill {
    int base, width, event;
    Life life = Life::Job;
};

struct Plan {
    bool online = false, divide = false, causal = false, paired = false, sink = false;
    float scale = 1;
    Ring scores{3, 2}, weights{4, 2};
    int partials = 0, packs = 0, legal = 0;
    // Double-buffer all L1 fills. Event numbers are scoped by pipe pair.
    Fill lhs{0, 1, 4}, first{2, 2, 0}, second{10, 2, 2};
    int partialBase() const { return 32768 * scores.slots; }
    int packBase() const { return partialBase() + 32768 * partials; }
    int outBase() const { return packBase() + 33280 * packs; }
    int stateBase() const { return outBase() + 16384; }
    bool hasReturn() const { return online || divide; }
    int waitAt(int count) const { return sink ? scores.wait(count) : 0; }
    int returnDistance() const
    {
        // Online combine reads the previous partial too. The next possible
        // overwrite must therefore await the reader of two adjacent banks.
        return partials - (online ? 1 : 0);
    }
    bool permits(int f, int g) const
    {
        Dependences graph;
        graph.edges = {
            {0, 1, 0}, {1, 2, 0}, {0, 2, -f}, {2, 0, f + 1}, {1, 0, scores.distance()}, {2, 1, weights.distance()}};
        if (!hasReturn())
            return g == 0 && graph.progress(3);
        graph.edges.append({{2, 3, 0}, {1, 3, -g}, {3, 1, g + 1}, {3, 2, returnDistance()}});
        return graph.progress(4);
    }
    std::string contract() const
    {
        std::string text;
        llvm::raw_string_ostream s(text);
        s << "{\"broadcast\":" << int(!causal) << ",\"online\":" << int(online) << ",\"divide\":" << int(divide)
          << ",\"pair\":" << int(paired) << ",\"ring\":" << scores.slots << ",\"s\":" << scores.distance()
          << ",\"p\":" << weights.distance() << ",\"o\":" << returnDistance() << ",\"packs\":" << packs
          << ",\"ub\":" << stateBase() + 5 * 512 << ",\"wait\":[" << waitAt(1) << "," << waitAt(2) << "]"
          << ",\"life\":[" << int(lhs.life) << "," << int(first.life) << "," << int(second.life)
          << "],\"legal\":" << legal << "}";
        return text;
    }
};

bool window(Value v, bool half)
{
    auto t = dyn_cast<RankedTensorType>(v.getType());
    return t && t.getRank() == 2 && t.getDimSize(0) == 128 && t.getDimSize(1) == 128 &&
           (half ? t.getElementType().isBF16() : t.getElementType().isF32()) && v.hasOneUse();
}

// Match the SSA producer chain, including the distinction between recurrent
// and pointwise weights. No Python graph, kernel names or schedule strings.
LogicalResult infer(PipelineStoreOp root, PipelineOptions opt, Plan& p)
{
    auto fn = root->getParentOfType<func::FuncOp>();
    if (!fn || !llvm::hasSingleElement(fn.getBody()) || root->getParentOp() != fn || fn.getNumArguments() != 8 ||
        fn.getNumResults() || root.getDst() != fn.getArgument(3))
        return root.emitError("expected one top-level reduction with four buffers and four controls");
    for (int i = 0; i < 4; ++i) {
        auto mem = dyn_cast<MemRefType>(fn.getArgument(i).getType());
        if (!mem || mem.getRank() != 1 || mem.getMemorySpaceAsInt() != 22 || !mem.getElementType().isBF16() ||
            root->getOperand(2 + i) != fn.getArgument(4 + i))
            return root.emitError("expected ordered BF16 GM buffers and runtime pages, groups, f, g");
    }
    if (opt.pages != 3 && opt.pages != 4)
        return root.emitError("expected three or four score pages");
    Value r = root.getInput();
    if (auto div = r.getDefiningOp<TileDivideOp>()) {
        if (!window(r, false))
            return root.emitError("invalid output window");
        p.divide = true;
        r = div.getInput();
    }
    auto value = r.getDefiningOp<TileContractOp>();
    if (!value || !window(r, false) || value.getTransposeRhs())
        return root.emitError("expected a final contraction without transpose");
    auto rhs = value.getRhs().getDefiningOp<TileInputOp>();
    Value w = value.getLhs();
    if (!window(w, true) || !isa_and_nonnull<TileSoftmaxOp, TileSiluOp>(w.getDefiningOp()))
        return root.emitError("expected a BF16 weight producer");
    p.online = isa<TileSoftmaxOp>(w.getDefiningOp());
    r = w.getDefiningOp()->getOperand(0);
    if (auto mask = r.getDefiningOp<TileCausalOp>()) {
        if (!window(r, false))
            return root.emitError("invalid masked window");
        p.causal = true;
        r = mask.getInput();
    }
    if (auto scale = r.getDefiningOp<TileScaleOp>()) {
        p.scale = scale.getScale().convertToFloat();
        if (!window(r, false) || !std::isfinite(p.scale) || std::abs(p.scale) > 1.e6f)
            return root.emitError("invalid score scale or window");
        r = scale.getInput();
    }
    auto dot = r.getDefiningOp<TileContractOp>();
    if (!dot || !window(r, false) || !dot.getTransposeRhs())
        return root.emitError("expected the first contraction with transpose");
    auto x = dot.getLhs().getDefiningOp<TileInputOp>();
    auto y = dot.getRhs().getDefiningOp<TileInputOp>();
    if (!x || !y || !rhs || x.getShared() || y.getShared() == p.causal || rhs.getShared() != y.getShared() ||
        x.getSource() != fn.getArgument(0) || y.getSource() != fn.getArgument(1) ||
        rhs.getSource() != fn.getArgument(2) || !window(x.getResult(), true) || !window(y.getResult(), true) ||
        !window(rhs.getResult(), true))
        return root.emitError("expected matching right-operand domains and distinct input windows");
    if (p.online && (!p.causal || p.divide || opt.pair))
        return root.emitError("online state requires one unpaired causal reduction");
    if (!opt.pair && (opt.shareFirst || opt.shareSecond))
        return root.emitError("RHS reuse needs two adjacent readers");
    if (p.divide && !p.causal)
        return root.emitError("length scaling needs a causal reduction");
    // Require a closed component. Other effects (including manual waits)
    // must never be silently discarded by a fusion.
    for (Operation& op : fn.front().without_terminator()) {
        if (auto call = dyn_cast<emitasc::CallOpaqueOp>(op); call && call.getCallee() == "init_soc_state")
            continue;
        if (&op == root.getOperation())
            continue;
        if (!isa<TileInputOp, TileContractOp, TileCausalOp, TileScaleOp, TileSoftmaxOp, TileSiluOp, TileDivideOp>(op) ||
            !op.hasOneUse())
            return op.emitError("unaccounted operation in pipeline region");
    }
    p.scores.slots = opt.pages;
    p.sink = opt.sink;
    p.paired = opt.pair;
    if (opt.reuse)
        p.lhs.life = Life::Row;
    if (opt.shareFirst)
        p.first.life = Life::Pair;
    if (opt.shareSecond)
        p.second.life = Life::Pair;
    p.partials = p.online ? 2 : int(p.divide);
    p.packs = std::min(2, (248 * 1024 - 16384 - 5 * 512 - p.packBase()) / 33280);
    if (p.packs < 1)
        return root.emitError("pipeline exceeds available UB");
    for (int f = 0; f < 4; ++f)
        for (int g = 0; g < 4; ++g)
            if (p.permits(f, g))
                p.legal |= 1 << (4 * f + g);
    if (!p.legal)
        return root.emitError("no issue order makes progress");
    return success();
}
#include "TileEmitter.inc"
} // namespace

LogicalResult mlir::te::schedulePipeline(ModuleOp module, PipelineOptions opt)
{
    SmallVector<PipelineStoreOp> roots;
    module.walk([&](PipelineStoreOp op) { roots.push_back(op); });
    if (roots.size() != 1)
        return module.emitError("a pipeline schedule requires one pipeline_store");
    Plan p;
    if (failed(infer(roots[0], opt, p)))
        return failure();
    Builder b(module.getContext());
    int32_t mode[] = {opt.pages, opt.sink, opt.pair, opt.reuse, opt.shareFirst, opt.shareSecond};
    roots[0]->setAttr("te.pipeline_options", b.getDenseI32ArrayAttr(mode));
    module->setAttr("asc.te_pipeline_plan", b.getStringAttr(p.contract()));
    return success();
}

LogicalResult mlir::te::lowerPipeline(ModuleOp module, StringRef target)
{
    PipelineStoreOp root;
    unsigned count = 0;
    module.walk([&](PipelineStoreOp op) {
        root = op;
        ++count;
    });
    if (!count)
        return success();
    auto attr = root->getAttrOfType<DenseI32ArrayAttr>("te.pipeline_options");
    if (count != 1 || target != "3510" || !attr || attr.size() != 6)
        return root.emitError("pipeline_store needs te-schedule-buffers and dav-3510");
    auto a = attr.asArrayRef();
    PipelineOptions opt{a[0], bool(a[1]), bool(a[2]), bool(a[3]), bool(a[4]), bool(a[5])};
    Plan p;
    if (failed(infer(root, opt, p)))
        return failure();
    auto plan = module->getAttrOfType<StringAttr>("asc.te_pipeline_plan");
    if (!plan || plan.getValue() != p.contract())
        return root.emitError("inconsistent pipeline plan");
    PipelineBuilder(root, p).emit();
    return success();
}
