/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "TileIntrinsics.inc"

// Build the mixed program as native MLIR. Calls have SSA arguments. Each
// producer and consumer owns a distinct cursor to allow independent issue.
struct PipelineBuilder {
    OpBuilder b;
    Location loc;
    PipelineStoreOp root;
    const Plan& p;
    Value q, k, v, out, pages, groups, f, g, rows, jobs, base, source, a, c, issued, scores, side;
    std::string helpers;
    explicit PipelineBuilder(PipelineStoreOp op, const Plan& plan)
        : b(op), loc(op.getLoc()), root(op), p(plan), helpers(intrinsics.str())
    {}

    Value call(StringRef name, ValueRange args = {}, Type result = {})
    {
        SmallVector<Type> types;
        if (result)
            types.push_back(result);
        auto op = ascir::createOp<emitasc::CallOpaqueOp>(b, loc, TypeRange(types), name, ArrayAttr(), args);
        return result ? op->getResult(0) : Value();
    }
    Value i(int x) { return ascir::createOp<arith::ConstantIntOp>(b, loc, x, 32); }
    Value flag(bool x) { return ascir::createOp<arith::ConstantIntOp>(b, loc, int(x), 1); }
    Value num(StringRef name, ValueRange args = {}) { return call(name, args, b.getI32Type()); }
    Type opaque(StringRef type) { return emitc::OpaqueType::get(b.getContext(), type); }
    template <typename Op>
    Value binary(Value x, Value y)
    {
        return ascir::createOp<Op>(b, loc, x, y);
    }
    Value add(Value x, Value y) { return binary<arith::AddIOp>(x, y); }
    Value sub(Value x, Value y) { return binary<arith::SubIOp>(x, y); }
    Value mul(Value x, Value y) { return binary<arith::MulIOp>(x, y); }
    Value mod(Value x, int n) { return binary<arith::RemSIOp>(x, i(n)); }
    Value half(Value x) { return binary<arith::DivSIOp>(x, i(2)); }
    Value both(Value x, Value y) { return binary<arith::AndIOp>(x, y); }
    Value eq(Value x, Value y) { return ascir::createOp<arith::CmpIOp>(b, loc, arith::CmpIPredicate::eq, x, y); }
    Value lt(Value x, Value y) { return ascir::createOp<arith::CmpIOp>(b, loc, arith::CmpIPredicate::slt, x, y); }
    Value ge(Value x, Value y) { return ascir::createOp<arith::CmpIOp>(b, loc, arith::CmpIPredicate::sge, x, y); }
    Value select(Value cond, Value x, Value y) { return ascir::createOp<arith::SelectOp>(b, loc, cond, x, y); }
    void when(Value cond, llvm::function_ref<void()> body)
    {
        if (!cond) {
            body();
            return;
        }
        OpBuilder::InsertionGuard scope(b);
        OperationState state(loc, scf::IfOp::getOperationName());
        state.addOperands(cond);
        state.addRegion();
        state.addRegion();
        auto* op = b.create(state);
        b.createBlock(&op->getRegion(0));
        body();
        ascir::createOp<scf::YieldOp>(b, loc);
    }
    void loop(Value count, llvm::function_ref<void(Value)> body)
    {
        OpBuilder::InsertionGuard scope(b);
        auto zero = ascir::createOp<arith::ConstantIndexOp>(b, loc, 0);
        auto one = ascir::createOp<arith::ConstantIndexOp>(b, loc, 1);
        auto hi = ascir::createOp<arith::IndexCastOp>(b, loc, b.getIndexType(), count);
        OperationState state(loc, scf::ForOp::getOperationName());
        state.addOperands({zero, hi, one});
        state.addRegion();
        auto* op = b.create(state);
        auto* block = b.createBlock(&op->getRegion(0), {}, TypeRange{b.getIndexType()}, ArrayRef<Location>{loc});
        body(ascir::createOp<arith::IndexCastOp>(b, loc, b.getI32Type(), block->getArgument(0)));
        ascir::createOp<scf::YieldOp>(b, loc);
    }
    void participant(bool cube, llvm::function_ref<void()> body)
    {
        OpBuilder::InsertionGuard scope(b);
        OperationState state(loc, cube ? "ascendc.if_aic" : "ascendc.if_aiv");
        state.addRegion();
        auto* region = &b.create(state)->getRegion(0);
        b.setInsertionPointToEnd(b.createBlock(region));
        body();
        OperationState end(loc, "ascendc.yield");
        b.create(end);
    }
    void event(bool send, StringRef pipe, Value id, Value pred = {})
    {
        when(pred, [&] {
            call(
                (Twine("AscendC::") + (send ? "SetFlag" : "WaitFlag") + "<AscendC::HardEvent::" + pipe + ">").str(),
                {id});
        });
    }
    void fence(StringRef pipe, Value id)
    {
        event(true, pipe, id);
        event(false, pipe, id);
    }
    void cross(StringRef pipe, int tag, bool send, bool cube, Value pred = {})
    {
        when(pred, [&] {
            auto type = opaque("pipe_t");
            auto val = emitc::OpaqueAttr::get(b.getContext(), (Twine("PIPE_") + pipe).str());
            Value selector = ascir::createOp<emitc::ConstantOp>(b, loc, type, val);
            for (int side = 0; side < (cube ? 2 : 1); ++side)
                call(send ? "asc_sync_intra_arrive" : "asc_sync_intra_wait", {selector, i(tag + side * 16)});
        });
    }
    struct Job {
        Value index, row, pos, count, first, last, parity;
    };
    Job job(Value index, Value cursor)
    {
        Value row = num("pytile::row", {cursor}), pos = num("pytile::offset", {cursor});
        Value bound = num("pytile::bound", {cursor});
        return {index,         row,
                pos,           select(lt(add(pos, i(1)), bound), i(2), i(1)),
                eq(pos, i(0)), ge(add(pos, i(2)), bound),
                mod(index, 2)};
    }
    void advance(Value cursor)
    {
        call(
            (Twine("pytile::advance<") + (p.causal ? "1" : "0") + "," + (p.paired ? "1" : "0") + ">").str(),
            {cursor, pages});
    }
    struct Loaded {
        Value slot, event, last;
    };
    Loaded fill(const Fill& read, const Job& j, Value input)
    {
        Value gen = j.index, first = flag(true), last = first;
        if (read.life == Life::Row) {
            gen = j.row;
            first = j.first;
            last = j.last;
        }
        if (read.life == Life::Pair) {
            gen = half(j.index);
            first = eq(j.parity, i(0));
            last = eq(j.parity, i(1));
        }
        Value bank = mod(gen, 2), slot = add(i(read.base), mul(bank, i(read.width)));
        Value id = add(i(read.event), bank);
        event(false, "MTE1_MTE2", id, both(first, ge(gen, i(2))));
        for (int t = 0; t < read.width; ++t) {
            // The union includes the long partner's last page even if the
            // short member of a causal pair has only one page left.
            Value live = t && read.life != Life::Pair ? both(first, lt(i(t), j.count)) : first;
            when(live, [&] {
                Value page = input == q ? add(base, j.row) : add(source, add(j.pos, i(t)));
                call(
                    input == v ? "pytile::dn" : (input == q ? "pytile::nd<1>" : "pytile::nd<0>"),
                    {input, page, add(slot, i(t))});
            });
        }
        return {slot, id, last};
    }
    void release(const Loaded& read, Value tail) { event(true, "MTE1_MTE2", read.event, both(tail, read.last)); }
    Value scoreAddress(Value tick, Value lane)
    {
        return mul(mod(add(mul(tick, i(p.scores.width)), lane), p.scores.slots), i(32768));
    }
    Value packedSlot(Value bank) { return add(i(6), mul(bank, i(p.weights.width))); }
    Value partial(Value parity) { return add(i(p.partialBase()), mul(parity, i(p.online ? 32768 : 0))); }
    void product(const Job& j, bool score)
    {
        Loaded left;
        if (score)
            left = fill(p.lhs, j, q);
        auto right = fill(score ? p.first : p.second, j, score ? k : v);
        fence("MTE2_MTE1", add(i(score ? 0 : 2), j.parity));
        Value outputGen = p.online ? j.index : j.row;
        Value accum = add(i(2), mod(outputGen, 2));
        loop(j.count, [&](Value page) {
            auto ordinal = num("pytile::take", {issued});
            auto lane = mod(ordinal, 2), tail = eq(add(page, i(1)), j.count);
            auto seq = score ? num("pytile::take", {scores}) : outputGen;
            Value bank = score ? mod(seq, 2) : accum;
            event(false, "M_MTE1", add(i(4), lane), ge(ordinal, i(2)));
            if (score)
                call("pytile::stage<1>", {left.slot, lane});
            call("pytile::stage<0>", {add(right.slot, page), lane});
            release(right, tail);
            if (score)
                release(left, tail);
            else {
                cross("MTE1", 1, false, true, eq(page, i(0)));
                call("pytile::stage<1>", {add(packedSlot(j.parity), page), lane});
                cross("MTE1", 4, true, true, tail);
            }
            fence("MTE1_M", lane);
            Value init = score ? flag(true) : both(eq(page, i(0)), p.online ? flag(true) : j.first);
            event(false, "FIX_M", bank, both(init, ge(seq, i(2))));
            call("pytile::product", {bank, lane, init});
            event(true, "M_MTE1", add(i(4), lane));
            if (score) {
                fence("M_FIX", i(0));
                Value wait = select(eq(j.count, i(1)), i(p.waitAt(1)), i(p.waitAt(2)));
                cross("FIX", 3, false, true, both(ge(j.index, i(p.scores.distance())), eq(page, wait)));
                call("pytile::split", {scoreAddress(j.index, page), bank});
                event(true, "FIX_M", bank);
            }
        });
        if (score)
            cross("FIX", 0, true, true);
        else
            when(p.online ? Value() : j.last, [&] {
                fence("M_FIX", i(1));
                if (p.hasReturn()) {
                    cross("FIX", 5, false, true, ge(outputGen, i(p.returnDistance())));
                    call("pytile::split", {partial(j.parity), accum});
                } else
                    call("pytile::store", {out, add(base, j.row), accum});
                event(true, "FIX_M", accum);
                if (p.hasReturn())
                    cross("FIX", 2, true, true);
            });
    }
    void cube()
    {
        call("pytile::setup");
        issued = call("pytile::counter", {}, opaque("pytile::Counter"));
        scores = call("pytile::counter", {}, opaque("pytile::Counter"));
        loop(add(jobs, f), [&](Value tick) {
            when(lt(tick, jobs), [&] {
                product(job(tick, a), true);
                advance(a);
            });
            when(ge(tick, f), [&] {
                product(job(sub(tick, f), c), false);
                advance(c);
            });
        });
        for (int lane = 0; lane < 2; ++lane) {
            event(false, "M_MTE1", i(4 + lane), lt(i(lane), num("pytile::total", {issued})));
            event(false, "FIX_M", i(lane), lt(i(lane), num("pytile::total", {scores})));
            event(false, "FIX_M", i(2 + lane), lt(i(lane), p.online ? jobs : rows));
            for (const auto& read : {p.lhs, p.first, p.second}) {
                Value gens = read.life == Life::Row ? rows : (read.life == Life::Pair ? half(jobs) : jobs);
                event(false, "MTE1_MTE2", i(read.event + lane), lt(i(lane), gens));
            }
        }
        for (int d = 0; d < p.scores.distance(); ++d)
            cross("FIX", 3, false, true);
        for (int d = 0; d < p.returnDistance(); ++d)
            cross("FIX", 5, false, true);
        call("pytile::drain");
    }
    Value aux(const Job& j) { return add(i(p.stateBase() + 512), mul(mod(j.index, 4), i(512))); }
    void vectorFn(const Job& j, bool weights, ValueRange args)
    {
        for (int width = 1; width <= (weights ? 2 : 1); ++width)
            for (int first = 0; first < 2; ++first)
                for (int last = 0; last < 2; ++last) {
                    if (!p.online && !first)
                        continue;
                    if (!p.causal && !last)
                        continue;
                    if (weights && width == 1 && (!last || !p.causal))
                        continue;
                    if (!weights && !p.online && !last)
                        continue;
                    auto name =
                        (Twine(weights ? "weights" : "combine") + Twine(width) + Twine(first) + Twine(last)).str();
                    llvm::raw_string_ostream s(helpers);
                    if (weights)
                        vfWeights(s, p, width, first, last, name);
                    else
                        vfCombine(s, p, first, last, name);
                    Value cond = flag(true);
                    if (weights && p.causal)
                        cond = eq(j.count, i(width));
                    if (p.online)
                        cond = both(cond, eq(j.first, flag(first)));
                    if (p.causal && (weights || p.online))
                        cond = both(cond, eq(j.last, flag(last)));
                    when(cond, [&] { call("pytile::" + name, args); });
                }
    }
    void transform(const Job& j)
    {
        Value bank = mod(j.index, p.packs), pack = add(i(p.packBase()), mul(bank, i(33280)));
        cross("V", 0, false, false);
        event(false, "MTE3_V", bank, ge(j.index, i(p.packs)));
        vectorFn(
            j, true, {scoreAddress(j.index, i(0)), scoreAddress(j.index, i(1)), pack, i(p.stateBase()), aux(j), side});
        cross("V", 3, true, false);
        fence("V_MTE3", j.parity);
        cross("MTE3", 4, false, false, ge(j.index, i(p.weights.distance())));
        call("pytile::send", {packedSlot(j.parity), side, pack, j.count});
        event(true, "MTE3_V", bank);
        cross("MTE3", 1, true, false);
    }
    void combine(const Job& j)
    {
        when(p.online ? Value() : j.last, [&] {
            cross("V", 2, false, false);
            event(false, "MTE3_V", i(2), both(j.last, ge(j.row, i(1))));
            vectorFn(j, false, {partial(j.parity), partial(sub(i(1), j.parity)), aux(j), i(p.outBase()), pages});
            cross("V", 5, true, false);
            when(j.last, [&] {
                fence("V_MTE3", i(2));
                call("pytile::write", {out, add(base, j.row), side, i(p.outBase())});
                event(true, "MTE3_V", i(2));
            });
        });
    }
    void vector()
    {
        side = num("pytile::sub");
        loop(p.hasReturn() ? add(jobs, g) : jobs, [&](Value tick) {
            when(lt(tick, jobs), [&] {
                transform(job(tick, a));
                advance(a);
            });
            if (p.hasReturn())
                when(ge(tick, g), [&] {
                    combine(job(sub(tick, g), c));
                    advance(c);
                });
        });
        for (int bank = 0; bank < p.packs; ++bank)
            event(false, "MTE3_V", i(bank));
        for (int d = 0; d < p.weights.distance(); ++d)
            cross("MTE3", 4, false, false);
        if (p.hasReturn())
            event(false, "MTE3_V", i(2));
        call("pytile::drain");
    }
    void emit()
    {
        auto fn = root->getParentOfType<func::FuncOp>();
        q = fn.getArgument(0);
        k = fn.getArgument(1);
        v = fn.getArgument(2);
        out = root.getDst();
        pages = root.getPages();
        groups = root.getGroups();
        f = root.getCubeLag();
        g = root.getVectorLag();
        ascir::createOp<emitasc::VerbatimOp>(b, loc, "AscendC::TPipe pyascPipe;", ValueRange{});
        // A second guard protects direct object launches. Runtime host checks
        // provide a diagnostic before enqueue. A bad descriptor cannot stall.
        Value valid = call(
            ("pytile::valid<" + std::to_string(p.legal) + "," + std::to_string(int(p.causal)) + "," +
             std::to_string(int(p.paired)) + ">"),
            {pages, groups, f, g}, b.getI1Type());
        when(valid, [&] {
            auto core = num("pytile::core");
            rows = p.causal ? mul(pages, groups) : groups;
            jobs = mul(groups, p.causal ? mul(half(add(pages, i(1))), half(add(pages, i(2)))) : half(pages));
            base = mul(core, rows);
            source = p.causal ? mul(core, pages) : i(0);
            for (bool matrix : {true, false}) {
                participant(matrix, [&] {
                    Value extent = p.causal ? i(1) : pages;
                    a = call("pytile::begin", {extent}, opaque("pytile::Cursor"));
                    c = call("pytile::begin", {extent}, opaque("pytile::Cursor"));
                    if (matrix)
                        cube();
                    else
                        vector();
                });
            }
        });
        b.setInsertionPoint(fn);
        helpers += "}\n";
        ascir::createOp<emitasc::VerbatimOp>(b, loc, helpers, ValueRange{});
        root.erase();
        SmallVector<Operation*> dead;
        for (Operation& op : fn.front().without_terminator())
            if (isa<TileInputOp, TileContractOp, TileCausalOp, TileScaleOp, TileSoftmaxOp, TileSiluOp, TileDivideOp>(
                    op))
                dead.push_back(&op);
        for (auto* op : llvm::reverse(dead))
            op->erase();
    }
};
