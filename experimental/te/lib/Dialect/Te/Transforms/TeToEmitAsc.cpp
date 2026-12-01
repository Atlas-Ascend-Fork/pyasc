/*
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ascir/Dialect/EmitAsc/IR/EmitAsc.h"
#include "ascir/Support/MLIRCompat.h"
#include "te/Dialect/Te/IR/TeRouteTable.h"
#include "te/Dialect/Te/Transforms/Passes.h"
#include "te/Dialect/Te/Transforms/TeLoweringInterop.h"
#include "te/Dialect/Te/Utils/FrameLayout.h"
#include "te/Dialect/Te/Utils/LayoutAlgebra.h"
#include "te/Target/NormalizeTemplateArgs.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/EmitC/IR/EmitC.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/ErrorHandling.h"

#include <algorithm>
#include <limits>
#include <string>
#include <type_traits>

namespace mlir {
namespace te {
#define GEN_PASS_DEF_TETOEMITASC
#include "te/Dialect/Te/Transforms/Passes.h.inc"
} // namespace te
} // namespace mlir

using namespace mlir;
using namespace mlir::te;

namespace {

//===----------------------------------------------------------------------===//
// Shared helpers
//===----------------------------------------------------------------------===//

emitasc::CallOpaqueOp createCall(
    PatternRewriter& rewriter, Location loc, TypeRange results, StringRef callee, ArrayAttr templateArgs,
    ValueRange operands)
{
    if (templateArgs) {
        SmallVector<Attribute> normalized;
        if (failed(normalizeTemplateArgs(templateArgs, normalized)))
            llvm::report_fatal_error("te template argument cannot be formatted for the mainline printer");
        templateArgs = rewriter.getArrayAttr(normalized);
    }
    return ascir::createOp<emitasc::CallOpaqueOp>(rewriter, loc, results, callee, templateArgs, operands);
}

Value constI32(PatternRewriter& rewriter, Location loc, int64_t v)
{
    return ascir::createOp<arith::ConstantOp>(rewriter, loc, rewriter.getI32IntegerAttr(static_cast<int32_t>(v)));
}

Value constBool(PatternRewriter& rewriter, Location loc, bool v)
{
    return ascir::createOp<arith::ConstantOp>(rewriter, loc, rewriter.getBoolAttr(v));
}

// A C++ literal carrying its own type, for callees whose parameter type is not
// expressible as an arith constant (``const half&``, ``const float&``). Emitted
// as an EmitC opaque constant, the same way te's enum selectors are.
Value constOpaque(PatternRewriter& rewriter, Location loc, StringRef spelling, StringRef cppType)
{
    auto type = emitc::OpaqueType::get(rewriter.getContext(), cppType);
    auto attr = emitc::OpaqueAttr::get(rewriter.getContext(), spelling);
    return ascir::createOp<emitc::ConstantOp>(rewriter, loc, type, attr);
}

StringRef tokenResourceSuffix(TokenResource resource)
{
    switch (resource) {
        case TokenResource::MTE1:
            return "MTE1";
        case TokenResource::MTE2:
            return "MTE2";
        case TokenResource::MTE3:
            return "MTE3";
        case TokenResource::FIX:
            return "FIX";
        case TokenResource::CUBE:
            return "CUBE";
        case TokenResource::V:
            return "V";
    }
    llvm_unreachable("unhandled te token resource");
}

std::string tokenCallee(StringRef action, TokenResource resource)
{
    return ("PyAscTe" + action + "Token" + tokenResourceSuffix(resource)).str();
}

// Build a (possibly nested) tuple value: static leaves become arith.constant i32,
// dynamic leaves consume the next i32 from `dims` (DFS order), and nested tuples
// become nested `funcName(...)` call_opaque ops typed with the matching
// te.int_tuple type (so the translator emits `auto` / type-deduced C++).
Value buildTupleValueMixed(
    PatternRewriter& rewriter, Location loc, StringRef funcName, IntTupleAttr attr, ValueRange dims, unsigned& dimIdx)
{
    Attribute v = attr.getValue();
    if (auto leafInt = dyn_cast<IntAttr>(v)) {
        if (leafInt.getStaticFlag())
            return constI32(rewriter, loc, leafInt.getValue());
        if (dimIdx >= dims.size())
            return constI32(rewriter, loc, leafInt.getValue());
        return dims[dimIdx++];
    }

    auto arr = cast<ArrayAttr>(v);
    SmallVector<Value> operands;
    operands.reserve(arr.size());
    for (Attribute child : arr)
        operands.push_back(buildTupleValueMixed(rewriter, loc, funcName, cast<IntTupleAttr>(child), dims, dimIdx));
    Type resultTy = IntTupleType::get(rewriter.getContext(), attr);
    return createCall(rewriter, loc, resultTy, funcName, ArrayAttr(), operands).getResult();
}

// All-static convenience: every leaf is folded to arith.constant i32.
Value buildTupleValue(PatternRewriter& rewriter, Location loc, StringRef funcName, IntTupleAttr attr)
{
    unsigned unused = 0;
    return buildTupleValueMixed(rewriter, loc, funcName, attr, ValueRange{}, unused);
}

// Build a top-level tuple value (MakeShape/MakeCoord/MakeStride) from an int_tuple
// attribute: a leaf becomes a single arith.constant operand, an array becomes one
// (possibly nested) operand per child. The result is typed with the matching
// te.int_tuple type so the translator deduces `auto`. Mirrors the static-coord
// handling in SliceLowering and is shared by static tuple constructors.
Value buildTopTupleFromAttr(PatternRewriter& rewriter, Location loc, StringRef funcName, IntTupleAttr attr)
{
    SmallVector<Value> operands;
    Attribute v = attr.getValue();
    if (auto leafInt = dyn_cast<IntAttr>(v)) {
        operands.push_back(constI32(rewriter, loc, leafInt.getValue()));
    } else {
        for (Attribute child : cast<ArrayAttr>(v))
            operands.push_back(buildTupleValue(rewriter, loc, funcName, cast<IntTupleAttr>(child)));
    }
    Type ty = IntTupleType::get(rewriter.getContext(), attr);
    return createCall(rewriter, loc, ty, funcName, ArrayAttr(), operands).getResult();
}

//===----------------------------------------------------------------------===//
// Constructors (Task 9)
//===----------------------------------------------------------------------===//

// Shared lowering for make_shape / make_stride / make_coord.
template <typename OpTy>
LogicalResult lowerTupleCtor(OpTy op, PatternRewriter& rewriter, StringRef funcName)
{
    Location loc = op.getLoc();
    Type resultTy = op.getResult().getType();
    SmallVector<Value> operands;
    if (auto sv = op.getStaticValueAttr()) {
        unsigned dimIdx = 0;
        Attribute v = sv.getValue();
        if (auto leafInt = dyn_cast<IntAttr>(v)) {
            if (leafInt.getStaticFlag() || op.getDims().empty())
                operands.push_back(constI32(rewriter, loc, leafInt.getValue()));
            else
                operands.push_back(op.getDims()[dimIdx++]);
        } else {
            for (Attribute child : cast<ArrayAttr>(v))
                operands.push_back(
                    buildTupleValueMixed(rewriter, loc, funcName, cast<IntTupleAttr>(child), op.getDims(), dimIdx));
        }
        if (dimIdx != op.getDims().size())
            return op.emitError() << "nested dynamic " << funcName << " has " << dimIdx << " dynamic leaves but "
                                  << op.getDims().size() << " i32 operands";
    } else {
        operands.assign(op.getDims().begin(), op.getDims().end());
    }
    rewriter.replaceOp(op, createCall(rewriter, loc, resultTy, funcName, ArrayAttr(), operands).getResult());
    return success();
}

struct MakeShapeLowering : OpRewritePattern<MakeShapeOp> {
    using OpRewritePattern::OpRewritePattern;
    LogicalResult matchAndRewrite(MakeShapeOp op, PatternRewriter& rewriter) const override
    {
        return lowerTupleCtor(op, rewriter, "make_shape");
    }
};

struct MakeStrideLowering : OpRewritePattern<MakeStrideOp> {
    using OpRewritePattern::OpRewritePattern;
    LogicalResult matchAndRewrite(MakeStrideOp op, PatternRewriter& rewriter) const override
    {
        return lowerTupleCtor(op, rewriter, "make_stride");
    }
};

struct MakeCoordLowering : OpRewritePattern<MakeCoordOp> {
    using OpRewritePattern::OpRewritePattern;
    LogicalResult matchAndRewrite(MakeCoordOp op, PatternRewriter& rewriter) const override
    {
        return lowerTupleCtor(op, rewriter, "make_coord");
    }
};

// True for fractal layout patterns whose AscendC representation MUST be a
// MakeFrameLayout<Ptn, Trait> template (the static CheckLayoutPattern rejects a
// materialized concrete MakeLayout for these). The ND/DN extent patterns are not
// fractal: a raw MakeLayout is fine for them.
static bool isFractalLayoutPattern(LayoutPattern p)
{
    switch (p) {
        case LayoutPattern::NZ:
        case LayoutPattern::ZN:
        case LayoutPattern::ZZ:
        case LayoutPattern::NN:
        case LayoutPattern::L0C:
        case LayoutPattern::ScaleADN:
        case LayoutPattern::ScaleAND:
        case LayoutPattern::ScaleBDN:
        case LayoutPattern::ScaleBND:
            return true;
        default:
            return false;
    }
}

struct MakeLayoutLowering : OpRewritePattern<MakeLayoutOp> {
    MakeLayoutLowering(MLIRContext* ctx, bool materialize) : OpRewritePattern(ctx), materialize(materialize) {}

    LogicalResult matchAndRewrite(MakeLayoutOp op, PatternRewriter& rewriter) const override
    {
        Location loc = op.getLoc();
        Type resultTy = op.getResult().getType();
        LayoutAttr la = cast<LayoutType>(resultTy).getAttr();

        // A te.make_layout carrying a fractal pattern (produced by te-materialize-layout
        // re-tagging an algebra result) must reach C++ as MakeFrameLayout<Ptn, Trait>(m, n)
        // so AscendC's static layout check accepts it. The logical (m, n) are the per-top-mode
        // products of the materialized shape, which reproduce the identical fractal.
        if (!materialize && isFractalLayoutPattern(la.getPattern().getValue())) {
            SmallVector<int64_t> dims;
            layoutTopModeSizes(la, dims);
            if (dims.size() == 2) {
                Type i32 = rewriter.getI32Type();
                Value mVal =
                    ascir::createOp<arith::ConstantOp>(rewriter, loc, i32, rewriter.getIntegerAttr(i32, dims[0]));
                Value nVal =
                    ascir::createOp<arith::ConstantOp>(rewriter, loc, i32, rewriter.getIntegerAttr(i32, dims[1]));
                SmallVector<Attribute> targs{la.getPattern()};
                if (la.getTrait())
                    targs.push_back(la.getTrait());
                Value mn[] = {mVal, nVal};
                rewriter.replaceOp(
                    op, createCall(rewriter, loc, resultTy, "make_frame_layout", rewriter.getArrayAttr(targs), mn)
                            .getResult());
                return success();
            }
        }

        Value operands[] = {op.getShape(), op.getStride()};
        rewriter.replaceOp(op, createCall(rewriter, loc, resultTy, "make_layout", ArrayAttr(), operands).getResult());
        return success();
    }

    bool materialize;
};

struct MakeFrameLayoutLowering : OpRewritePattern<MakeFrameLayoutOp> {
    MakeFrameLayoutLowering(MLIRContext* ctx, bool materialize) : OpRewritePattern(ctx), materialize(materialize) {}

    LogicalResult matchAndRewrite(MakeFrameLayoutOp op, PatternRewriter& rewriter) const override
    {
        Location loc = op.getLoc();
        MLIRContext* ctx = rewriter.getContext();
        LayoutPatternAttr patternAttr =
            op.getPatternAttr() ? op.getPatternAttr() : LayoutPatternAttr::get(ctx, LayoutPattern::ND);
        LayoutTraitAttr traitAttr = op.getTraitAttr();

        std::optional<int64_t> m, n;
        if (op.getDims().size() == 2) {
            m = getConstantIntValue(op.getDims()[0]);
            n = getConstantIntValue(op.getDims()[1]);
        }
        bool canMaterialize = m.has_value() && n.has_value();

        Type resultTy = op.getResult().getType();
        if (canMaterialize) {
            LayoutAttr mat = materializeFrameLayout(ctx, patternAttr.getValue(), *m, *n, traitAttr);
            resultTy = LayoutType::get(ctx, mat);
            if (materialize) {
                Value shapeVal = buildTupleValue(rewriter, loc, "make_shape", mat.getShape());
                Value strideVal = buildTupleValue(rewriter, loc, "make_stride", mat.getStride());
                Value mk[] = {shapeVal, strideVal};
                rewriter.replaceOp(op, createCall(rewriter, loc, resultTy, "make_layout", ArrayAttr(), mk).getResult());
                return success();
            }
        }

        SmallVector<Attribute> targs{patternAttr};
        if (traitAttr)
            targs.push_back(traitAttr);
        SmallVector<Value> operands(op.getDims().begin(), op.getDims().end());
        rewriter.replaceOp(
            op, createCall(rewriter, loc, resultTy, "make_frame_layout", rewriter.getArrayAttr(targs), operands)
                    .getResult());
        return success();
    }

    bool materialize;
};

struct MakePointerLowering : OpRewritePattern<MakePointerOp> {
    using OpRewritePattern::OpRewritePattern;
    LogicalResult matchAndRewrite(MakePointerOp op, PatternRewriter& rewriter) const override
    {
        SmallVector<Value> operands(op.getArgs().begin(), op.getArgs().end());
        rewriter.replaceOp(
            op, createCall(rewriter, op.getLoc(), op.getResult().getType(), "make_mem_ptr", ArrayAttr(), operands)
                    .getResult());
        return success();
    }
};

struct MakeLocalPointerLowering : OpRewritePattern<MakeLocalPointerOp> {
    using OpRewritePattern::OpRewritePattern;
    LogicalResult matchAndRewrite(MakeLocalPointerOp op, PatternRewriter& rewriter) const override
    {
        SmallVector<Attribute> targs{op.getEngineAttr(), op.getElemTypeAttr()};
        SmallVector<Value> operands(op.getArgs().begin(), op.getArgs().end());
        rewriter.replaceOp(
            op,
            createCall(
                rewriter, op.getLoc(), op.getResult().getType(), "make_mem_ptr", rewriter.getArrayAttr(targs), operands)
                .getResult());
        return success();
    }
};

struct MakeTensorLowering : OpRewritePattern<MakeTensorOp> {
    using OpRewritePattern::OpRewritePattern;
    LogicalResult matchAndRewrite(MakeTensorOp op, PatternRewriter& rewriter) const override
    {
        Value operands[] = {op.getPtr(), op.getLayout()};
        rewriter.replaceOp(
            op, createCall(rewriter, op.getLoc(), op.getResult().getType(), "make_tensor", ArrayAttr(), operands)
                    .getResult());
        return success();
    }
};

struct SliceLowering : OpRewritePattern<SliceOp> {
    using OpRewritePattern::OpRewritePattern;
    LogicalResult matchAndRewrite(SliceOp op, PatternRewriter& rewriter) const override
    {
        Location loc = op.getLoc();
        Value coordVal;
        if (auto sc = op.getStaticCoordAttr()) {
            // Top-level MakeCoord built from the static coord attr.
            coordVal = buildTopTupleFromAttr(rewriter, loc, "make_coord", sc);
        } else {
            SmallVector<Value> coordOps(op.getCoord().begin(), op.getCoord().end());
            // No static type info; produce a MakeCoord with a dynamic int_tuple result type.
            SmallVector<Attribute> leaves(
                coordOps.size(),
                IntTupleAttr::get(rewriter.getContext(), IntAttr::get(rewriter.getContext(), 0, 32, false)));
            Type coordTy = IntTupleType::get(
                rewriter.getContext(), IntTupleAttr::get(rewriter.getContext(), rewriter.getArrayAttr(leaves)));
            coordVal = createCall(rewriter, loc, coordTy, "make_coord", ArrayAttr(), coordOps).getResult();
        }
        SmallVector<Value> operands{op.getSrc(), coordVal, op.getShape()};
        rewriter.replaceOp(
            op, createCall(rewriter, loc, op.getResult().getType(), "slice", ArrayAttr(), operands).getResult());
        return success();
    }
};

struct MakeSingleBatchSubTensorLowering : OpRewritePattern<MakeSingleBatchSubTensorOp> {
    using OpRewritePattern::OpRewritePattern;
    LogicalResult matchAndRewrite(MakeSingleBatchSubTensorOp op, PatternRewriter& rewriter) const override
    {
        SmallVector<Value> operands;
        operands.push_back(op.getSrc());
        operands.append(op.getBatch().begin(), op.getBatch().end());
        rewriter.replaceOp(
            op,
            createCall(
                rewriter, op.getLoc(), op.getResult().getType(), "make_single_batch_sub_tensor", ArrayAttr(), operands)
                .getResult());
        return success();
    }
};

struct GetLowering : OpRewritePattern<GetOp> {
    using OpRewritePattern::OpRewritePattern;
    LogicalResult matchAndRewrite(GetOp op, PatternRewriter& rewriter) const override
    {
        SmallVector<Attribute> targs;
        for (int32_t idx : op.getIndices())
            targs.push_back(rewriter.getI32IntegerAttr(idx));
        Value operands[] = {op.getTuple()};
        rewriter.replaceOp(
            op,
            createCall(rewriter, op.getLoc(), op.getResult().getType(), "get", rewriter.getArrayAttr(targs), operands)
                .getResult());
        return success();
    }
};

struct SizeLowering : OpRewritePattern<SizeOp> {
    using OpRewritePattern::OpRewritePattern;
    LogicalResult matchAndRewrite(SizeOp op, PatternRewriter& rewriter) const override
    {
        Type inputType = op.getInput().getType();
        StringRef callee;
        if (isa<IntTupleType>(inputType))
            callee = "PyAscTeSizeShape";
        else if (isa<LayoutType>(inputType))
            callee = "PyAscTeSizeLayout";
        else
            callee = "PyAscTeSizeTensor";
        Value operands[] = {op.getInput()};
        rewriter.replaceOp(
            op, createCall(rewriter, op.getLoc(), op.getResult().getType(), callee, ArrayAttr(), operands).getResult());
        return success();
    }
};

//===----------------------------------------------------------------------===//
// Atoms (Task 10)
//===----------------------------------------------------------------------===//

// A #te.copy_trait field, rendered as the template argument the asc::te
// trait helper declares for it. Which fields appear, and in what order, comes
// from the route's TraitArgs list in TeRoutes.td — the lowering never asks what
// arch it is looking at.
Attribute copyTraitArg(PatternRewriter& rewriter, CopyTraitAttr trait, CopyTraitField field)
{
    switch (field) {
        case CopyTraitField::Transposed:
            return rewriter.getBoolAttr(trait.getTransposed());
        case CopyTraitField::RoundMode:
            return trait.getRoundMode();
        case CopyTraitField::EnableRelu:
            return rewriter.getBoolAttr(trait.getEnableRelu());
        case CopyTraitField::EnableChannelSplit:
            return rewriter.getBoolAttr(trait.getEnableChannelSplit());
        case CopyTraitField::DualDst:
            return trait.getDualDst();
    }
    llvm_unreachable("unhandled te copy trait field");
}

Attribute mmadTraitArg(PatternRewriter& rewriter, MmadTraitAttr trait, MmadTraitField field)
{
    switch (field) {
        case MmadTraitField::FmOffset:
            return rewriter.getI32IntegerAttr(trait.getFmOffset());
        case MmadTraitField::KDirectionAlign:
            return rewriter.getBoolAttr(trait.getKDirectionAlign());
        case MmadTraitField::CmatrixSource:
            return rewriter.getBoolAttr(trait.getCmatrixSource());
        case MmadTraitField::DisableGemv:
            return rewriter.getBoolAttr(trait.getDisableGemv());
        case MmadTraitField::MmadType:
            return trait.getMmadType();
    }
    llvm_unreachable("unhandled te mmad trait field");
}

struct MakeCopyLowering : OpRewritePattern<MakeCopyOp> {
    MakeCopyLowering(MLIRContext* ctx, StringRef target) : OpRewritePattern(ctx), target(target) {}

    LogicalResult matchAndRewrite(MakeCopyOp op, PatternRewriter& rewriter) const override
    {
        Location loc = op.getLoc();
        CopyTraitAttr trait = op.getTrait();
        const CopyRoute* route = lookupCopyRoute(op.getArch(), trait.getKind().getValue());
        // The verifier already rejected a missing row, so reaching this means the
        // route table and the op verifier disagree — fail loudly either way.
        if (!route)
            return op.emitError("no te copy route for arch ") << stringifyCopyArch(op.getArch());
        if (!routeAvailableOnTarget(route->targets, target))
            return op.emitError("copy route ")
                   << stringifyCopyArch(op.getArch()) << " is not available on target '" << target << "'";

        Type atomTy = op.getResult().getType();
        SmallVector<Attribute> targs;
        targs.reserve(route->traitArgs.size());
        for (CopyTraitField field : route->traitArgs)
            targs.push_back(copyTraitArg(rewriter, trait, field));
        ArrayAttr targsAttr = targs.empty() ? ArrayAttr() : rewriter.getArrayAttr(targs);

        Value traitVal = createCall(rewriter, loc, atomTy, route->traitCallee, targsAttr, {}).getResult();
        Value operands[] = {traitVal};
        rewriter.replaceOp(op, createCall(rewriter, loc, atomTy, route->makeCallee, ArrayAttr(), operands).getResult());
        return success();
    }

private:
    StringRef target;
};

struct MakeMmadLowering : OpRewritePattern<MakeMmadOp> {
    MakeMmadLowering(MLIRContext* ctx, StringRef target) : OpRewritePattern(ctx), target(target) {}

    LogicalResult matchAndRewrite(MakeMmadOp op, PatternRewriter& rewriter) const override
    {
        Location loc = op.getLoc();
        MmadTraitAttr trait = op.getTrait();
        MmadType mmadType = trait.getMmadType().getValue();
        const MmadRoute* route = lookupMmadRoute(mmadType);
        if (!route)
            return op.emitError("no te mmad route for mmad type ") << stringifyMmadType(mmadType);
        if (!routeAvailableOnTarget(route->targets, target))
            return op.emitError("mmad route ")
                   << stringifyMmadType(mmadType) << " is not available on target '" << target << "'";

        Type atomTy = op.getResult().getType();
        SmallVector<Attribute> targs;
        targs.reserve(route->traitArgs.size());
        for (MmadTraitField field : route->traitArgs)
            targs.push_back(mmadTraitArg(rewriter, trait, field));

        Value traitVal =
            createCall(rewriter, loc, atomTy, route->traitCallee, rewriter.getArrayAttr(targs), {}).getResult();
        Value operands[] = {traitVal};
        rewriter.replaceOp(op, createCall(rewriter, loc, atomTy, route->makeCallee, ArrayAttr(), operands).getResult());
        return success();
    }

private:
    StringRef target;
};

struct MakeMmadParamsLowering : OpRewritePattern<MakeMmadParamsOp> {
    using OpRewritePattern::OpRewritePattern;
    LogicalResult matchAndRewrite(MakeMmadParamsOp op, PatternRewriter& rewriter) const override
    {
        Location loc = op.getLoc();
        SmallVector<Value> operands;
        if (auto p = op.getParamsAttr()) {
            // m/n/k/unitFlag are always static; cmatrixInit may be dynamic — when the op
            // carries a runtime operand (an i32 produced by extending an i1 compare such
            // as `k_iter == 0`), use it for the final argument instead of the static
            // placeholder in the attr.
            Value cmatrix = op.getArgs().empty() ? constBool(rewriter, loc, p.getCmatrixInit()) : op.getArgs().front();
            operands = {
                constI32(rewriter, loc, p.getM()), constI32(rewriter, loc, p.getN()), constI32(rewriter, loc, p.getK()),
                constI32(rewriter, loc, p.getUnitFlag()), cmatrix};
        } else {
            operands.assign(op.getArgs().begin(), op.getArgs().end());
        }
        rewriter.replaceOp(
            op, createCall(rewriter, loc, op.getResult().getType(), "PyAscTeMmadParams", ArrayAttr(), operands)
                    .getResult());
        return success();
    }
};

struct MakeFixpipeParamsLowering : OpRewritePattern<MakeFixpipeParamsOp> {
    using OpRewritePattern::OpRewritePattern;
    LogicalResult matchAndRewrite(MakeFixpipeParamsOp op, PatternRewriter& rewriter) const override
    {
        Location loc = op.getLoc();
        SmallVector<Value> operands;
        if (auto p = op.getParamsAttr()) {
            // subBlockId is a uint8 upstream, so it materializes as an integer;
            // constBool here is what folded every non-zero id to true.
            operands = {constI32(rewriter, loc, p.getUnitFlag()), constI32(rewriter, loc, p.getSubBlockId())};
        } else {
            operands.assign(op.getArgs().begin(), op.getArgs().end());
        }
        rewriter.replaceOp(
            op, createCall(rewriter, loc, op.getResult().getType(), "PyAscTeFixpipeParams", ArrayAttr(), operands)
                    .getResult());
        return success();
    }
};

struct MakeGmToUbParamsLowering : OpRewritePattern<MakeGmToUbParamsOp> {
    using OpRewritePattern::OpRewritePattern;
    LogicalResult matchAndRewrite(MakeGmToUbParamsOp op, PatternRewriter& rewriter) const override
    {
        Location loc = op.getLoc();
        SmallVector<Value> operands;
        if (auto p = op.getParamsAttr()) {
            operands = {
                constI32(rewriter, loc, p.getLeftPadding()), constI32(rewriter, loc, p.getRightPadding()),
                constBool(rewriter, loc, p.getConstantPad())};
        } else {
            operands.assign(op.getArgs().begin(), op.getArgs().end());
        }
        rewriter.replaceOp(
            op, createCall(rewriter, loc, op.getResult().getType(), "PyAscTeGmToUbParams", ArrayAttr(), operands)
                    .getResult());
        return success();
    }
};

struct WithParamsLowering : OpRewritePattern<WithParamsOp> {
    using OpRewritePattern::OpRewritePattern;
    LogicalResult matchAndRewrite(WithParamsOp op, PatternRewriter& rewriter) const override
    {
        Value operands[] = {op.getAtom(), op.getParams()};
        StringRef callee = "PyAscTeWith";
        if (auto atom = dyn_cast<CopyAtomType>(op.getAtom().getType())) {
            if (atom.getArch().getValue() == CopyArch::L0C2UB)
                callee = "PyAscTeWithL0C2UB";
        }
        rewriter.replaceOp(
            op, createCall(rewriter, op.getLoc(), op.getResult().getType(), callee, ArrayAttr(), operands).getResult());
        return success();
    }
};

//===----------------------------------------------------------------------===//
// Actions (Task 11)
//===----------------------------------------------------------------------===//

bool vectorTupleLeaves(IntTupleAttr tuple, SmallVectorImpl<int64_t>& values)
{
    if (auto leaf = dyn_cast<IntAttr>(tuple.getValue())) {
        if (!leaf.getStaticFlag())
            return false;
        values.push_back(leaf.getValue());
        return true;
    }
    for (Attribute child : cast<ArrayAttr>(tuple.getValue())) {
        if (!vectorTupleLeaves(cast<IntTupleAttr>(child), values))
            return false;
    }
    return true;
}

// Check before rewriting the constructors to opaque calls: pointer provenance
// and constant frame dimensions must still be available for alias/layout proof.
LogicalResult validateVectorAction(Operation* op, StringRef target)
{
    if (target != "3510")
        return op->emitOpError("requires an explicit supported target (3510)");
    SmallVector<int64_t> referenceShape, referenceStride, offsets;
    int64_t count = 1;
    for (auto [index, operand] : llvm::enumerate(op->getOperands())) {
        auto tensor = operand.getDefiningOp<MakeTensorOp>();
        if (!tensor)
            return op->emitOpError("requires direct local tensor views; indirect/sliced views are unsupported");
        auto ptr = tensor.getPtr().getDefiningOp<MakeLocalPointerOp>();
        if (!ptr || ptr.getArgs().size() != 1)
            return op->emitOpError("requires a constant local UB byte offset");
        auto offset = getConstantIntValue(ptr.getArgs().front());
        if (!offset || *offset < 0 || *offset > std::numeric_limits<int32_t>::max() || *offset % 32 != 0)
            return op->emitOpError(
                "requires nonnegative static UB offsets aligned to 32 bytes and within signed i32 range");
        offsets.push_back(*offset);
        auto ty = cast<te::TensorType>(operand.getType());
        LayoutAttr layout = ty.getLayout();
        if (auto frame = tensor.getLayout().getDefiningOp<MakeFrameLayoutOp>()) {
            if (frame.getDims().size() != 2)
                return op->emitOpError("requires a static two-dimensional frame layout");
            auto m = getConstantIntValue(frame.getDims()[0]);
            auto n = getConstantIntValue(frame.getDims()[1]);
            if (!m || !n || *m <= 0 || *n <= 0)
                return op->emitOpError("requires positive static shape dimensions");
            layout =
                materializeFrameLayout(op->getContext(), layout.getPattern().getValue(), *m, *n, layout.getTrait());
        }
        switch (layout.getPattern().getValue()) {
            case LayoutPattern::ND:
            case LayoutPattern::ND_EXT:
            case LayoutPattern::DN:
            case LayoutPattern::DN_EXT:
                break;
            default:
                return op->emitOpError("requires a dense ND/DN layout; fractal arithmetic is unsupported");
        }
        SmallVector<int64_t> shape, stride;
        if (!vectorTupleLeaves(layout.getShape(), shape) || !vectorTupleLeaves(layout.getStride(), stride) ||
            shape.empty() || shape.size() != stride.size())
            return op->emitOpError("requires a static shape and stride");
        SmallVector<std::pair<int64_t, int64_t>> modes;
        for (size_t i = 0; i < shape.size(); ++i) {
            if (shape[i] <= 0 || stride[i] < 0)
                return op->emitOpError("requires positive shape dimensions and nonnegative strides");
            if (shape[i] == 1)
                stride[i] = 0;
            else
                modes.emplace_back(stride[i], shape[i]);
        }
        std::sort(modes.begin(), modes.end());
        int64_t extent = 1;
        for (auto [step, dimension] : modes) {
            if (step != extent)
                return op->emitOpError("requires a dense nonoverlapping layout without gaps or broadcast");
            if (dimension > std::numeric_limits<int32_t>::max() / extent)
                return op->emitOpError("element count exceeds the supported i32 range");
            extent *= dimension;
        }
        if (index == 0) {
            count = extent;
            referenceShape = shape;
            referenceStride = stride;
        } else if (shape != referenceShape || stride != referenceStride) {
            return op->emitOpError("requires identical operand shapes and physical mappings");
        }
    }
    // Element footprint for the overlap check below. The Vector ops reach every
    // width this dialect carries - 8-bit integers and fp8, 16-bit integers and
    // half/bf16, 32-bit integers and float - so the size comes from the type
    // rather than a 2-or-4 assumption. Sub-byte types cannot reach here: the
    // per-op verifiers admit only byte-aligned elements.
    Type elemTy = cast<te::TensorType>(op->getOperand(0).getType()).getElemTy();
    int64_t elementBytes = 0;
    if (isa<HiFloat8Type>(elemTy) || isa<Fp8E8M0Type>(elemTy))
        elementBytes = 1;
    else if (elemTy.isIntOrFloat())
        elementBytes = elemTy.getIntOrFloatBitWidth() / 8;
    if (elementBytes <= 0)
        return op->emitOpError("requires a byte-aligned element type");
    int64_t bytes = count * elementBytes;
    int64_t footprint = ((bytes + 31) / 32) * 32;
    for (unsigned i = 1; i < offsets.size(); ++i) {
        if (offsets[0] != offsets[i] && offsets[0] < offsets[i] + footprint && offsets[i] < offsets[0] + footprint)
            return op->emitOpError("rejects partial destination/input overlap; exact in-place aliases are supported");
    }
    Builder builder(op->getContext());
    op->setAttr("te.element_count", builder.getI64IntegerAttr(count));
    op->setAttr("te.issue_domain", builder.getStringAttr("AIV"));
    op->setAttr("te.resource", builder.getStringAttr("V"));
    return success();
}

static LogicalResult validateDataTriple(Operation* op, StringRef target);

static LogicalResult validateCarryAction(Operation* op, StringRef target)
{
    auto tensorOf = [](Value value) -> MakeTensorOp { return value.getDefiningOp<MakeTensorOp>(); };
    auto carry = tensorOf(op->getOperand(1));
    if (!carry)
        return op->emitOpError("requires a direct local tensor view for the carry destination");
    auto ptr = carry.getPtr().getDefiningOp<MakeLocalPointerOp>();
    if (!ptr || ptr.getArgs().size() != 1)
        return op->emitOpError("requires a constant local UB byte offset");
    auto offset = getConstantIntValue(ptr.getArgs().front());
    if (!offset || *offset < 0 || *offset > std::numeric_limits<int32_t>::max() || *offset % 32 != 0)
        return op->emitOpError("requires a nonnegative static 32-byte-aligned UB offset for the carry view");
    if (!tensorOf(op->getOperand(0)) || !tensorOf(op->getOperand(2)) || !tensorOf(op->getOperand(3)))
        return op->emitOpError("requires direct local tensor views; indirect/sliced views are unsupported");
    return validateDataTriple(op, target);
}

// `select`'s operands are three data tensors and one packed mask. The data
// triple goes through the ordinary elementwise validator; the mask is checked
// as an eight-word UB view, because it is a register image rather than one
// element per lane.
static LogicalResult validateSelectAction(Operation* op, StringRef target)
{
    auto tensorOf = [](Value value) -> MakeTensorOp { return value.getDefiningOp<MakeTensorOp>(); };
    auto cond = tensorOf(op->getOperand(1));
    if (!cond)
        return op->emitOpError("requires a direct local tensor view for the mask");
    auto ptr = cond.getPtr().getDefiningOp<MakeLocalPointerOp>();
    if (!ptr || ptr.getArgs().size() != 1)
        return op->emitOpError("requires a constant local UB byte offset");
    auto offset = getConstantIntValue(ptr.getArgs().front());
    if (!offset || *offset < 0 || *offset > std::numeric_limits<int32_t>::max() || *offset % 32 != 0)
        return op->emitOpError("requires a nonnegative static 32-byte-aligned UB offset for the mask");
    // The data operands are dst(0), src0(2), src1(3); splice them into a
    // synthetic operand order for the elementwise validator by validating the
    // data slice directly.
    for (Value value : {op->getOperand(0), op->getOperand(2), op->getOperand(3)}) {
        if (!tensorOf(value))
            return op->emitOpError("requires direct local tensor views; indirect/sliced views are unsupported");
    }
    return validateDataTriple(op, target);
}

// ``histograms`` accumulates into a bin vector, so the destination shape
// legitimately differs from the source's: the element count comes from the
// source alone and the destination is only required to be a direct UB view.
static LogicalResult validateHistogramAction(Operation* op, StringRef target)
{
    if (target != "3510")
        return op->emitOpError("requires an explicit supported target (3510)");
    auto tensorOf = [](Value value) -> MakeTensorOp { return value.getDefiningOp<MakeTensorOp>(); };
    auto src = tensorOf(op->getOperand(1));
    if (!src)
        return op->emitOpError("requires direct local tensor views; indirect/sliced views are unsupported");
    for (Value value : {op->getOperand(0), op->getOperand(1)}) {
        auto ptr = tensorOf(value).getPtr().getDefiningOp<MakeLocalPointerOp>();
        if (!ptr || ptr.getArgs().size() != 1)
            return op->emitOpError("requires a constant local UB byte offset");
        auto offset = getConstantIntValue(ptr.getArgs().front());
        if (!offset || *offset < 0 || *offset > std::numeric_limits<int32_t>::max() || *offset % 32 != 0)
            return op->emitOpError("requires nonnegative static UB offsets aligned to 32 bytes");
    }
    LayoutAttr layout = cast<te::TensorType>(op->getOperand(1).getType()).getLayout();
    if (auto frame = src.getLayout().getDefiningOp<MakeFrameLayoutOp>()) {
        if (frame.getDims().size() != 2)
            return op->emitOpError("requires a static two-dimensional frame layout");
        auto m = getConstantIntValue(frame.getDims()[0]);
        auto n = getConstantIntValue(frame.getDims()[1]);
        if (!m || !n || *m <= 0 || *n <= 0)
            return op->emitOpError("requires positive static shape dimensions");
        layout = materializeFrameLayout(op->getContext(), layout.getPattern().getValue(), *m, *n, layout.getTrait());
    }
    SmallVector<int64_t> shape;
    if (!vectorTupleLeaves(layout.getShape(), shape) || shape.empty())
        return op->emitOpError("requires a static source shape");
    int64_t count = 1;
    for (int64_t dimension : shape) {
        if (dimension <= 0)
            return op->emitOpError("requires positive shape dimensions");
        count *= dimension;
    }
    Builder builder(op->getContext());
    op->setAttr("te.element_count", builder.getI64IntegerAttr(count));
    op->setAttr("te.issue_domain", builder.getStringAttr("AIV"));
    op->setAttr("te.resource", builder.getStringAttr("V"));
    return success();
}

// The elementwise shape agreement, applied to a destination and two sources
// that are operands 0, 2 and 3 of `select`. Kept separate from
// validateVectorAction because it must not see the mask operand.
// The shape agreement over two data views, and over three for `select`.
static LogicalResult validateDataPair(Operation* op, StringRef target, Value lhs, Value rhs)
{
    if (target != "3510")
        return op->emitOpError("requires an explicit supported target (3510)");
    SmallVector<Value> operands{lhs, rhs};
    SmallVector<int64_t> referenceShape, referenceStride;
    int64_t count = 0;
    for (auto [index, operand] : llvm::enumerate(operands)) {
        auto tensor = operand.getDefiningOp<MakeTensorOp>();
        auto ty = cast<te::TensorType>(operand.getType());
        LayoutAttr layout = ty.getLayout();
        if (auto frame = tensor.getLayout().getDefiningOp<MakeFrameLayoutOp>()) {
            if (frame.getDims().size() != 2)
                return op->emitOpError("requires a static two-dimensional frame layout");
            auto m = getConstantIntValue(frame.getDims()[0]);
            auto n = getConstantIntValue(frame.getDims()[1]);
            if (!m || !n || *m <= 0 || *n <= 0)
                return op->emitOpError("requires positive static shape dimensions");
            layout =
                materializeFrameLayout(op->getContext(), layout.getPattern().getValue(), *m, *n, layout.getTrait());
        }
        SmallVector<int64_t> shape, stride;
        if (!vectorTupleLeaves(layout.getShape(), shape) || !vectorTupleLeaves(layout.getStride(), stride) ||
            shape.empty() || shape.size() != stride.size())
            return op->emitOpError("requires a static shape and stride");
        if (index == 0) {
            referenceShape = shape;
            referenceStride = stride;
            count = 1;
            for (int64_t dimension : shape) {
                if (dimension <= 0)
                    return op->emitOpError("requires positive shape dimensions");
                count *= dimension;
            }
        } else if (shape != referenceShape || stride != referenceStride) {
            return op->emitOpError("requires identical operand shapes and physical mappings");
        }
    }
    Builder builder(op->getContext());
    op->setAttr("te.element_count", builder.getI64IntegerAttr(count));
    op->setAttr("te.issue_domain", builder.getStringAttr("AIV"));
    op->setAttr("te.resource", builder.getStringAttr("V"));
    return success();
}

static LogicalResult validateDataTriple(Operation* op, StringRef target)
{
    if (target != "3510")
        return op->emitOpError("requires an explicit supported target (3510)");
    SmallVector<int64_t> referenceShape, referenceStride;
    int64_t count = 1;
    unsigned index = 0;
    for (Value operand : {op->getOperand(0), op->getOperand(2), op->getOperand(3)}) {
        auto tensor = operand.getDefiningOp<MakeTensorOp>();
        auto ptr = tensor.getPtr().getDefiningOp<MakeLocalPointerOp>();
        auto offset = getConstantIntValue(ptr.getArgs().front());
        if (!offset || *offset < 0 || *offset % 32 != 0)
            return op->emitOpError("requires nonnegative static UB offsets aligned to 32 bytes");
        auto ty = cast<te::TensorType>(operand.getType());
        LayoutAttr layout = ty.getLayout();
        if (auto frame = tensor.getLayout().getDefiningOp<MakeFrameLayoutOp>()) {
            if (frame.getDims().size() != 2)
                return op->emitOpError("requires a static two-dimensional frame layout");
            auto m = getConstantIntValue(frame.getDims()[0]);
            auto n = getConstantIntValue(frame.getDims()[1]);
            if (!m || !n || *m <= 0 || *n <= 0)
                return op->emitOpError("requires positive static shape dimensions");
            layout =
                materializeFrameLayout(op->getContext(), layout.getPattern().getValue(), *m, *n, layout.getTrait());
        }
        SmallVector<int64_t> shape, stride;
        if (!vectorTupleLeaves(layout.getShape(), shape) || !vectorTupleLeaves(layout.getStride(), stride) ||
            shape.empty() || shape.size() != stride.size())
            return op->emitOpError("requires a static shape and stride");
        if (index == 0) {
            referenceShape = shape;
            referenceStride = stride;
            for (auto dimension : shape)
                count *= dimension;
        } else if (shape != referenceShape || stride != referenceStride) {
            return op->emitOpError("requires identical operand shapes and physical mappings");
        }
        ++index;
    }
    Builder builder(op->getContext());
    op->setAttr("te.element_count", builder.getI64IntegerAttr(count));
    op->setAttr("te.issue_domain", builder.getStringAttr("AIV"));
    op->setAttr("te.resource", builder.getStringAttr("V"));
    return success();
}

// Reductions collapse a whole tensor into lane 0 of the destination, so the
// elementwise validator above does not apply: dst need only hold one element,
// shapes legitimately differ, and the count comes from the *source* alone.
// The destination still has to be a direct, 32-byte-aligned UB view, and the
// source must be a dense ND/DN tensor of the same shape rules.
static LogicalResult validateReduceAction(Operation* op, StringRef target)
{
    if (target != "3510")
        return op->emitOpError("requires an explicit supported target (3510)");
    auto tensorOf = [](Value value) -> MakeTensorOp { return value.getDefiningOp<MakeTensorOp>(); };
    auto src = tensorOf(op->getOperand(1));
    auto dst = tensorOf(op->getOperand(0));
    if (!src || !dst)
        return op->emitOpError("requires direct local tensor views; indirect/sliced views are unsupported");
    for (Value value : {op->getOperand(0), op->getOperand(1)}) {
        auto ptr = tensorOf(value).getPtr().getDefiningOp<MakeLocalPointerOp>();
        if (!ptr || ptr.getArgs().size() != 1)
            return op->emitOpError("requires a constant local UB byte offset");
        auto offset = getConstantIntValue(ptr.getArgs().front());
        if (!offset || *offset < 0 || *offset > std::numeric_limits<int32_t>::max() || *offset % 32 != 0)
            return op->emitOpError(
                "requires nonnegative static UB offsets aligned to 32 bytes and within signed i32 range");
    }
    // Only the source's extent matters; the destination's contents beyond lane 0
    // are never read.
    auto srcTy = cast<te::TensorType>(op->getOperand(1).getType());
    LayoutAttr layout = srcTy.getLayout();
    if (auto frame = src.getLayout().getDefiningOp<MakeFrameLayoutOp>()) {
        auto m = getConstantIntValue(frame.getDims()[0]);
        auto n = getConstantIntValue(frame.getDims()[1]);
        if (!m || !n || *m <= 0 || *n <= 0)
            return op->emitOpError("requires positive static shape dimensions");
        layout = materializeFrameLayout(op->getContext(), layout.getPattern().getValue(), *m, *n, layout.getTrait());
    }
    switch (layout.getPattern().getValue()) {
        case LayoutPattern::ND:
        case LayoutPattern::ND_EXT:
        case LayoutPattern::DN:
        case LayoutPattern::DN_EXT:
            break;
        default:
            return op->emitOpError("requires a dense ND/DN layout; fractal arithmetic is unsupported");
    }
    SmallVector<int64_t> shape, stride;
    if (!vectorTupleLeaves(layout.getShape(), shape) || !vectorTupleLeaves(layout.getStride(), stride) ||
        shape.empty() || shape.size() != stride.size())
        return op->emitOpError("requires a static shape and stride");
    SmallVector<std::pair<int64_t, int64_t>> modes;
    for (size_t i = 0; i < shape.size(); ++i) {
        if (shape[i] <= 0 || stride[i] < 0)
            return op->emitOpError("requires positive shape dimensions and nonnegative strides");
        if (shape[i] == 1)
            stride[i] = 0;
        else
            modes.emplace_back(stride[i], shape[i]);
    }
    std::sort(modes.begin(), modes.end());
    int64_t count = 1;
    for (auto [step, dimension] : modes) {
        if (step != count)
            return op->emitOpError("requires a dense nonoverlapping layout without gaps or broadcast");
        if (dimension > std::numeric_limits<int32_t>::max() / count)
            return op->emitOpError("element count exceeds the supported i32 range");
        count *= dimension;
    }
    Builder builder(op->getContext());
    op->setAttr("te.reduce_count", builder.getI64IntegerAttr(count));
    op->setAttr("te.issue_domain", builder.getStringAttr("AIV"));
    op->setAttr("te.resource", builder.getStringAttr("V"));
    return success();
}

// One wrapper per operation, matching the PyAscTe* helpers jit.py emits. Every
// operation in the set is named explicitly so that adding one to the op list
// without a helper fails to compile rather than lowering to a neighbour's call.
template <typename Op>
static StringRef vectorArithmeticCallee()
{
    if constexpr (std::is_same_v<Op, AddOp>)
        return "PyAscTeAdd";
    else if constexpr (std::is_same_v<Op, MulOp>)
        return "PyAscTeMul";
    else if constexpr (std::is_same_v<Op, SubOp>)
        return "PyAscTeSub";
    else if constexpr (std::is_same_v<Op, DivOp>)
        return "PyAscTeDiv";
    else if constexpr (std::is_same_v<Op, MaxOp>)
        return "PyAscTeMax";
    else if constexpr (std::is_same_v<Op, AbsOp>)
        return "PyAscTeAbs";
    else if constexpr (std::is_same_v<Op, NegOp>)
        return "PyAscTeNeg";
    else if constexpr (std::is_same_v<Op, ReluOp>)
        return "PyAscTeRelu";
    else if constexpr (std::is_same_v<Op, ExpOp>)
        return "PyAscTeExp";
    else if constexpr (std::is_same_v<Op, LnOp>)
        return "PyAscTeLn";
    else if constexpr (std::is_same_v<Op, LogOp>)
        return "PyAscTeLog";
    else if constexpr (std::is_same_v<Op, Log2Op>)
        return "PyAscTeLog2";
    else if constexpr (std::is_same_v<Op, SqrtOp>)
        return "PyAscTeSqrt";
    else if constexpr (std::is_same_v<Op, TruncOp>)
        return "PyAscTeTrunc";
    else if constexpr (std::is_same_v<Op, NotOp>)
        return "PyAscTeBitNot";
    else if constexpr (std::is_same_v<Op, AbsDiffOp>)
        return "PyAscTeAbsDiff";
    else if constexpr (std::is_same_v<Op, FmaOp>)
        return "PyAscTeFma";
    else if constexpr (std::is_same_v<Op, AndOp>)
        return "PyAscTeBitAnd";
    else if constexpr (std::is_same_v<Op, OrOp>)
        return "PyAscTeBitOr";
    else if constexpr (std::is_same_v<Op, XorOp>)
        return "PyAscTeBitXor";
    else if constexpr (std::is_same_v<Op, MaddOp>)
        return "PyAscTeMadd";
    else if constexpr (std::is_same_v<Op, MulaOp>)
        return "PyAscTeMula";
    else if constexpr (std::is_same_v<Op, ShiftLeftOp>)
        return "PyAscTeShiftLeft";
    else if constexpr (std::is_same_v<Op, ShiftRightOp>)
        return "PyAscTeShiftRight";
    else if constexpr (std::is_same_v<Op, PreluOp>)
        return "PyAscTePrelu";
    else if constexpr (std::is_same_v<Op, ExpDiffOp>)
        return "PyAscTeExpDiff";
    else
        return "PyAscTeMin";
}

// Reductions. One wrapper per op; the scope and the source/destination dtype
// pair ride as template arguments, because upstream spells all three of
// `reduce_scope` and the element types in `<...>`.
template <typename Op>
static StringRef vectorReduceCallee()
{
    if constexpr (std::is_same_v<Op, ReduceSumOp>)
        return "PyAscTeReduceSum";
    else if constexpr (std::is_same_v<Op, ReduceMaxOp>)
        return "PyAscTeReduceMax";
    else
        return "PyAscTeReduceMin";
}

template <typename Op>
struct VectorReduceLowering : OpRewritePattern<Op> {
    using OpRewritePattern<Op>::OpRewritePattern;
    LogicalResult matchAndRewrite(Op op, PatternRewriter& rewriter) const override
    {
        auto count = op->template getAttrOfType<IntegerAttr>("te.reduce_count");
        if (!count)
            return op.emitOpError("is missing validated reduction metadata");
        static const llvm::StringMap<StringRef> cppTypes{
            {"f16", "half"},    {"bf16", "bfloat16_t"}, {"f32", "float"},   {"i16", "int16_t"},
            {"i32", "int32_t"}, {"u16", "uint16_t"},    {"u32", "uint32_t"}};
        // Signed and unsigned integers of one width differ only by signedness, so
        // the key is chosen in two steps rather than one long ternary.
        auto cppName = [&](Type element) -> StringRef {
            if (element.isF16())
                return "half";
            if (element.isBF16())
                return "bfloat16_t";
            if (element.isF32())
                return "float";
            if (!element.isIntOrFloat())
                return "";
            bool unsignedType = !element.isSignlessInteger();
            unsigned bits = element.getIntOrFloatBitWidth();
            if (unsignedType)
                return bits == 16 ? "uint16_t" : bits == 32 ? "uint32_t" : "";
            return bits == 16 ? "int16_t" : bits == 32 ? "int32_t" : "";
        };
        StringRef dstType = cppName(cast<te::TensorType>(op.getDst().getType()).getElemTy());
        StringRef srcType = cppName(cast<te::TensorType>(op.getSrc().getType()).getElemTy());
        // Every wrapper takes its element type explicitly: `reduce_sum` may widen
        // so it needs the pair, and min/max name theirs after the scope even though
        // both are the source type -- the emitted wrapper's DataType is otherwise
        // never mentioned in its signature and so cannot be deduced.
        SmallVector<Attribute> targs;
        // The enumerator needs its namespace: the emitted file has no `using`
        // directive for the experimental layer.
        targs.push_back(
            emitc::OpaqueAttr::get(
                rewriter.getContext(), "asc::te::experimental::reduce_scope::" + op.getScope().str()));
        // `PyAscTeReduceSum<SCOPE, DstType, SrcType>` mirrors the intrinsic's own
        // order: the destination is named first because it cannot be deduced.
        if constexpr (std::is_same_v<Op, ReduceSumOp>)
            targs.push_back(emitc::OpaqueAttr::get(rewriter.getContext(), dstType));
        targs.push_back(emitc::OpaqueAttr::get(rewriter.getContext(), srcType));
        Value operands[] = {op.getDst(), op.getSrc(), constI32(rewriter, op.getLoc(), count.getInt())};
        createCall(
            rewriter, op.getLoc(), TypeRange{}, vectorReduceCallee<Op>(), rewriter.getArrayAttr(targs), operands);
        rewriter.eraseOp(op);
        return success();
    }
};

// ``prelu`` carries the same (dst, src, slope, count) shape as the binary
// arithmetic wrappers; only the operand names differ, so it needs its own
// pattern rather than the generic VectorArithmeticLowering.
struct VectorPreluLowering : OpRewritePattern<PreluOp> {
    using OpRewritePattern<PreluOp>::OpRewritePattern;
    LogicalResult matchAndRewrite(PreluOp op, PatternRewriter& rewriter) const override
    {
        auto count = op->getAttrOfType<IntegerAttr>("te.element_count");
        if (!count)
            return op.emitOpError("is missing validated Vector layout metadata");
        Value operands[] = {op.getDst(), op.getSrc(), op.getSlope(), constI32(rewriter, op.getLoc(), count.getInt())};
        createCall(rewriter, op.getLoc(), TypeRange{}, "PyAscTePrelu", ArrayAttr(), operands);
        rewriter.eraseOp(op);
        return success();
    }
};

// ``leaky_relu`` carries its slope as an F64 attribute, so the emitted call gets
// a literal cast to the element type rather than a traced operand.
struct VectorLeakyReluLowering : OpRewritePattern<LeakyReluOp> {
    using OpRewritePattern<LeakyReluOp>::OpRewritePattern;
    LogicalResult matchAndRewrite(LeakyReluOp op, PatternRewriter& rewriter) const override
    {
        auto count = op->getAttrOfType<IntegerAttr>("te.element_count");
        if (!count)
            return op.emitOpError("is missing validated Vector layout metadata");
        Type element = cast<te::TensorType>(op.getDst().getType()).getElemTy();
        StringRef cppType = element.isF16() ? "half" : "float";
        std::string literal =
            "static_cast<" + cppType.str() + ">(" + std::to_string(op.getSlope().convertToDouble()) + ")";
        Value operands[] = {
            op.getDst(), op.getSrc(), constOpaque(rewriter, op.getLoc(), literal, cppType),
            constI32(rewriter, op.getLoc(), count.getInt())};
        createCall(rewriter, op.getLoc(), TypeRange{}, "PyAscTeLeakyRelu", ArrayAttr(), operands);
        rewriter.eraseOp(op);
        return success();
    }
};

// ``iota`` takes its order as a template argument (`iota<order, T>(start)`) and
// has no source tensor, so the emitted call carries one operand - the start
// literal - plus the order in the template argument list.
struct VectorIotaLowering : OpRewritePattern<IotaOp> {
    using OpRewritePattern<IotaOp>::OpRewritePattern;
    LogicalResult matchAndRewrite(IotaOp op, PatternRewriter& rewriter) const override
    {
        auto count = op->getAttrOfType<IntegerAttr>("te.element_count");
        if (!count)
            return op.emitOpError("is missing validated Vector layout metadata");
        Type element = cast<te::TensorType>(op.getDst().getType()).getElemTy();
        // The impl's static_assert list, spelled as the C++ type.
        StringRef cppType = element.isF16() ? "half" : element.isF32() ? "float" : "";
        std::string elementType = element.isInteger(8)  ? "int8_t" :
                                  element.isInteger(16) ? "int16_t" :
                                  element.isInteger(32) ? "int32_t" :
                                                          cppType.str();
        std::string literal =
            "static_cast<" + elementType + ">(" + std::to_string(op.getStart().convertToDouble()) + ")";
        // The template-argument printer accepts IntegerAttr, TypeAttr and
        // emitc::OpaqueAttr only; an enumerator is an opaque C++ token.
        auto order = emitc::OpaqueAttr::get(rewriter.getContext(), "iota_order::" + op.getOrder().str());
        Value operands[] = {
            constOpaque(rewriter, op.getLoc(), literal, elementType), constI32(rewriter, op.getLoc(), count.getInt())};
        createCall(rewriter, op.getLoc(), TypeRange{}, "PyAscTeIota", rewriter.getArrayAttr({order}), operands);
        rewriter.eraseOp(op);
        return success();
    }
};

// A ratio-2 widening: 16-bit source, integer 32-bit destination. Mirrors the
// predicate in Ops.cpp; it is restated here because the verifier's copy is
// static to that file.
static bool isWidening2Cast(Type dstElement, Type srcElement)
{
    auto is16 = [](Type t) { return t.isF16() || t.isBF16() || t.isInteger(16); };
    return is16(srcElement) && dstElement.isInteger(32);
}

// ``cast<Dst, opt>(src)`` needs three things in the emitted call: the
// destination element type as a template argument, the options as a
// `cast_options{...}` value, and the count. The options are a constexpr
// aggregate in the devkit's own gtest spelling, so they are emitted as one
// opaque C++ token rather than three separate ones.
struct VectorCastLowering : OpRewritePattern<CastOp> {
    using OpRewritePattern<CastOp>::OpRewritePattern;
    LogicalResult matchAndRewrite(CastOp op, PatternRewriter& rewriter) const override
    {
        auto count = op->getAttrOfType<IntegerAttr>("te.element_count");
        if (!count)
            return op.emitOpError("is missing validated Vector layout metadata");
        Type element = cast<te::TensorType>(op.getDst().getType()).getElemTy();
        static const llvm::StringMap<StringRef> cppTypes{
            {"f16", "half"}, {"bf16", "bfloat16_t"}, {"f32", "float"}, {"i16", "int16_t"}, {"i32", "int32_t"}};
        auto entry = cppTypes.find(
            element.isF16()       ? "f16" :
            element.isBF16()      ? "bf16" :
            element.isF32()       ? "f32" :
            element.isInteger(16) ? "i16" :
                                    "i32");
        StringRef cppType = entry == cppTypes.end() ? "float" : entry->second;
        // The options ride as a template argument naming a namespace-scope
        // constexpr object, because `cast` takes them by reference and a
        // reference non-type template parameter cannot bind to a temporary.
        auto dstType = emitc::OpaqueAttr::get(rewriter.getContext(), cppType);
        auto optionFor = [&](StringRef layout) {
            return emitc::OpaqueAttr::get(
                rewriter.getContext(),
                "PyAscTeCastOpt_" + layout.str() + "_" + op.getRound().str() + "_" + op.getSat().str());
        };

        // A ratio-2 widening is two casts plus an interleaved store, and the two
        // parities are te's business: the caller names a rounding/saturation
        // policy, not which half of the source register to convert first. So the
        // op's `layout` is ignored here and the parities are fixed at zero/one -
        // the pair the conversion table instantiates for every widening pair.
        Type srcElement = cast<te::TensorType>(op.getSrc().getType()).getElemTy();
        bool widening = isWidening2Cast(element, srcElement);
        SmallVector<Attribute> targs{dstType};
        if (widening)
            targs.push_back(optionFor("zero")), targs.push_back(optionFor("one"));
        else
            targs.push_back(optionFor(op.getLayout()));
        Value operands[] = {op.getDst(), op.getSrc(), constI32(rewriter, op.getLoc(), count.getInt())};
        createCall(
            rewriter, op.getLoc(), TypeRange{}, widening ? "PyAscTeCastWiden2" : "PyAscTeCast",
            rewriter.getArrayAttr(targs), operands);
        rewriter.eraseOp(op);
        return success();
    }
};

template <typename Op>
static StringRef vectorCarryCallee()
{
    if constexpr (std::is_same_v<Op, AddCarryOp>)
        return "PyAscTeAddCarry";
    else
        return "PyAscTeSubCarry";
}

// Both mask-shaped ops need their own validator: one operand is eight mask
// words and the other is one element per lane, so the elementwise agreement
// would reject a correct kernel.
static LogicalResult validateMaskPairing(Operation* op, StringRef target)
{
    if (target != "3510")
        return op->emitOpError("requires an explicit supported target (3510)");
    auto tensorOf = [](Value value) -> MakeTensorOp { return value.getDefiningOp<MakeTensorOp>(); };
    int64_t dataCount = 0;
    SmallVector<Value> operands{op->getOperand(0), op->getOperand(1)};
    for (auto [index, value] : llvm::enumerate(operands)) {
        auto tensor = tensorOf(value);
        if (!tensor)
            return op->emitOpError("requires direct local tensor views; indirect/sliced views are unsupported");
        auto ptr = tensor.getPtr().getDefiningOp<MakeLocalPointerOp>();
        if (!ptr || ptr.getArgs().size() != 1)
            return op->emitOpError("requires a constant local UB byte offset");
        auto offset = getConstantIntValue(ptr.getArgs().front());
        if (!offset || *offset < 0 || *offset > std::numeric_limits<int32_t>::max() || *offset % 32 != 0)
            return op->emitOpError("requires nonnegative static UB offsets aligned to 32 bytes");
        // `expand`'s data view is its destination (index 0); the condition
        // (index 1) is the mask. The mask is eight words and says nothing about
        // how many lanes the op covers, so the count comes from the data view.
        auto ty = cast<te::TensorType>(value.getType());
        bool isMask = index == 1;
        if (!isMask && dataCount == 0) {
            LayoutAttr layout = ty.getLayout();
            if (auto frame = tensor.getLayout().getDefiningOp<MakeFrameLayoutOp>()) {
                if (frame.getDims().size() != 2)
                    return op->emitOpError("requires a static two-dimensional frame layout");
                auto m = getConstantIntValue(frame.getDims()[0]);
                auto n = getConstantIntValue(frame.getDims()[1]);
                if (!m || !n || *m <= 0 || *n <= 0)
                    return op->emitOpError("requires positive static shape dimensions");
                layout =
                    materializeFrameLayout(op->getContext(), layout.getPattern().getValue(), *m, *n, layout.getTrait());
            }
            SmallVector<int64_t> shape;
            if (!vectorTupleLeaves(layout.getShape(), shape) || shape.empty())
                return op->emitOpError("requires a static data shape");
            dataCount = 1;
            for (int64_t dimension : shape) {
                if (dimension <= 0)
                    return op->emitOpError("requires positive shape dimensions");
                dataCount *= dimension;
            }
        }
    }
    if (dataCount <= 0)
        return op->emitOpError("requires a static data shape");
    Builder builder(op->getContext());
    op->setAttr("te.element_count", builder.getI64IntegerAttr(dataCount));
    op->setAttr("te.issue_domain", builder.getStringAttr("AIV"));
    op->setAttr("te.resource", builder.getStringAttr("V"));
    return success();
}

// ``expand`` reads the packed mask view and writes data lanes; the reverse of
// ``select``'s pairing, so it gets its own validator for the same reason.
struct VectorExpandLowering : OpRewritePattern<ExpandOp> {
    using OpRewritePattern<ExpandOp>::OpRewritePattern;
    LogicalResult matchAndRewrite(ExpandOp op, PatternRewriter& rewriter) const override
    {
        auto count = op->getAttrOfType<IntegerAttr>("te.element_count");
        if (!count)
            return op.emitOpError("is missing validated Vector layout metadata");
        Type element = cast<te::TensorType>(op.getDst().getType()).getElemTy();
        StringRef cppType =
            element.getIntOrFloatBitWidth() == 8  ? (element.isSignlessInteger() ? "int8_t" : "uint8_t") :
            element.getIntOrFloatBitWidth() == 16 ? (element.isSignlessInteger() ? "int16_t" : "uint16_t") :
                                                    (element.isSignlessInteger() ? "int32_t" : "uint32_t");
        auto targs = rewriter.getArrayAttr({emitc::OpaqueAttr::get(rewriter.getContext(), cppType)});
        Value operands[] = {op.getDst(), op.getCond(), constI32(rewriter, op.getLoc(), count.getInt())};
        createCall(rewriter, op.getLoc(), TypeRange{}, "PyAscTeExpand", targs, operands);
        rewriter.eraseOp(op);
        return success();
    }
};

// ``fill_`` broadcasts a scalar over the whole tensor; the literal rides as a
// typed constant so the emitted call does not need a conversion.
struct VectorRegFillLowering : OpRewritePattern<RegFillOp> {
    using OpRewritePattern<RegFillOp>::OpRewritePattern;
    LogicalResult matchAndRewrite(RegFillOp op, PatternRewriter& rewriter) const override
    {
        auto count = op->getAttrOfType<IntegerAttr>("te.element_count");
        if (!count)
            return op.emitOpError("is missing validated Vector layout metadata");
        Type element = cast<te::TensorType>(op.getDst().getType()).getElemTy();
        StringRef cppType = element.isF16()       ? "half" :
                            element.isBF16()      ? "bfloat16_t" :
                            element.isF32()       ? "float" :
                            element.isInteger(8)  ? (element.isSignlessInteger() ? "int8_t" : "uint8_t") :
                            element.isInteger(16) ? (element.isSignlessInteger() ? "int16_t" : "uint16_t") :
                                                    (element.isSignlessInteger() ? "int32_t" : "uint32_t");
        std::string literal =
            "static_cast<" + cppType.str() + ">(" + std::to_string(op.getValue().convertToDouble()) + ")";
        Value operands[] = {
            op.getDst(), constOpaque(rewriter, op.getLoc(), literal, cppType),
            constI32(rewriter, op.getLoc(), count.getInt())};
        auto targs = rewriter.getArrayAttr({emitc::OpaqueAttr::get(rewriter.getContext(), cppType)});
        createCall(rewriter, op.getLoc(), TypeRange{}, "PyAscTeRegFill", targs, operands);
        rewriter.eraseOp(op);
        return success();
    }
};

struct VectorCompressLowering : OpRewritePattern<CompressOp> {
    using OpRewritePattern<CompressOp>::OpRewritePattern;
    LogicalResult matchAndRewrite(CompressOp op, PatternRewriter& rewriter) const override
    {
        auto count = op->getAttrOfType<IntegerAttr>("te.element_count");
        if (!count)
            return op.emitOpError("is missing validated Vector layout metadata");
        Type element = cast<te::TensorType>(op.getDst().getType()).getElemTy();
        StringRef cppType = element.isInteger(32) && !element.isSignlessInteger() ? "uint32_t" : "int32_t";
        auto targs = rewriter.getArrayAttr({emitc::OpaqueAttr::get(rewriter.getContext(), cppType)});
        Value operands[] = {op.getDst(), op.getSrc(), op.getCond(), constI32(rewriter, op.getLoc(), count.getInt())};
        createCall(rewriter, op.getLoc(), TypeRange{}, "PyAscTeCompress", targs, operands);
        rewriter.eraseOp(op);
        return success();
    }
};

struct VectorMoveMaskLowering : OpRewritePattern<MoveMaskOp> {
    using OpRewritePattern<MoveMaskOp>::OpRewritePattern;
    LogicalResult matchAndRewrite(MoveMaskOp op, PatternRewriter& rewriter) const override
    {
        Type element = cast<te::TensorType>(op.getSrc().getType()).getElemTy();
        StringRef cppType = element.getIntOrFloatBitWidth() == 16 ? "uint16_t" : "uint32_t";
        auto targs = rewriter.getArrayAttr(
            {rewriter.getI32IntegerAttr(op.getOffset()), emitc::OpaqueAttr::get(rewriter.getContext(), cppType)});
        Value operands[] = {op.getDst(), op.getSrc()};
        createCall(rewriter, op.getLoc(), TypeRange{}, "PyAscTeMoveMask", targs, operands);
        rewriter.eraseOp(op);
        return success();
    }
};

// ``histograms`` accumulates into a bin vector, so its destination shape is// ``histograms`` accumulates into a bin
// vector, so its destination shape is not the source's and it needs the validator that reads the count from the source
// alone.
struct VectorHistogramsLowering : OpRewritePattern<HistogramsOp> {
    using OpRewritePattern<HistogramsOp>::OpRewritePattern;
    LogicalResult matchAndRewrite(HistogramsOp op, PatternRewriter& rewriter) const override
    {
        auto count = op->getAttrOfType<IntegerAttr>("te.element_count");
        if (!count)
            return op.emitOpError("is missing validated Vector layout metadata");
        auto options = emitc::OpaqueAttr::get(
            rewriter.getContext(), "PyAscTeHistogramOpt_" + op.getHalf().str() + "_" + op.getMode().str());
        auto targs = rewriter.getArrayAttr({options});
        Value operands[] = {op.getDst(), op.getSrc(), constI32(rewriter, op.getLoc(), count.getInt())};
        createCall(rewriter, op.getLoc(), TypeRange{}, "PyAscTeHistograms", targs, operands);
        rewriter.eraseOp(op);
        return success();
    }
};

// ``move`` merges into its destination, so it takes a mask operand like// ``move`` merges into its destination, so it
// takes a mask operand like// ``move`` merges into its destination, so it takes a mask operand like// ``move`` merges
// into its destination, so it takes a mask operand like// ``move`` merges into its destination, so it takes a mask
// operand like
// ``select`` but reads the destination as well.
struct VectorMoveLowering : OpRewritePattern<MoveOp> {
    using OpRewritePattern<MoveOp>::OpRewritePattern;
    LogicalResult matchAndRewrite(MoveOp op, PatternRewriter& rewriter) const override
    {
        auto count = op->getAttrOfType<IntegerAttr>("te.element_count");
        if (!count)
            return op.emitOpError("is missing validated Vector layout metadata");
        Type element = cast<te::TensorType>(op.getDst().getType()).getElemTy();
        StringRef cppType = element.isF16()       ? "half" :
                            element.isBF16()      ? "bfloat16_t" :
                            element.isF32()       ? "float" :
                            element.isInteger(8)  ? (element.isSignlessInteger() ? "int8_t" : "uint8_t") :
                            element.isInteger(16) ? (element.isSignlessInteger() ? "int16_t" : "uint16_t") :
                                                    (element.isSignlessInteger() ? "int32_t" : "uint32_t");
        auto targs = rewriter.getArrayAttr({emitc::OpaqueAttr::get(rewriter.getContext(), cppType)});
        Value operands[] = {op.getDst(), op.getSrc(), op.getCond(), constI32(rewriter, op.getLoc(), count.getInt())};
        createCall(rewriter, op.getLoc(), TypeRange{}, "PyAscTeMove", targs, operands);
        rewriter.eraseOp(op);
        return success();
    }
};

// ``move`` takes a mask condition alongside two data views, so it needs the
// same split validation `select` gets.
static LogicalResult validateMoveAction(Operation* op, StringRef target)
{
    auto tensorOf = [](Value value) -> MakeTensorOp { return value.getDefiningOp<MakeTensorOp>(); };
    SmallVector<Value> data{op->getOperand(0), op->getOperand(2)};
    for (Value value : {op->getOperand(0), op->getOperand(1), op->getOperand(2)}) {
        auto tensor = tensorOf(value);
        if (!tensor)
            return op->emitOpError("requires direct local tensor views; indirect/sliced views are unsupported");
        auto ptr = tensor.getPtr().getDefiningOp<MakeLocalPointerOp>();
        if (!ptr || ptr.getArgs().size() != 1)
            return op->emitOpError("requires a constant local UB byte offset");
        auto offset = getConstantIntValue(ptr.getArgs().front());
        if (!offset || *offset < 0 || *offset > std::numeric_limits<int32_t>::max() || *offset % 32 != 0)
            return op->emitOpError("requires nonnegative static UB offsets aligned to 32 bytes");
    }
    return validateDataPair(op, target, data[0], data[1]);
}

// ``pack``/``unpack`` change only the element width// ``pack``/``unpack`` change only the element width//
// ``pack``/``unpack`` change only the element width, so they take two element types and one part selector, and the two
// views advance differently: one source register of 16-bit elements is half a register of 32-bit ones.
template <typename Op>
static StringRef vectorPackCallee()
{
    if constexpr (std::is_same_v<Op, PackOp>)
        return "PyAscTePack";
    else
        return "PyAscTeUnpack";
}

template <typename Op>
struct VectorPackLowering : OpRewritePattern<Op> {
    using OpRewritePattern<Op>::OpRewritePattern;
    LogicalResult matchAndRewrite(Op op, PatternRewriter& rewriter) const override
    {
        auto count = op->template getAttrOfType<IntegerAttr>("te.element_count");
        if (!count)
            return op.emitOpError("is missing validated Vector layout metadata");
        auto cppName = [](Type element) -> StringRef {
            unsigned bits = element.getIntOrFloatBitWidth();
            bool signless = !element.isSignlessInteger();
            if (bits == 8)
                return signless ? "uint8_t" : "int8_t";
            if (bits == 16)
                return signless ? "uint16_t" : "int16_t";
            return signless ? "uint32_t" : "int32_t";
        };
        StringRef dstType = cppName(cast<te::TensorType>(op.getDst().getType()).getElemTy());
        StringRef srcType = cppName(cast<te::TensorType>(op.getSrc().getType()).getElemTy());
        auto targs = rewriter.getArrayAttr(
            {emitc::OpaqueAttr::get(
                 rewriter.getContext(), "asc::te::experimental::high_low_part::" + op.getPart().str()),
             emitc::OpaqueAttr::get(rewriter.getContext(), dstType),
             emitc::OpaqueAttr::get(rewriter.getContext(), srcType)});
        Value operands[] = {op.getDst(), op.getSrc(), constI32(rewriter, op.getLoc(), count.getInt())};
        createCall(rewriter, op.getLoc(), TypeRange{}, vectorPackCallee<Op>(), targs, operands);
        rewriter.eraseOp(op);
        return success();
    }
};

// The carry pair has two destinations of different kinds// The carry pair has two destinations of different kinds - a
// data view and a packed mask view - so it needs its own validator: the elementwise shape agreement cannot hold between
// a data tensor and eight mask words.
template <typename CarryOp>
struct VectorCarryLowering : OpRewritePattern<CarryOp> {
    using OpRewritePattern<CarryOp>::OpRewritePattern;
    LogicalResult matchAndRewrite(CarryOp op, PatternRewriter& rewriter) const override
    {
        auto count = op->template getAttrOfType<IntegerAttr>("te.element_count");
        if (!count)
            return op.emitOpError("is missing validated Vector layout metadata");
        Type element = cast<te::TensorType>(op.getDst().getType()).getElemTy();
        StringRef cppType = element.isSignlessInteger() ? "int32_t" : "uint32_t";
        auto targs = rewriter.getArrayAttr({emitc::OpaqueAttr::get(rewriter.getContext(), cppType)});
        Value operands[] = {
            op.getDst(), op.getCarry(), op.getSrc0(), op.getSrc1(), constI32(rewriter, op.getLoc(), count.getInt())};
        createCall(rewriter, op.getLoc(), TypeRange{}, vectorCarryCallee<CarryOp>(), targs, operands);
        rewriter.eraseOp(op);
        return success();
    }
};

// ``select`` is the one Vector op with a mask operand. The condition rides as a
// fourth tensor; the emitted helper loads it as a mask register.
struct VectorSelectLowering : OpRewritePattern<SelectOp> {
    using OpRewritePattern<SelectOp>::OpRewritePattern;
    LogicalResult matchAndRewrite(SelectOp op, PatternRewriter& rewriter) const override
    {
        auto count = op->getAttrOfType<IntegerAttr>("te.element_count");
        if (!count)
            return op.emitOpError("is missing validated Vector layout metadata");
        Type element = cast<te::TensorType>(op.getDst().getType()).getElemTy();
        StringRef cppType = element.isF16()       ? "half" :
                            element.isBF16()      ? "bfloat16_t" :
                            element.isF32()       ? "float" :
                            element.isInteger(8)  ? (element.isSignlessInteger() ? "int8_t" : "uint8_t") :
                            element.isInteger(16) ? (element.isSignlessInteger() ? "int16_t" : "uint16_t") :
                                                    (element.isSignlessInteger() ? "int32_t" : "uint32_t");
        auto targs = rewriter.getArrayAttr({emitc::OpaqueAttr::get(rewriter.getContext(), cppType)});
        Value operands[] = {
            op.getDst(), op.getSrc0(), op.getSrc1(), op.getCond(), constI32(rewriter, op.getLoc(), count.getInt())};
        createCall(rewriter, op.getLoc(), TypeRange{}, "PyAscTeSelect", targs, operands);
        rewriter.eraseOp(op);
        return success();
    }
};

// ``make_mask`` has no source: the pattern and the lane-granularity dtype are
// both template arguments, and the destination is the eight-word packed view.
struct VectorMakeMaskLowering : OpRewritePattern<MakeMaskOp> {
    using OpRewritePattern<MakeMaskOp>::OpRewritePattern;
    LogicalResult matchAndRewrite(MakeMaskOp op, PatternRewriter& rewriter) const override
    {
        SmallVector<Attribute> targs{
            emitc::OpaqueAttr::get(
                rewriter.getContext(), "asc::te::experimental::mask_pattern::" + op.getPattern().str()),
            emitc::OpaqueAttr::get(rewriter.getContext(), op.getDtype().str())};
        Value operands[] = {op.getDst()};
        createCall(rewriter, op.getLoc(), TypeRange{}, "PyAscTeMakeMask", rewriter.getArrayAttr(targs), operands);
        rewriter.eraseOp(op);
        return success();
    }
};

// ``muls_cast`` scales by a scalar and narrows float -> half in one step, so it
// needs `cast`'s two-element-type shape *and* `leaky_relu`'s scalar literal.
struct VectorMulsCastLowering : OpRewritePattern<MulsCastOp> {
    using OpRewritePattern<MulsCastOp>::OpRewritePattern;
    LogicalResult matchAndRewrite(MulsCastOp op, PatternRewriter& rewriter) const override
    {
        auto count = op->getAttrOfType<IntegerAttr>("te.element_count");
        if (!count)
            return op.emitOpError("is missing validated Vector layout metadata");
        std::string literal = "static_cast<float>(" + std::to_string(op.getScale().convertToDouble()) + ")";
        Value operands[] = {
            op.getDst(), op.getSrc(), constOpaque(rewriter, op.getLoc(), literal, "float"),
            constI32(rewriter, op.getLoc(), count.getInt())};
        createCall(rewriter, op.getLoc(), TypeRange{}, "PyAscTeMulsCast", ArrayAttr(), operands);
        rewriter.eraseOp(op);
        return success();
    }
};

// ``axpy`` is the accumulator shape with a scalar factor, so it needs both the
// destination-as-input lowering and a literal cast like leaky_relu's.
struct VectorAxpyLowering : OpRewritePattern<AxpyOp> {
    using OpRewritePattern<AxpyOp>::OpRewritePattern;
    LogicalResult matchAndRewrite(AxpyOp op, PatternRewriter& rewriter) const override
    {
        auto count = op->getAttrOfType<IntegerAttr>("te.element_count");
        if (!count)
            return op.emitOpError("is missing validated Vector layout metadata");
        Type element = cast<te::TensorType>(op.getDst().getType()).getElemTy();
        StringRef cppType = element.isF16() ? "half" : "float";
        std::string literal =
            "static_cast<" + cppType.str() + ">(" + std::to_string(op.getScale().convertToDouble()) + ")";
        Value operands[] = {
            op.getDst(), op.getSrc(), constOpaque(rewriter, op.getLoc(), literal, cppType),
            constI32(rewriter, op.getLoc(), count.getInt())};
        createCall(rewriter, op.getLoc(), TypeRange{}, "PyAscTeAxpy", ArrayAttr(), operands);
        rewriter.eraseOp(op);
        return success();
    }
};

template <typename Op>
struct VectorArithmeticLowering : OpRewritePattern<Op> {
    using OpRewritePattern<Op>::OpRewritePattern;
    LogicalResult matchAndRewrite(Op op, PatternRewriter& rewriter) const override
    {
        auto count = op->template getAttrOfType<IntegerAttr>("te.element_count");
        if (!count)
            return op.emitOpError("is missing validated Vector layout metadata");
        Value operands[] = {op.getDst(), op.getLhs(), op.getRhs(), constI32(rewriter, op.getLoc(), count.getInt())};
        createCall(rewriter, op.getLoc(), TypeRange{}, vectorArithmeticCallee<Op>(), ArrayAttr(), operands);
        rewriter.eraseOp(op);
        return success();
    }
};

// Accumulator composites (``madd`` / ``mula``). The upstream register call takes
// the destination accumulator by non-const reference and returns it, so the
// emitted wrapper has the same (dst, src0, src1, count) shape as the binary
// arithmetic wrappers - the difference is entirely inside the VF body, which
// loads dst as well as writing it.
template <typename Op>
static StringRef vectorAccumulatorCallee()
{
    if constexpr (std::is_same_v<Op, MaddOp>)
        return "PyAscTeMadd";
    else
        return "PyAscTeMula";
}

template <typename Op>
struct VectorAccumulatorLowering : OpRewritePattern<Op> {
    using OpRewritePattern<Op>::OpRewritePattern;
    LogicalResult matchAndRewrite(Op op, PatternRewriter& rewriter) const override
    {
        auto count = op->template getAttrOfType<IntegerAttr>("te.element_count");
        if (!count)
            return op.emitOpError("is missing validated Vector layout metadata");
        Value operands[] = {op.getDst(), op.getSrc0(), op.getSrc1(), constI32(rewriter, op.getLoc(), count.getInt())};
        createCall(rewriter, op.getLoc(), TypeRange{}, vectorAccumulatorCallee<Op>(), ArrayAttr(), operands);
        rewriter.eraseOp(op);
        return success();
    }
};

// ``fma`` takes three sources; the VF helper evaluates the register expression
// against all three and stores the result.
struct VectorTernaryLowering : OpRewritePattern<FmaOp> {
    using OpRewritePattern<FmaOp>::OpRewritePattern;
    LogicalResult matchAndRewrite(FmaOp op, PatternRewriter& rewriter) const override
    {
        auto count = op->getAttrOfType<IntegerAttr>("te.element_count");
        if (!count)
            return op.emitOpError("is missing validated Vector layout metadata");
        Value operands[] = {
            op.getDst(), op.getSrc0(), op.getSrc1(), op.getSrc2(), constI32(rewriter, op.getLoc(), count.getInt())};
        createCall(rewriter, op.getLoc(), TypeRange{}, "PyAscTeFma", ArrayAttr(), operands);
        rewriter.eraseOp(op);
        return success();
    }
};

template <typename Op>
static StringRef vectorUnaryCallee()
{
    if constexpr (std::is_same_v<Op, AbsOp>)
        return "PyAscTeAbs";
    else if constexpr (std::is_same_v<Op, NegOp>)
        return "PyAscTeNeg";
    else if constexpr (std::is_same_v<Op, ReluOp>)
        return "PyAscTeRelu";
    else if constexpr (std::is_same_v<Op, ExpOp>)
        return "PyAscTeExp";
    else if constexpr (std::is_same_v<Op, LnOp>)
        return "PyAscTeLn";
    else if constexpr (std::is_same_v<Op, LogOp>)
        return "PyAscTeLog";
    else if constexpr (std::is_same_v<Op, Log2Op>)
        return "PyAscTeLog2";
    else if constexpr (std::is_same_v<Op, Log10Op>)
        return "PyAscTeLog10";
    else if constexpr (std::is_same_v<Op, TruncOp>)
        return "PyAscTeTrunc";
    else if constexpr (std::is_same_v<Op, NotOp>)
        return "PyAscTeBitNot";
    else
        return "PyAscTeSqrt";
}

template <typename Op>
struct VectorUnaryLowering : OpRewritePattern<Op> {
    using OpRewritePattern<Op>::OpRewritePattern;
    LogicalResult matchAndRewrite(Op op, PatternRewriter& rewriter) const override
    {
        auto count = op->template getAttrOfType<IntegerAttr>("te.element_count");
        if (!count)
            return op.emitOpError("is missing validated Vector layout metadata");
        Value operands[] = {op.getDst(), op.getSrc(), constI32(rewriter, op.getLoc(), count.getInt())};
        createCall(rewriter, op.getLoc(), TypeRange{}, vectorUnaryCallee<Op>(), ArrayAttr(), operands);
        rewriter.eraseOp(op);
        return success();
    }
};

// Reorder ops write two destinations from two sources, so the wrapper takes
// (dst0, dst1, lhs, rhs, count); the register call returns a reg_pair that the
// helper stores into both destinations.
template <typename Op>
static StringRef vectorReorderCallee()
{
    if constexpr (std::is_same_v<Op, InterleaveOp>)
        return "PyAscTeInterleave";
    else if constexpr (std::is_same_v<Op, MullOp>)
        return "PyAscTeMull";
    else
        return "PyAscTeDeinterleave";
}

template <typename Op>
struct VectorReorderLowering : OpRewritePattern<Op> {
    using OpRewritePattern<Op>::OpRewritePattern;
    LogicalResult matchAndRewrite(Op op, PatternRewriter& rewriter) const override
    {
        auto count = op->template getAttrOfType<IntegerAttr>("te.element_count");
        if (!count)
            return op.emitOpError("is missing validated Vector layout metadata");
        Value operands[] = {
            op.getDst0(), op.getDst1(), op.getLhs(), op.getRhs(), constI32(rewriter, op.getLoc(), count.getInt())};
        createCall(rewriter, op.getLoc(), TypeRange{}, vectorReorderCallee<Op>(), ArrayAttr(), operands);
        rewriter.eraseOp(op);
        return success();
    }
};

// The trailing operands mix quant arguments with the region triple; only the
// non-tuple ones are quant. The two cannot collide: a quant is a tensor or an
// integer scalar, a region argument is a !te.int_tuple.
template <typename CopyLikeOp>
static bool hasCopyQuantOperands(CopyLikeOp op)
{
    for (Value operand : op.getQuant())
        if (!llvm::isa<te::IntTupleType>(operand.getType()))
            return true;
    return false;
}

struct CopyLowering : OpRewritePattern<CopyOp> {
    CopyLowering(MLIRContext* ctx, StringRef target) : OpRewritePattern(ctx), target(target) {}

    LogicalResult matchAndRewrite(CopyOp op, PatternRewriter& rewriter) const override
    {
        auto atomTy = cast<CopyAtomType>(op.getAtom().getType());
        CopyArch arch = atomTy.getArch().getValue();
        const CopyRoute* route = lookupCopyRoute(arch, atomTy.getTrait().getKind().getValue());
        if (!route)
            return op.emitError("no te copy route for arch ") << stringifyCopyArch(arch);
        // The verifier already enforced the address spaces. Layout patterns are
        // settled by te-materialize-layout just before this pass, and dtype rules
        // depend on the target, so both are checked here.
        auto emitError = [&]() { return op.emitError(); };
        if (failed(checkCopyRouteLowering(
                *route, cast<te::TensorType>(op.getDst().getType()), cast<te::TensorType>(op.getSrc().getType()),
                /*hasQuant=*/hasCopyQuantOperands(op), target, emitError)))
            return failure();

        SmallVector<Value> operands{op.getAtom(), op.getDst(), op.getSrc()};
        // Forward the trailing operands in order - quant operands first, then
        // the region triple when present - so the emitted call is upstream's
        // copy(atom, dst, src[, quant], dst_coord, src_coord, copy_shape) and
        // overload resolution picks the matching overload.
        llvm::append_range(operands, op.getQuant());
        createCall(rewriter, op.getLoc(), TypeRange{}, "copy", ArrayAttr(), operands);
        rewriter.eraseOp(op);
        return success();
    }

private:
    StringRef target;
};

struct MmadLowering : OpRewritePattern<MmadOp> {
    MmadLowering(MLIRContext* ctx, StringRef target) : OpRewritePattern(ctx), target(target) {}

    LogicalResult matchAndRewrite(MmadOp op, PatternRewriter& rewriter) const override
    {
        MmadType mmadType = cast<MmaAtomType>(op.getAtom().getType()).getTrait().getMmadType().getValue();
        const MmadRoute* route = lookupMmadRoute(mmadType);
        if (!route)
            return op.emitError("no te mmad route for mmad type ") << stringifyMmadType(mmadType);
        auto emitError = [&]() { return op.emitError(); };
        auto biasTy = op.getBias() ? cast<te::TensorType>(op.getBias().getType()) : te::TensorType();
        if (failed(checkMmadRouteLowering(
                *route, cast<te::TensorType>(op.getC().getType()), cast<te::TensorType>(op.getA().getType()),
                cast<te::TensorType>(op.getB().getType()), biasTy, target, emitError)))
            return failure();

        SmallVector<Value> operands{op.getAtom(), op.getC(), op.getA(), op.getB()};
        // The optional bias operand maps to the asc::te mmad(atom, c, a, b, bias)
        // overload (C = A @ B + bias on the accumulating step).
        if (op.getBias())
            operands.push_back(op.getBias());
        createCall(rewriter, op.getLoc(), TypeRange{}, "mmad", ArrayAttr(), operands);
        rewriter.eraseOp(op);
        return success();
    }

private:
    StringRef target;
};

struct CopyAsyncLowering : OpRewritePattern<CopyAsyncOp> {
    CopyAsyncLowering(MLIRContext* ctx, StringRef target) : OpRewritePattern(ctx), target(target) {}

    LogicalResult matchAndRewrite(CopyAsyncOp op, PatternRewriter& rewriter) const override
    {
        auto atomTy = cast<CopyAtomType>(op.getAtom().getType());
        CopyArch arch = atomTy.getArch().getValue();
        const CopyRoute* route = lookupCopyRoute(arch, atomTy.getTrait().getKind().getValue());
        if (!route)
            return op.emitError("no te copy route for arch ") << stringifyCopyArch(arch);
        auto emitError = [&]() { return op.emitError(); };
        if (failed(checkCopyRouteLowering(
                *route, cast<te::TensorType>(op.getDst().getType()), cast<te::TensorType>(op.getSrc().getType()),
                /*hasQuant=*/hasCopyQuantOperands(op), target, emitError)))
            return failure();

        SmallVector<Value> operands{op.getAtom(), op.getDst(), op.getSrc()};
        llvm::append_range(operands, op.getQuant());
        createCall(rewriter, op.getLoc(), TypeRange{}, "copy", ArrayAttr(), operands);

        auto tokenTy = cast<AsyncTokenType>(op.getToken().getType());
        std::string callee = tokenCallee("Issue", tokenTy.getResource().getValue());
        rewriter.replaceOp(
            op, createCall(rewriter, op.getLoc(), tokenTy, callee, ArrayAttr(), ValueRange{}).getResult());
        return success();
    }

private:
    StringRef target;
};

struct MmadAsyncLowering : OpRewritePattern<MmadAsyncOp> {
    MmadAsyncLowering(MLIRContext* ctx, StringRef target) : OpRewritePattern(ctx), target(target) {}

    LogicalResult matchAndRewrite(MmadAsyncOp op, PatternRewriter& rewriter) const override
    {
        MmadType mType = cast<MmaAtomType>(op.getAtom().getType()).getTrait().getMmadType().getValue();
        const MmadRoute* route = lookupMmadRoute(mType);
        if (!route)
            return op.emitError("no te mma route for type ") << stringifyMmadType(mType);
        auto emitError = [&]() { return op.emitError(); };
        auto biasTy = op.getBias() ? cast<te::TensorType>(op.getBias().getType()) : te::TensorType();
        if (failed(checkMmadRouteLowering(
                *route, cast<te::TensorType>(op.getC().getType()), cast<te::TensorType>(op.getA().getType()),
                cast<te::TensorType>(op.getB().getType()), biasTy, target, emitError)))
            return failure();

        SmallVector<Value> operands{op.getAtom(), op.getC(), op.getA(), op.getB()};
        if (op.getBias())
            operands.push_back(op.getBias());
        createCall(rewriter, op.getLoc(), TypeRange{}, "mmad", ArrayAttr(), operands);

        auto tokenTy = cast<AsyncTokenType>(op.getToken().getType());
        std::string callee = tokenCallee("Issue", tokenTy.getResource().getValue());
        rewriter.replaceOp(
            op, createCall(rewriter, op.getLoc(), tokenTy, callee, ArrayAttr(), ValueRange{}).getResult());
        return success();
    }

private:
    StringRef target;
};

struct WaitLowering : OpRewritePattern<WaitOp> {
    using OpRewritePattern::OpRewritePattern;

    LogicalResult matchAndRewrite(WaitOp op, PatternRewriter& rewriter) const override
    {
        auto tokenTy = cast<AsyncTokenType>(op.getToken().getType());
        Value operands[] = {op.getToken()};
        createCall(
            rewriter, op.getLoc(), TypeRange{}, tokenCallee("Wait", tokenTy.getResource().getValue()), ArrayAttr(),
            operands);
        rewriter.eraseOp(op);
        return success();
    }
};

struct JoinLowering : OpRewritePattern<JoinOp> {
    using OpRewritePattern::OpRewritePattern;

    LogicalResult matchAndRewrite(JoinOp op, PatternRewriter& rewriter) const override
    {
        // A wait covers all prior work on its resource, rather than an
        // independent event carried by one empty token object. Joining tokens
        // of the same resource therefore needs no runtime call; any one token
        // preserves the same resource-wide dependency. This rule must be
        // revisited if tokens later become precise hardware events.
        rewriter.replaceOp(op, op.getTokens().front());
        return success();
    }
};

struct SetL2CacheHintLowering : OpRewritePattern<SetL2CacheHintOp> {
    using OpRewritePattern::OpRewritePattern;
    LogicalResult matchAndRewrite(SetL2CacheHintOp op, PatternRewriter& rewriter) const override
    {
        SmallVector<Attribute> targs{op.getModeAttr()};
        Value operands[] = {op.getTensor()};
        createCall(rewriter, op.getLoc(), TypeRange{}, "PyAscTeSetL2CacheHint", rewriter.getArrayAttr(targs), operands);
        rewriter.eraseOp(op);
        return success();
    }
};

// asc::te::print_layout has no result, so this is a call and an erase, like the
// cache-hint action above.
struct PrintLayoutLowering : OpRewritePattern<PrintLayoutOp> {
    using OpRewritePattern::OpRewritePattern;
    LogicalResult matchAndRewrite(PrintLayoutOp op, PatternRewriter& rewriter) const override
    {
        Value operands[] = {op.getLayout()};
        createCall(rewriter, op.getLoc(), TypeRange{}, "PyAscTePrintLayout", ArrayAttr(), operands);
        rewriter.eraseOp(op);
        return success();
    }
};

//===----------------------------------------------------------------------===//
// Pass
//===----------------------------------------------------------------------===//

struct TeToEmitAscPass : mlir::te::impl::TeToEmitAscBase<TeToEmitAscPass> {
    using mlir::te::impl::TeToEmitAscBase<TeToEmitAscPass>::TeToEmitAscBase;

    void runOnOperation() override
    {
        MLIRContext* ctx = &getContext();
        WalkResult validation = getOperation()->walk([&](Operation* op) -> WalkResult {
            // `select` keeps a packed mask operand whose shape is not the data
            // shape - eight words cover a whole tensor - so it validates the
            // data operands together and the mask separately.
            if (isa<MoveMaskOp>(op)) {
                if (failed(validateMaskPairing(op, target)))
                    return WalkResult::interrupt();
                return WalkResult::advance();
            }
            if (isa<HistogramsOp>(op)) {
                if (failed(validateHistogramAction(op, target)))
                    return WalkResult::interrupt();
                return WalkResult::advance();
            }
            if (isa<CompressOp>(op)) {
                if (failed(validateMoveAction(op, target)))
                    return WalkResult::interrupt();
                return WalkResult::advance();
            }
            if (isa<MoveOp>(op)) {
                if (failed(validateMoveAction(op, target)))
                    return WalkResult::interrupt();
                return WalkResult::advance();
            }
            if (isa<ExpandOp>(op)) {
                if (failed(validateMaskPairing(op, target)))
                    return WalkResult::interrupt();
                return WalkResult::advance();
            }
            if (isa<AddCarryOp, SubCarryOp>(op)) {
                if (failed(validateCarryAction(op, target)))
                    return WalkResult::interrupt();
                return WalkResult::advance();
            }
            if (isa<SelectOp>(op)) {
                if (failed(validateSelectAction(op, target)))
                    return WalkResult::interrupt();
                return WalkResult::advance();
            }
            // Reductions have their own validator: dst holds one element where
            // src holds N, so the elementwise shape agreement does not apply.
            if (isa<ReduceSumOp, ReduceMaxOp, ReduceMinOp>(op)) {
                if (failed(validateReduceAction(op, target)))
                    return WalkResult::interrupt();
                return WalkResult::advance();
            }
            if (isa<AddOp, MulOp, SubOp, DivOp, MaxOp, MinOp, AbsOp, NegOp, ReluOp, ExpOp, LnOp, LogOp, Log2Op, SqrtOp,
                    TruncOp, Log10Op, AbsDiffOp, FmaOp, MaddOp, MulaOp, NotOp, AndOp, OrOp, XorOp, ShiftLeftOp,
                    ShiftRightOp, PreluOp, LeakyReluOp, AxpyOp, ExpDiffOp, IotaOp, CastOp, MullOp, InterleaveOp,
                    MulsCastOp, MakeMaskOp, SelectOp, AddCarryOp, SubCarryOp, ExpandOp, PackOp, UnpackOp, MoveOp,
                    CompressOp, RegFillOp, HistogramsOp, MoveMaskOp, DeinterleaveOp>(op) &&
                failed(validateVectorAction(op, target)))
                return WalkResult::interrupt();
            return WalkResult::advance();
        });
        if (validation.wasInterrupted()) {
            signalPassFailure();
            return;
        }
        RewritePatternSet patterns(ctx);
        patterns.add<
            VectorArithmeticLowering<AddOp>, VectorArithmeticLowering<MulOp>, VectorArithmeticLowering<SubOp>,
            VectorArithmeticLowering<DivOp>, VectorArithmeticLowering<MaxOp>, VectorArithmeticLowering<MinOp>,
            VectorArithmeticLowering<AbsDiffOp>, VectorArithmeticLowering<AndOp>, VectorArithmeticLowering<OrOp>,
            VectorArithmeticLowering<XorOp>, VectorArithmeticLowering<ShiftLeftOp>,
            VectorArithmeticLowering<ShiftRightOp>, VectorArithmeticLowering<ExpDiffOp>>(ctx);
        patterns.add<
            VectorPreluLowering, VectorLeakyReluLowering, VectorAxpyLowering, VectorIotaLowering, VectorCastLowering,
            VectorMulsCastLowering, VectorMakeMaskLowering, VectorSelectLowering, VectorCarryLowering<AddCarryOp>,
            VectorCarryLowering<SubCarryOp>, VectorExpandLowering, VectorPackLowering<PackOp>,
            VectorPackLowering<UnpackOp>, VectorMoveLowering, VectorRegFillLowering, VectorCompressLowering,
            VectorHistogramsLowering, VectorMoveMaskLowering>(ctx);
        patterns.add<VectorAccumulatorLowering<MaddOp>, VectorAccumulatorLowering<MulaOp>>(ctx);
        patterns.add<
            VectorReduceLowering<ReduceSumOp>, VectorReduceLowering<ReduceMaxOp>, VectorReduceLowering<ReduceMinOp>>(
            ctx);
        patterns.add<
            VectorUnaryLowering<AbsOp>, VectorUnaryLowering<NegOp>, VectorUnaryLowering<ReluOp>,
            VectorUnaryLowering<ExpOp>, VectorUnaryLowering<LnOp>, VectorUnaryLowering<LogOp>,
            VectorUnaryLowering<Log2Op>, VectorUnaryLowering<Log10Op>, VectorUnaryLowering<SqrtOp>,
            VectorUnaryLowering<TruncOp>, VectorUnaryLowering<NotOp>>(ctx);
        patterns.add<VectorTernaryLowering>(ctx);
        patterns.add<
            VectorReorderLowering<InterleaveOp>, VectorReorderLowering<DeinterleaveOp>, VectorReorderLowering<MullOp>>(
            ctx);
        patterns.add<
            MakeShapeLowering, MakeStrideLowering, MakeCoordLowering, MakePointerLowering, MakeLocalPointerLowering,
            MakeTensorLowering, SliceLowering, MakeSingleBatchSubTensorLowering, GetLowering, SizeLowering>(ctx);
        patterns.add<MakeMmadParamsLowering, MakeFixpipeParamsLowering, MakeGmToUbParamsLowering, WithParamsLowering>(
            ctx);
        // Atom and action lowering is route-table driven; `target` selects the
        // target-gated rows (empty means "unknown", which applies every rule).
        patterns
            .add<MakeCopyLowering, MakeMmadLowering, CopyLowering, MmadLowering, CopyAsyncLowering, MmadAsyncLowering>(
                ctx, target);
        patterns.add<WaitLowering, JoinLowering, SetL2CacheHintLowering, PrintLayoutLowering>(ctx);
        patterns.add<MakeLayoutLowering, MakeFrameLayoutLowering>(ctx, materializeLayout);

        // Route-validation patterns report rejected combinations via emitError and
        // then return pattern failure; the greedy driver treats that as "no match"
        // and still converges, so without tracking diagnostics the pass would exit
        // successfully despite the emitted errors.
        bool hadErrorDiagnostic = false;
        ScopedDiagnosticHandler diagnosticHandler(ctx, [&](Diagnostic& diag) {
            if (diag.getSeverity() == DiagnosticSeverity::Error)
                hadErrorDiagnostic = true;
            return failure();
        });
        if (failed(ascir::applyPatternsAndFoldGreedily(getOperation(), std::move(patterns))) || hadErrorDiagnostic)
            signalPassFailure();
    }
};

} // namespace

std::unique_ptr<Pass> mlir::te::createTeToEmitAscPass() { return std::make_unique<TeToEmitAscPass>(); }
