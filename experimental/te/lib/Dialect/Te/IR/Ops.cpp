/*
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "te/Dialect/Te/IR/Te.h"
#include "te/Dialect/Te/IR/TeRouteTable.h"
#include "te/Dialect/Te/Utils/LayoutAlgebra.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringSet.h"

#include <algorithm>
#include <limits>

#define GET_OP_CLASSES
#include "te/Dialect/Te/IR/TeOps.cpp.inc"

using namespace mlir;
using namespace mlir::te;

//===----------------------------------------------------------------------===//
// Helpers
//===----------------------------------------------------------------------===//

namespace {

// Build a rank-N int_tuple of dynamic leaves (used when no static attr is given).
IntTupleAttr makeDynamicTuple(MLIRContext* ctx, unsigned rank)
{
    SmallVector<Attribute> leaves;
    leaves.reserve(rank);
    for (unsigned i = 0; i < rank; ++i)
        leaves.push_back(
            IntTupleAttr::get(
                ctx, IntAttr::get(
                         ctx, /*value=*/0, /*width=*/32,
                         /*staticFlag=*/false)));
    return IntTupleAttr::get(ctx, ArrayAttr::get(ctx, leaves));
}

// Resolve the route for an (arch, trait kind) atom, reporting why it failed.
// The route table is the only authority: an arch with no row is unsupported, and
// an arch paired with the wrong trait kind names the kind it does require.
const CopyRoute* resolveCopyRoute(CopyArch arch, CopyTraitKind kind, llvm::function_ref<InFlightDiagnostic()> emitError)
{
    if (const CopyRoute* route = lookupCopyRoute(arch, kind))
        return route;
    std::optional<CopyTraitKind> expected = expectedTraitKindForArch(arch);
    if (expected)
        emitError() << "copy arch " << stringifyCopyArch(arch) << " requires a " << stringifyCopyTraitKind(*expected)
                    << " trait, got " << stringifyCopyTraitKind(kind);
    else
        emitError() << "no te copy route for arch " << stringifyCopyArch(arch);
    return nullptr;
}

std::optional<TokenResource> tokenResourceForCopyAtom(CopyAtomType atom)
{
    const CopyRoute* route = lookupCopyRoute(atom.getArch().getValue(), atom.getTrait().getKind().getValue());
    if (!route)
        return std::nullopt;
    return route->resource;
}

} // namespace

//===----------------------------------------------------------------------===//
// InferTypeOpInterface
//===----------------------------------------------------------------------===//

#define TE_INFER_RETURN_TYPES(OP)                                                                               \
    LogicalResult OP::inferReturnTypes(                                                                         \
        MLIRContext* context, std::optional<Location> location, ValueRange operands, DictionaryAttr attributes, \
        OpaqueProperties properties, RegionRange regions, SmallVectorImpl<Type>& inferredReturnTypes)

// --- shape / stride / coord -------------------------------------------------

static LogicalResult inferTupleCtor(
    MLIRContext* context, ValueRange operands, IntTupleAttr staticValue, SmallVectorImpl<Type>& results)
{
    if (staticValue) {
        results.assign({IntTupleType::get(context, staticValue)});
        return success();
    }
    results.assign({IntTupleType::get(context, makeDynamicTuple(context, operands.size()))});
    return success();
}

static Attribute namedAttr(DictionaryAttr attributes, StringRef name)
{
    return attributes ? attributes.get(name) : Attribute();
}

// Inherent attributes may live in the properties struct (normal ops) or still
// sit in the attribute dictionary (generic OperationState creation before
// Operation::create splits them). Read the property first, then fall back to
// the dictionary whenever the property *field* is empty — keying the fallback
// on the properties pointer alone would drop dictionary-resident attributes
// for any op that already has properties storage.
TE_INFER_RETURN_TYPES(MakeShapeOp)
{
    IntTupleAttr sv;
    if (properties)
        sv = properties.as<Properties*>()->static_value;
    if (!sv)
        sv = dyn_cast_or_null<IntTupleAttr>(namedAttr(attributes, "static_value"));
    return inferTupleCtor(context, operands, sv, inferredReturnTypes);
}

TE_INFER_RETURN_TYPES(MakeStrideOp)
{
    IntTupleAttr sv;
    if (properties)
        sv = properties.as<Properties*>()->static_value;
    if (!sv)
        sv = dyn_cast_or_null<IntTupleAttr>(namedAttr(attributes, "static_value"));
    return inferTupleCtor(context, operands, sv, inferredReturnTypes);
}

TE_INFER_RETURN_TYPES(MakeCoordOp)
{
    IntTupleAttr sv;
    if (properties)
        sv = properties.as<Properties*>()->static_value;
    if (!sv)
        sv = dyn_cast_or_null<IntTupleAttr>(namedAttr(attributes, "static_value"));
    return inferTupleCtor(context, operands, sv, inferredReturnTypes);
}

// --- layouts ----------------------------------------------------------------

TE_INFER_RETURN_TYPES(MakeLayoutOp)
{
    auto shapeTy = dyn_cast<IntTupleType>(operands[0].getType());
    auto strideTy = dyn_cast<IntTupleType>(operands[1].getType());
    if (!shapeTy || !strideTy)
        return emitOptionalError(location, "te.make_layout expects int_tuple shape and stride");
    LayoutPatternAttr pattern;
    LayoutTraitAttr trait;
    if (properties) {
        auto* props = properties.as<Properties*>();
        pattern = props->pattern;
        trait = props->trait;
    }
    if (!pattern)
        pattern = dyn_cast_or_null<LayoutPatternAttr>(namedAttr(attributes, "pattern"));
    if (!trait)
        trait = dyn_cast_or_null<LayoutTraitAttr>(namedAttr(attributes, "trait"));
    if (!pattern)
        pattern = LayoutPatternAttr::get(context, LayoutPattern::ND);
    if (!trait)
        trait = LayoutTraitAttr::get(context, NoneType::get(context), /*c0=*/16);
    auto layout = LayoutAttr::get(context, pattern, trait, shapeTy.getAttr(), strideTy.getAttr());
    inferredReturnTypes.assign({LayoutType::get(context, layout)});
    return success();
}

TE_INFER_RETURN_TYPES(MakeFrameLayoutOp)
{
    LayoutPatternAttr pattern;
    LayoutTraitAttr trait;
    if (properties) {
        auto* props = properties.as<Properties*>();
        pattern = props->pattern;
        trait = props->trait;
    }
    if (!pattern)
        pattern = dyn_cast_or_null<LayoutPatternAttr>(namedAttr(attributes, "pattern"));
    if (!trait)
        trait = dyn_cast_or_null<LayoutTraitAttr>(namedAttr(attributes, "trait"));
    if (!pattern)
        pattern = LayoutPatternAttr::get(context, LayoutPattern::ND);
    if (!trait)
        trait = LayoutTraitAttr::get(context, NoneType::get(context), /*c0=*/16);
    IntTupleAttr dynTuple = makeDynamicTuple(context, operands.size());
    auto layout = LayoutAttr::get(context, pattern, trait, dynTuple, dynTuple);
    inferredReturnTypes.assign({LayoutType::get(context, layout)});
    return success();
}

// --- pointers ---------------------------------------------------------------

static LogicalResult inferPointer(
    MLIRContext* context, std::optional<Location> location, AddressSpaceAttr engine, TypeAttr elemType,
    SmallVectorImpl<Type>& results)
{
    if (!engine || !elemType)
        return emitOptionalError(location, "te.make_pointer requires engine and element type");
    results.assign({PointerType::get(context, engine, elemType.getValue())});
    return success();
}

TE_INFER_RETURN_TYPES(MakePointerOp)
{
    AddressSpaceAttr engine;
    TypeAttr elemType;
    if (properties) {
        auto* props = properties.as<Properties*>();
        engine = props->engine;
        elemType = props->elem_type;
    }
    if (!engine)
        engine = dyn_cast_or_null<AddressSpaceAttr>(namedAttr(attributes, "engine"));
    if (!elemType)
        elemType = dyn_cast_or_null<TypeAttr>(namedAttr(attributes, "elem_type"));
    return inferPointer(context, location, engine, elemType, inferredReturnTypes);
}

TE_INFER_RETURN_TYPES(MakeLocalPointerOp)
{
    AddressSpaceAttr engine;
    TypeAttr elemType;
    if (properties) {
        auto* props = properties.as<Properties*>();
        engine = props->engine;
        elemType = props->elem_type;
    }
    if (!engine)
        engine = dyn_cast_or_null<AddressSpaceAttr>(namedAttr(attributes, "engine"));
    if (!elemType)
        elemType = dyn_cast_or_null<TypeAttr>(namedAttr(attributes, "elem_type"));
    return inferPointer(context, location, engine, elemType, inferredReturnTypes);
}

// --- tensors ----------------------------------------------------------------

TE_INFER_RETURN_TYPES(MakeTensorOp)
{
    auto ptrTy = dyn_cast<PointerType>(operands[0].getType());
    auto layoutTy = dyn_cast<LayoutType>(operands[1].getType());
    if (!ptrTy || !layoutTy)
        return emitOptionalError(location, "te.make_tensor expects a pointer and a layout");
    inferredReturnTypes.assign({TensorType::get(context, ptrTy.getElemTy(), ptrTy.getEngine(), layoutTy.getAttr())});
    return success();
}

TE_INFER_RETURN_TYPES(SliceOp)
{
    inferredReturnTypes.assign({operands[0].getType()});
    return success();
}

TE_INFER_RETURN_TYPES(MakeSingleBatchSubTensorOp)
{
    inferredReturnTypes.assign({operands[0].getType()});
    return success();
}

// --- atoms ------------------------------------------------------------------

TE_INFER_RETURN_TYPES(MakeCopyOp)
{
    CopyArchAttr arch;
    CopyTraitAttr trait;
    if (properties) {
        auto* props = properties.as<Properties*>();
        arch = props->arch;
        trait = props->trait;
    }
    if (!arch)
        arch = dyn_cast_or_null<CopyArchAttr>(namedAttr(attributes, "arch"));
    if (!trait)
        trait = dyn_cast_or_null<CopyTraitAttr>(namedAttr(attributes, "trait"));
    if (!arch || !trait)
        return emitOptionalError(location, "te.make_copy requires arch and trait");
    inferredReturnTypes.assign({CopyAtomType::get(context, arch, trait)});
    return success();
}

TE_INFER_RETURN_TYPES(MakeMmadOp)
{
    MmadTraitAttr trait;
    if (properties)
        trait = properties.as<Properties*>()->trait;
    if (!trait)
        trait = dyn_cast_or_null<MmadTraitAttr>(namedAttr(attributes, "trait"));
    if (!trait)
        return emitOptionalError(location, "te.make_mmad requires a trait");
    inferredReturnTypes.assign({MmaAtomType::get(context, trait)});
    return success();
}

TE_INFER_RETURN_TYPES(WithParamsOp)
{
    inferredReturnTypes.assign({operands[0].getType()});
    return success();
}

TE_INFER_RETURN_TYPES(CopyAsyncOp)
{
    auto atomTy = dyn_cast<CopyAtomType>(operands[0].getType());
    auto resource = atomTy ? tokenResourceForCopyAtom(atomTy) : std::nullopt;
    if (!resource)
        return emitOptionalError(location, "te.copy_async cannot determine the copy execution resource");
    inferredReturnTypes.assign({AsyncTokenType::get(context, TokenResourceAttr::get(context, *resource))});
    return success();
}

TE_INFER_RETURN_TYPES(MmadAsyncOp)
{
    inferredReturnTypes.assign({AsyncTokenType::get(context, TokenResourceAttr::get(context, TokenResource::CUBE))});
    return success();
}

TE_INFER_RETURN_TYPES(JoinOp)
{
    if (operands.empty())
        return emitOptionalError(location, "te.join requires at least one token");
    inferredReturnTypes.assign({operands.front().getType()});
    return success();
}

// Return the logical element count only when every shape leaf is a non-negative
// static integer and the product fits the i32 result. In particular, a SliceOp
// must use its explicit shape operand: its TensorType currently inherits the
// source tensor's layout and therefore cannot describe the sliced extent.
static std::optional<int32_t> staticShapeProduct(IntTupleAttr tuple)
{
    int64_t product = 1;
    Attribute value = tuple.getValue();
    if (auto leaf = dyn_cast<IntAttr>(value)) {
        if (!leaf.getStaticFlag() || leaf.getValue() < 0)
            return std::nullopt;
        product = leaf.getValue();
    } else {
        auto entries = dyn_cast<ArrayAttr>(value);
        if (!entries)
            return std::nullopt;
        for (Attribute entry : entries) {
            auto nested = dyn_cast<IntTupleAttr>(entry);
            if (!nested)
                return std::nullopt;
            std::optional<int32_t> factor = staticShapeProduct(nested);
            if (!factor || product > std::numeric_limits<int32_t>::max() / std::max<int64_t>(*factor, 1))
                return std::nullopt;
            product *= *factor;
        }
    }
    if (product > std::numeric_limits<int32_t>::max())
        return std::nullopt;
    return static_cast<int32_t>(product);
}

OpFoldResult SizeOp::fold(FoldAdaptor adaptor)
{
    (void)adaptor;
    IntTupleAttr shape;
    Type inputType = getInput().getType();
    if (auto tupleType = dyn_cast<IntTupleType>(inputType)) {
        shape = tupleType.getAttr();
    } else if (auto layoutType = dyn_cast<LayoutType>(inputType)) {
        shape = layoutType.getAttr().getShape();
    } else if (auto slice = getInput().getDefiningOp<SliceOp>()) {
        shape = cast<IntTupleType>(slice.getShape().getType()).getAttr();
    } else if (getInput().getDefiningOp<MakeTensorOp>()) {
        shape = cast<TensorType>(inputType).getLayout().getShape();
    }
    if (!shape)
        return {};
    std::optional<int32_t> product = staticShapeProduct(shape);
    if (!product)
        return {};
    return IntegerAttr::get(getResult().getType(), *product);
}

// --- layout algebra (Phase F) -----------------------------------------------
//
// Each algebra op folds its result to a fully materialized #te.layout via the
// LayoutAlgebra library (the math runs once, here). Classify its physical
// pattern immediately so frontend route inference sees the same layout that
// te-materialize-layout will later emit.
// The trait (dtype/c0) is inherited from the primary input layout.

namespace {

// Every leaf of an int_tuple must be static; a shape leaf must additionally be > 0 (stride
// leaves may legitimately be 0 for shape-1 modes). The static algebra (LayoutAlgebra.cpp) reads
// int64 leaves and would report_fatal_error on a zero extent (div-by-zero) or silently misread a
// dynamic leaf, so this lets the degenerate case surface as a clean type-inference diagnostic.
bool intTupleLeavesUsable(IntTupleAttr t, bool isShape)
{
    Attribute v = t.getValue();
    if (auto leaf = dyn_cast<IntAttr>(v)) {
        if (!leaf.getStaticFlag())
            return false;
        return isShape ? (leaf.getValue() > 0) : (leaf.getValue() >= 0);
    }
    for (Attribute e : cast<ArrayAttr>(v))
        if (!intTupleLeavesUsable(cast<IntTupleAttr>(e), isShape))
            return false;
    return true;
}

LogicalResult checkFoldableLayout(std::optional<Location> loc, LayoutAttr layout, StringRef opName)
{
    if (!intTupleLeavesUsable(layout.getShape(), /*isShape=*/true) ||
        !intTupleLeavesUsable(layout.getStride(), /*isShape=*/false))
        return emitOptionalError(
            loc, Twine(opName) + " requires a fully-static layout with positive extents (no zero/dynamic leaves)");
    return success();
}

LayoutType inferredAlgebraLayout(MLIRContext* context, LayoutAttr layout)
{
    if (std::optional<LayoutPattern> pattern = classifyFractalPattern(layout))
        layout = LayoutAttr::get(
            context, LayoutPatternAttr::get(context, *pattern), layout.getTrait(), layout.getShape(),
            layout.getStride());
    return LayoutType::get(context, layout);
}

} // namespace

TE_INFER_RETURN_TYPES(CompositionOp)
{
    auto outerTy = dyn_cast<LayoutType>(operands[0].getType());
    auto innerTy = dyn_cast<LayoutType>(operands[1].getType());
    if (!outerTy || !innerTy)
        return emitOptionalError(location, "te.composition expects two layouts");
    if (failed(checkFoldableLayout(location, outerTy.getAttr(), "te.composition")) ||
        failed(checkFoldableLayout(location, innerTy.getAttr(), "te.composition")))
        return failure();
    LayoutAttr result = layoutComposition(context, outerTy.getAttr(), innerTy.getAttr());
    inferredReturnTypes.assign({inferredAlgebraLayout(context, result)});
    return success();
}

TE_INFER_RETURN_TYPES(LogicalDivideOp)
{
    auto layoutTy = dyn_cast<LayoutType>(operands[0].getType());
    auto divisorTy = dyn_cast<LayoutType>(operands[1].getType());
    if (!layoutTy || !divisorTy)
        return emitOptionalError(location, "te.logical_divide expects two layouts");
    if (failed(checkFoldableLayout(location, layoutTy.getAttr(), "te.logical_divide")) ||
        failed(checkFoldableLayout(location, divisorTy.getAttr(), "te.logical_divide")))
        return failure();
    LayoutAttr result = layoutLogicalDivide(context, layoutTy.getAttr(), divisorTy.getAttr());
    inferredReturnTypes.assign({inferredAlgebraLayout(context, result)});
    return success();
}

TE_INFER_RETURN_TYPES(CoalesceOp)
{
    auto layoutTy = dyn_cast<LayoutType>(operands[0].getType());
    if (!layoutTy)
        return emitOptionalError(location, "te.coalesce expects a layout");
    if (failed(checkFoldableLayout(location, layoutTy.getAttr(), "te.coalesce")))
        return failure();
    LayoutAttr result = layoutCoalesce(context, layoutTy.getAttr());
    inferredReturnTypes.assign({inferredAlgebraLayout(context, result)});
    return success();
}

TE_INFER_RETURN_TYPES(ComplementOp)
{
    auto layoutTy = dyn_cast<LayoutType>(operands[0].getType());
    if (!layoutTy)
        return emitOptionalError(location, "te.complement expects a layout");
    if (failed(checkFoldableLayout(location, layoutTy.getAttr(), "te.complement")))
        return failure();
    std::optional<int64_t> codomain;
    IntegerAttr cod;
    if (properties)
        cod = properties.as<Properties*>()->codomain;
    if (!cod)
        cod = dyn_cast_or_null<IntegerAttr>(namedAttr(attributes, "codomain"));
    if (cod)
        codomain = cod.getInt();
    LayoutAttr result = layoutComplement(context, layoutTy.getAttr(), codomain);
    inferredReturnTypes.assign({inferredAlgebraLayout(context, result)});
    return success();
}

TE_INFER_RETURN_TYPES(BlockedProductOp)
{
    auto blockTy = dyn_cast<LayoutType>(operands[0].getType());
    auto gridTy = dyn_cast<LayoutType>(operands[1].getType());
    if (!blockTy || !gridTy)
        return emitOptionalError(location, "te.blocked_product expects two layouts");
    if (failed(checkFoldableLayout(location, blockTy.getAttr(), "te.blocked_product")) ||
        failed(checkFoldableLayout(location, gridTy.getAttr(), "te.blocked_product")))
        return failure();
    LayoutAttr result = layoutBlockedProduct(context, blockTy.getAttr(), gridTy.getAttr());
    inferredReturnTypes.assign({inferredAlgebraLayout(context, result)});
    return success();
}

//===----------------------------------------------------------------------===//
// Op verifiers
//===----------------------------------------------------------------------===//

LogicalResult MakeTensorOp::verify()
{
    auto ptrTy = cast<PointerType>(getPtr().getType());
    auto resTy = cast<TensorType>(getResult().getType());
    if (ptrTy.getEngine() != resTy.getEngine())
        return emitOpError("pointer engine does not match tensor engine");
    if (ptrTy.getElemTy() != resTy.getElemTy())
        return emitOpError("pointer element type does not match tensor element type");
    return success();
}

LogicalResult CompositionOp::verify()
{
    LayoutAttr outer = cast<LayoutType>(getOuter().getType()).getAttr();
    LayoutAttr inner = cast<LayoutType>(getInner().getType()).getAttr();
    int64_t outerDomain = layoutSize(outer);
    int64_t innerCodomain = layoutCosize(inner);
    if (innerCodomain > outerDomain)
        return emitOpError("inner layout codomain (")
               << innerCodomain << ") exceeds outer layout domain (" << outerDomain << ")";
    return success();
}

LogicalResult LogicalDivideOp::verify()
{
    LayoutAttr layout = cast<LayoutType>(getLayout().getType()).getAttr();
    LayoutAttr divisor = cast<LayoutType>(getDivisor().getType()).getAttr();
    SmallVector<int64_t> layExtents, divTiles;
    layoutTopModeSizes(layout, layExtents);
    layoutTopModeSizes(divisor, divTiles);
    for (size_t i = 0; i < divTiles.size() && i < layExtents.size(); ++i) {
        if (divTiles[i] == 0 || (layExtents[i] % divTiles[i]) != 0)
            return emitOpError("divisor tile ")
                   << divTiles[i] << " does not divide layout mode extent " << layExtents[i] << " (mode " << i << ")";
    }
    return success();
}

LogicalResult MakeMmadParamsOp::verify()
{
    if (auto params = getParamsAttr()) {
        if (getArgs().size() > 1)
            return emitOpError("static parameters accept at most one runtime accumulator-init operand");
        if (params.getM() < 0 || params.getM() > 4095 || params.getN() < 0 || params.getN() > 4095 ||
            params.getK() < 0 || params.getK() > 4095)
            return emitOpError("matrix dimensions must be in [0, 4095]");
        if (params.getUnitFlag() != 0 && params.getUnitFlag() != 2 && params.getUnitFlag() != 3)
            return emitOpError("unit flag must be 0, 2, or 3");
    } else if (getArgs().size() != 5) {
        return emitOpError("runtime parameters require m, n, k, unit flag, and accumulator init");
    }
    return success();
}

LogicalResult MakeCopyOp::verify()
{
    auto emitError = [&]() { return emitOpError(); };
    return success(resolveCopyRoute(getArch(), getTrait().getKind().getValue(), emitError) != nullptr);
}

LogicalResult CopyOp::verify()
{
    // The region form is all-or-nothing: upstream's overload takes both
    // coordinates and the copy shape together, so a count other than 0 or 3 is
    // a malformed op rather than a partial region.
    unsigned regionArgs = 0;
    for (Value operand : getQuant())
        regionArgs += llvm::isa<IntTupleType>(operand.getType()) ? 1 : 0;
    if (regionArgs != 0 && regionArgs != 3)
        return emitOpError("region copy requires dst_coord, src_coord and copy_shape together");

    auto atomTy = cast<CopyAtomType>(getAtom().getType());
    auto emitError = [&]() { return emitOpError(); };
    const CopyRoute* route =
        resolveCopyRoute(atomTy.getArch().getValue(), atomTy.getTrait().getKind().getValue(), emitError);
    if (!route)
        return failure();
    // Address spaces only: layout patterns are not final until
    // te-materialize-layout, and dtype rules are target-specific, so both are
    // checked by te-to-emitasc.
    return checkCopyRouteEngines(
        *route, cast<TensorType>(getDst().getType()), cast<TensorType>(getSrc().getType()), emitError);
}

static LogicalResult verifyVectorOperands(Operation* op, Value dst, Value lhs, Value rhs)
{
    auto dstTy = cast<te::TensorType>(dst.getType());
    for (Value value : {dst, lhs, rhs}) {
        auto ty = cast<te::TensorType>(value.getType());
        if (ty.getEngine().getValue() != AddressSpace::UB)
            return op->emitOpError("requires all operands in UB");
        if (!ty.getElemTy().isF16() && !ty.getElemTy().isF32())
            return op->emitOpError("supports only f16 and f32 operands");
        if (ty.getElemTy() != dstTy.getElemTy())
            return op->emitOpError("requires identical operand dtypes");
    }
    // Materialization resolves frame-layout dimensions before the lowering
    // pass checks the dense mapping and proves the storage alias relationship.
    return success();
}

LogicalResult AddOp::verify() { return verifyVectorOperands(*this, getDst(), getLhs(), getRhs()); }

LogicalResult MulOp::verify() { return verifyVectorOperands(*this, getDst(), getLhs(), getRhs()); }

LogicalResult SubOp::verify() { return verifyVectorOperands(*this, getDst(), getLhs(), getRhs()); }

LogicalResult DivOp::verify() { return verifyVectorOperands(*this, getDst(), getLhs(), getRhs()); }

LogicalResult MaxOp::verify() { return verifyVectorOperands(*this, getDst(), getLhs(), getRhs()); }

LogicalResult MinOp::verify() { return verifyVectorOperands(*this, getDst(), getLhs(), getRhs()); }

// Unary ops share add/mul's destination-first UB contract but accept a wider set
// than f16/f32: the devkit's ``supports_abs_v`` / ``supports_neg_v`` /
// ``supports_relu_v`` / ``supports_float_math_v`` traits cover the integer
// types too. The union is checked here; the per-op restriction is a
// static_assert in the register layer, which is the authority.
static LogicalResult verifyUnaryVectorOperands(Operation* op, Value dst, Value src)
{
    auto dstTy = cast<te::TensorType>(dst.getType());
    for (Value value : {dst, src}) {
        auto ty = cast<te::TensorType>(value.getType());
        if (ty.getEngine().getValue() != AddressSpace::UB)
            return op->emitOpError("requires all operands in UB");
        Type element = ty.getElemTy();
        if (!element.isF16() && !element.isBF16() && !element.isF32() && !element.isInteger(8) &&
            !element.isInteger(16) && !element.isInteger(32))
            return op->emitOpError("requires an 8/16/32-bit element type");
        if (ty.getElemTy() != dstTy.getElemTy())
            return op->emitOpError("requires identical operand dtypes");
    }
    return success();
}

LogicalResult AbsOp::verify() { return verifyUnaryVectorOperands(*this, getDst(), getSrc()); }

LogicalResult NegOp::verify() { return verifyUnaryVectorOperands(*this, getDst(), getSrc()); }

LogicalResult ReluOp::verify() { return verifyUnaryVectorOperands(*this, getDst(), getSrc()); }

LogicalResult ExpOp::verify() { return verifyUnaryVectorOperands(*this, getDst(), getSrc()); }

LogicalResult LnOp::verify() { return verifyUnaryVectorOperands(*this, getDst(), getSrc()); }

LogicalResult LogOp::verify() { return verifyUnaryVectorOperands(*this, getDst(), getSrc()); }

LogicalResult Log10Op::verify() { return verifyUnaryVectorOperands(*this, getDst(), getSrc()); }

LogicalResult Log2Op::verify() { return verifyUnaryVectorOperands(*this, getDst(), getSrc()); }

LogicalResult SqrtOp::verify() { return verifyUnaryVectorOperands(*this, getDst(), getSrc()); }

// ``trunc`` is float-only upstream (half / bfloat16_t / float); integer sources
// have no fractional part to drop, so the type is part of its contract rather
// than a restriction to discover at bisheng time.
LogicalResult TruncOp::verify()
{
    auto dstTy = cast<te::TensorType>(getDst().getType());
    for (Value value : {getDst(), getSrc()}) {
        auto ty = cast<te::TensorType>(value.getType());
        if (ty.getEngine().getValue() != AddressSpace::UB)
            return emitOpError("requires all operands in UB");
        Type element = ty.getElemTy();
        if (!element.isF16() && !element.isBF16() && !element.isF32())
            return emitOpError("supports only f16, bf16 and f32 operands");
        if (ty.getElemTy() != dstTy.getElemTy())
            return emitOpError("requires identical operand dtypes");
    }
    return success();
}

LogicalResult AbsDiffOp::verify() { return verifyVectorOperands(*this, getDst(), getLhs(), getRhs()); }

// ``prelu`` is ``supports_float_math_v`` (half / float) on both operands, which
// is narrower than the general binary set add/mul accept.
LogicalResult PreluOp::verify()
{
    auto dstTy = cast<te::TensorType>(getDst().getType());
    for (Value value : {getDst(), getSrc(), getSlope()}) {
        auto ty = cast<te::TensorType>(value.getType());
        if (ty.getEngine().getValue() != AddressSpace::UB)
            return emitOpError("requires all operands in UB");
        Type element = ty.getElemTy();
        if (!element.isF16() && !element.isF32())
            return emitOpError("supports only f16 and f32 operands");
        if (ty.getElemTy() != dstTy.getElemTy())
            return emitOpError("requires identical operand dtypes");
    }
    return success();
}

// ``leaky_relu`` is prelu's scalar-slope sibling. Same two-operand shape and the
// same ``supports_float_math_v`` element set; the slope is an attribute, so only
// the two tensors are checked here.
LogicalResult LeakyReluOp::verify()
{
    auto dstTy = cast<te::TensorType>(getDst().getType());
    for (Value value : {getDst(), getSrc()}) {
        auto ty = cast<te::TensorType>(value.getType());
        if (ty.getEngine().getValue() != AddressSpace::UB)
            return emitOpError("requires all operands in UB");
        Type element = ty.getElemTy();
        if (!element.isF16() && !element.isF32())
            return emitOpError("supports only f16 and f32 operands");
        if (ty.getElemTy() != dstTy.getElemTy())
            return emitOpError("requires identical operand dtypes");
    }
    return success();
}

// ``iota`` has no source tensor: a scalar start plus an order fills the
// destination. The element set is the impl's static_assert list, which unlike
// the other integer ops excludes the unsigned types.
LogicalResult IotaOp::verify()
{
    auto ty = cast<te::TensorType>(getDst().getType());
    if (ty.getEngine().getValue() != AddressSpace::UB)
        return emitOpError("requires the destination in UB");
    Type element = ty.getElemTy();
    // The impl's static_assert list is the *signed* integers plus half/float;
    // isInteger() alone would also admit ui8/ui16/ui32, so signedness is checked.
    bool signedInteger =
        element.isSignlessInteger() && (element.isInteger(8) || element.isInteger(16) || element.isInteger(32));
    if (!element.isF16() && !element.isF32() && !signedInteger)
        return emitOpError("supports only int8, int16, int32, f16 and f32 operands");
    StringRef order = getOrder();
    if (order != "increase" && order != "decrease")
        return emitOpError("order must be 'increase' or 'decrease'");
    return success();
}

// ``cast`` is bound for two families from `type_conversion_table.h`:
//
//  * *same-width* pairs - the six `ASC_REG_CAST_OP(_NO_POSITION)` entries whose
//    source and destination are equally wide (half<->bfloat16, half<->int16,
//    float<->int32). One cast, one store.
//  * *ratio-2 widening into an integer* - a 16-bit source and a 32-bit
//    ``int32_t``/``uint32_t`` destination. There one cast only yields the source's
//    even lanes (measured: layout=zero gives dst[i] = src[2i]), so the lowering
//    runs both parities and stores them interleaved.
//
// Everything else stays rejected. half->float is excluded because the
// interleaved store does not accept ``float`` destinations, and the ratio-4
// pairs need a quarter addressing scheme with no store to match.
static bool isSameWidthCastPair(Type dstElement, Type srcElement)
{
    if (dstElement == srcElement)
        return false;
    auto is16 = [](Type t) { return t.isF16() || t.isBF16() || t.isInteger(16); };
    auto is32 = [](Type t) { return t.isF32() || t.isInteger(32); };
    if (is16(dstElement) && is16(srcElement))
        return true;
    return is32(dstElement) && is32(srcElement);
}

static bool isWidening2CastPair(Type dstElement, Type srcElement)
{
    auto is16 = [](Type t) { return t.isF16() || t.isBF16() || t.isInteger(16); };
    if (!is16(srcElement))
        return false;
    // The interleaved store accepts int32_t/uint32_t but not float.
    return dstElement.isInteger(32);
}

// ``muls_cast`` fixes both element types: ``supports_muls_cast_v`` is exactly
// float -> half, so there is nothing to choose and only a mismatch to report.
// ``expand`` consumes the packed mask view and writes data lanes.
LogicalResult ExpandOp::verify()
{
    auto dstTy = cast<te::TensorType>(getDst().getType());
    auto condTy = cast<te::TensorType>(getCond().getType());
    for (Value value : {getDst(), getCond()}) {
        if (cast<te::TensorType>(value.getType()).getEngine().getValue() != AddressSpace::UB)
            return emitOpError("requires all operands in UB");
    }
    // `is_expand_support_type_v` is the signed and unsigned 8/16/32-bit set.
    Type element = dstTy.getElemTy();
    if (!element.isInteger(8) && !element.isInteger(16) && !element.isInteger(32))
        return emitOpError("supports 8/16/32-bit integer destinations only");
    if (!condTy.getElemTy().isInteger(32) || condTy.getElemTy().isSignlessInteger())
        return emitOpError("requires a packed uint32 condition");
    return success();
}

// `pack` narrows: the destination is half the source's width, and the impl's
// `pack_dst_type` makes it unsigned even from a signed source.
//
// Only `part="low"` is bound. A dav-3510 run shows `high` writes into the upper
// half of the destination *register*, which a dense store starting at a tensor
// coordinate never reaches - the whole destination came back zero. Reaching it
// would need a register-level shift the dense contract has no room for.
LogicalResult PackOp::verify()
{
    for (Value value : {getDst(), getSrc()}) {
        if (cast<te::TensorType>(value.getType()).getEngine().getValue() != AddressSpace::UB)
            return emitOpError("requires all operands in UB");
    }
    if (getPart() != "low")
        return emitOpError(
            "binds part='low' only; 'high' writes the upper half of the register, "
            "which a dense store cannot address");
    Type dstElement = cast<te::TensorType>(getDst().getType()).getElemTy();
    Type srcElement = cast<te::TensorType>(getSrc().getType()).getElemTy();
    if (!dstElement.isInteger() || !srcElement.isInteger())
        return emitOpError("supports integer elements only");
    if (dstElement.getIntOrFloatBitWidth() * 2 != srcElement.getIntOrFloatBitWidth())
        return emitOpError("requires a destination half the source's width");
    return success();
}

// `unpack` widens, so the destination is twice the source's width.
//
// Only `part="low"` is bound. A dav-3510 run shows `high` reads the upper half
// of the source *register*: with 8-bit sources that makes out[i] come from
// src[i + 128], so the source would have to be a whole register longer than the
// destination - a shape relation the dense two-view contract does not carry.
LogicalResult UnpackOp::verify()
{
    for (Value value : {getDst(), getSrc()}) {
        if (cast<te::TensorType>(value.getType()).getEngine().getValue() != AddressSpace::UB)
            return emitOpError("requires all operands in UB");
    }
    if (getPart() != "low")
        return emitOpError(
            "binds part='low' only; 'high' reads the upper half of the register, "
            "which needs the source a full register longer than the destination");
    Type dstElement = cast<te::TensorType>(getDst().getType()).getElemTy();
    Type srcElement = cast<te::TensorType>(getSrc().getType()).getElemTy();
    if (!dstElement.isInteger() || !srcElement.isInteger())
        return emitOpError("supports integer elements only");
    if (dstElement.getIntOrFloatBitWidth() != srcElement.getIntOrFloatBitWidth() * 2)
        return emitOpError("requires a destination twice the source's width");
    return success();
}

LogicalResult HistogramsOp::verify()
{
    auto dstTy = cast<te::TensorType>(getDst().getType());
    auto srcTy = cast<te::TensorType>(getSrc().getType());
    for (Value value : {getDst(), getSrc()}) {
        if (cast<te::TensorType>(value.getType()).getEngine().getValue() != AddressSpace::UB)
            return emitOpError("requires all operands in UB");
    }
    if (!dstTy.getElemTy().isInteger(16) || dstTy.getElemTy().isSignlessInteger() || !srcTy.getElemTy().isInteger(8) ||
        srcTy.getElemTy().isSignlessInteger())
        return emitOpError("requires a uint16 destination and a uint8 source");
    // All four (half, mode) combinations measure exactly once the halves are
    // read correctly. `half` selects a VALUE range, not a half of the register:
    // `low` bins [0, 127] and `high` bins [128, 255] at index `value - 128`,
    // which is what the C API's `bin0` / `bin1` names encode. A measured run of
    // 219 elements of value 130 with 37 of value 200 returned {2: 219, 72: 37}
    // under `high`, and `low` dropped both values entirely.
    static const llvm::StringSet<> halves{"low", "high"};
    if (!halves.contains(getHalf()))
        return emitOpError("has an unknown histogram half");
    static const llvm::StringSet<> modes{"frequency", "cumulative"};
    if (!modes.contains(getMode()))
        return emitOpError("has an unknown histogram mode");
    return success();
}

// ``move_mask`` reads a uint16/uint32 data block and writes the mask view.
LogicalResult MoveMaskOp::verify()
{
    auto dstTy = cast<te::TensorType>(getDst().getType());
    auto srcTy = cast<te::TensorType>(getSrc().getType());
    for (Value value : {getDst(), getSrc()}) {
        if (cast<te::TensorType>(value.getType()).getEngine().getValue() != AddressSpace::UB)
            return emitOpError("requires all operands in UB");
    }
    Type element = srcTy.getElemTy();
    if (!element.isInteger(16) && !element.isInteger(32))
        return emitOpError("supports uint16 and uint32 sources only");
    if (!dstTy.getElemTy().isInteger(32) || dstTy.getElemTy().isSignlessInteger())
        return emitOpError("requires a packed uint32 destination");
    // A block is 8 bytes for uint32 and 16 for uint16, so the valid range halves.
    int64_t limit = element.getIntOrFloatBitWidth() == 16 ? 16 : 32;
    if (getOffset() < 0 || getOffset() >= limit)
        return emitOpError("has an out-of-range block offset");
    return success();
}

// ``compress`` keeps the source's shape: the selected lanes are compacted into
// the low positions and the rest are zero, so no element count changes.
LogicalResult CompressOp::verify()
{
    auto dstTy = cast<te::TensorType>(getDst().getType());
    auto condTy = cast<te::TensorType>(getCond().getType());
    for (Value value : {getDst(), getCond(), getSrc()}) {
        if (cast<te::TensorType>(value.getType()).getEngine().getValue() != AddressSpace::UB)
            return emitOpError("requires all operands in UB");
    }
    if (!condTy.getElemTy().isInteger(32) || condTy.getElemTy().isSignlessInteger())
        return emitOpError("requires a packed uint32 condition");
    // `is_compress_support_type_v`: every byte-aligned data type the dialect
    // carries, but not the fp8 forms, which have no C++ spelling here.
    Type element = cast<te::TensorType>(getSrc().getType()).getElemTy();
    if (!element.isInteger(8) && !element.isInteger(16) && !element.isInteger(32) && !element.isF16() &&
        !element.isBF16() && !element.isF32())
        return emitOpError("requires an 8/16/32-bit element type");
    if (element != dstTy.getElemTy())
        return emitOpError("requires identical data operand dtypes");
    return success();
}

// ``move`` merges: the destination keeps every element the condition does not
// select, so it is read as well as written.
LogicalResult MoveOp::verify()
{
    auto dstTy = cast<te::TensorType>(getDst().getType());
    auto condTy = cast<te::TensorType>(getCond().getType());
    for (Value value : {getDst(), getCond(), getSrc()}) {
        if (cast<te::TensorType>(value.getType()).getEngine().getValue() != AddressSpace::UB)
            return emitOpError("requires all operands in UB");
    }
    if (!condTy.getElemTy().isInteger(32) || condTy.getElemTy().isSignlessInteger())
        return emitOpError("requires a packed uint32 condition");
    Type element = cast<te::TensorType>(getSrc().getType()).getElemTy();
    if (!element.isF16() && !element.isBF16() && !element.isF32() && !element.isInteger(8) && !element.isInteger(16) &&
        !element.isInteger(32))
        return emitOpError("requires an 8/16/32-bit data element type");
    if (element != dstTy.getElemTy())
        return emitOpError("requires identical data operand dtypes");
    return success();
}

// ``fill_`` writes a scalar into every lane, so it needs only the destination
// and an element type the devkit's `is_fill_support_type` admits.
LogicalResult RegFillOp::verify()
{
    auto dstTy = cast<te::TensorType>(getDst().getType());
    if (dstTy.getEngine().getValue() != AddressSpace::UB)
        return emitOpError("requires the destination in UB");
    Type element = dstTy.getElemTy();
    // fp8 and hifloat8 appear in the devkit's trait but carry no C++ spelling
    // here, so the set this verifier accepts is the byte-aligned subset.
    if (!element.isInteger(8) && !element.isInteger(16) && !element.isInteger(32) && !element.isF16() &&
        !element.isBF16() && !element.isF32())
        return emitOpError("requires an 8/16/32-bit element type");
    return success();
}

// The carry pair: two destinations of different kinds. The data side must be
// the int32/uint32 `supports_carry_v` admits; the carry side is the packed mask
// view every mask round-trips through.
static LogicalResult verifyCarryOperands(Operation* op, Value dst, Value carry, Value src0, Value src1)
{
    auto dstTy = cast<te::TensorType>(dst.getType());
    auto carryTy = cast<te::TensorType>(carry.getType());
    for (Value value : {dst, carry, src0, src1}) {
        if (cast<te::TensorType>(value.getType()).getEngine().getValue() != AddressSpace::UB)
            return op->emitOpError("requires all operands in UB");
    }
    Type element = dstTy.getElemTy();
    if (!element.isInteger(32))
        return op->emitOpError("supports int32 and uint32 operands only");
    for (Value value : {src0, src1}) {
        if (cast<te::TensorType>(value.getType()).getElemTy() != element)
            return op->emitOpError("requires identical data operand dtypes");
    }
    if (!carryTy.getElemTy().isInteger(32) || carryTy.getElemTy().isSignlessInteger())
        return op->emitOpError("requires a packed uint32 carry destination");
    return success();
}

LogicalResult AddCarryOp::verify() { return verifyCarryOperands(*this, getDst(), getCarry(), getSrc0(), getSrc1()); }

LogicalResult SubCarryOp::verify() { return verifyCarryOperands(*this, getDst(), getCarry(), getSrc0(), getSrc1()); }

// ``select`` takes a packed mask plus two data tensors. The data operands must
// agree, and the mask must be the uint32 view every mask read goes through.
LogicalResult SelectOp::verify()
{
    auto dstTy = cast<te::TensorType>(getDst().getType());
    auto condTy = cast<te::TensorType>(getCond().getType());
    for (Value value : {getDst(), getCond(), getSrc0(), getSrc1()}) {
        if (cast<te::TensorType>(value.getType()).getEngine().getValue() != AddressSpace::UB)
            return emitOpError("requires all operands in UB");
    }
    if (!condTy.getElemTy().isInteger(32) || condTy.getElemTy().isSignlessInteger())
        return emitOpError("requires a packed uint32 condition");
    for (Value value : {getSrc0(), getSrc1()}) {
        Type element = cast<te::TensorType>(value.getType()).getElemTy();
        if (!element.isF16() && !element.isBF16() && !element.isF32() && !element.isInteger(8) &&
            !element.isInteger(16) && !element.isInteger(32))
            return emitOpError("requires an 8/16/32-bit data element type");
        if (element != dstTy.getElemTy())
            return emitOpError("requires identical data operand dtypes");
    }
    return success();
}

// A mask destination is a packed-word view, so it must be a uint32 UB tensor.
// Eight words is the register width the devkit's mask load and store transfer;
// a shorter view would be written past its end.
LogicalResult MakeMaskOp::verify()
{
    auto dstTy = cast<te::TensorType>(getDst().getType());
    if (dstTy.getEngine().getValue() != AddressSpace::UB)
        return emitOpError("requires the destination in UB");
    Type element = dstTy.getElemTy();
    if (!element.isInteger(32) || element.isSignlessInteger())
        return emitOpError("requires a packed uint32 destination");
    static const llvm::StringSet<> patterns{"all",  "vl1",   "vl2",    "vl3",    "vl4",  "vl8",     "vl16", "vl32",
                                            "vl64", "vl128", "every3", "every4", "half", "quarter", "none"};
    if (!patterns.contains(getPattern()))
        return emitOpError("has an unknown mask_pattern");
    static const llvm::StringSet<> dtypes{"half",    "bfloat16_t", "float",   "int8_t",  "uint8_t",
                                          "int16_t", "uint16_t",   "int32_t", "uint32_t"};
    if (!dtypes.contains(getDtype()))
        return emitOpError("has an unknown lane-granularity dtype");
    return success();
}

LogicalResult MulsCastOp::verify()
{
    auto dstTy = cast<te::TensorType>(getDst().getType());
    auto srcTy = cast<te::TensorType>(getSrc().getType());
    for (Value value : {getDst(), getSrc()}) {
        if (cast<te::TensorType>(value.getType()).getEngine().getValue() != AddressSpace::UB)
            return emitOpError("requires all operands in UB");
    }
    if (!srcTy.getElemTy().isF32() || !dstTy.getElemTy().isF16())
        return emitOpError("supports only a float source and a half destination");
    return success();
}

LogicalResult CastOp::verify()
{
    auto dstTy = cast<te::TensorType>(getDst().getType());
    auto srcTy = cast<te::TensorType>(getSrc().getType());
    for (Value value : {getDst(), getSrc()}) {
        if (cast<te::TensorType>(value.getType()).getEngine().getValue() != AddressSpace::UB)
            return emitOpError("requires all operands in UB");
    }
    if (!isSameWidthCastPair(dstTy.getElemTy(), srcTy.getElemTy()) &&
        !isWidening2CastPair(dstTy.getElemTy(), srcTy.getElemTy()))
        return emitOpError(
            "requires two different element types that are either the same width, or a 16-bit source with an "
            "int32/uint32 destination; other cross-width casts are not supported yet");
    static const llvm::StringSet<> layouts{"unknown", "zero", "one", "two", "three"};
    static const llvm::StringSet<> rounds{"unknown", "rint", "round", "floor", "ceil", "trunc", "odd", "hybrid"};
    static const llvm::StringSet<> sats{"unknown", "not_sat", "sat"};
    if (!layouts.contains(getLayout()))
        return emitOpError("has an unknown cast_layout");
    if (!rounds.contains(getRound()))
        return emitOpError("has an unknown cast_round_mode");
    if (!sats.contains(getSat()))
        return emitOpError("has an unknown cast_sat_mode");
    return success();
}

// ``axpy`` is the accumulator shape with a scalar factor: the destination is
// both input and output, and ``supports_axpy_v`` is half / float.
LogicalResult AxpyOp::verify()
{
    auto dstTy = cast<te::TensorType>(getDst().getType());
    for (Value value : {getDst(), getSrc()}) {
        auto ty = cast<te::TensorType>(value.getType());
        if (ty.getEngine().getValue() != AddressSpace::UB)
            return emitOpError("requires all operands in UB");
        Type element = ty.getElemTy();
        if (!element.isF16() && !element.isF32())
            return emitOpError("supports only f16 and f32 operands");
        if (ty.getElemTy() != dstTy.getElemTy())
            return emitOpError("requires identical operand dtypes");
    }
    return success();
}

// Bitwise ops reuse the vector operand shapes. ``operator!`` accepts the
// ``supports_not_v`` set, which reaches half/float as well as the integers, so
// it takes the unary verifier. The three binary operators are integer-only
// upstream (``supports_and_v`` / ``supports_or_v`` / ``supports_xor_v`` all
// exclude both float types), and that restriction is visible statically, so it
// is checked here rather than left to the register layer's static_assert.
static LogicalResult verifyBitwiseBinaryVectorOperands(Operation* op, Value dst, Value lhs, Value rhs)
{
    if (failed(verifyUnaryVectorOperands(op, dst, lhs)) || failed(verifyUnaryVectorOperands(op, dst, rhs)))
        return failure();
    for (Value value : {dst, lhs, rhs}) {
        Type element = cast<te::TensorType>(value.getType()).getElemTy();
        if (!element.isIntOrFloat() || element.isF16() || element.isBF16() || element.isF32())
            return op->emitOpError("supports only integer operands");
    }
    return success();
}

LogicalResult NotOp::verify() { return verifyUnaryVectorOperands(*this, getDst(), getSrc()); }

LogicalResult AndOp::verify() { return verifyBitwiseBinaryVectorOperands(*this, getDst(), getLhs(), getRhs()); }

LogicalResult OrOp::verify() { return verifyBitwiseBinaryVectorOperands(*this, getDst(), getLhs(), getRhs()); }

LogicalResult XorOp::verify() { return verifyBitwiseBinaryVectorOperands(*this, getDst(), getLhs(), getRhs()); }

// Accumulator composites. Operand shape is the binary one plus a destination that
// is also an input. Each has its own upstream element set
// (``supports_madd_v`` / ``supports_mula_v`` in reg_utils.h); unlike abs_diff /
// fma these are not expressible as "float only", because mula admits the 16- and
// 32-bit integers that madd does not.
static LogicalResult verifyAccumulatorVectorOperands(
    Operation* op, Value dst, Value src0, Value src1, bool allowIntegers)
{
    auto dstTy = cast<te::TensorType>(dst.getType());
    for (Value value : {dst, src0, src1}) {
        auto ty = cast<te::TensorType>(value.getType());
        if (ty.getEngine().getValue() != AddressSpace::UB)
            return op->emitOpError("requires all operands in UB");
        Type element = ty.getElemTy();
        bool isInteger = (element.isInteger(16) || element.isInteger(32)) && !element.isBF16();
        if (!element.isF16() && !element.isBF16() && !element.isF32() && !(allowIntegers && isInteger))
            return op->emitOpError(
                allowIntegers ? "supports only f16, bf16, f32 and 16/32-bit integer operands" :
                                "supports only f16, bf16 and f32 operands");
        if (ty.getElemTy() != dstTy.getElemTy())
            return op->emitOpError("requires identical operand dtypes");
    }
    return success();
}

LogicalResult MaddOp::verify()
{
    return verifyAccumulatorVectorOperands(*this, getDst(), getSrc0(), getSrc1(), /*allowIntegers=*/false);
}

LogicalResult MulaOp::verify()
{
    return verifyAccumulatorVectorOperands(*this, getDst(), getSrc0(), getSrc1(), /*allowIntegers=*/true);
}

// Shift pair. The shape is the binary one but the dtype relation is different:
// the register shift must be the *signed* integer of the same width as the
// source (`supports_shift_pair_v`: int8/uint8 with int8, and so on), not the
// same dtype. Both operands are integer-only - `supports_shift_v` excludes
// half, bfloat16 and float.
static LogicalResult verifyShiftVectorOperands(Operation* op, Value dst, Value lhs, Value rhs)
{
    auto dstTy = cast<te::TensorType>(dst.getType());
    for (Value value : {dst, lhs}) {
        auto ty = cast<te::TensorType>(value.getType());
        Type element = ty.getElemTy();
        if (!element.isInteger(8) && !element.isInteger(16) && !element.isInteger(32))
            return op->emitOpError("supports only 8/16/32-bit integer operands");
    }
    for (Value value : {dst, lhs, rhs}) {
        if (cast<te::TensorType>(value.getType()).getEngine().getValue() != AddressSpace::UB)
            return op->emitOpError("requires all operands in UB");
    }
    if (cast<te::TensorType>(lhs.getType()).getElemTy() != dstTy.getElemTy())
        return op->emitOpError("requires identical destination and input dtypes");
    // The shift amount must be the signed counterpart at the same width: the
    // register layer's static_assert names exactly this pairing.
    Type shiftElement = cast<te::TensorType>(rhs.getType()).getElemTy();
    if (!shiftElement.isSignlessInteger() ||
        shiftElement.getIntOrFloatBitWidth() != dstTy.getElemTy().getIntOrFloatBitWidth())
        return op->emitOpError("requires a signed shift operand of the same width as the input");
    return success();
}

LogicalResult ShiftLeftOp::verify() { return verifyShiftVectorOperands(*this, getDst(), getLhs(), getRhs()); }

LogicalResult ShiftRightOp::verify() { return verifyShiftVectorOperands(*this, getDst(), getLhs(), getRhs()); }

// ``mull`` writes two destinations from two sources, like the reorder pair, but
// its element set is much narrower: `supports_mull_v` is int32 / uint32 only.
LogicalResult MullOp::verify()
{
    auto reference = cast<te::TensorType>(getDst0().getType());
    for (Value value : {getDst0(), getDst1(), getLhs(), getRhs()}) {
        auto ty = cast<te::TensorType>(value.getType());
        if (ty.getEngine().getValue() != AddressSpace::UB)
            return emitOpError("requires all operands in UB");
        Type element = ty.getElemTy();
        if (!element.isInteger(32))
            return emitOpError("supports only 32-bit integer operands");
        if (ty.getElemTy() != reference.getElemTy())
            return emitOpError("requires identical operand dtypes");
    }
    return success();
}

// Reorder ops take two sources and write two destinations, all of one element
// type (``interleave`` / ``deinterleave`` return a ``reg_pair<T>``). The type
// set is `is_data_reorder_support_type`: every 8/16/32-bit int or float.
static LogicalResult verifyReorderVectorOperands(Operation* op, Value dst0, Value dst1, Value lhs, Value rhs)
{
    auto reference = cast<te::TensorType>(dst0.getType());
    for (Value value : {dst0, dst1, lhs, rhs}) {
        auto ty = cast<te::TensorType>(value.getType());
        if (ty.getEngine().getValue() != AddressSpace::UB)
            return op->emitOpError("requires all operands in UB");
        Type element = ty.getElemTy();
        if (!element.isF16() && !element.isBF16() && !element.isF32() && !element.isInteger(8) &&
            !element.isInteger(16) && !element.isInteger(32))
            return op->emitOpError("requires an 8/16/32-bit element type");
        if (ty.getElemTy() != reference.getElemTy())
            return op->emitOpError("requires identical operand dtypes");
    }
    return success();
}

LogicalResult InterleaveOp::verify()
{
    return verifyReorderVectorOperands(*this, getDst0(), getDst1(), getLhs(), getRhs());
}

LogicalResult DeinterleaveOp::verify()
{
    return verifyReorderVectorOperands(*this, getDst0(), getDst1(), getLhs(), getRhs());
}

// ``exp_diff`` in its float/float form: the impl static_asserts that both the
// sources and the destination are float, so int32 and half are rejected here.
LogicalResult ExpDiffOp::verify()
{
    auto dstTy = cast<te::TensorType>(getDst().getType());
    for (Value value : {getDst(), getLhs(), getRhs()}) {
        auto ty = cast<te::TensorType>(value.getType());
        if (ty.getEngine().getValue() != AddressSpace::UB)
            return emitOpError("requires all operands in UB");
        if (!ty.getElemTy().isF32())
            return emitOpError("supports only f32 operands");
        if (ty.getElemTy() != dstTy.getElemTy())
            return emitOpError("requires identical operand dtypes");
    }
    return success();
}

// Reductions. Each has its own source/destination relation:
//  * reduce_sum may *widen* (int16 -> int32, uint16 -> uint32, half -> half,
//    float -> float), so the two dtypes need not match - only the pair needs to
//    be one the impl instantiates.
//  * reduce_max / reduce_min require matching dtypes.
// All three leave the result in lane 0, so the destination only has to hold one
// element; that is a layout property the lowering checks, not a dtype one.
// Only the two scopes whose result the emitted helper can fold are accepted.
// Upstream's `pair` reduces the two halves of a register pair, so a
// one-register-at-a-time loop does not reproduce it: a dav-3510 measurement over
// 64 floats returned the eight pair sums of the first sixteen elements only
// (136 of 2080). Binding it would be silently wrong, so it is rejected here.
static LogicalResult verifyReduceScope(Operation* op, StringRef scope)
{
    static const llvm::StringSet<> scopes{"element", "datablock"};
    if (!scopes.contains(scope))
        return op->emitOpError("scope must be 'element' or 'datablock'");
    return success();
}

static LogicalResult verifyReduceOperands(Operation* op, Value dst, Value src, bool sum)
{
    auto dstTy = cast<te::TensorType>(dst.getType());
    auto srcTy = cast<te::TensorType>(src.getType());
    for (Value value : {dst, src}) {
        if (cast<te::TensorType>(value.getType()).getEngine().getValue() != AddressSpace::UB)
            return op->emitOpError("requires all operands in UB");
    }
    Type dstElement = dstTy.getElemTy();
    Type srcElement = srcTy.getElemTy();
    if (sum) {
        // The four pairs is_reduce_sum_support_type_v instantiates.
        bool supported = (dstElement.isInteger(32) && (srcElement.isInteger(16) || srcElement.isInteger(32))) ||
                         (dstElement.isF16() && srcElement.isF16()) || (dstElement.isF32() && srcElement.isF32());
        if (!supported)
            return op->emitOpError(
                "supports int16->int32, int32->int32, uint16->uint32, uint32->uint32, half->half and float->float");
        return success();
    }
    if (!dstElement.isF16() && !dstElement.isF32() && !dstElement.isInteger(16) && !dstElement.isInteger(32))
        return op->emitOpError("supports only int16/uint16/int32/uint32/half/float operands");
    if (dstElement != srcElement)
        return op->emitOpError("requires identical operand dtypes");
    return success();
}

LogicalResult ReduceSumOp::verify()
{
    if (failed(verifyReduceScope(*this, getScope())))
        return failure();
    return verifyReduceOperands(*this, getDst(), getSrc(), /*sum=*/true);
}

LogicalResult ReduceMaxOp::verify()
{
    if (failed(verifyReduceScope(*this, getScope())))
        return failure();
    return verifyReduceOperands(*this, getDst(), getSrc(), /*sum=*/false);
}

LogicalResult ReduceMinOp::verify()
{
    if (failed(verifyReduceScope(*this, getScope())))
        return failure();
    return verifyReduceOperands(*this, getDst(), getSrc(), /*sum=*/false);
}

LogicalResult FmaOp::verify()
{
    auto dstTy = cast<te::TensorType>(getDst().getType());
    for (Value value : {getDst(), getSrc0(), getSrc1(), getSrc2()}) {
        auto ty = cast<te::TensorType>(value.getType());
        if (ty.getEngine().getValue() != AddressSpace::UB)
            return emitOpError("requires all operands in UB");
        Type element = ty.getElemTy();
        // fma is `supports_fma_v`: half, bfloat16, float.
        if (!element.isF16() && !element.isBF16() && !element.isF32())
            return emitOpError("supports only f16, bf16 and f32 operands");
        if (ty.getElemTy() != dstTy.getElemTy())
            return emitOpError("requires identical operand dtypes");
    }
    return success();
}

LogicalResult MmadOp::verify()
{
    auto emitError = [&]() { return emitOpError(); };
    MmadType mmadType = cast<MmaAtomType>(getAtom().getType()).getTrait().getMmadType().getValue();
    const MmadRoute* route = lookupMmadRoute(mmadType);
    if (!route)
        return emitError() << "no te mmad route for mmad type " << stringifyMmadType(mmadType);
    auto biasTy = getBias() ? cast<TensorType>(getBias().getType()) : TensorType();
    return checkMmadRouteEngines(
        *route, cast<TensorType>(getC().getType()), cast<TensorType>(getA().getType()),
        cast<TensorType>(getB().getType()), biasTy, emitError);
}

LogicalResult CopyAsyncOp::verify()
{
    auto atomTy = cast<CopyAtomType>(getAtom().getType());
    auto emitError = [&]() { return emitOpError(); };
    const CopyRoute* route =
        resolveCopyRoute(atomTy.getArch().getValue(), atomTy.getTrait().getKind().getValue(), emitError);
    if (!route)
        return failure();
    return checkCopyRouteEngines(
        *route, cast<TensorType>(getDst().getType()), cast<TensorType>(getSrc().getType()), emitError);
}

LogicalResult MmadAsyncOp::verify()
{
    auto emitError = [&]() { return emitOpError(); };
    MmadType mType = cast<MmaAtomType>(getAtom().getType()).getTrait().getMmadType().getValue();
    const MmadRoute* route = lookupMmadRoute(mType);
    if (!route)
        return emitError() << "no te mma route for type " << stringifyMmadType(mType);
    auto biasTy = getBias() ? cast<TensorType>(getBias().getType()) : TensorType();
    return checkMmadRouteEngines(
        *route, cast<TensorType>(getC().getType()), cast<TensorType>(getA().getType()),
        cast<TensorType>(getB().getType()), biasTy, emitError);
}

LogicalResult JoinOp::verify()
{
    if (getTokens().empty())
        return emitOpError("requires at least one token");
    TokenResource resource = cast<AsyncTokenType>(getTokens().front().getType()).getResource().getValue();
    for (Value token : getTokens()) {
        if (cast<AsyncTokenType>(token.getType()).getResource().getValue() != resource)
            return emitOpError("requires all inputs to use the same resource");
    }
    return success();
}

//===----------------------------------------------------------------------===//
// TeDialect
//===----------------------------------------------------------------------===//

void TeDialect::registerOps()
{
    addOperations<
#define GET_OP_LIST
#include "te/Dialect/Te/IR/TeOps.cpp.inc"
        >();
}
