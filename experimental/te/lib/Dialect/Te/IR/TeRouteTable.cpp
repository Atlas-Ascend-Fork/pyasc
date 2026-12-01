/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "te/Dialect/Te/IR/TeRouteTable.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/raw_ostream.h"

#include <string>
#include <vector>

using namespace mlir;
using namespace mlir::te;

namespace {

//===----------------------------------------------------------------------===//
// Trait field spellings
//
// The generated rows carry the #te.copy_trait / #te.mmad_trait field names
// verbatim from TeRoutes.td. These aliases turn each one into an enumerator, so
// a misspelled field in the .td fails to compile here instead of silently
// dropping a template argument.
//===----------------------------------------------------------------------===//

constexpr CopyTraitField CopyTraitField_transposed = CopyTraitField::Transposed;
constexpr CopyTraitField CopyTraitField_roundMode = CopyTraitField::RoundMode;
constexpr CopyTraitField CopyTraitField_enableRelu = CopyTraitField::EnableRelu;
constexpr CopyTraitField CopyTraitField_enableChannelSplit = CopyTraitField::EnableChannelSplit;
constexpr CopyTraitField CopyTraitField_dualDst = CopyTraitField::DualDst;

constexpr MmadTraitField MmadTraitField_fmOffset = MmadTraitField::FmOffset;
constexpr MmadTraitField MmadTraitField_kDirectionAlign = MmadTraitField::KDirectionAlign;
constexpr MmadTraitField MmadTraitField_cmatrixSource = MmadTraitField::CmatrixSource;
constexpr MmadTraitField MmadTraitField_disableGemv = MmadTraitField::DisableGemv;
constexpr MmadTraitField MmadTraitField_mmadType = MmadTraitField::MmadType;

//===----------------------------------------------------------------------===//
// Owned storage
//
// The public structs hand out ArrayRefs, so the sublists must outlive them and
// must not move once the views are built. Rows are filled first, views second.
//===----------------------------------------------------------------------===//

struct CopyRouteStorage {
    CopyArch arch;
    CopyTraitKind traitKind;
    AddressSpace dstEngine;
    AddressSpace srcEngine;
    TokenResource resource;
    llvm::StringRef issueDomain;
    llvm::StringRef makeCallee;
    llvm::StringRef traitCallee;
    llvm::StringRef cppClass;
    std::vector<LayoutPair> layouts;
    std::vector<DtypePair> dtypes;
    std::vector<DtypePair> quantDtypes;
    std::vector<llvm::StringRef> targets;
    std::vector<llvm::StringRef> dtypeTargets;
    std::vector<llvm::StringRef> domainTargets;
    std::vector<CopyTraitField> traitArgs;
};

struct MmadRouteStorage {
    MmadType mmadType;
    AddressSpace cEngine;
    AddressSpace aEngine;
    AddressSpace bEngine;
    TokenResource resource;
    llvm::StringRef issueDomain;
    llvm::StringRef makeCallee;
    llvm::StringRef traitCallee;
    llvm::StringRef cppClass;
    std::vector<AddressSpace> biasEngines;
    std::vector<LayoutPattern> cPatterns;
    std::vector<LayoutPattern> aPatterns;
    std::vector<LayoutPattern> bPatterns;
    std::vector<MmadDtype> dtypes;
    std::vector<llvm::StringRef> targets;
    std::vector<llvm::StringRef> dtypeTargets;
    std::vector<llvm::StringRef> domainTargets;
    std::vector<MmadTraitField> traitArgs;
};

struct RouteTables {
    std::vector<CopyRouteStorage> copyStorage;
    std::vector<MmadRouteStorage> mmadStorage;
    std::vector<CopyRoute> copyView;
    std::vector<MmadRoute> mmadView;

    CopyRouteStorage& copyRow(CopyArch arch, CopyTraitKind kind)
    {
        for (CopyRouteStorage& row : copyStorage)
            if (row.arch == arch && row.traitKind == kind)
                return row;
        llvm::report_fatal_error("te route table: generated sublist references an unknown copy route");
    }

    MmadRouteStorage& mmadRow(MmadType type)
    {
        for (MmadRouteStorage& row : mmadStorage)
            if (row.mmadType == type)
                return row;
        llvm::report_fatal_error("te route table: generated sublist references an unknown mmad route");
    }

    RouteTables()
    {
#define TE_COPY_ROUTE(ARCH, KIND, DST, SRC, RESOURCE, DOMAIN, MAKE_CALLEE, TRAIT_CALLEE, CPP_CLASS)                 \
    addCopyRow(                                                                                                     \
        CopyArch::ARCH, CopyTraitKind::KIND, AddressSpace::DST, AddressSpace::SRC, TokenResource::RESOURCE, DOMAIN, \
        MAKE_CALLEE, TRAIT_CALLEE, CPP_CLASS);
#include "te/Dialect/Te/IR/TeRoutes.inc"

#define TE_COPY_LAYOUT(ARCH, KIND, DST, SRC) \
    copyRow(CopyArch::ARCH, CopyTraitKind::KIND).layouts.push_back({LayoutPattern::DST, LayoutPattern::SRC});
#include "te/Dialect/Te/IR/TeRoutes.inc"

#define TE_COPY_DTYPE(ARCH, KIND, DST, SRC) copyRow(CopyArch::ARCH, CopyTraitKind::KIND).dtypes.push_back({DST, SRC});
#include "te/Dialect/Te/IR/TeRoutes.inc"

#define TE_COPY_QUANT_DTYPE(ARCH, KIND, DST, SRC) \
    copyRow(CopyArch::ARCH, CopyTraitKind::KIND).quantDtypes.push_back({DST, SRC});
#include "te/Dialect/Te/IR/TeRoutes.inc"

#define TE_COPY_TRAIT_ARG(ARCH, KIND, FIELD) \
    copyRow(CopyArch::ARCH, CopyTraitKind::KIND).traitArgs.push_back(CopyTraitField_##FIELD);
#include "te/Dialect/Te/IR/TeRoutes.inc"

#define TE_COPY_TARGET(ARCH, KIND, TARGET) copyRow(CopyArch::ARCH, CopyTraitKind::KIND).targets.push_back(TARGET);
#include "te/Dialect/Te/IR/TeRoutes.inc"

#define TE_COPY_DTYPE_TARGET(ARCH, KIND, TARGET) \
    copyRow(CopyArch::ARCH, CopyTraitKind::KIND).dtypeTargets.push_back(TARGET);
#include "te/Dialect/Te/IR/TeRoutes.inc"

#define TE_MMAD_ROUTE(TYPE, C, A, B, RESOURCE, DOMAIN, MAKE_CALLEE, TRAIT_CALLEE, CPP_CLASS)                \
    addMmadRow(                                                                                             \
        MmadType::TYPE, AddressSpace::C, AddressSpace::A, AddressSpace::B, TokenResource::RESOURCE, DOMAIN, \
        MAKE_CALLEE, TRAIT_CALLEE, CPP_CLASS);
#include "te/Dialect/Te/IR/TeRoutes.inc"

#define TE_MMAD_BIAS_ENGINE(TYPE, ENGINE) mmadRow(MmadType::TYPE).biasEngines.push_back(AddressSpace::ENGINE);
#include "te/Dialect/Te/IR/TeRoutes.inc"

#define TE_MMAD_C_PATTERN(TYPE, PATTERN) mmadRow(MmadType::TYPE).cPatterns.push_back(LayoutPattern::PATTERN);
#include "te/Dialect/Te/IR/TeRoutes.inc"

#define TE_MMAD_A_PATTERN(TYPE, PATTERN) mmadRow(MmadType::TYPE).aPatterns.push_back(LayoutPattern::PATTERN);
#include "te/Dialect/Te/IR/TeRoutes.inc"

#define TE_MMAD_B_PATTERN(TYPE, PATTERN) mmadRow(MmadType::TYPE).bPatterns.push_back(LayoutPattern::PATTERN);
#include "te/Dialect/Te/IR/TeRoutes.inc"

#define TE_MMAD_DTYPE(TYPE, C, A, B, BIAS) mmadRow(MmadType::TYPE).dtypes.push_back({C, A, B, BIAS});
#include "te/Dialect/Te/IR/TeRoutes.inc"

#define TE_MMAD_TRAIT_ARG(TYPE, FIELD) mmadRow(MmadType::TYPE).traitArgs.push_back(MmadTraitField_##FIELD);
#include "te/Dialect/Te/IR/TeRoutes.inc"

#define TE_MMAD_TARGET(TYPE, TARGET) mmadRow(MmadType::TYPE).targets.push_back(TARGET);
#include "te/Dialect/Te/IR/TeRoutes.inc"

#define TE_MMAD_DTYPE_TARGET(TYPE, TARGET) mmadRow(MmadType::TYPE).dtypeTargets.push_back(TARGET);
#include "te/Dialect/Te/IR/TeRoutes.inc"

#define TE_COPY_DOMAIN_TARGET(ARCH, KIND, TARGET) \
    copyRow(CopyArch::ARCH, CopyTraitKind::KIND).domainTargets.push_back(TARGET);
#include "te/Dialect/Te/IR/TeRoutes.inc"

#define TE_MMAD_DOMAIN_TARGET(TYPE, TARGET) mmadRow(MmadType::TYPE).domainTargets.push_back(TARGET);
#include "te/Dialect/Te/IR/TeRoutes.inc"

        buildViews();
    }

    void addCopyRow(
        CopyArch arch, CopyTraitKind kind, AddressSpace dst, AddressSpace src, TokenResource resource,
        llvm::StringRef issueDomain, llvm::StringRef makeCallee, llvm::StringRef traitCallee, llvm::StringRef cppClass)
    {
        copyStorage.push_back(
            CopyRouteStorage{
                arch,
                kind,
                dst,
                src,
                resource,
                issueDomain,
                makeCallee,
                traitCallee,
                cppClass,
                {},
                {},
                {},
                {},
                {},
                {},
                {}});
    }

    void addMmadRow(
        MmadType type, AddressSpace c, AddressSpace a, AddressSpace b, TokenResource resource,
        llvm::StringRef issueDomain, llvm::StringRef makeCallee, llvm::StringRef traitCallee, llvm::StringRef cppClass)
    {
        mmadStorage.push_back(
            MmadRouteStorage{
                type,
                c,
                a,
                b,
                resource,
                issueDomain,
                makeCallee,
                traitCallee,
                cppClass,
                {},
                {},
                {},
                {},
                {},
                {},
                {},
                {},
                {}});
    }

    void buildViews()
    {
        copyView.reserve(copyStorage.size());
        for (const CopyRouteStorage& row : copyStorage) {
            if (row.layouts.empty())
                llvm::report_fatal_error(
                    "te route table: a copy route has no layout pairs, which would accept "
                    "anything; give it explicit rows in TeRoutes.td");
            copyView.push_back(
                CopyRoute{
                    row.arch, row.traitKind, row.dstEngine, row.srcEngine, row.resource, row.issueDomain, row.layouts,
                    row.dtypes, row.quantDtypes, row.targets, row.dtypeTargets, row.domainTargets, row.makeCallee,
                    row.traitCallee, row.traitArgs, row.cppClass});
        }
        mmadView.reserve(mmadStorage.size());
        for (const MmadRouteStorage& row : mmadStorage) {
            if (row.dtypes.empty())
                llvm::report_fatal_error("te route table: an mmad route has no dtype rows");
            mmadView.push_back(
                MmadRoute{
                    row.mmadType, row.cEngine, row.aEngine, row.bEngine, row.resource, row.issueDomain, row.biasEngines,
                    row.cPatterns, row.aPatterns, row.bPatterns, row.dtypes, row.targets, row.dtypeTargets,
                    row.domainTargets, row.makeCallee, row.traitCallee, row.traitArgs, row.cppClass});
        }
    }
};

const RouteTables& tables()
{
    static const RouteTables instance;
    return instance;
}

std::string layoutPairList(llvm::ArrayRef<LayoutPair> pairs)
{
    std::string text;
    llvm::raw_string_ostream os(text);
    llvm::interleaveComma(pairs, os, [&](const LayoutPair& pair) {
        os << stringifyLayoutPattern(pair.dst) << " <- " << stringifyLayoutPattern(pair.src);
    });
    return os.str();
}

std::string dtypePairList(llvm::ArrayRef<DtypePair> pairs)
{
    std::string text;
    llvm::raw_string_ostream os(text);
    llvm::interleaveComma(pairs, os, [&](const DtypePair& pair) { os << pair.dst << " <- " << pair.src; });
    return os.str();
}

} // namespace

//===----------------------------------------------------------------------===//
// Queries
//===----------------------------------------------------------------------===//

llvm::ArrayRef<CopyRoute> mlir::te::copyRoutes() { return tables().copyView; }

llvm::ArrayRef<MmadRoute> mlir::te::mmadRoutes() { return tables().mmadView; }

const CopyRoute* mlir::te::lookupCopyRoute(CopyArch arch, CopyTraitKind kind)
{
    for (const CopyRoute& route : copyRoutes())
        if (route.arch == arch && route.traitKind == kind)
            return &route;
    return nullptr;
}

const MmadRoute* mlir::te::lookupMmadRoute(MmadType type)
{
    for (const MmadRoute& route : mmadRoutes())
        if (route.mmadType == type)
            return &route;
    return nullptr;
}

std::optional<CopyTraitKind> mlir::te::expectedTraitKindForArch(CopyArch arch)
{
    for (const CopyRoute& route : copyRoutes())
        if (route.arch == arch)
            return route.traitKind;
    return std::nullopt;
}

bool mlir::te::routeAvailableOnTarget(llvm::ArrayRef<llvm::StringRef> targets, llvm::StringRef target)
{
    if (targets.empty() || target.empty())
        return true;
    return llvm::is_contained(targets, target);
}

std::string mlir::te::dtypeSpelling(Type type)
{
    if (!type)
        return {};
    std::string text;
    llvm::raw_string_ostream os(text);
    type.print(os);
    return os.str();
}

//===----------------------------------------------------------------------===//
// Checks
//===----------------------------------------------------------------------===//

LogicalResult mlir::te::checkCopyRouteEngines(
    const CopyRoute& route, TensorType dst, TensorType src, llvm::function_ref<InFlightDiagnostic()> emitError)
{
    AddressSpace dstEngine = dst.getEngine().getValue();
    AddressSpace srcEngine = src.getEngine().getValue();
    if (dstEngine != route.dstEngine || srcEngine != route.srcEngine)
        return emitError() << "copy route " << stringifyCopyArch(route.arch) << " moves "
                           << stringifyAddressSpace(route.dstEngine) << " <- " << stringifyAddressSpace(route.srcEngine)
                           << ", but the operands are " << stringifyAddressSpace(dstEngine) << " <- "
                           << stringifyAddressSpace(srcEngine);
    return success();
}

LogicalResult mlir::te::checkCopyRouteLowering(
    const CopyRoute& route, TensorType dst, TensorType src, bool hasQuant, llvm::StringRef target,
    llvm::function_ref<InFlightDiagnostic()> emitError)
{
    llvm::StringRef archName = stringifyCopyArch(route.arch);

    if (!routeAvailableOnTarget(route.targets, target))
        return emitError() << "copy route " << archName << " is not available on target '" << target << "'";

    LayoutPattern dstPattern = dst.getLayout().getPattern().getValue();
    LayoutPattern srcPattern = src.getLayout().getPattern().getValue();
    const bool layoutOk = llvm::any_of(
        route.layouts, [&](const LayoutPair& pair) { return pair.dst == dstPattern && pair.src == srcPattern; });
    if (!layoutOk)
        return emitError() << "copy route " << archName << " does not admit layout "
                           << stringifyLayoutPattern(dstPattern) << " <- " << stringifyLayoutPattern(srcPattern)
                           << "; supported: " << layoutPairList(route.layouts);

    // The asc-devkit only compiles its dtype static_asserts on the targets in
    // dtypeTargets, so do not invent a rule for the others.
    if (!target.empty() && !llvm::is_contained(route.dtypeTargets, target))
        return success();

    std::string dstDtype = dtypeSpelling(dst.getElemTy());
    std::string srcDtype = dtypeSpelling(src.getElemTy());

    if (route.dtypes.empty()) {
        // No explicit table: the devkit's Check*DataType rows for this route are
        // all same-type tuples.
        if (dstDtype != srcDtype)
            return emitError() << "copy route " << archName << " requires matching element types, got " << dstDtype
                               << " <- " << srcDtype;
        return success();
    }

    auto matches = [&](llvm::ArrayRef<DtypePair> pairs) {
        return llvm::any_of(pairs, [&](const DtypePair& pair) { return pair.dst == dstDtype && pair.src == srcDtype; });
    };
    if (matches(route.dtypes))
        return success();
    if (hasQuant && matches(route.quantDtypes))
        return success();

    InFlightDiagnostic diag = emitError();
    diag << "copy route " << archName << " does not admit element types " << dstDtype << " <- " << srcDtype
         << "; supported: " << dtypePairList(route.dtypes);
    if (!route.quantDtypes.empty())
        diag << (hasQuant ? ", with quant: " : ", or with a quant operand: ") << dtypePairList(route.quantDtypes);
    return diag;
}

LogicalResult mlir::te::checkMmadRouteEngines(
    const MmadRoute& route, TensorType c, TensorType a, TensorType b, TensorType bias,
    llvm::function_ref<InFlightDiagnostic()> emitError)
{
    auto checkEngine = [&](llvm::StringRef role, TensorType tensor, AddressSpace expected) -> LogicalResult {
        AddressSpace actual = tensor.getEngine().getValue();
        if (actual != expected)
            return emitError() << "mmad operand " << role << " must be on " << stringifyAddressSpace(expected)
                               << ", got " << stringifyAddressSpace(actual);
        return success();
    };
    if (failed(checkEngine("c", c, route.cEngine)) || failed(checkEngine("a", a, route.aEngine)) ||
        failed(checkEngine("b", b, route.bEngine)))
        return failure();

    if (bias) {
        AddressSpace biasEngine = bias.getEngine().getValue();
        if (!llvm::is_contained(route.biasEngines, biasEngine)) {
            InFlightDiagnostic diag = emitError();
            diag << "mmad bias must be on ";
            llvm::interleave(
                route.biasEngines, diag, [&](AddressSpace space) { diag << stringifyAddressSpace(space); }, " or ");
            diag << ", got " << stringifyAddressSpace(biasEngine);
            return diag;
        }
    }
    return success();
}

LogicalResult mlir::te::checkMmadRouteLowering(
    const MmadRoute& route, TensorType c, TensorType a, TensorType b, TensorType bias, llvm::StringRef target,
    llvm::function_ref<InFlightDiagnostic()> emitError)
{
    llvm::StringRef typeName = stringifyMmadType(route.mmadType);

    if (!routeAvailableOnTarget(route.targets, target))
        return emitError() << "mmad route " << typeName << " is not available on target '" << target << "'";

    auto checkPattern = [&](llvm::StringRef role, TensorType tensor,
                            llvm::ArrayRef<LayoutPattern> allowed) -> LogicalResult {
        LayoutPattern actual = tensor.getLayout().getPattern().getValue();
        if (llvm::is_contained(allowed, actual))
            return success();
        InFlightDiagnostic diag = emitError();
        diag << "mmad operand " << role << " must use layout ";
        llvm::interleave(
            allowed, diag, [&](LayoutPattern pattern) { diag << stringifyLayoutPattern(pattern); }, " or ");
        diag << ", got " << stringifyLayoutPattern(actual);
        return diag;
    };
    if (failed(checkPattern("c", c, route.cPatterns)) || failed(checkPattern("a", a, route.aPatterns)) ||
        failed(checkPattern("b", b, route.bPatterns)))
        return failure();

    if (!target.empty() && !llvm::is_contained(route.dtypeTargets, target))
        return success();

    std::string cDtype = dtypeSpelling(c.getElemTy());
    std::string aDtype = dtypeSpelling(a.getElemTy());
    std::string bDtype = dtypeSpelling(b.getElemTy());
    std::string biasDtype = bias ? dtypeSpelling(bias.getElemTy()) : std::string();

    const bool ok = llvm::any_of(route.dtypes, [&](const MmadDtype& row) {
        if (row.c != cDtype || row.a != aDtype || row.b != bDtype)
            return false;
        return !bias || row.bias == biasDtype;
    });
    if (ok)
        return success();

    InFlightDiagnostic diag = emitError();
    diag << "mmad route " << typeName << " does not admit element types c=" << cDtype << " a=" << aDtype
         << " b=" << bDtype;
    if (bias)
        diag << " bias=" << biasDtype;
    diag << "; supported: ";
    llvm::interleaveComma(route.dtypes, diag, [&](const MmadDtype& row) {
        diag << "c=" << row.c << " a=" << row.a << " b=" << row.b << " bias=" << row.bias;
    });
    return diag;
}
