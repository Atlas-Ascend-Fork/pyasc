/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ASCIR_DIALECT_TE_IR_TEROUTETABLE_H
#define ASCIR_DIALECT_TE_IR_TEROUTETABLE_H

#include "te/Dialect/Te/IR/Te.h"

#include "mlir/IR/Diagnostics.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"

namespace mlir {
namespace te {

//===----------------------------------------------------------------------===//
// The te copy / mmad route table.
//
// Rows are generated from include/te/Dialect/Te/IR/TeRoutes.td, which is the
// only place a route is written down. Both the op verifiers and te-to-emitasc go
// through this API; nothing may special-case an arch, engine, pattern or dtype
// on its own. A combination with no row here is an error, never a fallback.
//===----------------------------------------------------------------------===//

// A #te.copy_trait field forwarded to the asc::te trait helper as a template
// argument. The order in CopyRoute::traitArgs is the C++ template parameter order.
enum class CopyTraitField { Transposed, RoundMode, EnableRelu, EnableChannelSplit, DualDst };

// A #te.mmad_trait field forwarded to PyAscTeMmadTrait as a template argument.
enum class MmadTraitField { FmOffset, KDirectionAlign, CmatrixSource, DisableGemv, MmadType };

struct LayoutPair {
    LayoutPattern dst;
    LayoutPattern src;
};

struct DtypePair {
    // MLIR element type spellings ("f16", "bf16", "f32", "i8", "ui8", ...). Kept
    // as text because the table is generated ahead of any MLIRContext.
    llvm::StringRef dst;
    llvm::StringRef src;
};

struct MmadDtype {
    llvm::StringRef c;
    llvm::StringRef a;
    llvm::StringRef b;
    llvm::StringRef bias;
};

struct CopyRoute {
    CopyArch arch;
    CopyTraitKind traitKind;
    AddressSpace dstEngine;
    AddressSpace srcEngine;
    TokenResource resource;
    llvm::StringRef issueDomain;
    llvm::ArrayRef<LayoutPair> layouts;
    // Empty means "destination element type must equal the source element type".
    llvm::ArrayRef<DtypePair> dtypes;
    // Extra pairs legal only when te.copy carries a quant operand.
    llvm::ArrayRef<DtypePair> quantDtypes;
    // Empty means no recorded target restriction. Unknown targets defer this check.
    llvm::ArrayRef<llvm::StringRef> targets;
    // Targets whose dtype table the asc-devkit actually verifies.
    llvm::ArrayRef<llvm::StringRef> dtypeTargets;
    // Targets on which issueDomain has been audited; independent of availability.
    llvm::ArrayRef<llvm::StringRef> domainTargets;
    llvm::StringRef makeCallee;
    llvm::StringRef traitCallee;
    llvm::ArrayRef<CopyTraitField> traitArgs;
    llvm::StringRef cppClass;
};

struct MmadRoute {
    MmadType mmadType;
    AddressSpace cEngine;
    AddressSpace aEngine;
    AddressSpace bEngine;
    TokenResource resource;
    llvm::StringRef issueDomain;
    llvm::ArrayRef<AddressSpace> biasEngines;
    llvm::ArrayRef<LayoutPattern> cPatterns;
    llvm::ArrayRef<LayoutPattern> aPatterns;
    llvm::ArrayRef<LayoutPattern> bPatterns;
    llvm::ArrayRef<MmadDtype> dtypes;
    llvm::ArrayRef<llvm::StringRef> targets;
    llvm::ArrayRef<llvm::StringRef> dtypeTargets;
    // Targets on which issueDomain has been audited; independent of availability.
    llvm::ArrayRef<llvm::StringRef> domainTargets;
    llvm::StringRef makeCallee;
    llvm::StringRef traitCallee;
    llvm::ArrayRef<MmadTraitField> traitArgs;
    llvm::StringRef cppClass;
};

// Every row, in table order. Exposed so tests and tooling can enumerate the
// contract instead of restating it.
llvm::ArrayRef<CopyRoute> copyRoutes();
llvm::ArrayRef<MmadRoute> mmadRoutes();

// The unique route for an (arch, trait kind) key, or null when the combination
// has no row. A null result is an error at every call site.
const CopyRoute* lookupCopyRoute(CopyArch arch, CopyTraitKind kind);
const MmadRoute* lookupMmadRoute(MmadType type);

// The trait kind an arch requires, or nullopt for an arch with no row. Used to
// give a precise diagnostic when the caller paired the wrong trait with an arch.
std::optional<CopyTraitKind> expectedTraitKindForArch(CopyArch arch);

// Checks split by how much of the module has to be settled before the rule holds.
//
// Address spaces are fixed the moment a tensor is built and no pass moves a
// tensor between engines, so the op verifiers enforce them.
//
// Layout patterns and element types are not verifier material:
//
//   * A layout produced by the algebra ops keeps its pre-materialization pattern
//     until te-materialize-layout re-tags it (a blocked_product destined for L1
//     still reads ND at trace time, NZ afterwards). Enforcing the pattern in the
//     verifier would reject a legal kernel mid-pipeline.
//   * Every Check*DataType body in the asc-devkit sits behind
//     `#if __NPU_ARCH__ == 3510`, so a dtype rule is only known for the targets
//     in route.dtypeTargets. Making it an IR invariant would bake one target's
//     rules into the dialect.
//
// Both therefore belong to te-to-emitasc, which runs after te-materialize-layout
// and knows the target.

LogicalResult checkCopyRouteEngines(
    const CopyRoute& route, TensorType dst, TensorType src, llvm::function_ref<InFlightDiagnostic()> emitError);

// `hasQuant` widens the dtype table to route.quantDtypes, matching the devkit's
// GetScalarQuantMode / GetVectorQuantMode overloads. An empty `target` means
// "unknown", which applies the table (the strictest reading).
LogicalResult checkCopyRouteLowering(
    const CopyRoute& route, TensorType dst, TensorType src, bool hasQuant, llvm::StringRef target,
    llvm::function_ref<InFlightDiagnostic()> emitError);

LogicalResult checkMmadRouteEngines(
    const MmadRoute& route, TensorType c, TensorType a, TensorType b, TensorType bias,
    llvm::function_ref<InFlightDiagnostic()> emitError);

LogicalResult checkMmadRouteLowering(
    const MmadRoute& route, TensorType c, TensorType a, TensorType b, TensorType bias, llvm::StringRef target,
    llvm::function_ref<InFlightDiagnostic()> emitError);

// Check recorded target availability. An empty target defers the check.
bool routeAvailableOnTarget(llvm::ArrayRef<llvm::StringRef> targets, llvm::StringRef target);

// The element-type spelling this table keys on ("f16", "ui8", ...). Returns an
// empty string for a type the table cannot name.
std::string dtypeSpelling(Type type);

} // namespace te
} // namespace mlir

#endif // ASCIR_DIALECT_TE_IR_TEROUTETABLE_H
