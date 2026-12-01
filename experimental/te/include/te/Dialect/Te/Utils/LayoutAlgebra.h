/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ASCIR_DIALECT_TE_UTILS_LAYOUTALGEBRA_H
#define ASCIR_DIALECT_TE_UTILS_LAYOUTALGEBRA_H

#include "te/Dialect/Te/IR/Te.h"

#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <optional>

namespace mlir {
namespace te {

//===----------------------------------------------------------------------===//
// Pure attribute-level CuTe/FlyDSL layout algebra (Phase F, Task 3).
//
// Faithful C++ port of the research-gate oracle
// (python/test/unit/te_mlir/_algebra_oracle.py), itself a port of FlyDSL's
// include/flydsl/Dialect/Fly/Utils/LayoutUtils.h. Every function operates on
// concrete te::LayoutAttr (shape/stride int_tuples carrying static leaves) and
// returns a fully materialized te::LayoutAttr; the result pattern is ND (a
// generic value -- Task 5 retags via classifyFractalPattern) and the trait
// (dtype/c0) is inherited from the primary input layout. No IR / OpBuilder is
// used, so these are callable from inferReturnTypes.
//
// Semantic pitfalls carried over from the oracle (RESULT SUMMARY (4)):
//   * coalesce is inner-first (merge i,i+1 iff shape[i+1]*stride[i+1]==stride[i]).
//   * canonicalizeStridePair forces any shape-1 mode's stride to 0.
//   * complement injects the inter-fractal stride via codomain=size*cosize.
//   * blocked_product zips (block_i, grid_i) -> tile-contiguous fractals.
//===----------------------------------------------------------------------===//

// outer ∘ inner.
LayoutAttr layoutComposition(MLIRContext* ctx, LayoutAttr outer, LayoutAttr inner);

// Inner-first coalesce (full; merges adjacent compatible modes).
LayoutAttr layoutCoalesce(MLIRContext* ctx, LayoutAttr layout);

// complement(layout, codomain). When codomain is nullopt, defaults to
// cosize(layout) (CuTe convention).
LayoutAttr layoutComplement(MLIRContext* ctx, LayoutAttr layout, std::optional<int64_t> codomain);

// logical_divide(layout, divisor): per top mode i, tile the mode by the size of
// divisor's i-th top mode (== composition with (tile, complement(tile,size))).
LayoutAttr layoutLogicalDivide(MLIRContext* ctx, LayoutAttr layout, LayoutAttr divisor);

// blocked_product(block, grid) == zip(logical_product(block, grid)); the
// load-bearing fractal recipe (NZ/ZN/L0C, oracle RESULT SUMMARY (1)).
LayoutAttr layoutBlockedProduct(MLIRContext* ctx, LayoutAttr block, LayoutAttr grid);

//===----------------------------------------------------------------------===//
// Reverse pattern classifier (oracle RESULT SUMMARY (3)/(4), D#1 defuse).
//===----------------------------------------------------------------------===//

// Map a materialized concrete layout back to NZ / ZN / L0C from its structural
// signature, treating shape-1 strides as wildcards:
//   NZ/L0C : shape ((16,*),(c0,*)), stride ((c0,16c0),(1,*))
//   ZN     : shape ((c0,*),(16,*)), stride ((1,*),(c0,16c0))
// NZ and L0C are structurally identical; L0C is disambiguated via the trait
// (NoneType dtype + c0==16). Returns nullopt for non-fractal layouts.
std::optional<LayoutPattern> classifyFractalPattern(LayoutAttr layout);

//===----------------------------------------------------------------------===//
// Scalar helpers (for op verifiers).
//===----------------------------------------------------------------------===//

// size == product of all shape leaves.
int64_t layoutSize(LayoutAttr layout);

// cosize == 1 + sum_leaves((shape-1)*stride).
int64_t layoutCosize(LayoutAttr layout);

// Per-top-mode sizes of the shape (one entry per top-level mode).
void layoutTopModeSizes(LayoutAttr layout, llvm::SmallVectorImpl<int64_t>& sizes);

} // namespace te
} // namespace mlir

#endif // ASCIR_DIALECT_TE_UTILS_LAYOUTALGEBRA_H
