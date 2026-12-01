/*
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ASCIR_DIALECT_TE_UTILS_FRAMELAYOUT_H
#define ASCIR_DIALECT_TE_UTILS_FRAMELAYOUT_H

#include "te/Dialect/Te/IR/Te.h"

#include <cstdint>

namespace mlir {
namespace te {

// Materialize a fractal frame layout into a fully concrete te::LayoutAttr (shape
// and stride int_tuples carrying static leaves), porting the 13 _build_*_layout
// constructors in python/asc/experimental/te/layout.py 1:1 (formulas, nested
// structure, pinned/default C0). `trait` may be null (matches layout.py
// trait=None default paths). The returned attribute is verifier-valid.
LayoutAttr materializeFrameLayout(MLIRContext* ctx, LayoutPattern pattern, int64_t m, int64_t n, LayoutTraitAttr trait);

} // namespace te
} // namespace mlir

#endif // ASCIR_DIALECT_TE_UTILS_FRAMELAYOUT_H
