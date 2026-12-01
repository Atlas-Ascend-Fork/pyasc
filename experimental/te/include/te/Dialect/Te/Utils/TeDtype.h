/*
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ASCIR_DIALECT_TE_UTILS_TEDTYPE_H
#define ASCIR_DIALECT_TE_UTILS_TEDTYPE_H

#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"

#include <cstdint>

namespace mlir {
namespace te {

//===----------------------------------------------------------------------===//
// dtype tables ported verbatim from the project-wide dtype registry
// python/asc/language/core/dtype.py:_CANONICAL (surfaced in the Tensor API as layout.py:_C0_TABLE
// and dtype.py:_DTYPE_TO_CPP). Single C++ source of truth for the D2 fractal-C0
// materialization and the translate-side dtype->cpp map.
//===----------------------------------------------------------------------===//

// dtype keyword -> C0_ELEMENT (32-byte / 64-byte-for-4bit-packed lane in elems).
const llvm::StringMap<int64_t>& c0Table();

// dtype keyword/alias -> AscendC C++ type spelling.
const llvm::StringMap<llvm::StringRef>& dtypeToCpp();

// Lookup C0_ELEMENT for a dtype keyword. Unknown -> report_fatal_error
// (mirrors layout.py LayoutTrait raising ValueError).
int64_t lookupC0(llvm::StringRef dtype);

// Lookup the AscendC C++ type for a dtype keyword. Unknown -> report_fatal_error.
llvm::StringRef dtypeCpp(llvm::StringRef dtype);

} // namespace te
} // namespace mlir

#endif // ASCIR_DIALECT_TE_UTILS_TEDTYPE_H
