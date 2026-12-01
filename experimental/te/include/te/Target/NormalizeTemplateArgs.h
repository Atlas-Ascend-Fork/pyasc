/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TE_TARGET_NORMALIZETEMPLATEARGS_H
#define TE_TARGET_NORMALIZETEMPLATEARGS_H

#include "mlir/IR/Attributes.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir {
namespace te {

// The mainline call_opaque printer formats IntegerAttr, TypeAttr, and
// emitc::OpaqueAttr only. Dialect attributes are rewritten to opaque C++ tokens
// here so that printer stays the prerequisite implementation.
LogicalResult normalizeTemplateArgs(ArrayAttr args, SmallVectorImpl<Attribute>& normalized);

} // namespace te
} // namespace mlir

#endif // TE_TARGET_NORMALIZETEMPLATEARGS_H
