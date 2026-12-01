/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TE_DIALECT_UTILS_REGISTRATION_H
#define TE_DIALECT_UTILS_REGISTRATION_H

#include "ascir/Dialect/Utils/Registration.h"
#include "te/Dialect/Te/IR/Te.h"
#include "te/Dialect/Te/Transforms/Passes.h"

namespace mlir {
namespace te_ext {

inline void registerDialects(DialectRegistry& registry)
{
    ascir::registerDialects(registry);
    registry.insert<te::TeDialect>();
}

inline void registerPasses()
{
    ascir::registerPasses();
    registertePasses();
}

} // namespace te_ext
} // namespace mlir

#endif // TE_DIALECT_UTILS_REGISTRATION_H
