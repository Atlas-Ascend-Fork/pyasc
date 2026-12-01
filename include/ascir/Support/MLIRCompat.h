/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ASCIR_SUPPORT_MLIRCOMPAT_H
#define ASCIR_SUPPORT_MLIRCOMPAT_H

#include "llvm/Config/llvm-config.h"
#include "mlir/IR/Builders.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include <utility>

namespace mlir {
namespace ascir {

// LLVM 22 deprecates OpBuilder::create in favor of the operation's static factory.
template <typename OpTy, typename... Args>
OpTy createOp(OpBuilder& builder, Location loc, Args&&... args)
{
#if LLVM_VERSION_MAJOR >= 22
    return OpTy::create(builder, loc, std::forward<Args>(args)...);
#else
    return builder.create<OpTy>(loc, std::forward<Args>(args)...);
#endif
}

inline LogicalResult applyPatternsAndFoldGreedily(Operation* op, const FrozenRewritePatternSet& patterns)
{
#if LLVM_VERSION_MAJOR >= 22
    // Preserve the old driver's folding behavior explicitly.
    GreedyRewriteConfig config;
    config.enableFolding();
    return mlir::applyPatternsGreedily(op, patterns, config);
#else
    return mlir::applyPatternsAndFoldGreedily(op, patterns);
#endif
}

} // namespace ascir
} // namespace mlir

#endif // ASCIR_SUPPORT_MLIRCOMPAT_H
