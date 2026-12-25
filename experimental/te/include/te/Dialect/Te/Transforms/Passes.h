/*
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ASCIR_DIALECT_TE_TRANSFORMS_PASSES_H
#define ASCIR_DIALECT_TE_TRANSFORMS_PASSES_H

#include "mlir/Dialect/EmitC/IR/EmitC.h" // TeToEmitAsc declares it a dependent dialect
#include "mlir/Pass/Pass.h"

namespace mlir {
namespace te {

#define GEN_PASS_DECL
#include "te/Dialect/Te/Transforms/Passes.h.inc"

std::unique_ptr<Pass> createTeFoldFrameLayoutPass();
std::unique_ptr<Pass> createTeMaterializeLayoutPass();
std::unique_ptr<Pass> createTeRemoveRedundantSyncPass();
std::unique_ptr<Pass> createTeScheduleBuffersPass();
std::unique_ptr<Pass> createTeToEmitAscPass();
std::unique_ptr<Pass> createTeLowerMixedPass();

} // namespace te

#define GEN_PASS_REGISTRATION
#include "te/Dialect/Te/Transforms/Passes.h.inc"

} // namespace mlir

#endif // ASCIR_DIALECT_TE_TRANSFORMS_PASSES_H
