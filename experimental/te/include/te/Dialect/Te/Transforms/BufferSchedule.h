/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TE_BUFFER_SCHEDULE_H
#define TE_BUFFER_SCHEDULE_H

#include "te/Dialect/Te/IR/Te.h"
#include "mlir/IR/BuiltinOps.h"

#include <utility>

namespace mlir::te {
struct PipelineOptions {
    int pages;
    bool sink, pair, reuse, shareFirst, shareSecond;
};
LogicalResult schedulePipeline(ModuleOp module, PipelineOptions options);
LogicalResult lowerPipeline(ModuleOp module, StringRef target);

// Return the first and last AIV actions that may touch the published slot.
// A null pair requires the normal drained protocol.
std::pair<Operation*, Operation*> inferHandoff(MixedTileOp stage, Value slot);
} // namespace mlir::te

#endif // TE_BUFFER_SCHEDULE_H
