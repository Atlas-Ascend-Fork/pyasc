/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ASCIR_TARGET_ASC_EXTENSIONEMIT_H
#define ASCIR_TARGET_ASC_EXTENSIONEMIT_H

#include "mlir/IR/Attributes.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/Types.h"
#include "mlir/Support/LogicalResult.h"

namespace mlir {
struct CodeEmitter;

// Extensions register emitters without the mainline naming them. AscTile uses the
// same posture for Python bindings (ASC_PYTHON_EXTENSION).
enum class ExtensionEmitResult { Unhandled, Success, Failure };

using TemplateArgFormatter = LogicalResult (*)(CodeEmitter&, Attribute);
void registerTemplateArgFormatter(TemplateArgFormatter formatter);
LogicalResult formatRegisteredTemplateArg(CodeEmitter& emitter, Attribute attr);

using TypeEmitHook = ExtensionEmitResult (*)(CodeEmitter&, Location, Type, bool emitAsUnsigned);
void registerTypeEmitHook(TypeEmitHook hook);
ExtensionEmitResult applyTypeEmitHooks(CodeEmitter& emitter, Location loc, Type type, bool emitAsUnsigned);

} // namespace mlir

#endif // ASCIR_TARGET_ASC_EXTENSIONEMIT_H
