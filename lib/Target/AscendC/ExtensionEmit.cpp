/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ascir/Target/Asc/ExtensionEmit.h"

#include "llvm/ADT/SmallVector.h"

using namespace mlir;

namespace {

llvm::SmallVector<TemplateArgFormatter, 4>& templateArgFormatters()
{
    static llvm::SmallVector<TemplateArgFormatter, 4> formatters;
    return formatters;
}

llvm::SmallVector<TypeEmitHook, 4>& typeEmitHooks()
{
    static llvm::SmallVector<TypeEmitHook, 4> hooks;
    return hooks;
}

} // namespace

void mlir::registerTemplateArgFormatter(TemplateArgFormatter formatter)
{
    if (formatter)
        templateArgFormatters().push_back(formatter);
}

LogicalResult mlir::formatRegisteredTemplateArg(CodeEmitter& emitter, Attribute attr)
{
    for (TemplateArgFormatter formatter : templateArgFormatters()) {
        if (succeeded(formatter(emitter, attr)))
            return success();
    }
    return failure();
}

void mlir::registerTypeEmitHook(TypeEmitHook hook)
{
    if (hook)
        typeEmitHooks().push_back(hook);
}

ExtensionEmitResult mlir::applyTypeEmitHooks(CodeEmitter& emitter, Location loc, Type type, bool emitAsUnsigned)
{
    for (TypeEmitHook hook : typeEmitHooks()) {
        ExtensionEmitResult result = hook(emitter, loc, type, emitAsUnsigned);
        if (result != ExtensionEmitResult::Unhandled)
            return result;
    }
    return ExtensionEmitResult::Unhandled;
}
