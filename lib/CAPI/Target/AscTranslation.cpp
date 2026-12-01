/*
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ascir-c/Translation.h"

#include "ascir/Target/Asc/Translation.h"
#include "mlir/CAPI/IR.h"
#include "mlir/CAPI/Support.h"

#include "llvm/Support/raw_ostream.h"

#include <string>

// Buffer the translation result into a local std::string backed by a
// raw_string_ostream, then hand the full text to the callback at the end. This
// keeps buffer ownership entirely on this side of the C ABI (see Translation.h).
MlirLogicalResult mlirAscTranslateModuleToAscendC(MlirModule module, MlirStringCallback callback, void* userData)
{
    std::string result;
    llvm::raw_string_ostream stream(result);
    if (mlir::translateToAscendC(unwrap(module).getOperation(), stream).failed())
        return mlirLogicalResultFailure();
    stream.flush();
    callback(mlirStringRefCreate(result.data(), result.size()), userData);
    return mlirLogicalResultSuccess();
}
