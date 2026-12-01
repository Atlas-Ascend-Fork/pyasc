/*
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ASCIR_C_TRANSLATION_H
#define ASCIR_C_TRANSLATION_H

#include "mlir-c/IR.h"
#include "mlir-c/Support.h"

#ifdef __cplusplus
extern "C" {
#endif

// Translate the given module to AscendC C++ source text.
//
// The result is delivered through a string callback (the same convention used
// by mlirOperationPrint) rather than returned as an MlirStringRef. This avoids
// exposing the ownership / lifetime of an internal buffer across the C ABI: the
// implementation owns the buffer for the duration of the call and the caller
// copies whatever it needs inside the callback.
//
// Returns success if translation succeeded (the callback has been invoked with
// the full text), failure otherwise (the callback may not have been invoked).
MLIR_CAPI_EXPORTED MlirLogicalResult
mlirAscTranslateModuleToAscendC(MlirModule module, MlirStringCallback callback, void* userData);

#ifdef __cplusplus
}
#endif

#endif // ASCIR_C_TRANSLATION_H
