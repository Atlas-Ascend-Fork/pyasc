/*
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ASCIR_DIALECT_TE_IR_TE_H
#define ASCIR_DIALECT_TE_IR_TE_H

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "te/Dialect/Te/IR/TeDialect.h.inc"

#include "te/Dialect/Te/IR/TeEnums.h.inc"

#define GET_ATTRDEF_CLASSES
#include "te/Dialect/Te/IR/TeAttributes.h.inc"

#define GET_TYPEDEF_CLASSES
#include "te/Dialect/Te/IR/TeTypes.h.inc"

#define GET_OP_CLASSES
#include "te/Dialect/Te/IR/TeOps.h.inc"

#endif // ASCIR_DIALECT_TE_IR_TE_H
