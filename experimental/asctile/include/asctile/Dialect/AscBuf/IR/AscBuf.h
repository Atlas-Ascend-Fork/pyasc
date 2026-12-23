/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ASCTILE_DIALECT_ASCBUF_IR_ASCBUF_H
#define ASCTILE_DIALECT_ASCBUF_IR_ASCBUF_H

#include "asctile/Dialect/AscTile/IR/AscTile.h"

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/StringRef.h"

#include <optional>

// Inline dialect definitions
#include "asctile/Dialect/AscBuf/IR/AscBufDialect.h.inc"

// Inline enum definitions
#include "asctile/Dialect/AscBuf/IR/AscBufEnums.h.inc"

// Inline interface definitions
#include "asctile/Dialect/AscBuf/IR/AscBufOpInterfaces.h.inc"

#define GET_ATTRDEF_CLASSES
#include "asctile/Dialect/AscBuf/IR/AscBufAttributes.h.inc"

#define GET_TYPEDEF_CLASSES
#include "asctile/Dialect/AscBuf/IR/AscBufTypes.h.inc"

#define GET_OP_CLASSES
#include "asctile/Dialect/AscBuf/IR/AscBufOps.h.inc"

#endif // ASCTILE_DIALECT_ASCBUF_IR_ASCBUF_H
