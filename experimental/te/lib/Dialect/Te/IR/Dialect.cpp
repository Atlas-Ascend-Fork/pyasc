/*
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ascir/Support/MLIRCompat.h"
#include "te/Dialect/Te/IR/Te.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/DialectImplementation.h"

#include "te/Dialect/Te/IR/TeDialect.cpp.inc"

using namespace mlir;
using namespace mlir::te;

//===----------------------------------------------------------------------===//
// TeDialect
//===----------------------------------------------------------------------===//

void TeDialect::initialize()
{
    registerAttributes();
    registerTypes();
    registerOps();
}

Operation* TeDialect::materializeConstant(OpBuilder& builder, Attribute value, Type type, Location loc)
{
    auto integer = dyn_cast<IntegerAttr>(value);
    if (!integer || !type.isSignlessInteger(32))
        return nullptr;
    return ascir::createOp<arith::ConstantOp>(builder, loc, type, integer);
}
