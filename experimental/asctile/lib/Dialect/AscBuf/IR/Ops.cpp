/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "asctile/Dialect/AscBuf/IR/AscBuf.h"

#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/TypeUtilities.h"

#define GET_OP_CLASSES
#include "asctile/Dialect/AscBuf/IR/AscBufOps.cpp.inc"

using namespace mlir;
using namespace mlir::ascbuf;

namespace {

std::pair<unsigned, unsigned> getNumBuffers(ElementwiseKind kind)
{
    using Kind = ElementwiseKind;
    switch (kind) {
        case Kind::Neg:
        case Kind::Abs:
        case Kind::Log:
        case Kind::Exp:
        case Kind::Sqrt:
        case Kind::Rsqrt:
        case Kind::Reciprocal:
        case Kind::Not:
        case Kind::Relu:
        case Kind::Erf:
        case Kind::Asin:
        case Kind::Acos:
        case Kind::Cos:
        case Kind::Sin:
        case Kind::Tan:
        case Kind::Sinh:
        case Kind::Cosh:
        case Kind::Tanh:
        case Kind::Ceil:
        case Kind::Floor:
        case Kind::Round:
        case Kind::Log2:
            return {1U, 1U};
        case Kind::Add:
        case Kind::Sub:
        case Kind::Mul:
        case Kind::Div:
        case Kind::Max:
        case Kind::Min:
        case Kind::And:
        case Kind::Or:
        case Kind::CmpEQ:
        case Kind::CmpNE:
        case Kind::CmpLT:
        case Kind::CmpLE:
        case Kind::CmpGT:
        case Kind::CmpGE:
            return {2U, 1U};
        case Kind::Select:
            return {3U, 1U};
        default:
            return {0U, 0U};
    }
}

} // namespace

//===----------------------------------------------------------------------===//
// ElementwiseOp
//===----------------------------------------------------------------------===//

LogicalResult ElementwiseOp::verify()
{
    auto [numInputs, numOutputs] = getNumBuffers(getKind());
    if (auto actInputs = getInputs().size(); actInputs != numInputs)
        return emitOpError() << "must have " << numInputs << "inputs, got " << actInputs;
    if (auto actOutputs = getOutputs().size(); actOutputs != numOutputs)
        return emitOpError() << "must have " << numOutputs << "outputs, got " << actOutputs;
    return success();
}

//===----------------------------------------------------------------------===//
// AscBufDialect
//===----------------------------------------------------------------------===//

void AscBufDialect::registerOps()
{
    addOperations<
#define GET_OP_LIST
#include "asctile/Dialect/AscBuf/IR/AscBufOps.cpp.inc"
        >();
}
