/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ASCBUF_INTERFACES_TD
#define ASCBUF_INTERFACES_TD

include "mlir/Interfaces/DestinationStyleOpInterface.td"
include "mlir/IR/OpBase.td"

def BufferOpInterface : OpInterface<"BufferOp", [DestinationStyleOpInterface]> {
  let cppNamespace = "::mlir::ascbuf";
  let description = "Buffer-holding operation + Destination-passing style operation (DPS)";
  let methods = [
    InterfaceMethod<"Get input tensors or memrefs", "::mlir::MutableOperandRange", "getInputsMutable", /*args*/ (ins),
                    /*methodBody*/ "", /*defaultImplementation*/ "return MutableOperandRange{$_op};">,
    InterfaceMethod<"Get output tensors or memrefs", "::mlir::MutableOperandRange", "getOutputsMutable", /*args*/ (ins),
                    /*methodBody*/ "", /*defaultImplementation*/ "return MutableOperandRange{$_op};">,
    InterfaceMethod<"Get interim tensors or memrefs", "::mlir::MutableOperandRange", "getTempsMutable", /*args*/ (ins),
                    /*methodBody*/ "", /*defaultImplementation*/ "return MutableOperandRange{$_op};">,
  ];
  let extraClassDeclaration = [{
    ::mlir::OperandRange getInputs() { return getInputsMutable(); }
    ::mlir::OperandRange getOutputs() { return getOutputsMutable(); }
    ::mlir::OperandRange getTemps() { return getTempsMutable(); }
  }];
}

#endif // ASCBUF_INTERFACES_TD
