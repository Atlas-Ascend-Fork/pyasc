/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ASCBUF_ATTRIBUTES_TD
#define ASCBUF_ATTRIBUTES_TD

include "Dialect.td"

include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/EnumAttr.td"

class AscBuf_Attr<string name, string attrMnemonic, list<Trait> traits = []> : AttrDef<AscBuf_Dialect, name, traits> {
  let cppNamespace = "::mlir::ascbuf";
  let mnemonic = attrMnemonic;
}

def AscBuf_ElementwiseKindAttr : I32EnumAttr<"ElementwiseKind", "elementwise kind", [
  // Binary
  I32EnumAttrCase<"Add", 0, "add">,
  I32EnumAttrCase<"Sub", 1, "sub">,
  I32EnumAttrCase<"Mul", 2, "mul">,
  I32EnumAttrCase<"Div", 3, "div">,
  I32EnumAttrCase<"Max", 4, "max">,
  I32EnumAttrCase<"Min", 5, "min">,
  I32EnumAttrCase<"And", 6, "and">,
  I32EnumAttrCase<"Or", 7, "or">,
  // Unary
  I32EnumAttrCase<"Neg", 8, "neg">,
  I32EnumAttrCase<"Abs", 9, "abs">,
  I32EnumAttrCase<"Log", 10, "log">,
  I32EnumAttrCase<"Exp", 11, "exp">,
  I32EnumAttrCase<"Sqrt", 12, "sqrt">,
  I32EnumAttrCase<"Rsqrt", 13, "rsqrt">,
  I32EnumAttrCase<"Reciprocal", 14, "reciprocal">,
  I32EnumAttrCase<"Not", 15, "not">,
  I32EnumAttrCase<"Relu", 16, "relu">,
  // Math
  I32EnumAttrCase<"Erf", 17, "erf">,
  I32EnumAttrCase<"Asin", 18, "asin">,
  I32EnumAttrCase<"Acos", 19, "acos">,
  I32EnumAttrCase<"Cos", 20, "cos">,
  I32EnumAttrCase<"Sin", 21, "sin">,
  I32EnumAttrCase<"Tan", 22, "tan">,
  I32EnumAttrCase<"Sinh", 23, "sinh">,
  I32EnumAttrCase<"Cosh", 24, "cosh">,
  I32EnumAttrCase<"Tanh", 25, "tanh">,
  I32EnumAttrCase<"Ceil", 26, "ceil">,
  I32EnumAttrCase<"Floor", 27, "floor">,
  I32EnumAttrCase<"Round", 28, "round">,
  I32EnumAttrCase<"Log2", 29, "log2">,
  // Select
  I32EnumAttrCase<"Select", 30, "select">,
  // Compare
  I32EnumAttrCase<"CmpEQ", 31, "cmpeq">,
  I32EnumAttrCase<"CmpNE", 32, "cmpne">,
  I32EnumAttrCase<"CmpLT", 33, "cmplt">,
  I32EnumAttrCase<"CmpLE", 34, "cmple">,
  I32EnumAttrCase<"CmpGT", 35, "cmpgt">,
  I32EnumAttrCase<"CmpGE", 36, "cmpge">,
]> {
  let cppNamespace = "::mlir::ascbuf";
  let description = "Kind of an elementwise operation";
}

#endif // ASCBUF_ATTRIBUTES_TD
