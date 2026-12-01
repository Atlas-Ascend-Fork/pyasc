/*
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TE_BASE_TD
#define TE_BASE_TD

include "Dialect.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/EnumAttr.td"

class Te_Type<string typeName, string typeMnemonic, list<Trait> traits = []>
    : TypeDef<Te_Dialect, typeName, traits> {
  let mnemonic = typeMnemonic;
}

class Te_Attr<string attrName, string attrMnemonic, list<Trait> traits = []>
    : AttrDef<Te_Dialect, attrName, traits> {
  let mnemonic = attrMnemonic;
}

class Te_I32EnumAttr<string enumName, string summary, list<I32EnumAttrCase> cases>
    : I32EnumAttr<enumName, summary, cases> {
  let genSpecializedAttr = 0;
  let cppNamespace = Te_Dialect.cppNamespace;
}

class Te_EnumAttr<Te_I32EnumAttr enumInfo, string attrMnemonic, list<Trait> traits = []>
    : EnumAttr<Te_Dialect, enumInfo, attrMnemonic, traits>;

#endif // TE_BASE_TD
