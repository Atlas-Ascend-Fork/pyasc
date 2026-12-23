/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ASCBUF_TYPES_TD
#define ASCBUF_TYPES_TD

include "Dialect.td"

include "mlir/IR/BuiltinTypeInterfaces.td"

class AscBuf_Type<string name, string typeMnemonic, list<Trait> traits = []> : TypeDef<AscBuf_Dialect, name, traits> {
  let mnemonic = typeMnemonic;
}

def GlobalTensor : Type<CPred<"::llvm::isa<::mlir::asctile::GlobalTensorType>($_self)">, "global tensor type",
  "::mlir::asctile::GlobalTensorType">;

def LocalTensor : Type<CPred<"::llvm::isa<::mlir::asctile::LocalTensorType>($_self)">, "local tensor type",
  "::mlir::asctile::LocalTensorType">;

def GlobalBuffer : AnyTypeOf<[GlobalTensor, AnyNon0RankedMemRef]>;

def LocalBuffer : AnyTypeOf<[LocalTensor, AnyNon0RankedMemRef]>;

#endif // ASCBUF_TYPES_TD
