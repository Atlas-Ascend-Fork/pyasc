/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ASC_ADV_INDEX_TD
#define ASC_ADV_INDEX_TD

include "Base.td"
include "Core/Attributes.td"
include "Core/Interfaces.td"
include "Core/Types.td"

include "mlir/Interfaces/CastInterfaces.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/IR/OpBase.td"

//===----------------------------------------------------------------------===//
// Arange Op
//===----------------------------------------------------------------------===//

def AscendC_ArangeOp : VectorOp<"arange", "Arange", [OpWithDstInterface, AscFunc]> {
  let description = "Generate an arithmetic sequence with the first value and the difference value";
  let arguments = (ins AscendC_LocalTensor:$dst, AnyType:$firstValue, AnyType:$diffValue,
                       AnyType:$calCount);
  let paramTypeLists = [2, 0, 0, 0];
}

#endif //ASC_ADV_INDEX_TD
