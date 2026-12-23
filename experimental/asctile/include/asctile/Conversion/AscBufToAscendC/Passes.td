/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ASCBUFTOASCENDC_PASSES_TD
#define ASCBUFTOASCENDC_PASSES_TD

include "mlir/Pass/PassBase.td"

def LowerAscBuf : Pass<"ascbuf-lower", "func::FuncOp"> {
  let summary = "Lower AscBuf allocations, fills, and elementwise operations to AscendC";
  let constructor = "mlir::ascbuf::createLowerAscBufPass()";
  let dependentDialects = ["arith::ArithDialect", "ascendc::AscendCDialect"];
  let description = [{
    Converts the currently supported AscBuf operations to AscendC vector operations: `memref.alloca`, `ascbuf.fill`,
    `ascbuf.elementwise` (with special handling for select and compare).

    The type converter maps local memrefs to AscendC local tensors. Conversion casts are materialized at type boundaries
    and left in the IR. Other AscBuf operations remain unchanged.
  }];
}

#endif // ASCBUFTOASCENDC_PASSES_TD
