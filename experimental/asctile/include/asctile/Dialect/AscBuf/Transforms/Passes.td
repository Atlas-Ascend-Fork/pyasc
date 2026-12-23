/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ASCBUF_PASSES_TD
#define ASCBUF_PASSES_TD

include "mlir/Pass/PassBase.td"

def Bufferize : Pass<"ascbuf-bufferize", "func::FuncOp"> {
  let summary = "Convert AscBuf tensor-semantics operations and tensor constants to memref semantics";
  let constructor = "mlir::ascbuf::createBufferizePass()";
  let dependentDialects = ["ascbuf::AscBufDialect", "memref::MemRefDialect"];
  let description = [{
    Converts operations implementing `ascbuf::BufferOp` from pure tensor semantics to pure buffer semantics. Input,
    output, and temporary operands are remapped to their memref representations, and the operations become
    result-less. `tensor.empty` destinations are replaced by `memref.alloca`.

    AscTile local and global tensor types are converted to memrefs while preserving their encodings as memory spaces.
    Dense splat tensor constants become `tensor.empty` plus `ascbuf.fill`; dense non-splat constants become a memref
    allocation followed by one scalar `memref.store` per element. Scalar constants remain unchanged. Unrealized
    conversion casts materialize any remaining boundary between tensor and memref values.
  }];
}

def TileToBuf : Pass<"ascbuf-tile-to-buf", "func::FuncOp"> {
  let summary = "Convert supported elementwise tile operations to destination-passing AscBuf operations";
  let constructor = "mlir::ascbuf::createTileToBufPass()";
  let dependentDialects = ["arith::ArithDialect", "ascbuf::AscBufDialect", "bufferization::BufferizationDialect"];
  let description = [{
    Converts supported `arith` and `math` elementwise operations with AscTile local or global tensor results into
    `ascbuf.elementwise`. A `tensor.empty` is created for each result and supplied as the destination, while the
    original operands become inputs and the original tensor results are preserved.

    The operation kind is represented by `ascbuf::ElementwiseKind`, with integer and floating-point variants sharing
    the same kind. Binary arithmetic, unary arithmetic and math, library math, and `arith.select` are supported.
    Elementwise operations without a supported kind, or without AscTile tensor results, remain unchanged.
  }];
}

#endif // ASCBUF_PASSES_TD
