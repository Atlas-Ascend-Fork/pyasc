/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ASCBUF_OPS_TD
#define ASCBUF_OPS_TD

include "Attributes.td"
include "Dialect.td"
include "Interfaces.td"
include "Types.td"

include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/IR/BuiltinAttributeInterfaces.td"
include "mlir/IR/CommonAttrConstraints.td"

class AscBuf_Op<string mnemonic, list<Trait> traits = []> : Op<AscBuf_Dialect, mnemonic, traits> {
  let cppNamespace = "::mlir::ascbuf";
}

class BufferOp<string mnemonic, list<Trait> traits = []> : AscBuf_Op<mnemonic, traits # [BufferOpInterface]>;

def CopyOp : BufferOp<"copy", [AttrSizedOperandSegments]> {
  let summary = "Copy data from a source buffer to a destination buffer at provided offsets";
  let arguments = (ins AnyTypeOf<[GlobalBuffer, LocalBuffer]>:$src, Variadic<I32>:$srcOffsets,
                   AnyTypeOf<[GlobalBuffer, LocalBuffer]>:$dst, Variadic<I32>:$dstOffsets);
  let results = (outs Optional<AnyTypeOf<[GlobalTensor, LocalTensor]>>:$result);
  let assemblyFormat = [{
    $src `[` $srcOffsets `]` `,` $dst `[` $dstOffsets `]` attr-dict `:` type($src) `,` type($dst) (`,` type($result)^)?
  }];
  let extraClassDeclaration = [{
    MutableOperandRange getInputsMutable() { return getSrcMutable(); }
    MutableOperandRange getOutputsMutable() { return getDstMutable(); }
    MutableOperandRange getDpsInitsMutable() { return getDstMutable(); }
  }];
}

def ElementwiseOp : BufferOp<"elementwise", [AttrSizedOperandSegments]> {
  let summary = "Perform an elementwise operation";
  let arguments = (ins AscBuf_ElementwiseKindAttr:$kind, Variadic<LocalBuffer>:$inputs, Variadic<LocalBuffer>:$outputs,
                   Variadic<LocalBuffer>:$temps);
  let results = (outs Variadic<LocalTensor>:$results);
  let assemblyFormat = [{
    $kind (`ins` `(` $inputs^ `:` type($inputs) `)`)? (`outs` `(` $outputs^ `:` type($outputs) `)`)? (`tmps` `(`
    $temps^ `:` type($temps) `)`)? attr-dict (`:` type($results)^)?
  }];
  let extraClassDeclaration = [{
    MutableOperandRange getDpsInitsMutable() { return getOutputsMutable(); }
  }];
  let hasVerifier = 1;
}

def FillOp : BufferOp<"fill"> {
  let summary = "Fill a buffer with the same scalar values";
  let arguments = (ins LocalBuffer:$output, AnyType:$value);
  let results = (outs Optional<LocalTensor>:$result);
  let assemblyFormat = [{
    $output `,` $value attr-dict `:` type($output) `,` type($value) (`,` type($result)^)?
  }];
  let extraClassDeclaration = [{
    MutableOperandRange getOutputsMutable() { return getOutputMutable(); }
    MutableOperandRange getDpsInitsMutable() { return getOutputMutable(); }
  }];
}

def GlobalBufferOp : AscBuf_Op<"global_buffer", [Pure, AllElementTypesMatch<["base", "result"]>]> {
  let summary = "Declare a global buffer with (optionally) dynamic shape";
  let arguments = (ins AnyRankedOrUnrankedMemRef:$base, Variadic<I32>:$sizes);
  let results = (outs AnyNon0RankedMemRef:$result);
  let assemblyFormat = "$base `(` $sizes `)` attr-dict `:` type($base) `->` type($result)";
}

def ReduceOp : BufferOp<"reduce"> {
  let summary = "Perform a reduction operation";
  let arguments = (ins LocalBuffer:$input, LocalBuffer:$output, Variadic<LocalBuffer>:$temp, StrAttr:$kind,
                   I32ArrayAttr:$dims);
  let results = (outs Optional<LocalTensor>:$result);
  let assemblyFormat = [{
    $kind `ins` `(` $input `:` type($input) `)` `outs` `(` $output `:` type($output) `)` (`tmps` `(` $temp^ `:`
    type($temp) `)`)? attr-dict (`:` type($result)^)?
  }];
  let extraClassDeclaration = [{
    MutableOperandRange getInputsMutable() { return getInputMutable(); }
    MutableOperandRange getOutputsMutable() { return getOutputMutable(); }
    MutableOperandRange getTempsMutable() { return getTempMutable(); }
    MutableOperandRange getDpsInitsMutable() { return getOutputMutable(); }
  }];
}

#endif // ASCBUF_OPS_TD
