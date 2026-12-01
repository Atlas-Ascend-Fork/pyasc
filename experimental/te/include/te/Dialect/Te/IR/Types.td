/*
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TE_TYPES_TD
#define TE_TYPES_TD

include "Base.td"
include "Attributes.td"
include "mlir/IR/BuiltinTypeInterfaces.td"

// IntTuple value type (shape / stride / coord), wraps a nested Te_IntTupleAttr.
def Te_IntTupleType : Te_Type<"IntTuple", "int_tuple"> {
  let parameters = (ins Te_IntTupleAttr:$attr);
  let assemblyFormat = "`<` $attr `>`";
}

// Rich layout value type, wraps a Te_LayoutAttr.
def Te_LayoutType : Te_Type<"Layout", "layout"> {
  let parameters = (ins Te_LayoutAttr:$attr);
  let assemblyFormat = "`<` $attr `>`";
}

// Typed pointer with explicit address space (engine).
def Te_PointerType : Te_Type<"Pointer", "ptr"> {
  let parameters = (ins "AddressSpaceAttr":$engine, "::mlir::Type":$elemTy);
  let assemblyFormat = "`<` $engine `,` $elemTy `>`";
}

// Tensor = element type + engine + layout descriptor.
def Te_TensorType : Te_Type<"Tensor", "tensor"> {
  let parameters = (ins "::mlir::Type":$elemTy, "AddressSpaceAttr":$engine,
                        "LayoutAttr":$layout);
  let assemblyFormat = "`<` $elemTy `,` $engine `,` $layout `>`";
}

// Copy atom = arch op tag + copy trait.
def Te_CopyAtomType : Te_Type<"CopyAtom", "copy_atom"> {
  let parameters = (ins "CopyArchAttr":$arch, "CopyTraitAttr":$trait);
  let assemblyFormat = "`<` $arch `,` $trait `>`";
}

// Mma atom = mmad trait.
def Te_MmaAtomType : Te_Type<"MmaAtom", "mma_atom"> {
  let parameters = (ins "MmadTraitAttr":$trait);
  let assemblyFormat = "`<` $trait `>`";
}

// Marker type for static mmad params (assembled value via te.make_mmad_params).
// Compile-time completion dependency for one hardware execution resource.
def Te_AsyncTokenType : Te_Type<"AsyncToken", "async_token"> {
  let parameters = (ins "TokenResourceAttr":$resource);
  let assemblyFormat = "`<` $resource `>`";
}

def Te_MmadParamsType : Te_Type<"MmadParams", "mmad_params"> {
  let assemblyFormat = "";
}

// Marker type for static fixpipe params.
def Te_FixpipeParamsType : Te_Type<"FixpipeParams", "fixpipe_params"> {
  let assemblyFormat = "";
}

// Marker type for static GM-to-UB copy params (CANN 9.3.0 gm_to_ub_params).
def Te_GmToUbParamsType : Te_Type<"GmToUbParams", "gm_to_ub_params"> {
  let assemblyFormat = "";
}

//===----------------------------------------------------------------------===//
// Element types with no upstream MLIR builtin
//===----------------------------------------------------------------------===//

// Huawei HiFloat8 (hif8): an 8-bit tapered-precision float (posit-like variable
// exponent/mantissa split), which no upstream MLIR builtin type represents at
// any LLVM version — the fixed-layout Builtin_FloatType + APFloat model does
// not fit it. Carrying it as a dialect type keeps the IR self-describing and
// honest: the registry never substitutes a look-alike builtin (e.g. f8E4M3FN)
// for a semantically different format. Emits as AscendC `hifloat8_t`.
// MemRefElementTypeInterface opts it in as a memref element (GM arguments are
// memref<?x!te.hif8, 22>); the interface's default methods suffice.
def Te_HiFloat8Type : Te_Type<"HiFloat8", "hif8", [DeclareTypeInterfaceMethods<MemRefElementTypeInterface>]> {
  let summary = "Huawei HiFloat8 element type (no upstream MLIR builtin)";
  let assemblyFormat = "";
}

// MX scale type (OCP fp8 e8m0): the payload of the L1 -> L0ScaleA / L0ScaleB
// copies. MLIR does carry it as the builtin f8E8M0FNU, but only from 20.0, and
// this checkout pins 19.1.7 - so the same reasoning that gives HiFloat8 a
// dialect spelling applies here: the honest spelling te can actually parse is
// its own. Emits as AscendC `fp8_e8m0_t`, which is what the devkit's
// l1_to_l0scalea implementation reinterprets its buffers to.
def Te_Fp8E8M0Type : Te_Type<"Fp8E8M0", "fp8_e8m0", [DeclareTypeInterfaceMethods<MemRefElementTypeInterface>]> {
  let summary = "OCP fp8 e8m0 scale type (MLIR builtin only from 20.0)";
  let assemblyFormat = "";
}

#endif // TE_TYPES_TD
