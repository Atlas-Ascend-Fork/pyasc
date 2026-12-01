/*
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TE_ATTRIBUTES_TD
#define TE_ATTRIBUTES_TD

include "Base.td"

//===----------------------------------------------------------------------===//
// Enum attributes (spec section 4.1)
//===----------------------------------------------------------------------===//

def Te_LayoutPattern : Te_I32EnumAttr<"LayoutPattern", "te layout pattern", [
  I32EnumAttrCase<"ND", 0, "ND">,
  I32EnumAttrCase<"DN", 1, "DN">,
  I32EnumAttrCase<"ND_EXT", 2, "ND_EXT">,
  I32EnumAttrCase<"DN_EXT", 3, "DN_EXT">,
  I32EnumAttrCase<"NZ", 4, "NZ">,
  I32EnumAttrCase<"ZN", 5, "ZN">,
  I32EnumAttrCase<"ZZ", 6, "ZZ">,
  I32EnumAttrCase<"NN", 7, "NN">,
  I32EnumAttrCase<"L0C", 8, "L0C">,
  I32EnumAttrCase<"ScaleADN", 9, "ScaleADN">,
  I32EnumAttrCase<"ScaleAND", 10, "ScaleAND">,
  I32EnumAttrCase<"ScaleBDN", 11, "ScaleBDN">,
  I32EnumAttrCase<"ScaleBND", 12, "ScaleBND">
]>;
def Te_LayoutPatternAttr : Te_EnumAttr<Te_LayoutPattern, "layout_pattern">;

def Te_AddressSpace : Te_I32EnumAttr<"AddressSpace", "te address space", [
  I32EnumAttrCase<"GM", 0, "GM">,
  I32EnumAttrCase<"UB", 1, "UB">,
  I32EnumAttrCase<"L1", 2, "L1">,
  I32EnumAttrCase<"L0A", 3, "L0A">,
  I32EnumAttrCase<"L0B", 4, "L0B">,
  I32EnumAttrCase<"L0C", 5, "L0C">,
  I32EnumAttrCase<"BIAS", 6, "BIAS">,
  I32EnumAttrCase<"FIXBUF", 7, "FIXBUF">,
  // MX scale destinations. The devkit declares location::l0scalea /
  // location::l0scaleb and its L1 -> L0Scale{A,B} copies static_assert the
  // destination is one of them, so without these two cases those copy routes
  // are listed but cannot compile.
  I32EnumAttrCase<"L0ScaleA", 8, "L0ScaleA">,
  I32EnumAttrCase<"L0ScaleB", 9, "L0ScaleB">
]>;
def Te_AddressSpaceAttr : Te_EnumAttr<Te_AddressSpace, "address_space">;

def Te_CopyArch : Te_I32EnumAttr<"CopyArch", "te copy arch", [
  I32EnumAttrCase<"GM2L1", 0, "GM2L1">,
  I32EnumAttrCase<"L12UB", 1, "L12UB">,
  I32EnumAttrCase<"L12L0A", 2, "L12L0A">,
  I32EnumAttrCase<"L12L0B", 3, "L12L0B">,
  I32EnumAttrCase<"L12L0ScaleA", 4, "L12L0ScaleA">,
  I32EnumAttrCase<"L12L0ScaleB", 5, "L12L0ScaleB">,
  I32EnumAttrCase<"L12FB", 6, "L12FB">,
  I32EnumAttrCase<"L12BT", 7, "L12BT">,
  I32EnumAttrCase<"L0C2GM", 8, "L0C2GM">,
  I32EnumAttrCase<"L0C2UB", 9, "L0C2UB">,
  I32EnumAttrCase<"GM2UB", 10, "GM2UB">,
  I32EnumAttrCase<"UB2L1", 11, "UB2L1">,
  I32EnumAttrCase<"UB2GM", 12, "UB2GM">,
  I32EnumAttrCase<"L0C2L1", 13, "L0C2L1">,
  I32EnumAttrCase<"UB2UB", 14, "UB2UB">
]>;
def Te_CopyArchAttr : Te_EnumAttr<Te_CopyArch, "copy_arch">;

def Te_TokenResource : Te_I32EnumAttr<"TokenResource", "te async completion resource", [
  I32EnumAttrCase<"MTE1", 0, "MTE1">,
  I32EnumAttrCase<"MTE2", 1, "MTE2">,
  I32EnumAttrCase<"MTE3", 2, "MTE3">,
  I32EnumAttrCase<"FIX", 3, "FIX">,
  I32EnumAttrCase<"CUBE", 4, "CUBE">,
  I32EnumAttrCase<"V", 5, "V">
]>;
def Te_TokenResourceAttr : Te_EnumAttr<Te_TokenResource, "token_resource">;

def Te_CacheMode : Te_I32EnumAttr<"CacheMode", "te l2 cache mode", [
  I32EnumAttrCase<"NORMAL", 0, "NORMAL">,
  I32EnumAttrCase<"DISABLE", 4, "DISABLE">,
  I32EnumAttrCase<"LAST", 5, "LAST">,
  I32EnumAttrCase<"PERSISTENT", 6, "PERSISTENT">
]>;
def Te_CacheModeAttr : Te_EnumAttr<Te_CacheMode, "cache_mode">;

def Te_MmadType : Te_I32EnumAttr<"MmadType", "te mmad type", [
  I32EnumAttrCase<"NORMAL", 0, "NORMAL">,
  I32EnumAttrCase<"MX", 1, "MX">
]>;
def Te_MmadTypeAttr : Te_EnumAttr<Te_MmadType, "mmad_type">;

def Te_RoundMode : Te_I32EnumAttr<"RoundMode", "te fixpipe round mode", [
  I32EnumAttrCase<"DEFAULT", 0, "DEFAULT">,
  I32EnumAttrCase<"HYBRID", 1, "HYBRID">
]>;
def Te_RoundModeAttr : Te_EnumAttr<Te_RoundMode, "round_mode">;

def Te_DualDstMode : Te_I32EnumAttr<"DualDstMode", "te fixpipe dual dst mode", [
  I32EnumAttrCase<"DUAL_DST_DISABLE", 0, "DUAL_DST_DISABLE">,
  I32EnumAttrCase<"DUAL_DST_SPLIT_M", 1, "DUAL_DST_SPLIT_M">,
  I32EnumAttrCase<"DUAL_DST_SPLIT_N", 2, "DUAL_DST_SPLIT_N">
]>;
def Te_DualDstModeAttr : Te_EnumAttr<Te_DualDstMode, "dual_dst_mode">;

def Te_CopyTraitKind : Te_I32EnumAttr<"CopyTraitKind", "te copy trait kind", [
  I32EnumAttrCase<"DataCopy", 0, "DataCopy">,
  I32EnumAttrCase<"LoadData", 1, "LoadData">,
  I32EnumAttrCase<"Fixpipe", 2, "Fixpipe">
]>;
def Te_CopyTraitKindAttr : Te_EnumAttr<Te_CopyTraitKind, "copy_trait_kind">;

//===----------------------------------------------------------------------===//
// Structured attributes (spec section 4.2)
//===----------------------------------------------------------------------===//

// Unified integer attribute: static value, or a dynamic placeholder (staticFlag
// false). width/staticFlag are reserved for the dynamic-shape extension (Phase F).
def Te_IntAttr : Te_Attr<"Int", "int"> {
  let parameters = (ins "int32_t":$value, "int32_t":$width, "bool":$staticFlag);
  let assemblyFormat = "`<` $value `,` $width `,` $staticFlag `>`";

  let extraClassDeclaration = [{
    static IntAttr getStatic(::mlir::MLIRContext *ctx, int32_t value);
  }];
}

// Nested IntTuple: value is either a leaf (Te_IntAttr) or a nested ArrayAttr of
// Te_IntTupleAttr. Mirrors Fly_IntTupleAttr.
def Te_IntTupleAttr : Te_Attr<"IntTuple", "int_tuple"> {
  let parameters = (ins "::mlir::Attribute":$value);
  let assemblyFormat = "`<` $value `>`";
}

// dtype -> C0 (layout.py:_C0_TABLE); c0 may be explicitly overridden.
def Te_LayoutTraitAttr : Te_Attr<"LayoutTrait", "layout_trait"> {
  let parameters = (ins "::mlir::Type":$dtype, "int32_t":$c0);
  let assemblyFormat = "`<` struct(params) `>`";
}

// Rich layout: pattern + trait + (shape : stride) profiles.
def Te_LayoutAttr : Te_Attr<"Layout", "layout"> {
  let parameters = (ins "LayoutPatternAttr":$pattern, "LayoutTraitAttr":$trait,
                        "IntTupleAttr":$shape, "IntTupleAttr":$stride);
  let assemblyFormat = "`<` $pattern `,` $trait `,` $shape `:` $stride `>`";
  let genVerifyDecl = 1;
}

// Three-way copy trait union; verifier checks field-vs-kind applicability.
def Te_CopyTraitAttr : Te_Attr<"CopyTrait", "copy_trait"> {
  let parameters = (ins "CopyTraitKindAttr":$kind, "bool":$transposed,
                        "RoundModeAttr":$roundMode, "bool":$enableRelu,
                        "bool":$enableChannelSplit, "DualDstModeAttr":$dualDst);
  let assemblyFormat = "`<` struct(params) `>`";
  let genVerifyDecl = 1;

  let builders = [
    AttrBuilderWithInferredContext<(ins "CopyTraitKindAttr":$kind), [{
      ::mlir::MLIRContext *ctx = kind.getContext();
      return $_get(ctx, kind, /*transposed=*/false,
                   RoundModeAttr::get(ctx, RoundMode::DEFAULT),
                   /*enableRelu=*/false, /*enableChannelSplit=*/false,
                   DualDstModeAttr::get(ctx, DualDstMode::DUAL_DST_DISABLE));
    }]>
  ];
}

def Te_MmadTraitAttr : Te_Attr<"MmadTrait", "mmad_trait"> {
  let parameters = (ins "int32_t":$fmOffset, "bool":$kDirectionAlign,
                        "bool":$cmatrixSource, "bool":$disableGemv,
                        "MmadTypeAttr":$mmadType);
  let assemblyFormat = "`<` struct(params) `>`";
}

def Te_MmadParamsAttr : Te_Attr<"MmadParams", "mmad_params"> {
  let parameters = (ins "int32_t":$m, "int32_t":$n, "int32_t":$k,
                        "int32_t":$unitFlag, "bool":$cmatrixInit);
  let assemblyFormat = "`<` struct(params) `>`";
}

// asc::te::gm_to_ub_params (arch/vector/vector_copy_op.h): the GM-to-UB copy
// takes left/right padding counts and a constant-pad switch.
def Te_GmToUbParamsAttr : Te_Attr<"GmToUbParams", "gm_to_ub_params"> {
  let parameters = (ins "int32_t":$leftPadding, "int32_t":$rightPadding, "bool":$constantPad);
  let assemblyFormat = "`<` struct(params) `>`";
}

def Te_FixpipeParamsAttr : Te_Attr<"FixpipeParams", "fixpipe_params"> {
  // subBlockId is a uint8_t upstream, not a flag: a bool parameter folds
  // every non-zero value to 1.
  let parameters = (ins "int32_t":$unitFlag, "int32_t":$subBlockId);
  let assemblyFormat = "`<` struct(params) `>`";
}

#endif // TE_ATTRIBUTES_TD
