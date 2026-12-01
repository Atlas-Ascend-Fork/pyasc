/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

//===----------------------------------------------------------------------===//
// The te copy / mmad route table.
//
// This file is the single authority for which (engine, pattern, dtype, trait,
// target) combinations te.copy and te.mmad accept, and for the asc::te
// helper each one lowers to. experimental/te/scripts/gen_te_routes.py turns it into
//   * TeRoutes.inc          — X-macro rows consumed by lib/Dialect/Te/IR/TeRouteTable.cpp
//   * python/asc/experimental/te/_route_data.py — the same rows for the MLIR-free host contract
// Nothing else may restate this knowledge; add a route by adding a row here.
//
// Every row is transcribed from the CANN 9.3.0 asc-devkit under
// $ASCEND_HOME_PATH/asc/{include,impl}/tensor_api/. Layout pairs come from the
// `*Routing<Version, DstLayoutPtn, SrcLayoutPtn>` template specializations in
// arch/<engine-pair>/routing.h; dtype rules come from the `Check*DataType`
// static_asserts in arch/utils/check_data_type.h. Each row cites its source so
// a future CANN bump can be re-audited row by row.
//
// Re-audited against CANN 9.3.0. The Cube routes and every dtype pair
// are unchanged; 9.3.0 widened the four Vector routes, whose new rows are listed
// in the Vector copies section below. Upstream also added `one_dim_layout_ptn` to
// all four Vector routes; those rows are not transcribed here because
// Te_LayoutPattern has no OneDim case yet.
//
// This file is intentionally free of MLIR ODS includes: llvm-tblgen --dump-json
// reads it standalone. Enum spellings below must match the mnemonics in
// Attributes.td; a typo becomes a C++ compile error in the generated .inc
// because the generator emits the real enum symbols.
//===----------------------------------------------------------------------===//

#ifndef TE_ROUTES_TD
#define TE_ROUTES_TD

//===----------------------------------------------------------------------===//
// Row building blocks
//===----------------------------------------------------------------------===//

// One legal (destination, source) layout-pattern pair. Spellings are
// Te_LayoutPattern mnemonics (ND, DN, ND_EXT, DN_EXT, NZ, ZN, ZZ, NN, L0C,
// ScaleADN, ScaleAND, ScaleBDN, ScaleBND).
class TeLayoutPair<string dst, string src> {
  string DstPattern = dst;
  string SrcPattern = src;
}

// One legal (destination, source) element-type pair. Spellings are MLIR
// element-type spellings as produced by _DTYPE_TO_MLIR in
// python/asc/experimental/te/_te_trace.py (f16, bf16, f32, i4, i8, ui8, i16,
// ui16, i32, ui32, i64, ui64, f8E4M3FN, f4E2M1FN). Formats with no upstream
// builtin spell their te dialect type instead (Huawei HiFloat8: !te.hif8).
class TeDtypePair<string dst, string src> {
  string DstDtype = dst;
  string SrcDtype = src;
}

// One legal mmad (c, a, b) element-type triple. `bias` is the bias element type
// when te.mmad carries a bias operand; the empty string means "same as c".
class TeMmadDtype<string c, string a, string b, string bias = ""> {
  string CDtype = c;
  string ADtype = a;
  string BDtype = b;
  string BiasDtype = bias;
}

//===----------------------------------------------------------------------===//
// Copy routes
//===----------------------------------------------------------------------===//

// A te.copy route, keyed on (Arch, TraitKind).
//
// The te.copy verifier checks Engine / Layouts / dtype, te-to-emitasc uses
// TraitCallee + TraitArgs + MakeCallee, and python/asc/experimental/te reads the same row for
// its host-side contract.
class TeCopyRoute<string arch, string kind, string dstEngine, string srcEngine,
                  string resource, string issueDomain> {
  // Te_CopyArch mnemonic.
  string Arch = arch;
  // Te_CopyTraitKind mnemonic. Exactly one kind per arch: the asc::te trait
  // type is fixed by the arch tag, so (Arch, TraitKind) is the primary key.
  string TraitKind = kind;
  // Te_AddressSpace mnemonics the destination / source tensors must live in.
  string DstEngine = dstEngine;
  string SrcEngine = srcEngine;

  // Completion resource is an instruction property, not a source-engine rule.
  // Spellings match Te_TokenResource; UB2UB uses V, unlike UB2GM/UB2L1.
  string Resource = resource;
  // Issuing domain on the audited targets, distinct from memory ownership.
  string IssueDomain = issueDomain;
  list<string> IssueDomainTargets = ["3510"];

  // Legal layout-pattern pairs. Never empty: an empty list would mean "accept
  // anything", which is the hardcoded-fallback behaviour this table replaces.
  list<TeLayoutPair> Layouts = [];

  // Legal element-type pairs when te.copy carries no quant operand. The empty
  // list means "destination element type must equal the source element type",
  // which is what every same-type Check*DataType table in the devkit encodes.
  list<TeDtypePair> DtypePairs = [];

  // Additional pairs legal only when te.copy carries a quant operand. The
  // devkit routes those through GetScalarQuantMode / GetVectorQuantMode in
  // arch/cube/utils/l0c2out_utils.h instead of Check*DataType.
  list<TeDtypePair> QuantDtypePairs = [];

  // Supported __NPU_ARCH__ ids for known-target lowering. Empty means no
  // recorded target restriction, not validation on every architecture.
  // An unknown target defers this availability check for compatibility.
  list<string> Targets = [];

  // Targets whose dtype table is authoritative. The devkit wraps every
  // Check*DataType body in `#if __NPU_ARCH__ == 3510`, so on other targets the
  // dtype rules below are unverified and must not be enforced.
  list<string> DtypeTargets = ["3510"];

  // asc::te helper wrappers injected by python/asc/experimental/te/jit.py.
  string MakeCallee = "PyAscTeMakeCopy" # arch;
  string TraitCallee = "PyAscTe" # kind # "Trait" # arch;

  // #te.copy_trait fields forwarded to TraitCallee as template arguments, in
  // order. This list is what removes the arch-string if/else from
  // TeToEmitAsc.cpp: the lowering just walks it.
  list<string> TraitArgs = [];

  // Python-side atom tag key (`te.CopyGM2L1`). It names the host binding, not
  // a C++ type: emitted C++ is the snake-case `MakeCallee` above.
  string CppClass = "Copy" # arch;
}

// -- GM -> L1 -----------------------------------------------------------------
// impl/tensor_api/arch/cube/gm_to_l1/routing.h:61-166
// Note the asymmetry: an ND-family destination only accepts the *same* ND
// spelling, while a fractal destination accepts any ND-family source. ZZ / NN
// destinations are the MX scale paths and only accept ScaleA* / ScaleB* (or
// themselves). NC1HWC0 / NCDHW convolution rows are omitted: Te_LayoutPattern
// has no such cases, so they cannot be spelled in this dialect yet.
def TeCopyRoute_GM2L1 : TeCopyRoute<"GM2L1", "DataCopy", "L1", "GM", "MTE2", "AIC"> {
  let Layouts = [
    TeLayoutPair<"ND_EXT", "ND_EXT">,
    TeLayoutPair<"ND", "ND">,
    TeLayoutPair<"NZ", "ND_EXT">,
    TeLayoutPair<"NZ", "ND">,
    TeLayoutPair<"NZ", "DN_EXT">,
    TeLayoutPair<"NZ", "DN">,
    TeLayoutPair<"NZ", "NZ">,
    TeLayoutPair<"ZN", "ND_EXT">,
    TeLayoutPair<"ZN", "ND">,
    TeLayoutPair<"ZN", "DN_EXT">,
    TeLayoutPair<"ZN", "DN">,
    TeLayoutPair<"ZN", "ZN">,
    TeLayoutPair<"ZZ", "ScaleAND">,
    TeLayoutPair<"ZZ", "ScaleADN">,
    TeLayoutPair<"ZZ", "ZZ">,
    TeLayoutPair<"NN", "ScaleBND">,
    TeLayoutPair<"NN", "ScaleBDN">,
    TeLayoutPair<"NN", "NN">,
  ];
}

// -- L1 -> UB -----------------------------------------------------------------
// impl/tensor_api/arch/cube/l1_to_ub/routing.h:45-65. No ZN row.
// There is no CheckL12UbDataType in the devkit, so the same-type default is this
// dialect's own (conservative) rule rather than a transcribed one.
def TeCopyRoute_L12UB : TeCopyRoute<"L12UB", "DataCopy", "UB", "L1", "MTE1", "AIC"> {
  // This copy is documented for 950 (3510) only.
  let Targets = ["3510"];
  let Layouts = [
    TeLayoutPair<"ND_EXT", "ND_EXT">,
    TeLayoutPair<"ND", "ND">,
    TeLayoutPair<"DN_EXT", "DN_EXT">,
    TeLayoutPair<"DN", "DN">,
    TeLayoutPair<"NZ", "NZ">,
  ];
  let DtypeTargets = [];
}

// -- L1 -> L0A / L0B ----------------------------------------------------------
// impl/tensor_api/arch/cube/l1_to_l0a/routing.h:50-75 and l1_to_l0b/routing.h:48-58.
// The NZ<-ZN / ZN<-NZ rows are the transposing CopyMode::TRANS(_B8B4) variants;
// the devkit derives the mode from the pattern pair and element width, so the
// #te.copy_trait `transposed` flag is only a call-site template parameter.
// Conv sources (NC1HWC0 / NDC1HWC0) are omitted for the same reason as GM2L1.
def TeCopyRoute_L12L0A : TeCopyRoute<"L12L0A", "LoadData", "L0A", "L1", "MTE1", "AIC"> {
  let Layouts = [
    TeLayoutPair<"NZ", "NZ">,
    TeLayoutPair<"NZ", "ZN">,
  ];
  let TraitArgs = ["transposed"];
}

def TeCopyRoute_L12L0B : TeCopyRoute<"L12L0B", "LoadData", "L0B", "L1", "MTE1", "AIC"> {
  let Layouts = [
    TeLayoutPair<"ZN", "ZN">,
    TeLayoutPair<"ZN", "NZ">,
  ];
  let TraitArgs = ["transposed"];
}

// -- L1 -> L0 MX scale --------------------------------------------------------
// impl/tensor_api/arch/cube/l1_to_l0scalea/routing.h:46 and l1_to_l0scaleb/routing.h:46.
// Exactly one pair each. The Scale*DN / Scale*ND patterns are GM-side spellings
// consumed by the GM2L1 ZZ / NN rows above, never by these routes.
//
// The payload is the MX scale type, fp8_e8m0, not fp8_e4m3fn, and it is
// spelled as te's own dialect type for the same reason hif8 is: upstream
// carries it only as the MLIR-20+ builtin f8E8M0FNU, which the pinned 19.1.7
// parser rejects, so !te.fp8_e8m0 is the honest spelling on both toolchains.
// It emits as AscendC fp8_e8m0_t either way. There is no declaration to read
// the dtype from - the earlier comment here cited a CheckGm2L1ScaleDataType
// that does not exist in the installed devkit - so the device implementation
// is the authority, and it accepts exactly one pair:
//
//   static_assert(Std::is_one_of_v<tuple<DstElem, DstPtr>, tuple<__fp8e8m0, __cbuf__ __fp8e8m0>>,
//                 "The data type is not supported.")
//
// l1_to_l0scalea/copy_impl/instruction.h then reinterprets the buffers as
// fp8_e8m0_t*. Declaring f8E4M3FN here let a caller build a tensor pair that
// passed route validation and then failed inside the toolkit.
//
// The devkit destination is Location::L0ScaleA / L0ScaleB, and its copy
// implementations static_assert exactly that - reaching these routes through
// L0A / L0B emitted C++ that could not compile. Te_AddressSpace now spells both,
// so the routes are typed as the devkit types them; the ZZ / NN layout pattern
// is what separates them from L12L0A / L12L0B, which want NZ / ZN.
def TeCopyRoute_L12L0ScaleA : TeCopyRoute<"L12L0ScaleA", "LoadData", "L0ScaleA", "L1", "MTE1", "AIC"> {
  let Layouts = [TeLayoutPair<"ZZ", "ZZ">];
  let DtypePairs = [TeDtypePair<"!te.fp8_e8m0", "!te.fp8_e8m0">];
  let TraitArgs = ["transposed"];
}

def TeCopyRoute_L12L0ScaleB : TeCopyRoute<"L12L0ScaleB", "LoadData", "L0ScaleB", "L1", "MTE1", "AIC"> {
  let Layouts = [TeLayoutPair<"NN", "NN">];
  let DtypePairs = [TeDtypePair<"!te.fp8_e8m0", "!te.fp8_e8m0">];
  let TraitArgs = ["transposed"];
}

// -- L1 -> fixpipe buffer / bias table ----------------------------------------
// impl/tensor_api/arch/cube/l1_to_fb/routing.h:45-50, l1_to_bt/routing.h:45-50.
// CheckL12FbDataType admits only uint64<-uint64; CheckL12BtDataType is the one
// DataCopy route in the devkit that widens (float bias from bf16 / half / float).
def TeCopyRoute_L12FB : TeCopyRoute<"L12FB", "DataCopy", "FIXBUF", "L1", "MTE1", "AIC"> {
  let Layouts = [
    TeLayoutPair<"ND_EXT", "ND_EXT">,
    TeLayoutPair<"ND", "ND">,
  ];
  let DtypePairs = [TeDtypePair<"ui64", "ui64">];
}

def TeCopyRoute_L12BT : TeCopyRoute<"L12BT", "DataCopy", "BIAS", "L1", "MTE1", "AIC"> {
  let Layouts = [
    TeLayoutPair<"ND_EXT", "ND_EXT">,
    TeLayoutPair<"ND", "ND">,
  ];
  let DtypePairs = [
    TeDtypePair<"f32", "bf16">,
    TeDtypePair<"f32", "f16">,
    TeDtypePair<"f32", "f32">,
    TeDtypePair<"i32", "i32">,
  ];
}

// -- L0C -> GM / UB (fixpipe) -------------------------------------------------
// impl/tensor_api/arch/cube/l0c_to_gm/routing.h:49-86 and l0c_to_ub/routing.h:46-63.
// The devkit source pattern is always NZLayoutPtn. This dialect additionally
// spells an L0C accumulator as LayoutPattern::L0C, which lib/Target/AscendC/
// TeTemplateArgs.cpp renders as NZLayoutPtn — so both source spellings are the
// same C++ route and both are listed here rather than aliased in C++.
// DtypePairs is CheckL0C2{Gm,Ub}DataType (NoQuant + F322F16 + F322BF16);
// QuantDtypePairs is GetScalarQuantMode / GetVectorQuantMode. The hifloat8 row
// (dst !te.hif8 <- src f32) is the F322HIF8 quant mode; it is also the only
// RoundMode::HYBRID-legal pair (l0c2out_utils.h: "Only when L0CType is float
// and output Type is hifloat8_t support RoundMode::HYBRID in Fixpipe").
def TeCopyRoute_L0C2GM : TeCopyRoute<"L0C2GM", "Fixpipe", "GM", "L0C", "FIX", "AIC"> {
  let Layouts = [
    TeLayoutPair<"ND_EXT", "NZ">,
    TeLayoutPair<"ND_EXT", "L0C">,
    TeLayoutPair<"DN_EXT", "NZ">,
    TeLayoutPair<"DN_EXT", "L0C">,
    TeLayoutPair<"ND", "NZ">,
    TeLayoutPair<"ND", "L0C">,
    TeLayoutPair<"DN", "NZ">,
    TeLayoutPair<"DN", "L0C">,
    TeLayoutPair<"NZ", "NZ">,
    TeLayoutPair<"NZ", "L0C">,
  ];
  let DtypePairs = [
    TeDtypePair<"f32", "f32">,
    TeDtypePair<"i32", "i32">,
    TeDtypePair<"f16", "f32">,
    TeDtypePair<"bf16", "f32">,
  ];
  let QuantDtypePairs = [
    TeDtypePair<"f16", "i32">,
    TeDtypePair<"i8", "f32">,
    TeDtypePair<"ui8", "f32">,
    TeDtypePair<"i8", "i32">,
    TeDtypePair<"ui8", "i32">,
    TeDtypePair<"f8E4M3FN", "f32">,
    TeDtypePair<"!te.hif8", "f32">,
    TeDtypePair<"bf16", "i32">,
    TeDtypePair<"f16", "f32">,
    TeDtypePair<"bf16", "f32">,
    TeDtypePair<"f32", "f32">,
  ];
  let TraitArgs = ["roundMode", "enableRelu", "enableChannelSplit"];
}

def TeCopyRoute_L0C2UB : TeCopyRoute<"L0C2UB", "Fixpipe", "UB", "L0C", "FIX", "AIC"> {
  // This copy is documented for 950 (3510) only.
  let Targets = ["3510"];
  let Layouts = [
    TeLayoutPair<"ND_EXT", "NZ">,
    TeLayoutPair<"ND_EXT", "L0C">,
    TeLayoutPair<"DN_EXT", "NZ">,
    TeLayoutPair<"DN_EXT", "L0C">,
    TeLayoutPair<"ND", "NZ">,
    TeLayoutPair<"ND", "L0C">,
    TeLayoutPair<"DN", "NZ">,
    TeLayoutPair<"DN", "L0C">,
    TeLayoutPair<"NZ", "NZ">,
    TeLayoutPair<"NZ", "L0C">,
  ];
  let DtypePairs = [
    TeDtypePair<"f32", "f32">,
    TeDtypePair<"i32", "i32">,
    TeDtypePair<"f16", "f32">,
    TeDtypePair<"bf16", "f32">,
  ];
  let QuantDtypePairs = [
    TeDtypePair<"f16", "i32">,
    TeDtypePair<"i8", "f32">,
    TeDtypePair<"ui8", "f32">,
    TeDtypePair<"i8", "i32">,
    TeDtypePair<"ui8", "i32">,
    TeDtypePair<"f8E4M3FN", "f32">,
    TeDtypePair<"!te.hif8", "f32">,
    TeDtypePair<"bf16", "i32">,
    TeDtypePair<"f16", "f32">,
    TeDtypePair<"bf16", "f32">,
    TeDtypePair<"f32", "f32">,
  ];
  let TraitArgs = ["roundMode", "enableRelu", "enableChannelSplit", "dualDst"];
}

// -- L0C -> L1 ---------------------------------------------------------------
// impl/tensor_api/arch/cube/l0c_to_l1/routing.h:45-48 admits NZ <- NZ.
// LayoutPattern::L0C renders as the same NZLayoutPtn on the accumulator side,
// so both source spellings name that one devkit route. The dtype and quant
// tables are CheckL0C2L1DataType / Get{Scalar,Vector}QuantMode and match the
// L0C2GM cast set.
def TeCopyRoute_L0C2L1 : TeCopyRoute<"L0C2L1", "Fixpipe", "L1", "L0C", "FIX", "AIC"> {
  let Layouts = [
    TeLayoutPair<"NZ", "NZ">,
    TeLayoutPair<"NZ", "L0C">,
  ];
  let DtypePairs = [
    TeDtypePair<"f32", "f32">,
    TeDtypePair<"i32", "i32">,
    TeDtypePair<"f16", "f32">,
    TeDtypePair<"bf16", "f32">,
  ];
  let QuantDtypePairs = [
    TeDtypePair<"f16", "i32">,
    TeDtypePair<"i8", "f32">,
    TeDtypePair<"ui8", "f32">,
    TeDtypePair<"i8", "i32">,
    TeDtypePair<"ui8", "i32">,
    TeDtypePair<"f8E4M3FN", "f32">,
    TeDtypePair<"!te.hif8", "f32">,
    TeDtypePair<"bf16", "i32">,
    TeDtypePair<"f16", "f32">,
    TeDtypePair<"bf16", "f32">,
    TeDtypePair<"f32", "f32">,
  ];
  let TraitArgs = ["roundMode", "enableRelu", "enableChannelSplit"];
}

// -- Vector copies ------------------------------------------------------------
// impl/tensor_api/arch/vector/{gm_to_ub,ub_to_l1,ub_to_gm,ub_to_ub}/routing.h.
// These four routes list the same layout pairs upstream: the _EXT ND and DN
// spellings, the plain ND and DN spellings, plus NZ and ZN. 9.3.0 added the
// plain ND / DN pairs to all four (9.2.0 routed only the _EXT spellings) and
// added ZN to UB2GM, which 9.2.0 did not route while the other three did.
// Upstream also added (one_dim, one_dim) to all four; it is not transcribed
// because Te_LayoutPattern has no OneDim case yet.
def TeCopyRoute_GM2UB : TeCopyRoute<"GM2UB", "DataCopy", "UB", "GM", "MTE2", "AIV"> {
  let Layouts = [
    TeLayoutPair<"ND_EXT", "ND_EXT">,
    TeLayoutPair<"ND", "ND">,
    TeLayoutPair<"DN_EXT", "DN_EXT">,
    TeLayoutPair<"DN", "DN">,
    TeLayoutPair<"NZ", "NZ">,
    TeLayoutPair<"ZN", "ZN">,
  ];
}

def TeCopyRoute_UB2L1 : TeCopyRoute<"UB2L1", "DataCopy", "L1", "UB", "MTE3", "AIV"> {
  let Layouts = [
    TeLayoutPair<"ND_EXT", "ND_EXT">,
    TeLayoutPair<"ND", "ND">,
    TeLayoutPair<"DN_EXT", "DN_EXT">,
    TeLayoutPair<"DN", "DN">,
    TeLayoutPair<"NZ", "NZ">,
    TeLayoutPair<"ZN", "ZN">,
  ];
}

def TeCopyRoute_UB2GM : TeCopyRoute<"UB2GM", "DataCopy", "GM", "UB", "MTE3", "AIV"> {
  let Layouts = [
    TeLayoutPair<"ND_EXT", "ND_EXT">,
    TeLayoutPair<"ND", "ND">,
    TeLayoutPair<"DN_EXT", "DN_EXT">,
    TeLayoutPair<"DN", "DN">,
    TeLayoutPair<"NZ", "NZ">,
    TeLayoutPair<"ZN", "ZN">,
  ];
}

def TeCopyRoute_UB2UB : TeCopyRoute<"UB2UB", "DataCopy", "UB", "UB", "V", "AIV"> {
  let Layouts = [
    TeLayoutPair<"ND_EXT", "ND_EXT">,
    TeLayoutPair<"ND", "ND">,
    TeLayoutPair<"DN_EXT", "DN_EXT">,
    TeLayoutPair<"DN", "DN">,
    TeLayoutPair<"NZ", "NZ">,
    TeLayoutPair<"ZN", "ZN">,
  ];
}

//===----------------------------------------------------------------------===//
// Mmad routes
//===----------------------------------------------------------------------===//

// A te.mmad route, keyed on the #te.mmad_trait mmadType.
class TeMmadRoute<string mmadType> {
  // Te_MmadType mnemonic.
  string MmadType = mmadType;

  string Resource = "CUBE";
  string IssueDomain = "AIC";
  list<string> IssueDomainTargets = ["3510"];

  // Te_AddressSpace mnemonics. impl/tensor_api/arch/cube/mmad/mmad.h asserts
  // c on L0C, a on L0A, b on L0B, and bias on either L0C or BIAS.
  string CEngine = "L0C";
  string AEngine = "L0A";
  string BEngine = "L0B";
  list<string> BiasEngines = ["L0C", "BIAS"];

  // Te_LayoutPattern mnemonics. mmad/routing.h keys on (NZ, NZ, ZN); L0C is this
  // dialect's spelling of the accumulator's NZLayoutPtn (see TeCopyRoute_L0C2GM).
  list<string> CPatterns = ["NZ", "L0C"];
  list<string> APatterns = ["NZ"];
  list<string> BPatterns = ["ZN"];

  // Legal (c, a, b[, bias]) element-type combinations.
  list<TeMmadDtype> Dtypes = [];

  list<string> Targets = [];
  list<string> DtypeTargets = ["3510"];

  string MakeCallee = "PyAscTeMakeMmad";
  string TraitCallee = "PyAscTeMmadTrait";
  // #te.mmad_trait fields forwarded to TraitCallee as template arguments.
  list<string> TraitArgs = [
    "fmOffset", "kDirectionAlign", "cmatrixSource", "disableGemv", "mmadType"
  ];
  // Python-side atom tag key (`te.MmadOperation`), not an emitted C++ type.
  string CppClass = "MmadOperation";
}

// impl/tensor_api/arch/utils/check_data_type.h:96-117 (CheckMmadDataType) and
// :120-159 (CheckMmadBiasDataType — same c/a/b, bias tracks c). The devkit
// distinguishes fp8_e4m3fn / fp8_e5m2 / hifloat8; this dialect maps every OCP
// fp8 spelling onto f8E4M3FN, so the four OCP fp8 combinations collapse into
// one row. Huawei HiFloat8 is a semantically distinct format with its own
// dialect element type (!te.hif8), so it gets its own row: f32 <- hif8 x hif8,
// the only hif8 combination the devkit admits (bias f32, like every row).
def TeMmadRoute_NORMAL : TeMmadRoute<"NORMAL"> {
  let Dtypes = [
    TeMmadDtype<"i32", "i8", "i8", "i32">,
    TeMmadDtype<"f32", "f16", "f16", "f32">,
    TeMmadDtype<"f32", "f32", "f32", "f32">,
    TeMmadDtype<"f32", "bf16", "bf16", "f32">,
    TeMmadDtype<"f32", "f8E4M3FN", "f8E4M3FN", "f32">,
    TeMmadDtype<"f32", "!te.hif8", "!te.hif8", "f32">,
  ];
}

// check_data_type.h:34-54 (CheckMxMmadDataType) and :57-94 (bias variant). The
// fp4x2_e1m2 / e2m1 pair and the four fp8 pairs collapse for the same reason.
def TeMmadRoute_MX : TeMmadRoute<"MX"> {
  let Dtypes = [
    TeMmadDtype<"f32", "f4E2M1FN", "f4E2M1FN", "f32">,
    TeMmadDtype<"f32", "f8E4M3FN", "f8E4M3FN", "f32">,
  ];
}

#endif // TE_ROUTES_TD
