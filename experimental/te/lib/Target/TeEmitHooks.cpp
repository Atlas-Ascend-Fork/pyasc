/*
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ascir/Target/Asc/CodeEmitter.h"
#include "ascir/Target/Asc/ExtensionEmit.h"
#include "te/Target/NormalizeTemplateArgs.h"

#include "te/Dialect/Te/IR/Te.h"
#include "te/Dialect/Te/Utils/TeDtype.h"

#include "mlir/Dialect/EmitC/IR/EmitC.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Location.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Config/llvm-config.h"
#include "llvm/Support/ErrorHandling.h"

using namespace mlir;
using namespace mlir::te;

namespace {

std::string asciiLower(StringRef name)
{
    std::string out(name.size(), '\0');
    for (size_t i = 0; i < name.size(); ++i)
        out[i] = llvm::toLower(name[i]);
    return out;
}

// Mirrors layout.py:_CPP_LAYOUT_PATTERN_NAMES (note: L0C -> nz_layout_ptn).
// Kept inline here so the C++ pattern-name table lives at a single point.
StringRef layoutPatternCppName(LayoutPattern pattern)
{
    switch (pattern) {
        case LayoutPattern::ND:
            return "nd_layout_ptn";
        case LayoutPattern::DN:
            return "dn_layout_ptn";
        case LayoutPattern::ND_EXT:
            return "nd_ext_layout_ptn";
        case LayoutPattern::DN_EXT:
            return "dn_ext_layout_ptn";
        case LayoutPattern::NZ:
            return "nz_layout_ptn";
        case LayoutPattern::ZN:
            return "zn_layout_ptn";
        case LayoutPattern::ZZ:
            return "zz_layout_ptn";
        case LayoutPattern::NN:
            return "nn_layout_ptn";
        case LayoutPattern::L0C:
            return "nz_layout_ptn";
        case LayoutPattern::ScaleADN:
            return "scalea_dn_layout_ptn";
        case LayoutPattern::ScaleAND:
            return "scalea_nd_layout_ptn";
        case LayoutPattern::ScaleBDN:
            return "scaleb_dn_layout_ptn";
        case LayoutPattern::ScaleBND:
            return "scaleb_nd_layout_ptn";
    }
    llvm_unreachable("unknown te::LayoutPattern");
}

// Map the MLIR dtype Type carried by a te.layout_trait to the layout.py
// dtype keyword, so the shared dtypeToCpp() table (Task 1) can resolve the
// AscendC C++ spelling (e.g. f16 -> "f16" -> "half", bf16 -> "bfloat16_t").
// Element types are builtin MLIR spellings, except formats no upstream builtin
// represents (te.hif8), which the te dialect carries as its own honest type.
StringRef dtypeKeyword(Type dtype)
{
    // Huawei HiFloat8 (te.hif8): no upstream MLIR builtin at any version, so
    // the te dialect carries it; dtypeToCpp resolves the "hif8" keyword to
    // hifloat8_t. Never aliased onto an OCP fp8 builtin.
    if (isa<HiFloat8Type>(dtype))
        return "hif8";
    // A NoneType / null dtype is the resolved-trait placeholder for pinned-C0
    // fractal patterns (L0C/NN/Scale); layout.py's dtype_to_cpp(None) falls back
    // to f32 ("float"), so do the same here.
    if (!dtype || isa<NoneType>(dtype))
        return "f32";
    if (dtype.isBF16())
        return "bf16";
    if (dtype.isF16())
        return "f16";
    if (dtype.isF32())
        return "f32";
    // f64 is intentionally not handled: AscendC has no f64 LayoutTrait and dtypeToCpp has no
    // "f64" entry, so it falls through to the clear "unsupported dtype" error below rather than
    // a misleading two-step abort (dtypeKeyword->"f64"->dtypeCpp fatal "unknown dtype 'f64'").
    // fp8 family: each MLIR type maps to its own registry keyword, so dtypeCpp
    // resolves the matching AscendC spelling — no cross-format aliasing (the
    // historical f8E4M3FN -> "fp8" -> fp8_e8m0_t impersonation is gone).
    if (isa<Float8E4M3FNType>(dtype))
        return "fp8_e4m3fn";
    if (isa<Float8E5M2Type>(dtype))
        return "fp8_e5m2";
    // te's own e8m0, unconditional, and needed here as well as in emitTeType:
    // the NN / Scale layout traits carry it as their default trait dtype, so a
    // make_nn_layout reaches this formatter. Missing it was a report_fatal_error
    // ("unsupported te.layout_trait dtype"), not a diagnosable failure.
    if (isa<Fp8E8M0Type>(dtype))
        return "fp8_e8m0";
#if LLVM_VERSION_MAJOR >= 20
    // f8E8M0FNU (OCP MX scale) entered upstream MLIR in LLVM 20.
    if (isa<Float8E8M0FNUType>(dtype))
        return "fp8_e8m0";
#endif
#if LLVM_VERSION_MAJOR >= 21
    // f4E2M1FN entered upstream MLIR in LLVM 21; MLIR has no E1M2 float format.
    if (isa<Float4E2M1FNType>(dtype))
        return "fp4";
#endif
    if (auto intTy = dyn_cast<IntegerType>(dtype)) {
        bool isUnsigned = intTy.isUnsigned();
        switch (intTy.getWidth()) {
            case 4:
                // asc-devkit declares int4b_t (signed) on the Tensor API include
                // path; an unsigned 4-bit element has no emittable AscendC
                // spelling. Refuse it here, matching CodeEmitter::emitIntegerType,
                // instead of silently mapping ui4 onto the signed type.
                if (isUnsigned)
                    llvm::report_fatal_error(
                        "unsupported te.layout_trait dtype for template_args formatting: "
                        "unsigned 4-bit integer has no AscendC spelling");
                return "i4"; // int4b_t
            case 8:
                return isUnsigned ? "u8" : "i8";
            case 16:
                return isUnsigned ? "u16" : "i16";
            case 32:
                return isUnsigned ? "u32" : "i32";
            case 64:
                return isUnsigned ? "u64" : "i64";
            default:
                break;
        }
    }
    llvm::report_fatal_error("unsupported te.layout_trait dtype for template_args formatting");
}

} // namespace

static LogicalResult formatTeTemplateArg(CodeEmitter& emitter, Attribute attr)
{
    raw_indented_ostream& os = emitter.ostream();

    // Layout pattern token (layout.py:layout_pattern_cpp_name).
    if (auto pattern = dyn_cast<LayoutPatternAttr>(attr)) {
        os << layoutPatternCppName(pattern.getValue());
        return success();
    }
    // layout_trait<dtype, Std::Int<c0>> (layout.py:_layout_trait_cpp_expr).
    if (auto trait = dyn_cast<LayoutTraitAttr>(attr)) {
        os << "layout_trait<" << dtypeCpp(dtypeKeyword(trait.getDtype())) << ", Std::Int<" << trait.getC0() << ">>";
        return success();
    }
    // location::<name> (jit.py:make_local_pointer).
    if (auto engine = dyn_cast<AddressSpaceAttr>(attr)) {
        os << "location::" << asciiLower(stringifyAddressSpace(engine.getValue()));
        return success();
    }
    // cache_mode::<name> (jit.py:_cache_mode_cpp).
    if (auto cache = dyn_cast<CacheModeAttr>(attr)) {
        os << "cache_mode::" << asciiLower(stringifyCacheMode(cache.getValue()));
        return success();
    }
    // Scoped enum round_mode::<name> (DEFAULT -> default_round).
    if (auto round = dyn_cast<RoundModeAttr>(attr)) {
        StringRef name = stringifyRoundMode(round.getValue());
        os << "round_mode::" << (name == "DEFAULT" ? "default_round" : asciiLower(name));
        return success();
    }
    // dual_dst_mode::<name> (DUAL_DST_DISABLE -> disable).
    if (auto dual = dyn_cast<DualDstModeAttr>(attr)) {
        StringRef name = stringifyDualDstMode(dual.getValue());
        if (name.starts_with("DUAL_DST_"))
            name = name.drop_front(9);
        os << "dual_dst_mode::" << asciiLower(name);
        return success();
    }
    // Scoped enum mmad_type::<name>.
    if (auto mmadType = dyn_cast<MmadTypeAttr>(attr)) {
        os << "mmad_type::" << asciiLower(stringifyMmadType(mmadType.getValue()));
        return success();
    }
    // i1 -> true/false (jit.py:_cpp_bool); other integers -> decimal literal
    // (Get indices, fm_offset; jit.py:_emit_mmad_trait).
    if (auto intAttr = dyn_cast<IntegerAttr>(attr)) {
        if (intAttr.getType().isInteger(1))
            os << (intAttr.getValue().getBoolValue() ? "true" : "false");
        else
            os << intAttr.getValue().getSExtValue();
        return success();
    }
    // dtype carried as a TypeAttr (make_local_pointer elem_type) -> reuse emitType.
    if (auto typeAttr = dyn_cast<TypeAttr>(attr))
        return emitter.emitType(UnknownLoc::get(attr.getContext()), typeAttr.getValue());
    // Verbatim opaque template token.
    if (isa<emitc::OpaqueAttr>(attr))
        return emitter.emitAttribute(UnknownLoc::get(attr.getContext()), attr);

    return failure();
}

LogicalResult mlir::te::normalizeTemplateArgs(ArrayAttr args, SmallVectorImpl<Attribute>& normalized)
{
    if (!args)
        return success();
    for (Attribute arg : args) {
        if (isa<IntegerAttr, TypeAttr, emitc::OpaqueAttr>(arg)) {
            normalized.push_back(arg);
            continue;
        }
        std::string spelling;
        llvm::raw_string_ostream os(spelling);
        CodeEmitter emitter(os);
        if (failed(formatTeTemplateArg(emitter, arg)))
            return failure();
        os.flush();
        normalized.push_back(emitc::OpaqueAttr::get(arg.getContext(), spelling));
    }
    return success();
}

ExtensionEmitResult emitTeType(CodeEmitter& emitter, Location, Type type, bool emitAsUnsigned)
{
    raw_indented_ostream& os = emitter.ostream();
    if (isa<te::IntTupleType, te::LayoutType, te::PointerType, te::TensorType, te::CopyAtomType, te::MmaAtomType,
            te::AsyncTokenType, te::MmadParamsType, te::FixpipeParamsType, te::GmToUbParamsType>(type)) {
        os << "auto";
        return ExtensionEmitResult::Success;
    }
    if (isa<HiFloat8Type>(type)) {
        os << "hifloat8_t";
        return ExtensionEmitResult::Success;
    }
    if (auto intTy = dyn_cast<IntegerType>(type)) {
        if (intTy.getWidth() != 4)
            return ExtensionEmitResult::Unhandled;
        if (emitter.shouldMapToUnsigned(intTy.getSignedness()) || emitAsUnsigned)
            return ExtensionEmitResult::Failure;
        os << "int4b_t";
        return ExtensionEmitResult::Success;
    }
    if (isa<Float8E4M3FNType>(type)) {
        os << "fp8_e4m3fn_t";
        return ExtensionEmitResult::Success;
    }
    if (isa<Float8E5M2Type>(type)) {
        os << "fp8_e5m2_t";
        return ExtensionEmitResult::Success;
    }
    // te's own e8m0, unconditional: the builtin exists only from MLIR 20 and
    // this checkout pins 19.1.7, so the dialect type is what actually parses.
    if (isa<Fp8E8M0Type>(type)) {
        os << "fp8_e8m0_t";
        return ExtensionEmitResult::Success;
    }
#if LLVM_VERSION_MAJOR >= 20
    if (isa<Float8E8M0FNUType>(type)) {
        os << "fp8_e8m0_t";
        return ExtensionEmitResult::Success;
    }
#endif
#if LLVM_VERSION_MAJOR >= 21
    if (isa<Float4E2M1FNType>(type)) {
        os << "fp4x2_e2m1_t";
        return ExtensionEmitResult::Success;
    }
#endif
    return ExtensionEmitResult::Unhandled;
}

namespace {
struct RegisterTeEmitHooks {
    RegisterTeEmitHooks()
    {
        registerTemplateArgFormatter(formatTeTemplateArg);
        registerTypeEmitHook(emitTeType);
    }
};
const RegisterTeEmitHooks registerTeEmitHooks;
} // namespace
