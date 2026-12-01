/*
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "te/Dialect/Te/Utils/TeDtype.h"

#include "llvm/ADT/Twine.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;
using namespace mlir::te;

//===----------------------------------------------------------------------===//
// _C0_TABLE (layout.py:_C0_TABLE, derived from the asc/language/core/dtype.py registry
// c0_element) — dtype keyword -> C0_ELEMENT (in elements).
//===----------------------------------------------------------------------===//

const llvm::StringMap<int64_t>& mlir::te::c0Table()
{
    static const llvm::StringMap<int64_t> table = {
        // 2-byte -> 32 / 2 = 16
        {"f16", 16},
        {"float16", 16},
        {"half", 16},
        {"bf16", 16},
        {"bfloat16", 16},
        {"bfloat16_t", 16},
        {"i16", 16},
        {"int16", 16},
        {"int16_t", 16},
        {"u16", 16},
        {"uint16", 16},
        {"uint16_t", 16},
        // 4-byte -> 32 / 4 = 8
        {"f32", 8},
        {"float32", 8},
        {"float", 8},
        {"float_", 8},
        {"i32", 8},
        {"int32", 8},
        {"int32_t", 8},
        {"int_", 8},
        {"u32", 8},
        {"uint32", 8},
        {"uint32_t", 8},
        // 8-byte -> 32 / 8 = 4
        {"i64", 4},
        {"int64", 4},
        {"int64_t", 4},
        {"u64", 4},
        {"uint64", 4},
        {"uint64_t", 4},
        // 1-byte -> 32 / 1 = 32 (int4b_t has 1-byte storage and is NOT IsB4Type -> 32)
        {"i8", 32},
        {"int8", 32},
        {"int8_t", 32},
        {"bool_", 32},
        {"u8", 32},
        {"uint8", 32},
        {"uint8_t", 32},
        {"fp8", 32},
        {"fp8_e8m0", 32},
        {"fp8_e8m0_t", 32},
        {"float8_e8m0_t", 32},
        {"fp8_e4m3fn", 32},
        {"fp8_e4m3fn_t", 32},
        {"float8_e4m3fn_t", 32},
        {"float8_e4m3_t", 32},
        {"fp8_e5m2", 32},
        {"fp8_e5m2_t", 32},
        {"float8_e5m2_t", 32},
        // hifloat8 (Huawei HiFloat8, te.hif8): 1-byte -> 32
        {"hif8", 32},
        {"hifloat8", 32},
        {"hifloat8_t", 32},
        {"i4", 32},
        {"int4", 32},
        {"int4b_t", 32},
        // 4-bit packed, IsB4Type -> C0_SIZE 64 / 1 = 64
        {"f4", 64},
        {"fp4", 64},
        {"fp4x2_e2m1", 64},
        {"fp4x2_e2m1_t", 64},
        {"float4_e2m1x2_t", 64},
    };
    return table;
}

//===----------------------------------------------------------------------===//
// _DTYPE_TO_CPP (te/dtype.py, derived from the asc/language/core/dtype.py registry) —
// dtype keyword/alias -> AscendC C++ type.
//===----------------------------------------------------------------------===//

const llvm::StringMap<llvm::StringRef>& mlir::te::dtypeToCpp()
{
    static const llvm::StringMap<llvm::StringRef> table = {
        {"float", "float"},
        {"f32", "float"},
        {"float32", "float"},
        {"float_", "float"},
        {"half", "half"},
        {"f16", "half"},
        {"float16", "half"},
        {"bfloat16_t", "bfloat16_t"},
        {"bf16", "bfloat16_t"},
        {"bfloat16", "bfloat16_t"},
        {"int32_t", "int32_t"},
        {"int32", "int32_t"},
        {"i32", "int32_t"},
        {"int_", "int32_t"},
        {"uint32_t", "uint32_t"},
        {"uint32", "uint32_t"},
        {"u32", "uint32_t"},
        {"int8_t", "int8_t"},
        {"int8", "int8_t"},
        {"i8", "int8_t"},
        {"bool_", "int8_t"},
        {"uint8_t", "uint8_t"},
        {"uint8", "uint8_t"},
        {"u8", "uint8_t"},
        {"int4", "int4b_t"},
        {"i4", "int4b_t"},
        {"int4b_t", "int4b_t"},
        {"fp4", "fp4x2_e2m1_t"},
        {"f4", "fp4x2_e2m1_t"},
        {"fp4x2_e2m1", "fp4x2_e2m1_t"},
        {"fp4x2_e2m1_t", "fp4x2_e2m1_t"},
        {"float4_e2m1x2_t", "fp4x2_e2m1_t"},
        {"fp8_e8m0_t", "fp8_e8m0_t"},
        {"fp8_e8m0", "fp8_e8m0_t"},
        {"fp8", "fp8_e8m0_t"},
        {"float8_e8m0_t", "fp8_e8m0_t"},
        {"fp8_e4m3fn", "fp8_e4m3fn_t"},
        {"fp8_e4m3fn_t", "fp8_e4m3fn_t"},
        {"float8_e4m3fn_t", "fp8_e4m3fn_t"},
        {"float8_e4m3_t", "fp8_e4m3fn_t"},
        {"fp8_e5m2", "fp8_e5m2_t"},
        {"fp8_e5m2_t", "fp8_e5m2_t"},
        {"float8_e5m2_t", "fp8_e5m2_t"},
        {"hif8", "hifloat8_t"},
        {"hifloat8", "hifloat8_t"},
        {"hifloat8_t", "hifloat8_t"},
        {"int16_t", "int16_t"},
        {"int16", "int16_t"},
        {"i16", "int16_t"},
        {"uint16_t", "uint16_t"},
        {"uint16", "uint16_t"},
        {"u16", "uint16_t"},
        {"int64_t", "int64_t"},
        {"int64", "int64_t"},
        {"i64", "int64_t"},
        {"uint64_t", "uint64_t"},
        {"uint64", "uint64_t"},
        {"u64", "uint64_t"},
    };
    return table;
}

namespace {

// Mirrors the layout.py assert set(_C0_TABLE) == set(_DTYPE_TO_CPP): the two
// alias sets cannot silently drift. Verified once on first access.
void verifyKeySetsAligned()
{
    static const bool ok = [] {
        const auto& c0 = c0Table();
        const auto& cpp = dtypeToCpp();
        if (c0.size() != cpp.size())
            llvm::report_fatal_error("te dtype tables drifted: c0Table and dtypeToCpp sizes differ");
        for (const auto& entry : c0)
            if (!cpp.count(entry.getKey()))
                llvm::report_fatal_error(
                    llvm::Twine("te dtype tables drifted: key '") + entry.getKey() + "' missing from dtypeToCpp");
        return true;
    }();
    (void)ok;
}

} // namespace

int64_t mlir::te::lookupC0(llvm::StringRef dtype)
{
    verifyKeySetsAligned();
    auto it = c0Table().find(dtype);
    if (it == c0Table().end())
        llvm::report_fatal_error(llvm::Twine("unknown dtype '") + dtype + "' for a fractal LayoutTrait");
    return it->second;
}

llvm::StringRef mlir::te::dtypeCpp(llvm::StringRef dtype)
{
    verifyKeySetsAligned();
    auto it = dtypeToCpp().find(dtype);
    if (it == dtypeToCpp().end())
        llvm::report_fatal_error(llvm::Twine("unknown dtype '") + dtype + "' for dtype->cpp mapping");
    return it->second;
}
