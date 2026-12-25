/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ASCTILE_DIALECT_ASCTILE_UTILS_ROUNDMODE_H
#define ASCTILE_DIALECT_ASCTILE_UTILS_ROUNDMODE_H

#include "asctile/Dialect/AscTile/IR/AscTile.h"

#include "ascir/Dialect/Asc/IR/Asc.h"

#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Types.h"
#include "mlir/Support/LogicalResult.h"

#include <cassert>

namespace mlir {
namespace asctile {

inline FailureOr<ascendc::RoundMode> inferCastRoundMode(Type srcType, Type dstType)
{
    bool srcIsInt = isa<IntegerType>(srcType);
    bool dstIsFloat = isa<FloatType>(dstType);
    bool srcIsFloat = isa<FloatType>(srcType);
    bool dstIsInt = isa<IntegerType>(dstType);
    if (srcIsInt && dstIsFloat) {
        unsigned srcWidth = cast<IntegerType>(srcType).getWidth();
        unsigned dstWidth = cast<FloatType>(dstType).getWidth();
        if ((srcWidth == 8 && dstWidth == 16) || (srcWidth == 16 && dstWidth == 32)) {
            return ascendc::RoundMode::CAST_NONE;
        }
        return ascendc::RoundMode::CAST_TRUNC;
    }
    if (srcIsFloat && dstIsInt)
        return ascendc::RoundMode::CAST_TRUNC;
    if (srcIsFloat && dstIsFloat) {
        unsigned srcWidth = cast<FloatType>(srcType).getWidth();
        unsigned dstWidth = cast<FloatType>(dstType).getWidth();
        if (srcWidth > dstWidth)
            return ascendc::RoundMode::CAST_RINT;
        if (srcWidth == 16 && dstWidth == 16 && srcType != dstType)
            return ascendc::RoundMode::CAST_RINT;
        if (srcWidth == 32 && dstWidth == 8)
            return ascendc::RoundMode::CAST_RINT;
        return ascendc::RoundMode::CAST_NONE;
    }
    return ascendc::RoundMode::CAST_NONE;
}

inline bool isCastRoundModeSupported(RoundMode mode, Type srcType, Type dstType)
{
    if (mode == RoundMode::Default)
        return true;
    bool srcIsInt = isa<IntegerType>(srcType);
    bool srcIsFloat = isa<FloatType>(srcType);
    bool dstIsInt = isa<IntegerType>(dstType);
    bool dstIsFloat = isa<FloatType>(dstType);
    if (srcIsInt && dstIsInt)
        return mode == RoundMode::NoRound;
    if (srcIsFloat && dstIsFloat) {
        if (isa<Float32Type>(srcType) && isa<Float16Type>(dstType))
            return true;
        if (isa<Float16Type>(srcType) && isa<Float32Type>(dstType))
            return mode == RoundMode::NoRound;
        if (isa<BFloat16Type>(srcType) && isa<Float32Type>(dstType))
            return mode == RoundMode::NoRound;
        if (isa<Float32Type>(srcType) && isa<Float32Type>(dstType))
            return mode != RoundMode::Odd && mode != RoundMode::NoRound;
        if (isa<Float32Type>(srcType) && isa<Float8E4M3FNType, Float8E5M2Type>(dstType))
            return mode == RoundMode::Rint;
        if (isa<Float8E4M3FNType, Float8E5M2Type>(srcType) && isa<Float32Type>(dstType))
            return mode == RoundMode::NoRound;
        return mode != RoundMode::Odd && mode != RoundMode::NoRound;
    }
    if (srcIsFloat && dstIsInt) {
        unsigned dstWidth = cast<IntegerType>(dstType).getWidth();
        if (isa<Float32Type>(srcType) && (dstWidth == 16 || dstWidth == 32 || dstWidth == 64))
            return mode != RoundMode::Odd && mode != RoundMode::NoRound;
        if (isa<Float16Type>(srcType) && (dstWidth == 8 || dstWidth == 16 || dstWidth == 32))
            return mode != RoundMode::Odd && mode != RoundMode::NoRound;
        if (isa<BFloat16Type>(srcType) && dstWidth == 32)
            return mode != RoundMode::Odd && mode != RoundMode::NoRound;
        return false;
    }
    if (srcIsInt && dstIsFloat) {
        unsigned srcWidth = cast<IntegerType>(srcType).getWidth();
        if (isa<Float16Type>(dstType) && srcWidth == 8)
            return mode == RoundMode::NoRound;
        if (isa<Float32Type>(dstType) && srcWidth == 16)
            return mode == RoundMode::NoRound;
        if (isa<Float16Type>(dstType) && (srcWidth == 16 || srcWidth == 32))
            return mode != RoundMode::Odd && mode != RoundMode::NoRound;
        if (isa<Float32Type>(dstType) && (srcWidth == 32 || srcWidth == 64))
            return mode != RoundMode::Odd && mode != RoundMode::NoRound;
        return false;
    }
    return false;
}

inline ascendc::RoundMode convertRoundMode(RoundMode mode)
{
    assert(mode != RoundMode::Default && "Default must be resolved with inferCastRoundMode before conversion");
    return static_cast<ascendc::RoundMode>(static_cast<uint32_t>(mode));
}

} // namespace asctile
} // namespace mlir

#endif // ASCTILE_DIALECT_ASCTILE_UTILS_ROUNDMODE_H
