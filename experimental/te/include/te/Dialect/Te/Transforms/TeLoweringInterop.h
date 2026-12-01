/*
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ASCIR_DIALECT_TE_TRANSFORMS_TELOWERINGINTEROP_H
#define ASCIR_DIALECT_TE_TRANSFORMS_TELOWERINGINTEROP_H

//===----------------------------------------------------------------------===//
// Single adaptation point for the Phase C `te` dialect C++ API consumed by the
// Phase D te->emitasc lowering (Task 2/3/9/10/11/12). If the Phase C contract
// drifts (class/getter names), only this header changes; all lowering code uses
// the aliases / getters surfaced here.
//
// The Phase C `te` API as built matches the planned contract directly, so this
// header mainly re-exports `Te.h` and documents the load-bearing accessors:
//
//   te::IntAttr          .getValue() -> int32_t, IntAttr::getStatic(ctx, v)
//   te::IntTupleAttr     .getValue() -> Attribute (IntAttr leaf | ArrayAttr)
//   te::LayoutAttr       .getPattern()/.getTrait()/.getShape()/.getStride()
//   te::LayoutTraitAttr  .getDtype() -> Type, .getC0() -> int32_t
//   te::LayoutPatternAttr .getValue() -> te::LayoutPattern
//   te::CopyArchAttr     .getValue() -> te::CopyArch ; te::stringifyCopyArch(..)
//   te::CopyTraitAttr    .getKind()/.getTransposed()/.getRoundMode()/
//                        .getEnableRelu()/.getEnableChannelSplit()/.getDualDst()
//   te::MmadTraitAttr    .getFmOffset()/.getKDirectionAlign()/.getCmatrixSource()/
//                        .getDisableGemv()/.getMmadType()
//   te::MmadParamsAttr   .getM()/.getN()/.getK()/.getUnitFlag()/.getCmatrixInit()
//   te::FixpipeParamsAttr .getUnitFlag()/.getSubBlockId()
//===----------------------------------------------------------------------===//

#include "te/Dialect/Te/IR/Te.h"

#endif // ASCIR_DIALECT_TE_TRANSFORMS_TELOWERINGINTEROP_H
