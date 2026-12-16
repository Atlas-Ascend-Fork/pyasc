// Copyright (c) 2025 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: ascir-translate -mlir-to-ascendc %s | FileCheck %s

// CHECK: void emit_fp8_fp4_types(AscendC::mx_fp8_e5m2_t v1, AscendC::mx_fp8_e4m3_t v2, hifloat8_t v3, fp4x2_e2m1_t v4, fp4x2_e1m2_t v5) {
func.func @emit_fp8_fp4_types(%a: !ascendc.mx_f8E5M2, %b: !ascendc.mx_f8E4M3, %c: !ascendc.hif8, %d: !ascendc.f4E2M1x2, %e: !ascendc.f4E1M2x2) {
  return
}
