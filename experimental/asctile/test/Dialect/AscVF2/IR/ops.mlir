// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: asctile-opt %s | asctile-opt | FileCheck %s

func.func @cast_rank_two_roundtrip(%arg0: vector<2x4xf16>) -> vector<2x4xf32> {
  %0 = ascvf2.cast <noround> %arg0 : vector<2x4xf16> to vector<2x4xf32>
  return %0 : vector<2x4xf32>
}
// CHECK: ascvf2.cast <noround> %{{.+}} : vector<2x4xf16> to vector<2x4xf32>
// CHECK: return %{{.+}} : vector<2x4xf32>
