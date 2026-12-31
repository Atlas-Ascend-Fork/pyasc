// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: te-opt %s -verify-diagnostics

func.func @cross_resource_join(
    %ingress: !te.async_token<MTE2>,
    %load: !te.async_token<MTE1>) {
  // expected-error @+1 {{'te.join' op requires all inputs to use the same resource}}
  %joined = te.join(%ingress, %load)
      : (!te.async_token<MTE2>, !te.async_token<MTE1>) -> !te.async_token<MTE2>
  te.wait(%joined) : (!te.async_token<MTE2>) -> ()
  return
}
