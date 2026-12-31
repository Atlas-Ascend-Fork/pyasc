# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

add_mlir_dialect_library(MLIRTeTransforms
  FoldFrameLayout.cpp
  MaterializeLayout.cpp
  RemoveRedundantSync.cpp
  ScheduleBuffers.cpp
  TilePipeline.cpp
  TeToEmitAsc.cpp
  TeMixed.cpp

  ADDITIONAL_HEADER_DIRS
  ${TE_EXTENSION_INCLUDE_DIR}/te/Dialect/Te

  DEPENDS
  MLIRTePassIncGen

  LINK_LIBS PUBLIC
  MLIRAsc
  MLIRSCFDialect
  MLIRArithDialect
  MLIRFuncDialect
  MLIRIR
  MLIRPass
  MLIRTransformUtils
  MLIRTe
  MLIRTeUtils
  MLIREmitAsc
)
