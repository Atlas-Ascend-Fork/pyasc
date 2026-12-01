# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

add_mlir_dialect_library(MLIRTe
  Attributes.cpp
  Dialect.cpp
  Ops.cpp
  Types.cpp
  # Layout algebra (header under Dialect/Te/Utils/) compiles into the IR library:
  # it both uses te::LayoutAttr and is called by the algebra ops' folding
  # InferType in Ops.cpp, so co-locating it here avoids an MLIRTe<->MLIRTeUtils
  # link cycle.
  LayoutAlgebra.cpp
  # The copy / mmad route table generated from TeRoutes.td. Op verifiers and
  # te-to-emitasc both query it, so it lives with the IR rather than in Utils.
  TeRouteTable.cpp

ADDITIONAL_HEADER_DIRS
  ${TE_EXTENSION_INCLUDE_DIR}/te/Dialect/Te/IR

DEPENDS
  MLIRTeIncGen
  MLIRTeRoutesIncGen

LINK_LIBS PUBLIC
  MLIRArithDialect
  MLIRIR
  MLIRSupport
  MLIRInferTypeOpInterface
)
