# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

set(LLVM_TARGET_DEFINITIONS Dialect.td)
mlir_tablegen(AscBufDialect.h.inc -gen-dialect-decls -dialect=ascbuf)
mlir_tablegen(AscBufDialect.cpp.inc -gen-dialect-defs -dialect=ascbuf)

set(LLVM_TARGET_DEFINITIONS Ops.td)
mlir_tablegen(AscBufOps.h.inc -gen-op-decls)
mlir_tablegen(AscBufOps.cpp.inc -gen-op-defs)

set(LLVM_TARGET_DEFINITIONS Types.td)
mlir_tablegen(AscBufTypes.h.inc -gen-typedef-decls -dialect=ascbuf -typedefs-dialect=ascbuf)
mlir_tablegen(AscBufTypes.cpp.inc -gen-typedef-defs -dialect=ascbuf -typedefs-dialect=ascbuf)

set(LLVM_TARGET_DEFINITIONS Attributes.td)
mlir_tablegen(AscBufAttributes.h.inc -gen-attrdef-decls -attrdefs-dialect=ascbuf)
mlir_tablegen(AscBufAttributes.cpp.inc -gen-attrdef-defs -attrdefs-dialect=ascbuf)
mlir_tablegen(AscBufEnums.h.inc -gen-enum-decls)
mlir_tablegen(AscBufEnums.cpp.inc -gen-enum-defs)

set(LLVM_TARGET_DEFINITIONS Interfaces.td)
mlir_tablegen(AscBufOpInterfaces.h.inc -gen-op-interface-decls)
mlir_tablegen(AscBufOpInterfaces.cpp.inc -gen-op-interface-defs)

add_public_tablegen_target(AscBufDialectIncGen)

add_mlir_doc(Doc AscBuf Dialects/ -gen-dialect-doc -dialect ascbuf)
