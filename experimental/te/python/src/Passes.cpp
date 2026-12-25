/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "te/Dialect/Te/Transforms/Passes.h"

#include "mlir/Pass/PassManager.h"

#include <pybind11/pybind11.h>

#include "InitFuncDef.h"

#define DEFINE_ADD_PASS(NAME, CONSTRUCTOR) m.def(NAME, [](PassManager& pm) { pm.addPass(CONSTRUCTOR()); })

namespace py = pybind11;
using namespace mlir;

namespace mlir {
namespace te_ext {

void initPassesModule(py::module&& m)
{
    using namespace te;
    registertePasses();
    DEFINE_ADD_PASS("add_te_fold_frame_layout", createTeFoldFrameLayoutPass);
    DEFINE_ADD_PASS("add_te_materialize_layout", createTeMaterializeLayoutPass);
    DEFINE_ADD_PASS("add_te_lower_mixed", createTeLowerMixedPass);
    DEFINE_ADD_PASS("add_te_remove_redundant_sync", createTeRemoveRedundantSyncPass);
    DEFINE_ADD_PASS("add_te_schedule_buffers", createTeScheduleBuffersPass);
    DEFINE_ADD_PASS("add_te_to_emitasc", createTeToEmitAscPass);
}

} // namespace te_ext
} // namespace mlir

#undef DEFINE_ADD_PASS
