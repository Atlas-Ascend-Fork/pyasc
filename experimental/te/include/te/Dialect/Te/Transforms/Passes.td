/*
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TE_PASSES_TD
#define TE_PASSES_TD

include "mlir/Pass/PassBase.td"

def TeFoldFrameLayout : Pass<"te-fold-frame-layout", "ModuleOp"> {
  let summary = "Materialize concrete shape/stride into te.make_frame_layout result types";
  let description = [{
    For each te.make_frame_layout whose dims are arith constants, rewrite the op
    to the same op but with its result te.layout type carrying the concrete
    shape/stride computed by the ported layout.py _build_*_layout fractal
    formulas. Non-constant dims are left untouched (dynamic-shape extension).
  }];
  let constructor = "mlir::te::createTeFoldFrameLayoutPass()";
  let dependentDialects = ["arith::ArithDialect"];
}

def TeMaterializeLayout : Pass<"te-materialize-layout", "ModuleOp"> {
  let summary = "Lower layout-algebra ops to materialized te.make_layout";
  let description = [{
    Replace each layout-algebra op (te.composition / logical_divide / coalesce /
    complement / blocked_product) with te.make_shape + te.make_stride +
    te.make_layout carrying the concrete shape/stride already folded into the op's
    InferType-derived result type. The materialized te.layout's pattern is
    reverse-classified back to NZ/ZN/L0C (classifyFractalPattern) when its
    structural signature matches a fractal, so the downstream te-to-emitasc
    (materialize-layout=false) path can emit MakeFrameLayout<NZ>. Idempotent: a
    module with no algebra ops is unchanged.
  }];
  let constructor = "mlir::te::createTeMaterializeLayoutPass()";
}

def TeRemoveRedundantSync : Pass<"te-remove-redundant-sync", "ModuleOp"> {
  let summary = "Remove block-local waits subsumed by a later or earlier fence";
  let description = [{
    Conservatively remove redundant native pipeline waits. The pass only looks
    through arith/emitc constants in one basic block. A PIPE_ALL fence subsumes
    an adjacent pipe wait or resource-wide token wait on either side, and two
    adjacent sync_pipe calls for the same pipeline are deduplicated. Any other
    operation breaks the proof and is left untouched.
  }];
  let constructor = "mlir::te::createTeRemoveRedundantSyncPass()";
}

def TeScheduleBuffers : Pass<"te-schedule-buffers", "ModuleOp"> {
  let summary = "Infer local buffer lifetimes and issue cross-pipeline events from TE effects";
  let constructor = "mlir::te::createTeScheduleBuffersPass()";
  let dependentDialects = ["arith::ArithDialect", "emitasc::EmitAscDialect", "emitc::EmitCDialect"];
  let options = [
    Option<"target", "target", "std::string", "\"\"", "Require an explicit 3510 target">,
    Option<"serial", "serial", "bool", "false", "Fence every action for the serial control">,
    Option<"sink", "sink", "bool", "false", "Wait at the first conflicting access">,
    Option<"reuse", "reuse", "bool", "false", "Reuse unmodified local fills and lift invariant loads">,
    Option<"pair", "pair", "bool", "false", "Try pairing two independent UB jobs in a counted loop">,
    Option<"prefetch", "prefetch", "bool", "false", "Interleave independent transfers with computation">,
    Option<"handoff", "handoff", "bool", "false", "Narrow MIX ownership to first and last overlapping accesses">,
    Option<"ringPages", "ring-pages", "int", "0", "Capacity of the split publication ring">,
    Option<"shareFirst", "share-first", "bool", "false", "Share the first contraction RHS between adjacent jobs">,
    Option<"shareSecond", "share-second", "bool", "false", "Share the second contraction RHS between adjacent jobs">,
    Option<"noalias", "noalias", "bool", "false", "Caller guarantees distinct GM arguments do not overlap">
  ];
}

def TeToEmitAsc : Pass<"te-to-emitasc", "ModuleOp"> {
  let summary = "Lower structured te.* to emitasc.call_opaque";
  let description = [{
    Lower the structured te dialect to emitasc.call_opaque: template arguments
    are carried structurally (emitasc.call_opaque template_args, no hand-built
    `<...>` callee strings) and result values keep their te types (self
    describing, no `!emitc.opaque<"auto">`). Frame layouts are materialized into
    concrete MakeShape/MakeStride (materialize-layout=true) or kept as
    MakeFrameLayout + template_args (materialize-layout=false).

    te.copy / te.mmad callees and template arguments come from the route table in
    include/te/Dialect/Te/IR/TeRoutes.td. A combination with no row there is an
    error; the pass has no fallback path.
  }];
  let constructor = "mlir::te::createTeToEmitAscPass()";
  // emitc is here because normalizeTemplateArgs builds emitc::OpaqueAttr for
  // every structured template argument. Without the declaration the attribute
  // is created without emitc loaded and MLIR aborts with "storage uniquer isn't
  // initialized" - which is what te-opt did, since it registers dialects
  // without loading them. The Python path loads every dialect up front, so it
  // never saw this.
  let dependentDialects = [
    "emitasc::EmitAscDialect", "emitc::EmitCDialect", "arith::ArithDialect", "func::FuncDialect",
  ];
  let options = [
    Option<"materializeLayout", "materialize-layout", "bool", "true",
           "Materialize frame layout into MakeShape/MakeStride (false: emit "
           "MakeFrameLayout + structured template_args)">,
    Option<"target", "target", "std::string", /*default=*/"\"\"",
           "__NPU_ARCH__ id being compiled for (e.g. 3510). Selects the "
           "target-gated rows of the route table; empty means unknown, which "
           "applies every rule">,
  ];
}


def TeLowerMixed : Pass<"te-lower-mixed", "ModuleOp"> {
  let summary = "Validate and lower bounded Cube/Vector participant regions";
  let constructor = "mlir::te::createTeLowerMixedPass()";
  let dependentDialects = ["ascendc::AscendCDialect", "emitasc::EmitAscDialect", "scf::SCFDialect", "arith::ArithDialect", "emitc::EmitCDialect"];
  let options = [Option<"target", "target", "std::string", "\"\"",
                        "Explicit NPU architecture; bounded MIX requires 3510">];
}

#endif // TE_PASSES_TD
