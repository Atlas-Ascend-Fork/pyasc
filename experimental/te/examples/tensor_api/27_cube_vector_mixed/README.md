<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# Cube / Vector MIX handoff

`cube_vector_mixed.py` runs two dav-3510 / Ascend 950 Model examples in a
`MIX_AIC_1_2` kernel inferred from typed participant regions:

- Three f16 32×32 GEMMs accumulate into f32 L0C, split by rows into the two
  AIV UB buffers, then compute `(product + bias) * scale` and store to GM.
  The first tile uses exactly the inputs of example 26.
- Three dense f32 32×32 tiles move GM → AIC L1 → both AIV UBs → GM. This
  verifies a real cross-core L1 handoff and direct MTE3 consumption.

Each `te.advanced.cube_vector_tile()` stage has one `stage.cube()` region,
one final `stage.publish(ub, source)`, and one `stage.vector()` region that
executes on both AIVs. `stage.sub_block_id()` selects the consumer's GM row
offset. A stage owns distinct ready/release/acknowledgement flags (defaults
3/4/7, each in [0, 15]). Both AIVs remain in the protocol until the AIC has
received their releases and acknowledged them. This includes the final stage
before kernel exit. An outer uniform loop can safely reuse the same slot.

The first implementation accepts only f32 32×32 canonical L0C or row-major
L1 sources and f32 row-major 16×32 UB destinations. It rejects nested dynamic
control flow inside participant regions, mismatched execution domains,
unpaired publication, non-3510 targets, and MIX_AIC_1_1. It does not expose
arbitrary participant selection, pipelined double buffering, or cross-kernel
local-memory sharing. Intra-core pipeline dependencies remain explicit.

Run from an initialized CANN environment and the pyasc conda environment:

```sh
export LD_LIBRARY_PATH=/usr/local/Ascend/cann/tools/simulator/Ascend950PR_9599/lib:$LD_LIBRARY_PATH
python experimental/te/examples/tensor_api/27_cube_vector_mixed/cube_vector_mixed.py
```

Both results are compared elementwise with NumPy references. The sample is
a functional simulator check; it is not a hardware performance benchmark.
