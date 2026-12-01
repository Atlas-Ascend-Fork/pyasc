<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# Cube / Vector Composition Through GM

This example computes `output = (A @ B + bias) * scale` with two ordered
kernels on one stream. An AIC kernel multiplies f16 32 by 32 inputs and writes
an f32 result to GM. An AIV kernel loads that intermediate into its own UB,
applies `te.add` and `te.mul`, and writes the final result to GM.

Each kernel owns its local storage and intra-core events. The GM intermediate
and stream ordering make the cross-kernel dependency explicit. The arithmetic
uses identical dense DN views over the row-major DMA storage, also checking
that a shared dense permutation has the expected elementwise behavior.

The inputs use seed 22 and exactly representable values. Both the intermediate
product and final output are compared elementwise with NumPy. Example 27 uses
the same inputs for its first tile, allowing a functional comparison with the
on-chip MIX handoff.

Run in the `pyasc` conda environment after initializing CANN:

```sh
python experimental/te/examples/tensor_api/26_cube_vector_gm_baseline/cube_vector_gm_baseline.py
```

The script selects the Model backend and `Ascend950PR_9599`. This is a
correctness reference, not a hardware performance benchmark.
