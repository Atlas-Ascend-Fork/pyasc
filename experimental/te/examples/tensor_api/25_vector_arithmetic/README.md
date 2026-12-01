<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# Whole-Tile Vector Arithmetic

This example uses the whole-tile arithmetic set in dav-3510 AIV kernels: `te.add`,
`te.mul`, `te.sub`, `te.div`, `te.max`, and `te.min`, each `(dst, lhs, rhs)`.

Two kernels run per dtype. `vector_arithmetic_matrix` covers the tail and alias
matrix for `add`/`mul`: eight logical lengths, two operations, and four alias
configurations, 64 cases. `vector_arithmetic_operations` covers the remaining
four operations over two lengths and two alias shapes, 16 cases. The two dtypes
provide 160 cases in total.

The logical lengths in the first kernel are 1, 63, 64, 65, 127, 128, 129, and
513. These cover partial registers, the f32 and f16 register boundaries, and
multiple registers. The destination is separate, identical to the left input,
identical to the right input, or identical to both inputs. Finite random inputs
are compared elementwise with NumPy. The check also covers unchanged UB padding
copied to GM and untouched GM guard elements.

The second kernel uses lengths 65 (a partial register) and 128 (a whole f32/f16
register pair), and only the `separate` and `both` aliases. `lhs` and `rhs` only
select which slot the destination reuses, and the arithmetic is elementwise, so
they add nothing an operation can fail independently of `add`/`mul`.

Addition, subtraction, multiplication, maximum, and minimum are compared
bit-for-bit. Division is compared within one ULP of the correctly rounded
result, because the device's f32 division is not correctly rounded.

DMA views reserve whole 32-byte blocks. Arithmetic views describe only the
logical elements. Explicit MTE2-to-V and V-to-MTE3 events order the operations;
an MTE3-to-MTE2 event permits safe buffer reuse between cases. GM slices are
used for copies, while arithmetic operands are direct local UB views.

Run in the `pyasc` conda environment after initializing CANN:

```sh
python experimental/te/examples/tensor_api/25_vector_arithmetic/vector_arithmetic.py --dtype all
```

Use `--dtype f16` or `--dtype f32` for one specialization, and `--json path`
to save per-case results. The Model backend selects `Ascend950PR_9599`.
The test does not establish special-value floating-point behavior or hardware
performance.
