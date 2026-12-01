# 13 — Static and Dynamic Shapes

This sample shows how the Tensor API handles static and dynamic extents. On the
host, a Python `int` is a compile-time static value, while `te.dyn`,
`te.mark_layout_dynamic` and `te.mark_compact_shape_dynamic` describe `?`
placeholders with optional divisibility constraints. Inside `@asc.jit`, a
kernel argument annotated `int` is a runtime i32, so one compilation can be
launched with different extents.

The numeric kernel is a single-tile f16 GEMM. Its GM, NZ/ZN/L0C layouts and
`MmadParams(m, n, k)` all use runtime dimensions. The native Tensor API accepts
ordinary integer values for these dimensions; only the inner hardware fractal
sizes remain static. `te.dyn` describes a host-side placeholder and cannot
appear inside a kernel.

The launcher accepts dimensions from 1 to 32 and checks the input/output
shapes. Local memory offsets reserve enough space for the maximum padded tile;
runtime dimensions do not imply dynamic device allocation. Native matrix
parameters allow dimensions in [0, 4095], with zero meaning no operation, but
this particular kernel deliberately implements a smaller positive domain.

The Model check runs `(m, n, k)` = `(16, 16, 16)`, `(16, 32, 16)`,
`(32, 16, 32)`, and `(17, 19, 23)`. It verifies all outputs against NumPy and
asserts that all four launches share one compiled specialization. This checks
correctness and cache reuse, not hardware throughput.

The kernel uses native `te.lock_guard(te.mutex(pipe, 0))` scopes to hand its
working set from MTE2 to MTE1 to M to FIX. It emits no `PIPE_ALL` handoff.

Compile-time specialization (`te.Constexpr`) and implicit tensor arguments
(`te.from_dlpack`, `te.GlobalTensor`) are covered by the next sample,
`14_constexpr_tensor_args`.

## Running

The sample runs on the dav_3510 simulator (Model backend), which models the
Ascend950PR SoC, so no NPU hardware is required. The simulator libraries and
the MLIR bindings must be on `LD_LIBRARY_PATH` before the Python interpreter
starts (`$(uname -m)` is `x86_64` or `aarch64`):

```bash
export LLVM_INSTALL_PREFIX=/path/to/llvm-19.1.7
export ASCEND_HOME_PATH=/usr/local/Ascend/cann
ARCH=$(uname -m)
export LD_LIBRARY_PATH=$LLVM_INSTALL_PREFIX/lib:$ASCEND_HOME_PATH/$ARCH-linux/simulator/dav_3510/lib:$ASCEND_HOME_PATH/$ARCH-linux/lib64:$ASCEND_HOME_PATH/runtime/lib64:$ASCEND_HOME_PATH/fwkacllib/lib64:$LD_LIBRARY_PATH
python experimental/te/examples/tensor_api/13_dynamic_shape_tensor_api/dynamic_shape_tensor_api.py -r Model
```

On success the sample prints `Sample dynamic_shape_tensor_api run success.`
after the host-side layout assertions and all four NumPy GEMM checks.
