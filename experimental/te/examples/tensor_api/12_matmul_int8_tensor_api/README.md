# 12 — INT8 Matmul

This sample is the quantized-inference GEMM primitive: INT8 inputs with a
widening INT32 accumulator, the standard quantized-linear building block. The
dav-3510 mmad route table includes the `(i32, i8, i8, i32)` combination, and
the result `C = A @ B` is exact integer arithmetic.

The i8 fractal atom packs C0 = 32 elements per 32-byte fractal column, folded
into the layouts at construction time. Because the elements are one byte wide,
the L1 buffer offsets are computed without the factor of two used by the f16
samples, and `make_l0c_layout(..., dtype="i32")` describes the widening
accumulator. The `CopyL0C2GM` drain runs `i32 <- i32` with no narrowing
conversion.

Tile extents are 16×32×32: i8 fractal C0 is 32, so K and N stay multiples of
32, while M = 16 is the smallest cube row the dav-3510 CPU simulator can
finish.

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
python experimental/te/examples/tensor_api/12_matmul_int8_tensor_api/matmul_int8_tensor_api.py -r Model
```

On success the sample prints `Sample matmul_int8_tensor_api run success.` after
checking the result against the NumPy reference `int32(A) @ int32(B)` with an
exact-equality assertion: integer numerics are exact, so any dropped
accumulation step or misaligned fractal shows up as a mismatch.
