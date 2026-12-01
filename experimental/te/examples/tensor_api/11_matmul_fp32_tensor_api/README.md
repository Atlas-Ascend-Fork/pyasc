# 11 — FP32 Matmul

This sample is the single-precision member of the series, the counterpart of a
classic SGEMM: the dav-3510 mmad route table includes the all-float32
combination, so the whole GEMM `C = A @ B` runs in f32.

The f32 fractal atom packs C0 = 8 elements per 32-byte fractal column (f16 uses
16), which is folded into the layouts at construction time, and the 4-byte
elements scale every byte offset in the kernel. The `CopyL0C2GM` drain runs
`f32 <- f32` with no down-conversion. Tile extents are chosen so the f32
working set fits L0A/L0B (32 KB each) and L0C (64 KB).

Tile extents are 16×16×16 (multiples of the f32 C0 = 8) so dav-3510 CPU
simulation can finish. The same kernel skeleton scales to multi-core panels
on hardware.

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
python experimental/te/examples/tensor_api/11_matmul_fp32_tensor_api/matmul_fp32_tensor_api.py -r Model
```

On success the sample prints `Sample matmul_fp32_tensor_api run success.` after
checking the result against the NumPy float32 reference `A @ B`. The inputs are
small integers, so the accumulation is exact in single precision.
