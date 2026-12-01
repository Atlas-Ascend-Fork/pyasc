# 06 — Static Matmul with the Tensor API

This is the minimal end-to-end GEMM written with `asc.experimental.te`, and the
skeleton every later sample in this series builds on. It computes `C = A @ B`
with f16 operands on the cube unit: GM tensors are described with
`make_nd_ext_layout`, the on-chip fractal layouts with `make_nz_layout` /
`make_zn_layout` / `make_l0c_layout`, data reaches L1 with
`te.copy(te.make_copy(te.CopyGM2L1()), ...)`, L0A/L0B with `te.load_data`, the
accumulation runs as `te.mmad` on L0C, and the result is drained to GM with
`te.fixpipe`.

The kernel is compiled with `@asc.jit`, which traces the function into
structured `te.*` IR and lowers it in-process to Ascend C. Tile extents are
16×16×16 so dav-3510 CPU simulation can finish; the same skeleton scales to
larger cubes on hardware.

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
python experimental/te/examples/tensor_api/06_matmul_tensor_api/matmul_tensor_api.py -r Model
```

On success the sample prints `Sample matmul_tensor_api run success.` after
checking the result against a NumPy reference.
