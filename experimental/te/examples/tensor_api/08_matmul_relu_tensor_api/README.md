# 08 — Matmul with a Fused ReLU Epilogue

This sample mirrors the canonical dense-GEMM-with-epilogue shape: a tiled GEMM
mainloop followed by an activation fused into the output data movement, so the
epilogue never round-trips through GM. It computes `C = relu(A @ B)` with f16
operands.

Over `06_matmul_tensor_api` it exercises four additional surfaces:
`te.data_copy_gm2l1` (GM to L1 with ND_EXT to NZ format conversion),
`te.load_data` (L1 to L0A/L0B, with the atom and transpose flag inferred from
the NZ/ZN fractal patterns), `te.fixpipe(..., trait=FixpipeTrait(enable_relu=True))`
(the ReLU is fused into the fixpipe unit), and the CuTe-style slice sugar
`t[m0:m1, k0:k1]`.

Tile extents are 16×16×16 so dav-3510 CPU simulation can finish. The same
kernel skeleton scales to multi-core panels on hardware.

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
python experimental/te/examples/tensor_api/08_matmul_relu_tensor_api/matmul_relu_tensor_api.py -r Model
```

On success the sample prints `Sample matmul_relu_tensor_api run success.` after
checking the result against the NumPy reference `np.maximum(A @ B, 0)`. The
inputs are drawn from `[-10, 10)`, so the golden matmul contains negative
values and the fused ReLU is genuinely exercised.
