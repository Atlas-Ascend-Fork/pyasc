# 06 (algebra variant) — Matmul with the Layout Algebra

This sample runs the same GEMM as `06_matmul_tensor_api`, but the five
NZ/ZN/L0C fractal layouts are expressed with the core layout algebra —
`te.blocked_product` over block/grid base layouts — instead of the
`make_nz_layout` / `make_zn_layout` / `make_l0c_layout` builders. The layout
trait (dtype and C0) is inherited through the algebra, and everything else in
the kernel (tensors, slices, copies, mmad, the K loop, the flags) is unchanged.

During compilation the `te-materialize-layout` pass folds the algebra ops into
materialized, re-tagged fractal layouts, so the emitted Ascend C is the same
`make_frame_layout<...>` code as the builder-based kernel. The sample therefore
demonstrates that the host-side layout algebra is a compile-time convenience,
not a different runtime layout. Tile extents match `06` (16×16×16) so the
dav-3510 CPU simulator can finish.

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
python experimental/te/examples/tensor_api/06_matmul_algebra_tensor_api/matmul_algebra.py -r Model
```

On success the sample prints `Sample matmul_algebra run success.` after
checking the result against a NumPy reference.
