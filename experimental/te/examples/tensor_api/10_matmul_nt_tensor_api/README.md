# 10 — NT Matmul (B Stored Transposed)

This sample covers the layout convention where the B operand is stored as an
`(N, K)` row-major tensor — exactly how `torch.nn.Linear` keeps its weight —
instead of `(K, N)`. It computes `C = A @ B^T` with f16 row-major operands.

`te.make_dn_ext_layout(K, N)` gives the `(N, K)` row-major storage a
column-major (DN_EXT) view: element `(k, n)` lives at offset `k + n * K` either
way. The `CopyGM2L1` `ZN <- DN_EXT` route then performs the DN to ZN fractal
transpose on the fly during the GM to L1 copy. The L1/L0B side of the kernel is
identical to the NN matmul, because all transposition is absorbed by the
format-converting copy.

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
python experimental/te/examples/tensor_api/10_matmul_nt_tensor_api/matmul_nt_tensor_api.py -r Model
```

On success the sample prints `Sample matmul_nt_tensor_api run success.` after
checking the result against the NumPy reference `A @ B.T`. A wrong fractal
transpose (for example treating the storage as `(K, N)` row-major) produces a
permuted result and fails the check.
