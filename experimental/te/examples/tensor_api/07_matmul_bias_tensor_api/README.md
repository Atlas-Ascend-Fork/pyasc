# 07 — Matmul with Bias

This sample extends `06_matmul_tensor_api` with two additional Tensor API
surfaces: the bias overload of `te.mmad` and the GM L2 cache hint
`set_l2_cache_hint`. The result is `C = A @ B + bias`, with the bias broadcast
across the M rows.

The bias is a length-N vector staged from GM to L1 and on to the BiasTable
(`data_copy_from_l1` via the `CopyL12BT` route), and is added to the
accumulator on the single accumulating step (`cmatrixInitVal=True`).
`set_l2_cache_hint(te.CacheMode.PERSISTENT)` is a performance hint only and
does not change the numeric result. Tile extents are 16×16×16 so dav-3510
CPU simulation can finish.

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
python experimental/te/examples/tensor_api/07_matmul_bias_tensor_api/matmul_bias_tensor_api.py -r Model
```

On success the sample prints `Sample matmul_bias_tensor_api run success.` after
checking the result against the NumPy reference `A @ B + bias`.
