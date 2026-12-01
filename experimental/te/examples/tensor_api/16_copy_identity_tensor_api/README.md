# 16 — Whole-Tile Identity Copy

This sample is the small-data migration of FlyDSL `examples/02-tiledCopy.py` and
CuTe `cute.copy` **without** thread-value partitioning. A 16 x 16 f16 tile is
copied `GM → UB → UB → GM` using `CopyGM2UB` / `CopyUB2UB` / `CopyUB2GM`.

FlyDSL's `TiledCopy`, `get_slice(tid)`, `partition_S` / `partition_D`, and
predicated 128-bit register copies are intentionally not reproduced: Ascend
Tensor API moves whole tiles. The host prelude still uses the new CuTe / FlyDSL
layout helpers (`make_ordered_layout`, `make_identity_layout`, `idx2crd`).

CuTe `elementwise_apply` and FlyDSL `01-vectorAdd` compute (`thr_rA.load() +
thr_rB.load()`) are **not** migrated: te has no register-fragment elementwise
op, and mixing language `Add` with Te tensors is still deferred.

## Running

```bash
export LLVM_INSTALL_PREFIX=/path/to/llvm-19.1.7
export ASCEND_HOME_PATH=/usr/local/Ascend/cann
ARCH=$(uname -m)
export LD_LIBRARY_PATH=$LLVM_INSTALL_PREFIX/lib:$ASCEND_HOME_PATH/$ARCH-linux/simulator/dav_3510/lib:$ASCEND_HOME_PATH/$ARCH-linux/lib64:$ASCEND_HOME_PATH/runtime/lib64:$ASCEND_HOME_PATH/fwkacllib/lib64:$LD_LIBRARY_PATH
python experimental/te/examples/tensor_api/16_copy_identity_tensor_api/copy_identity_tensor_api.py -r Model
```

On success the sample prints `Sample copy_identity_tensor_api run success.`
