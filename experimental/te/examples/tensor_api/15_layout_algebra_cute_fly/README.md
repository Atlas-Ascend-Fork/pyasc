# 15 — CuTe / FlyDSL Layout Algebra (Small Tile)

This sample migrates the *layout* half of FlyDSL `examples/notebooks/04_layout.ipynb`
and the thread/value layouts from `examples/01-vectorAdd.py` onto
`asc.experimental.te`. It does **not** take `TiledCopy` / register fragments /
predicated thread copies: those stay out of scope for the whole-tile Cube /
Vector model.

Host checks cover:

- `make_layout` / `size` / `crd2idx` / `idx2crd`
- `make_identity_layout` (left-major, first mode fastest)
- `make_ordered_layout` (outermost-to-innermost `order`)
- `flatten` / `recast_layout` / `filter` / `right_inverse`
- `logical_product` as the unzipped partner of `blocked_product`

The numeric kernel is a **16 x 16 x 16** f16 GEMM so dav-3510 simulation stays
short. CuTe `dense_gemm.py` jobs with `mnkl 8192,8192,8192` and FlyDSL
preshuffle GEMM are deliberately not migrated.

## Running

```bash
export LLVM_INSTALL_PREFIX=/path/to/llvm-19.1.7
export ASCEND_HOME_PATH=/usr/local/Ascend/cann
ARCH=$(uname -m)
export LD_LIBRARY_PATH=$LLVM_INSTALL_PREFIX/lib:$ASCEND_HOME_PATH/$ARCH-linux/simulator/dav_3510/lib:$ASCEND_HOME_PATH/$ARCH-linux/lib64:$ASCEND_HOME_PATH/runtime/lib64:$ASCEND_HOME_PATH/fwkacllib/lib64:$LD_LIBRARY_PATH
python experimental/te/examples/tensor_api/15_layout_algebra_cute_fly/layout_algebra_cute_fly.py -r Model
```

On success the sample prints `Sample layout_algebra_cute_fly run success.`
