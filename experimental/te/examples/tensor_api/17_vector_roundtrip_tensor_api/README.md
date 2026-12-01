# 17 — GEMM + ReLU Operator

A 16 x 16 f16 Cube GEMM whose fixpipe applies ReLU while writing the result
back to GM: `y = relu(x @ w)`. This is the small-tile operator counterpart of
the two-layer MLP in `18_mlp_two_layer_tensor_api`.

Tile size stays at 16 so dav-3510 CPU simulation can finish a numeric check
against NumPy.

## Running

```bash
export LLVM_INSTALL_PREFIX=/path/to/llvm-19.1.7
export ASCEND_HOME_PATH=/usr/local/Ascend/cann
ARCH=$(uname -m)
export LD_LIBRARY_PATH=$LLVM_INSTALL_PREFIX/lib:$ASCEND_HOME_PATH/$ARCH-linux/simulator/dav_3510/lib:$ASCEND_HOME_PATH/$ARCH-linux/lib64:$ASCEND_HOME_PATH/runtime/lib64:$ASCEND_HOME_PATH/fwkacllib/lib64:$LD_LIBRARY_PATH
unset PYASC_DRY_RUN
python experimental/te/examples/tensor_api/17_vector_roundtrip_tensor_api/vector_roundtrip_tensor_api.py -r Model
```

On success the sample prints `Sample vector_roundtrip_tensor_api run success.`
