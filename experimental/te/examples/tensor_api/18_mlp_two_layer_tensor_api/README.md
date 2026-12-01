# 18 — Two-Layer MLP Network

A CPU-simulation-sized whole-network sample: `y = relu(x @ w1) @ w2` on 16 x 16
f16 tiles. Layer 1 is a Cube GEMM whose fixpipe applies ReLU while writing the
hidden activation to GM. Layer 2 is a second Cube GEMM launched as its own
`@asc.jit` kernel. The two launches are the Tensor API counterpart of a tiny
feed-forward network, not a single fused operator.

Tile size stays at 16 so dav-3510 CPU simulation can finish a numeric check
against NumPy.

## Running

```bash
export LLVM_INSTALL_PREFIX=/path/to/llvm-19.1.7
export ASCEND_HOME_PATH=/usr/local/Ascend/cann
ARCH=$(uname -m)
export LD_LIBRARY_PATH=$LLVM_INSTALL_PREFIX/lib:$ASCEND_HOME_PATH/$ARCH-linux/simulator/dav_3510/lib:$ASCEND_HOME_PATH/$ARCH-linux/lib64:$ASCEND_HOME_PATH/runtime/lib64:$ASCEND_HOME_PATH/fwkacllib/lib64:$LD_LIBRARY_PATH
unset PYASC_DRY_RUN
python experimental/te/examples/tensor_api/18_mlp_two_layer_tensor_api/mlp_two_layer_tensor_api.py -r Model
```

On success the sample prints `Sample mlp_two_layer_tensor_api run success.`
