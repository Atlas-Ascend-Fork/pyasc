# 22 — Advanced Copy / Join / Wait Tokens

Ordinary `te.copy` returns `None`. `te.advanced.copy` returns a pipe-scoped
token; `join` merges same-resource tokens and `wait` lowers to the native
Tensor API `asc::te::sync_pipe`. This 16×16 GEMM prefetches A and B with two
advanced GM→L1 copies and waits on the joined token. The cube handshake is
still the same `MTE2_MTE1` / `M_FIX` `set_flag` / `wait_flag` pair as sample
06: tokens name the async copies, they do not replace those events, and the
waits lower to native `asc::te::sync_pipe` fences.

## Running

```bash
export LLVM_INSTALL_PREFIX=/path/to/llvm-19.1.7
export ASCEND_HOME_PATH=/usr/local/Ascend/cann
ARCH=$(uname -m)
export LD_LIBRARY_PATH=$LLVM_INSTALL_PREFIX/lib:$ASCEND_HOME_PATH/$ARCH-linux/simulator/dav_3510/lib:$ASCEND_HOME_PATH/$ARCH-linux/lib64:$ASCEND_HOME_PATH/runtime/lib64:$ASCEND_HOME_PATH/fwkacllib/lib64:$LD_LIBRARY_PATH
python experimental/te/examples/tensor_api/22_advanced_tokens_tensor_api/advanced_tokens_tensor_api.py -r Model
```

On success the sample prints `Sample advanced_tokens_tensor_api run success.`
