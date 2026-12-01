# 23 — BF16 Matmul

f16 / f32 / i8 already have tutorials. This sample is the remaining
dav-3510 cube dtype that does not need MX scale buffers: `C = A @ B` with
bf16 inputs, an f32 accumulator, and f32 writeback (`(f32, bf16, bf16, f32)`).
Tile 16×16×16 stays inside the dav-3510 CPU-simulation budget. Host inputs
are `te.GlobalTensor`; if numpy/PyTorch have no bf16, the sample stores the
bit pattern in `uint16` and pins the pointer dtype to bf16.

## Running

```bash
export LLVM_INSTALL_PREFIX=/path/to/llvm-19.1.7
export ASCEND_HOME_PATH=/usr/local/Ascend/cann
ARCH=$(uname -m)
export LD_LIBRARY_PATH=$LLVM_INSTALL_PREFIX/lib:$ASCEND_HOME_PATH/$ARCH-linux/simulator/dav_3510/lib:$ASCEND_HOME_PATH/$ARCH-linux/lib64:$ASCEND_HOME_PATH/runtime/lib64:$ASCEND_HOME_PATH/fwkacllib/lib64:$LD_LIBRARY_PATH
python experimental/te/examples/tensor_api/23_matmul_bf16_tensor_api/matmul_bf16_tensor_api.py -r Model
```

On success the sample prints `Sample matmul_bf16_tensor_api run success.`
Host inputs prefer `numpy.bfloat16` or PyTorch; without either, bf16 bits are
stored in `uint16` and the GM pointer is still `te.bf16`.
