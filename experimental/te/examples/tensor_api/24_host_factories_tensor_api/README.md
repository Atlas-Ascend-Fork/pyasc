# 24 — Host Destkit Factories

ZZ / NN / Scale* layouts, named host pointers (`make_gm_mem_ptr`,
`make_bias_mem_ptr`, `make_fixbuf_mem_ptr`, …), and `make_ptr` are supported
by asc-devkit but had no tutorial. The host prelude asserts those factories
and records that `make_single_batch_sub_tensor` is JIT-only. The numeric
kernel is a 16×16 AIV identity (`make_ptr` for GM and two UB buffers):
GM → UB source → UB destination → GM. The destination UB buffer is initialized
from a sentinel-filled output, so omitting the UB copy fails the numerical
check. This example makes no claim about L1-to-UB cross-core communication.

## Running

```bash
export LLVM_INSTALL_PREFIX=/path/to/llvm-19.1.7
export ASCEND_HOME_PATH=/usr/local/Ascend/cann
ARCH=$(uname -m)
export LD_LIBRARY_PATH=$LLVM_INSTALL_PREFIX/lib:$ASCEND_HOME_PATH/$ARCH-linux/simulator/dav_3510/lib:$ASCEND_HOME_PATH/$ARCH-linux/lib64:$ASCEND_HOME_PATH/runtime/lib64:$ASCEND_HOME_PATH/fwkacllib/lib64:$LD_LIBRARY_PATH
python experimental/te/examples/tensor_api/24_host_factories_tensor_api/host_factories_tensor_api.py -r Model
```

On success the sample prints `Sample host_factories_tensor_api run success.`
