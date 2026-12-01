# 20 — L0C Drain Reference and Negative Handoff Example

The 06–12 GEMMs drain L0C with `CopyL0C2GM`. This sample keeps a 16×16 GEMM
whose numerical writeback is that same L0C → GM `fixpipe`. The historical
directory name does not imply a numerically validated L0C-to-UB transfer.
The bare `CopyL0C2UB` companion is rejected because it lacks an associated
AIV participant and handoff protocol. The `CopyL0C2L1` companion remains
compilation coverage only. Tutorial 27 implements and numerically checks
the supported MIX L0C-to-UB-to-Vector path. These are separate kernels,
not multiple drains of one live accumulator.

## Running

```bash
export LLVM_INSTALL_PREFIX=/path/to/llvm-19.1.7
export ASCEND_HOME_PATH=/usr/local/Ascend/cann
ARCH=$(uname -m)
export LD_LIBRARY_PATH=$LLVM_INSTALL_PREFIX/lib:$ASCEND_HOME_PATH/$ARCH-linux/simulator/dav_3510/lib:$ASCEND_HOME_PATH/$ARCH-linux/lib64:$ASCEND_HOME_PATH/runtime/lib64:$ASCEND_HOME_PATH/fwkacllib/lib64:$LD_LIBRARY_PATH
python experimental/te/examples/tensor_api/20_l0c_to_ub_tensor_api/l0c_to_ub_tensor_api.py -r Model
```

On success the sample prints `Sample l0c_to_ub_tensor_api run success.`
