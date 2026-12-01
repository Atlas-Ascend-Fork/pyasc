# 14 — Constexpr, Nested Dynamic int_tuple, and Implicit Tensors

This sample covers the three kernel-argument features that follow static and
dynamic extents. `te.Constexpr` specializes the compilation: the value folds at
trace time, and changing it recompiles the kernel. A nested dynamic
`!te.int_tuple` keeps the hierarchical mode grouping when a runtime i32 is a
leaf, as in `te.make_layout(((rows, 2), 16))`. `te.from_dlpack` and a
`te.GlobalTensor` annotation bind a host NumPy array or `torch.Tensor` directly
as a GM tensor, so the kernel body receives an already-built Te tensor.

The numeric kernel is a 16 x 16 x 16 f16 GEMM whose GM operands arrive as
implicit tensors and whose on-chip tile size is a `Constexpr`. The
`nested_dynamic_view` function in the same file shows a hierarchical runtime
shape together with a routed ND_EXT copy.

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
python experimental/te/examples/tensor_api/14_constexpr_tensor_args/constexpr_tensor_args.py -r Model
```

On success the sample prints `Sample constexpr_tensor_args run success.` after
checking the result against a NumPy reference.
