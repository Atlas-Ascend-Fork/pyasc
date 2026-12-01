# 09 — Two-Stage Pipelined Matmul

This sample computes `C = A @ B` with f16 operands over four K tiles.
Two NZ buffers per operand allow the next GM tile to be staged independently
of cube work. Native `te.mutex` scopes protect the resources:

| Resource | Mutex ID | Pipelines |
| --- | --- | --- |
| L1 stage 0 | 0 | MTE2 writes, MTE1 reads |
| L1 stage 1 | 1 | MTE2 writes, MTE1 reads |
| L0 operands | 2 | MTE1 writes, M reads |
| L0C accumulator | 3 | M writes, FIX reads |

Every producer locks before issuing work and unlocks afterwards. Its consumer
uses the same ID on its own pipeline. Different resources have separate IDs,
so refilling L1 does not insert a global barrier before independent cube work.
The generated kernel has no `PIPE_ALL` wait. This is a scheduling mechanism;
actual overlap and throughput still need measurement on the target NPU.

The traced K loop contains a static `(0, 1)` loop to select the two stages.
The final pair is peeled to avoid refilling beyond the input matrices. Tile
extents are 16×64×16 with a 16-wide K step to keep Model validation practical.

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
python experimental/te/examples/tensor_api/09_matmul_pipeline_tensor_api/matmul_pipeline_tensor_api.py -r Model
```

On success the sample prints `Sample matmul_pipeline_tensor_api run success.`
after checking the result against the NumPy reference `A @ B`. A
synchronization bug in the pipeline (racy stage refill, dropped accumulation
step, wrong resource id) corrupts the result and fails the check, which makes this
sample a reliability exercise of the copy/mmad lowering under realistic
scheduling.
