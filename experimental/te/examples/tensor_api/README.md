# Tensor API Samples

This directory contains the runnable `asc.experimental.te` (Tensor API)
samples. The series builds one matmul kernel up feature by feature: static
GEMM first, then bias, a fused ReLU epilogue, software pipelining, a
transposed-B layout, FP32 and INT8 data types, dynamic shapes, and finally
compile-time and implicit kernel arguments. The samples are the Tensor API
counterpart of the CuTe DSL dense-GEMM tutorial series, running on the Ascend
cube unit.

Each sample is self-contained: one Python file plus its own README. Runnable
kernels are compiled with `@asc.jit`, traced into structured `te.*` IR, and
lowered in-process to Ascend C. Each sample checks its numerical output
against a NumPy reference; companion compile-only and negative kernels are
identified in the individual READMEs.

## Samples

- `06_matmul_tensor_api` — the minimal end-to-end GEMM and the skeleton every later sample reuses.
- `06_matmul_algebra_tensor_api` — the same GEMM with the fractal layouts expressed through the layout algebra.
- `07_matmul_bias_tensor_api` — adds the mmad bias overload and the GM L2 cache hint.
- `08_matmul_relu_tensor_api` — fuses a ReLU epilogue into the fixpipe writeback.
- `09_matmul_pipeline_tensor_api` — overlaps GM-to-L1 prefetch with cube compute using double-buffered stages.
- `10_matmul_nt_tensor_api` — B stored as `(N, K)` row-major, transposed on the fly by the GM-to-L1 copy.
- `11_matmul_fp32_tensor_api` — the full single-precision GEMM.
- `12_matmul_int8_tensor_api` — INT8 inputs with a widening INT32 accumulator.
- `13_dynamic_shape_tensor_api` — static versus dynamic extents, host `te.dyn`, runtime i32 kernel arguments.
- `14_constexpr_tensor_args` — `te.Constexpr`, nested dynamic int_tuple, and implicit tensor arguments.
- `15_layout_algebra_cute_fly` — FlyDSL notebook 04 / CuTe layout algebra (`idx2crd`, identity / ordered layout, `logical_product`, `filter`, `right_inverse`) plus a 16×16 GEMM.
- `16_copy_identity_tensor_api` — whole-tile GM→UB→GM identity copy (FlyDSL `02-tiledCopy` without TiledCopy). Large CuTe 8192³ GEMMs and FlyDSL vectorAdd compute are not migrated.
- `17_vector_roundtrip_tensor_api` — 16×16 Cube GEMM with a ReLU fixpipe epilogue (`y = relu(x @ w)`).
- `18_mlp_two_layer_tensor_api` — two-layer MLP `y = relu(x @ w1) @ w2` as two sequential 16×16 Cube kernels (a whole-network sample the dav-3510 CPU simulator can finish).
- `19_l1_ub_roundtrip_tensor_api` — observable GM → AIC L1 → two AIV UBs → GM handoff, using the MIX publication protocol.
- `20_l0c_to_ub_tensor_api` — 16×16 GEMM with numeric L0C → GM writeback; a companion `CopyL0C2L1` kernel is compile-only, and an unscoped `CopyL0C2UB` is rejected without a MIX handoff protocol.
- `21_print_tensor_api` — `te.print_tensor`, `te.print_layout`, `te.printf`, and callable `layout(i, j)` on an AIV identity copy; `te.if_` narrows the device prints to AIV0.
- `22_advanced_tokens_tensor_api` — `te.advanced.copy` / `join` / `wait` / `mmad` on a 16×16 GEMM (plus the usual cube pipe flags).
- `23_matmul_bf16_tensor_api` — bf16 inputs with an f32 accumulator.
- `24_host_factories_tensor_api` — ZZ / NN / Scale layouts, named host pointers, and `make_ptr` on an AIV identity copy.
- `25_vector_arithmetic` — f16/f32 `add`, `mul`, `sub`, `div`, `max`, and `min`, including tails, aliases, and padding (160 numerical cases).
- `26_cube_vector_gm_baseline` — GEMM followed by a Vector bias/scale epilogue, composed through GM with two ordered kernels.
- `27_cube_vector_mixed` — three GEMM epilogues and three L1 handoffs in a single-slot AIC/AIV MIX protocol.
- [28_buffer_schedule](28_buffer_schedule) — infer dependencies and vary the schedule without changing the row loop.
- [29_fused_pipeline](29_fused_pipeline) — fused BF16 reductions, bidirectional transfer rings and joint progress.

The introductory Cube samples use 16×16 tiles (INT8 uses 16×32×32 for C0 = 32;
the pipeline sample uses K = 64 so `K_LOOP` stays 4). The L1 handoff and
Cube/Vector composition samples use 32×32 tiles. These small extents keep
dav-3510 CPU simulation practical.

## Running

All samples run on the dav_3510 simulator (Model backend), which models the
Ascend950PR SoC, so no NPU hardware is required. The simulator libraries and
the MLIR bindings must be on `LD_LIBRARY_PATH` before the Python interpreter
starts; see any sample README for the exact commands. In general:

```bash
# From the repository root; build core and the optional te native extension.
PYASC_SETUP_EXPERIMENTAL=te pip install .
export ASC_DEVKIT_PATH=/path/to/asc-devkit
export LD_LIBRARY_PATH=$ASCEND_HOME_PATH/tools/simulator/dav_3510/lib:$LD_LIBRARY_PATH
unset PYASC_DRY_RUN
python3 experimental/te/examples/tensor_api/06_matmul_tensor_api/matmul_tensor_api.py -r Model
```

`ASC_DEVKIT_PATH` (or `ASCEND_DEVKIT_PATH`) must name a current asc-devkit
checkout: compilation uses its native `tensor_api/tensor.h`,
`tensor_api/arch/sync/sync_pipe.h`, and `tensor_api/utils/print.h`. CANN-packaged
legacy `c_api/` / `basic_api/` headers are not a fallback; when a native header
is missing, codegen fails and lists the include roots it searched.

Samples 06–24 accept `-r Model`; samples 25–27 select Model directly. Sample 25
accepts `--dtype all` (the default) to check both f16 and f32. Model execution
uses NumPy; PyTorch and torch_npu are only needed for NPU execution.

The `.py` files are the sample sources. Files under `__pycache__/` are local,
ignored Python bytecode caches; they are not runnable source replacements.
