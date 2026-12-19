# Tensor API (`te`) experimental module

Self-contained Tensor API implementation for PyAsc. Enable with:

```bash
PYASC_SETUP_EXPERIMENTAL=te pip install .
# or
cmake -DCANN_ASC_USE_EXPERIMENTAL=ON -DCANN_ASC_EXPERIMENTAL_EXTENSIONS=te ...
```

Select multiple extensions with `PYASC_SETUP_EXPERIMENTAL=te,asctile`.
`1` enables all registered extensions; an unset variable builds core only.
Native targets, generated Python bindings and package data are supplied by each
extension's `extension.py` hooks.

To build only the Python distribution against an existing matching native runtime:

```bash
pip wheel ./experimental/te --no-deps
```

This standalone `pyasc-te` wheel does not supply the native te dialect. Use the
root build above for a complete installation.

## Native headers

The extension emits only native `asc::te` calls, so generated Ascend C must
compile against a current asc-devkit checkout rather than the CANN-packaged
legacy Ascend C headers. Point `ASC_DEVKIT_PATH` (or `ASCEND_DEVKIT_PATH`) at
the asc-devkit root; its `include/` directory is prepended to the codegen
include path. A checkout at `~/asc-devkit` is also discovered automatically.

The compiler requires:

- `tensor_api/tensor.h` — every kernel
- `tensor_api/utils/print.h` — included by every kernel; backs `te.print_tensor`,
  `te.print_layout`, and `te.printf`
- `tensor_api/arch/sync/sync_pipe.h` with `asc::te::sync_pipe(pipe_t)` — validated
  for every kernel and used by flag and token waits
- `tensor_api/experimental/vector_ops.h` — kernels that use vector arithmetic

There is no fallback to `c_api/` or `basic_api/` headers from a CANN
installation: they do not provide the native `sync_pipe` and print surface, and
codegen reports the missing native header instead of compiling against them.

The current compatibility review uses asc-devkit commit
`d5b54b82acc593953a35ce4d8e55df85d4ad02d2` (2026-11-02) and CANN 9.3.0
BiSheng/Model for `dav-3510`. This is a source revision, not a claim of
compatibility with every CANN installation. Native Tensor API documentation
lists Ascend 950PR/950DT support; selecting an older target in a route table
does not establish end-to-end support on that hardware.

## Static and dynamic shapes

Native Tensor API supports runtime dimensions. Its `make_shape` and
`make_stride` accept ordinary integers as well as `Std::Int` constants. The
NZ/ZN frame builders calculate outer tile counts from runtime dimensions while
keeping inner hardware fractals static. Native `mmad_params` also stores runtime
matrix sizes. See the pinned [layout interface](https://gitcode.com/cann/asc-devkit/blob/d5b54b82acc593953a35ce4d8e55df85d4ad02d2/include/tensor_api/tensor/layout_interface.h)
and [frame implementation](https://gitcode.com/cann/asc-devkit/blob/d5b54b82acc593953a35ce4d8e55df85d4ad02d2/impl/tensor_api/tensor/layout_pattern.h).

| Python value | Compilation and launch contract |
| --- | --- |
| Python `int` inside a kernel, or `te.Constexpr` argument | Static; values participate in specialization and can fold during compilation. |
| Kernel argument annotated `int` | Runtime signed i32; changing its value reuses the compiled kernel. |
| `te.dyn` or `te.DynamicInt(divisibility)` in a host descriptor | Placeholder bound to concrete buffer metadata at launch; not a device scalar by itself. |
| Dynamic implicit tensor layout | Pointer followed by dynamic frame dimensions, or dynamic shape leaves then stride leaves, in depth-first order. |
| Rank, nested tuple structure, pattern, dtype and trait | Static; preserved in the specialization key even with dynamic dimensions. |

Use `te.mark_layout_dynamic(te.from_dlpack(array))` to retain the concrete
layout while allowing its non-unit dimensions and strides to vary between
launches. Use `mark_compact_shape_dynamic` when a compact layout and known
divisibility provide stronger specialization information. This follows the
[CuTe distinction between static and dynamic layouts](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/cute_dsl_general/dsl_dynamic_layout.html);
it does not promise identical backend capabilities or automatic scheduling.

Divisibility constraints are currently validated and included in the cache
identity. They are not yet emitted as compiler assumptions; marking a dimension
divisible does not by itself prove a device-code speedup.

Launch validation checks descriptor bounds, tuple structure, signed-i32 values
and divisibility. Static strides, pattern and layout traits cannot disappear
from the key. Non-contiguous CPU inputs use staging that preserves their actual
strides; copying back touches only view elements. Contiguous CPU tensors and
device tensors retain the existing launcher path. Individual native operations
still impose their own layout, alignment and dtype restrictions.

For NumPy storage containing BF16 bit patterns, use
`te.from_dlpack(uint16_buffer, dtype=te.bf16)`. This preserves the bits and the
declared kernel dtype; it does not numerically convert uint16 values to BF16.
The optional reinterpretation requires equal element widths.

Runtime dimensions do not allocate local memory. A kernel must reserve enough
L1/L0/UB memory for its supported padded extent and validate that domain before
launch. Native matrix dimensions are in `[0, 4095]` (zero is a no-op); the
dynamic GEMM tutorial implements the smaller positive range `[1, 32]`.
[Tutorial 13](examples/tensor_api/13_dynamic_shape_tensor_api/README.md) checks
four shapes with dynamic GM and on-chip layouts and one compiled specialization.

## Pipeline synchronization and performance

Use native mutex scopes for resource handoffs between pipelines:

```python
producer = te.mutex(te.Pipe.MTE2, 0)
consumer = te.mutex(te.Pipe.MTE1, 0)
with te.lock_guard(producer):
    te.copy(gm_to_l1, l1_tensor, gm_tensor)
with te.lock_guard(consumer):
    te.copy(l1_to_l0a, l0_tensor, l1_tensor)
```

The ID names the shared resource. Lock before issuing work; unlock after it.
Different independent resources use different IDs. The frontend rejects
unpaired handles, same-ID nesting, nested potentially aliasing runtime IDs,
and pairs spanning different control-flow blocks. AIC/AIV pipeline ownership
is checked before compilation. A runtime ID must fit uint8. Use
`te.sync_pipe(te.Pipe.V)` for ordering instructions on one pipeline: consecutive
mutex pairs on that same pipeline do not provide that ordering. These are
within-core primitives, not cross-core locks. The native contract is in
[mutex.h](https://gitcode.com/cann/asc-devkit/blob/d5b54b82acc593953a35ce4d8e55df85d4ad02d2/include/tensor_api/arch/sync/mutex.h).

Legacy `te.set_flag`/`te.wait_flag` remain conservative compatibility helpers:
the set emits no instruction and cross-pipeline waits emit `PIPE_ALL`. Their
event IDs do not create independent hardware events. They are unsuitable as
evidence of overlapping pipelines. Tutorial 09 uses separate native mutex IDs
for two L1 stages, the L0 operands and the accumulator; tutorial 13 also uses
native mutex handoffs.

Model numerical checks establish correctness for the tested cases. Model ticks
and wall time are not NPU throughput measurements. Performance acceptance must
compare the DSL with native C++ using the same algorithm, layouts, synchronization,
compiler flags and shapes, with compilation separated from warmed launches.
Report device timing and synchronization counts together; a Python source that
looks pipelined does not prove that its generated kernel overlaps work.

Persistent compilation keys include TE Python sources and native header contents,
in addition to the core PyAsc key, options and argument specialization. The
environment fingerprint is computed once and reused on warm launches. Restart
Python after editing compiler sources, headers or the toolchain.

Reproduce the native/DSL code-generation comparison from the repository root:

```bash
PYTHONPATH=python ASC_DEVKIT_PATH=/path/to/asc-devkit \
  python3 experimental/te/benchmarks/dynamic_gemm/compare.py \
  --output /tmp/te-native-parity --check --require-identical-text
```

This compiles the tutorial's DSL kernel and an independently written native
C++ reference with the same options, saves source/object/`.text` artifacts and
`report.json`, and checks both kernels on four shapes. On the pinned revision
with CANN 9.3.0, both produced identical 880-byte `.text` sections
(`215f5381fc7b951ca3b750defec9db3febfe10b226f258b435ae3ea2124d899d`).
This establishes code-generation parity for this kernel, not performance parity
for the whole API. Compilation timings are single-run observations, not a
statistical benchmark. Use `--backend NPU --check` for native numerical validation
on supported hardware; collect device timing separately with a profiler.

## Scope and upstream review

This extension is a partial native Tensor API frontend, not full C++ API parity.

| Area | Current boundary |
| --- | --- |
| Layouts and tensors | Static and runtime integer leaves, nested tuples, 13 matrix layout patterns, slicing, selected static algebra and host tensor binding. |
| Matrix movement and compute | Generated copy route table, cube operations and parameter objects; per-route constraints still apply. |
| Synchronization | Native pipeline mutex scopes and pipeline barriers; separate explicit mixed-core protocol. |
| Vector compute | Selected tensor-level arithmetic; general native register tensors, masks, gathers, reductions and most math operations remain unexposed. |
| Batch/convolution layouts | Some tensor batch helpers exist; native multi-argument convolution frame factories are not fully exposed. |
| Optimization | Static folding and native BiSheng optimization; no automatic tiling, autotuning or general software-pipeline scheduler. |

The main review questions for [PR 234](https://gitcode.com/cann/pyasc/merge_requests/234)
are ownership, proof of correctness, supported scope and performance evidence:

- **Why an extension?** TE describes layouts and hardware tensor actions while
  reusing PyAsc's compiler/runtime and extension hooks. TE-specific argument
  metadata, tracing, source generation, build hooks and tests belong here.
  Core changes must be useful extension infrastructure, with independent tests;
  the core JIT must not branch on TE types or names.
- **Does runtime shape invent unsupported hardware behavior?** No: it passes
  native integer dimensions. Rank, layout topology and allocation capacity stay
  static. Unsupported combinations should fail before device launch, and
  runtime bounds remain the kernel author's responsibility for raw pointers.
- **What establishes numerical correctness?** Host-layout tests, MLIR verifier
  tests, generated-source checks, real BiSheng compilation and numerical Model
  cases cover different failure modes. A source-string assertion alone is not
  sufficient.
- **What establishes performance?** A paired native/DSL benchmark on the target
  NPU. Cache reuse, absence of global fences and Model results are supporting
  evidence, not a throughput claim. Hardware results are still required before
  advertising competitive performance.
- **Can this be maintained upstream?** Keep the optional build independent,
  derive routes from one table, pin tested native revisions, and keep the
  supported API boundary explicit. The PR's existing core infrastructure and
  dtype changes remain substantial and should be reviewed as distinct changes.

The last public PR CI report (2026-11-01) also contains SCA findings whose file
details require the scan report. Local formatting and lint checks cannot resolve
those findings or establish that the remote gate has passed.

The 2026-11-02 review validated 22 computational tutorials numerically on Model,
including reruns after fixing the layout-algebra route and BF16 host-binding
regressions. Tutorial 21 compiled and began native device output, but its slow
Model printing check was interrupted before completion; its full output and
numerical check were not completed. No NPU timing was collected.

## Layout

- `include/te/Dialect/` — MLIR `te` dialect (TableGen + headers)
- `lib/Dialect/Te/` — dialect IR, passes, route table
- `python/asc/experimental/te/` — Python surface (`asc.experimental.te`)
- `python/asc/experimental/te/runtime/` — `TeCompiler` / `TeJITFunction`
- `scripts/` — extension-owned code generators
- [`examples/tensor_api/`](examples/tensor_api/README.md) — 23 runnable tutorials with numerical Model checks
- `bin/te-opt` and `bin/te-translate` — extension optimizer and translator

Development checkout: `asc.experimental` discovers each extension's
`python/asc/experimental` directory, so `import asc.experimental.te` works
through the repository's core Python package without an extension-specific
`PYTHONPATH`.

## Prepared eager launches for Torch NPU

Use `asc.experimental.te.runtime.prepare_torch_launch` to reuse a warmed
specialization in a loop. This experimental API only accepts TE kernels with
explicit pointer arguments and compile-time constants. Use matching core and TE
builds. The ordinary indexed API still handles compilation and registration.

For a runnable two-pointer example, see [the NPU test](test/python/npu_prepared.py).
Given its `copy_tile` kernel and two pairs of 16 by 16 FP16 NPU tensors,
the calling sequence is

```python
import ctypes
import torch
from asc.experimental.te.runtime import prepare_torch_launch
from asc.runtime.launcher import torch_npu_launch_batch

stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
copy_tile[1, stream](x, y)
submit = prepare_torch_launch(copy_tile, 1, x, y)
with torch_npu_launch_batch():
    submit(x, y)
    submit(x2, y2)
```

Pass all example arguments, including compile-time values, at preparation.
The returned callable accepts only tensors in runtime declaration order.
Preparation does not launch work. Both implementations read each address again
and record stream use on every call. The callable retains metadata, the compiled
specialization and stream, with no requirement to keep example buffers alive.

- Use plain, nonempty, contiguous, zero-offset Torch NPU tensors. Device,
  dtype, shape, stride and NPU storage format must match the examples. The
  caller owns alignment, aliasing, capacity, block count and bounds implied by
  raw pointer arithmetic. Validate examples against the kernel before warmup.
- Use the same process, thread, device, specialization and current stream.
  Prepare again after changing constants or streams. Use a fresh specialization
  after module unload or device reset. Do not race submission with teardown
  or tensor mutation. Order cross-stream producers before the batch and
  consumers after it, especially when using `synchronize=False`.
- Use ordinary launches for capture, debug, forced recompilation, hidden
  arguments, mixed scalar and pointer layouts, and dynamic descriptors.
  Errors propagate to the caller. Never retry a failed submission blindly.
- The default uses Python checks and the generic Torch stream API when
  compatible. Pass `native_checks=True` to move stream and tensor validation,
  address extraction, allocator stream recording and kernel submission into
  one native call. Each call packs fresh addresses into a local buffer. The
  extension holds the GIL and calls the already loaded KernelLaunchWrapper
  directly. It neither synchronizes nor retries. The caller still enters the
  batch context. No TVM-FFI installation or DLPack hook is needed.
  This keyword is reserved. Pass a kernel argument of that name positionally.
  Native checks require Ninja, a C++ compiler and matching CANN, Torch and torch_npu
  headers and libraries. The first preparation builds a cached extension.
  Prepare outside latency-sensitive loops and rebuild after toolchain or ABI
  changes. Build errors propagate. No compiler is needed for the default checks.

## Tests

Configure with `ASCIR_LLT_TEST=ON` to enable the extension's `check-te` CMake
target. It runs the dialect and translation fixtures under `test/`; the core
suite remains available as `check-ascir`.

With PyAsc and TE on the Python path, run the host guard tests with
`python3 -m pytest -q experimental/te/test/python/test_prepared.py`.
The extension's `python_ut` CI target runs them too. On a 950DT with one idle
NPU visible, matching CANN and Torch environments, and the native build
dependencies above, run `python3 -m pytest -q experimental/te/test/python/npu_prepared.py`
to exercise both paths with real device buffers.
