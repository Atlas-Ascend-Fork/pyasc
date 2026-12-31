# Stream compiler for Ascend 950DT

This example builds one Python function with two schedules. It uses an experimental compilation path in `asc.experimental.stream`. It constructs the expression, lowers the schedule, emits a complete mixed-core source file, calls the PyAsc compiler and launches the result on the current torch_npu stream. It does not read a prebuilt device binary or a kernel template.

Use PyAsc built from this tree, torch_npu and the matching CANN and asc-devkit environment on a 950DT. Set `ASCEND_HOME_PATH`, `ASC_DEVKIT_PATH`, `PYASC_COMPILER` and `PYASC_LINKER` to the matching installation paths. Map one idle card to device 0. From the repository root run

~~~sh
python3 examples/12_stream_compiler/stream_reduction.py
~~~

The example uses an odd number of pages and verifies both the FP32 reference error and equality of the two outputs. Its singletons consume the preceding return before the only write in either schedule. The two-page chunks consume the return before page zero or page one, respectively.

## Inspect IR without compiling

~~~python
from asc.experimental import stream as S

def attention(q, k, v):
    scores = (q @ k.T) * (128 ** -0.5)
    return (scores.causal().silu() @ v).divide_by_length()

plan = S.lower(S.trace(attention), S.Options(
    score_pages=4, pair_rows=True, reuse_query=True, share_key=True))
plan.check(pages=22, groups=1, f=3, g=2)
print(plan.key, plan.value)
print(S.emit(plan))
~~~

The target expects contiguous, 32-byte-aligned BF16 tensors. The head and feature width is 128. For attention, q and out have shape (32, groups × pages × 128, 128). The two other tensors have shape (32, pages × 128, 128). For a broadcast FFN the shapes are (32, groups × 128, 128) and (1, pages × 128, 128). Output must be disjoint. The kernel accepts only the validated shapes and lags in `passes.py`. It does not support gradients. Run `python3 python/test/unit/test_stream_compiler.py` for the standalone CPU checks.

## Scope of the switches

- `sink_wait` moves the return to the first potentially conflicting page. A four-page ring has no disjoint prefix.
- `reuse_query` stages the left matrix once per row.
- `pair_rows` interleaves adjacent SiLU rows. Each keeps its own accumulator.
- `share_key` and `share_value` coalesce staging of either right operand across the two jobs. They require pairing.

The host checks lags before launch, including the canonical unused FFN lag. These lags can vary without recompilation. Rebuild for a change in options. This compiler accepts a restricted expression family. It is separate from the general TE lowering pipeline.
