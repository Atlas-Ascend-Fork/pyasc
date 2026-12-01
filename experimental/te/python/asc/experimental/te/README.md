# `asc.experimental.te` Tensor API

This package is the experimental Python contract for the Ascend Tensor API.
It lives under `asc.experimental` because its API is not yet frozen. Static
descriptors and folds are usable without MLIR. Actions and dynamic queries go
through the private `Backend.emit` seam in `asc.experimental.te._dispatch`.

```python
import asc
from asc.experimental import te

layout = te.make_nd_ext_layout(16, 16)
pointer = te.make_l1_mem_ptr("l1", dtype="half")
tensor = te.make_tensor(pointer, layout)
nz = te.blocked_product(
    te.make_pattern_layout("ND", te.LayoutTrait("half", c0=16), (16, 16), (16, 1)),
    te.make_layout((8, 4), stride=(1, 8)),
)

@asc.jit(...)
def kernel(a: asc.GlobalAddress, ...):
    te.copy(te.CopyGM2L1(), l1_a, gm_a)  # short form: atom, dst, src
```

Static vs dynamic extents follow CuTe DSL: Python `int` is compile-time
static; `te.dyn` / `mark_layout_dynamic` / `mark_compact_shape_dynamic` describe
host `?` layouts; a kernel `int` argument is a runtime i32 that one compilation
can reuse. `te.Constexpr` / `te.const_expr` specialize the compilation.
`te.from_dlpack` and a `te.GlobalTensor` annotation bind a host NumPy /
`torch.Tensor`. Nested dynamic `!te.int_tuple` keeps hierarchical grouping.
See tutorial 14 for a dynamic-shape and Constexpr example. The public API is
defined by the package's `__all__` list.
