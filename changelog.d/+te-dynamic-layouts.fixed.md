The experimental Tensor API preserves dynamic shape and stride operands, layout
traits and specialization constraints when binding host tensors. Non-contiguous
CPU views retain their strides during transfers. Runtime matrix dimensions now
reach native Tensor API operations, and compiled kernels are invalidated when
the TE implementation or native headers change between processes.

Use `from_dlpack(buffer, dtype=...)` to reinterpret equal-width storage, including
NumPy uint16 buffers containing BF16 bits. The declared tensor dtype is preserved
in the compiled kernel.

Static layout algebra now classifies native fractal patterns before automatic
copy routing, so composed NZ layouts can select the matching hardware route.
