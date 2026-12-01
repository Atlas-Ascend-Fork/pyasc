The experimental Tensor API provides native pipeline mutexes, scope guards and
pipeline barriers. The dynamic and double-buffered GEMM examples use resource
handoffs without global pipeline fences. Lock pairing and pipeline ownership
are checked during compilation.
