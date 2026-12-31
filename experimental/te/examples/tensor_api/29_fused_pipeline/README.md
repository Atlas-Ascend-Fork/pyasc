# Fused mixed-core reductions on Ascend 950DT

Run `python run_pipeline.py` with a native TE build for dav-3510, a matching CANN installation, current asc-devkit and torch_npu. The built-in example uses logical device 0. It checks each schedule against a float32 reference, compares output bytes, and exercises rejection of a circular wait on the JIT cache path.

## Programming model

The three kernels in operators.py use the standard Tensor API JIT function. Tile inputs are views of contiguous BF16 GM, with a logical window of 128 rows by 128 features. A contraction produces FP32 values. The softmax or SiLU producer rounds weights to BF16 for the second product. In the online reduction, the denominator uses FP32 weights before rounding. The store narrows the final FP32 output to BF16. There is no GM score, probability or hidden-state array.

For attention, group 32 sets of queries by KV head. For P pages and G query heads per KV head, query and output shapes are (32, G × P × 128, 128), with keys and values (32, P × 128, 128). The SiLU example divides by P × 128. A broadcast pair of weights uses shapes (1, P × 128, 128) and inputs and outputs (32, G × 128, 128). Each core group handles G row tiles in this case. Use 32 launch groups. P must be 2 through 512 and G 1 through 64. The number of row tiles per group must be at least two and below 4096. Use even P for broadcast weights or pairing. Pairing also requires an even tile count. Supply four distinct aligned allocations in the illustrated order, with no in-place output.

Set `te_ring_pages` to 3 or 4 and `auto_sync=False, te_noalias=True`. The TE scheduler owns the cross-pipe events and the two-reader protocol. The following switches can be appended to `te_schedule="events"` with +. In this protocol `auto` means events+sink+reuse.

| Switch | Meaning |
| --- | --- |
| sink | Move each score return wait to the first overlapping page. Singletons still consume a return. |
| reuse | Keep the first left input live for the entire row. |
| pair | Alternate adjacent row tiles for a pointwise activation. Online softmax cannot share its recurrence state this way. |
| share_first | Coalesce the first right input across a pair and load the union of their pages. |
| share_second | Apply the same lifetime change independently to the second right input. |

## Inspecting the lowering

The registered te-schedule-buffers pass validates the typed SSA chain, computes distances from physical banks and derives a 16-bit admissibility mask by negative cycle detection. Bit 4f+g selects a pair of runtime issue lags. A direct Cube store has no Vector combine and uses g=0. The contract in asc.te_pipeline_plan is checked by the indexed JIT and the device prologue. The device guard suppresses both participants on an illegal descriptor. Use indexed JIT for host diagnostics. Bypassing the launcher also bypasses shape and alias checks.

te-lower-mixed checks the contract again before creating SCF loops, guards and SSA-addressed target operations. te-to-emitasc and the normal compiler then translate the module. TileIntrinsics.inc holds target leaf instructions and vector register generation. The 128-wide rule currently recognizes a pair of contractions, transposed first RHS, causal batched weights or jointly broadcast weights, optional constant scale, online softmax or SiLU and optional final length scaling for causal SiLU. It rejects unmatched effects, additional consumers and unsupported layouts. It does not infer arbitrary graph fusion.
