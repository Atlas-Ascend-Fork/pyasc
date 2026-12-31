# Scheduling after layout materialization

Build the TE extension with MLIR and run `python buffer_schedule.py` on a 950DT with PyTorch and torch_npu. This example launches 32 groups (64 Vector cores) for 512 rows. It checks the same FP32 result for three compile options. The row loop defines one set of buffers and contains no events.

Use `auto_sync=False` when TE owns synchronization. The pass runs on the dav-3510 target between layout materialization and mixed lowering. By default `te_schedule="manual"` preserves existing programs. Explicit flags, async tokens and unsupported actions are rejected in scheduled regions. The application still chooses layouts, core ownership, tile shapes and first-bank offsets. Cross-group races remain the caller's responsibility.

| te_schedule | Behavior |
| --- | --- |
| serial | Fence after every action for diagnosis. |
| events | Infer directed events for overlapping reads and writes. Issue waits immediately after producers. |
| auto | Equivalent to events+sink+reuse+prefetch+handoff. |
| events followed by selected options joined with + | Apply only those transformations. |

* **sink** places waits before the first conflicting access. Same-pipe actions are FIFO. The pass drains structured control boundaries and rejects more than eight simultaneously live events in one direction.
* **reuse** removes identical copies until a source or destination write. It may lift invariant loads out of provably nonempty straight-line loops.
* **prefetch** moves independent global reads earlier, respecting descriptor definitions and dependencies.
* **handoff** shortens ownership of the single published slot in a mixed stage. The vector core acquires before its first possible overlap and releases after its last. Both readers must still return the slot.
* **pair** is separately opt-in. A single even, unit-step job loop with independent full writes can use a second UB bank. The pass clones the body, offsets direct static ND tiles, then schedules the two jobs together. Odd bounds, uncertain live-ins, unsupported arithmetic, overlapping views or a doubled footprint over 248 KiB prevent pairing. A second bank can increase pressure without saving time.

Only set `te_noalias=True` when distinct global arguments have disjoint storage. The compiler trusts this promise. Otherwise global accesses may alias and pairing and handoff motion are disabled. Unknown local extents cover their entire memory space. This pass does not infer a ring across backedges or perform graph fusion.
