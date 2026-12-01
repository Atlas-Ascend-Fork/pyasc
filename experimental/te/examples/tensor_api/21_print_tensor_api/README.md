# 21 — print_tensor / print_layout / printf

This sample calls every native te debug surface, on the host and on the
device:

| Python | Host | Inside `@asc.jit` |
| --- | --- | --- |
| `te.print_tensor(t, ...)` | metadata line from `pretty_str`, plus a small `from_dlpack` contents view | `asc::te::print_tensor(t, print_type)` |
| `te.print_layout(layout)` | logical-coordinate-to-physical-index table | `asc::te::print_layout(layout)` |
| `te.printf(fmt, ...)` | formatted host line | `asc::te::print(...)` on `__gm__ const char*` |

All three device forms come from a current asc-devkit's
`tensor_api/utils/print.h`, pulled in by the generated source; there is no
Ascend C Basic API dump channel, and the CANN-packaged legacy `c_api/` headers
are not a fallback. Point `ASC_DEVKIT_PATH` at the asc-devkit checkout (see
[Running](#running)).

Parameter scope:

- `print_type` is the `asc::te::print_tensor` metadata flag (pointer and
  layout ahead of the elements). It is forwarded to the device call and also
  controls the host metadata line.
- `dump_size` and `verbose` shape the host demo's rendering only (element cap,
  coordinate/value pairs); the device calls pass neither, so they print the
  full tensor view.
- `desc` is accepted for API compatibility and has no effect on either path:
  the host renderer does not label output with it and the device overload
  takes no such argument.

`layout(i, j)` is `crd2idx`. The payload is a 16×16 AIV identity copy
(`CopyGM2UB` / `CopyUB2GM`), and the `MTE2_MTE3` / `MTE3_MTE2` events order it
so dav-3510 simulation can finish.

## Single printing participant

The four device print calls sit inside

```python
with te.if_((te.get_sub_block_num() > 1) & (te.get_sub_block_id() == 0)):
    ...
```

so they run on AIV0 only. The debug FIFO (and stdout) is shared by the AIC and
both AIVs, and every participant executes the same kernel body; without the
guard all three would print the same GM and UB tiles concurrently and their
fragments would interleave into an unreadable stream. `te.if_` is plain
`scf.if` control flow, and the condition is false on the AIC
(`get_sub_block_num() == 1`) and on AIV1 (`get_sub_block_id() == 1`).

The guard changes *who* prints, not *how much*: the identity copy still moves
the whole 16×16 tile, and both `print_tensor` calls still dump all 16×16
elements of the GM source and the UB view, so the Model's NumPy assertion and
the printed tile are unchanged.

## Output

The host demo prints the layout table and a tensor contents view before the
Model run. On success the sample ends with:

```
[host] print_layout:
...
[host] print_tensor:
...
[INFO] Sample print_tensor_api run success.
```

## Running

```bash
export LLVM_INSTALL_PREFIX=/path/to/llvm-19.1.7
export ASCEND_HOME_PATH=/usr/local/Ascend/cann
export ASC_DEVKIT_PATH=/path/to/asc-devkit
ARCH=$(uname -m)
export LD_LIBRARY_PATH=$LLVM_INSTALL_PREFIX/lib:$ASCEND_HOME_PATH/$ARCH-linux/simulator/dav_3510/lib:$ASCEND_HOME_PATH/$ARCH-linux/lib64:$ASCEND_HOME_PATH/runtime/lib64:$ASCEND_HOME_PATH/fwkacllib/lib64:$LD_LIBRARY_PATH
python experimental/te/examples/tensor_api/21_print_tensor_api/print_tensor_api.py -r Model
```

`ASC_DEVKIT_PATH` (or `ASCEND_DEVKIT_PATH`) must point at a current asc-devkit
checkout providing `tensor_api/tensor.h`,
`tensor_api/arch/sync/sync_pipe.h`, and `tensor_api/utils/print.h`. Missing
native headers fail compilation with the searched include roots; legacy
`c_api/` headers from the CANN installation are not used instead.
