# 19 — Observable L1-to-UB Handoff

This example transfers a 32x32 f32 tile from GM to AIC L1, then to the local
UB buffers of two associated AIVs, and finally back to GM. It uses the supported
`te.advanced.cube_vector_tile` protocol and `MIX_AIC_1_2` on dav-3510.

A preliminary stage explicitly initializes both receiving UB buffers with
`-91`. The second stage publishes the real input from L1. If that transfer
is removed while its ready signal remains, the output retains the sentinel
and the numerical assertion fails. Each AIV writes a different 16x32 half.
The protocol waits for both consumers before reusing the L1 and UB buffers.

The historical directory and function names remain for compatibility.
This example no longer claims an AIV-only UB-to-L1-to-UB round trip, and it
does not validate the independent UB-to-L1 route.

## Running

```bash
export LLVM_INSTALL_PREFIX=/path/to/llvm-19.1.7
export ASCEND_HOME_PATH=/usr/local/Ascend/cann
ARCH=$(uname -m)
export LD_LIBRARY_PATH=$LLVM_INSTALL_PREFIX/lib:$ASCEND_HOME_PATH/$ARCH-linux/simulator/dav_3510/lib:$ASCEND_HOME_PATH/$ARCH-linux/lib64:$ASCEND_HOME_PATH/runtime/lib64:$ASCEND_HOME_PATH/fwkacllib/lib64:$LD_LIBRARY_PATH
python experimental/te/examples/tensor_api/19_l1_ub_roundtrip_tensor_api/l1_ub_roundtrip_tensor_api.py -r Model
```

On success the sample prints `Sample l1_ub_roundtrip_tensor_api run success.`
