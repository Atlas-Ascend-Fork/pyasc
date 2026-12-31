# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Run the Python expressions with automatic TE scheduling on Ascend 950DT."""
import ctypes

import torch
import torch_npu  # noqa: F401

from asc.runtime import config
from operators import operators


def main():
    torch.npu.set_device(0)
    config.set_platform(config.Backend.NPU, device_id=0)
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    torch.npu.matmul.allow_hf32 = False
    torch.npu.manual_seed(61223)
    pages = 6
    n = 128 * pages
    mask = torch.ones(n, n, dtype=torch.bool, device="npu").triu(1)
    for op, kernel in enumerate(operators):
        groups = 1 if op != 2 else 4
        x = torch.randn(32, n if op != 2 else groups * 128, 128, device="npu").bfloat16()
        w, v = [torch.randn(32 if op != 2 else 1, n, 128, device="npu").bfloat16() for _ in range(2)]
        scores = x.float() @ w.float().transpose(-1, -2)
        if op != 2:
            scores *= 128**-0.5
        if op == 0:
            h = scores.masked_fill(mask, -float("inf")).softmax(-1)
        else:
            h = torch.nn.functional.silu(scores)
            if op == 1:
                h.masked_fill_(mask, 0)
        ref = (h @ v.float()) / (n if op == 1 else 1)
        modes = ("events", "events+sink") if not op else ("events+reuse+pair",
                                                          "events+reuse+pair+share_first+share_second")
        f, g = ((2, 2), (3, 2), (3, 0))[op]
        prev = None
        for mode in modes:
            out = torch.full_like(x, float("nan"))
            kernel[32, stream](x, w, v, out, pages, groups, f, g, te_ring_pages=3 if not op else 4, te_schedule=mode)
            error = ((out.float() - ref).norm() / ref.norm()).item()
            assert error < 0.008 and (prev is None or torch.equal(prev, out))
            prev = out
            print("PASS", kernel.fn.__name__, mode, error, flush=True)
        if not op:
            try:
                kernel[32, stream](x, w, v, out, pages, groups, 2, 0, te_ring_pages=3, te_schedule=modes[1])
            except ValueError as exc:
                assert "illegal issue" in str(exc)
                print("PASS rejected unsafe cached launch", flush=True)
            else:
                raise AssertionError("a zero-distance cycle must be rejected")


if __name__ == "__main__":
    main()
