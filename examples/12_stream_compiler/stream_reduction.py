# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Compile and launch two schedules from one Python expression on an Ascend 950DT."""

from dataclasses import replace

import torch
import torch_npu  # noqa: F401

from asc.experimental import stream
from asc.runtime import config


def gqa(q, k, v):
    scores = (q @ k.T) * (128 ** -0.5)
    return scores.causal().softmax() @ v


def main():
    torch.npu.set_device(0)
    torch.npu.matmul.allow_hf32 = False
    config.set_platform(config.Backend.NPU, device_id=0)
    torch.npu.manual_seed(428)
    pages, groups = 5, 2
    length = 128 * pages

    def random_input(rows):
        return torch.randn((32, rows, 128), device="npu", dtype=torch.float32).bfloat16()

    q = random_input(groups * length)
    k, v = random_input(length), random_input(length)
    causal = torch.ones((length, length), device="npu", dtype=torch.bool).triu(1)
    reference = torch.empty_like(q, dtype=torch.float32)
    for index in range(groups):
        rows = slice(index * length, (index + 1) * length)
        scores = torch.bmm(q[:, rows].float(), k.transpose(1, 2).float()) * 128**-0.5
        reference[:, rows] = torch.bmm(scores.masked_fill(causal, -torch.inf).softmax(-1), v.float())

    options = stream.Options(score_pages=3)
    outputs = []
    for opt in (options, replace(options, sink_wait=True)):
        kernel = stream.compile_kernel(gqa, opt)
        out = torch.full_like(q, float("nan"))
        kernel(q, k, v, out, pages=pages, groups=groups, lags=(2, 2))
        torch.npu.synchronize()
        error = ((out.float() - reference).norm() / reference.norm()).item()
        print(f"wait pages {kernel.schedule.wait_at}, relative error {error:.6f}")
        if not error < 0.008:
            raise RuntimeError("failed numerical check")
        outputs.append(out)
    torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)


if __name__ == "__main__":
    main()
