# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import torch


def flash_attention_reference(q, k, v, scale, q_rope=None, k_rope=None, actual_kv_len=None, kv_start=0,
                              return_lse=False):
    B, N, S1, D = q.shape
    N_kv = k.shape[1]
    N_repeats = N // N_kv
    o_ref = torch.zeros(B, N, S1, D, dtype=torch.float32)
    lse_ref = torch.zeros(B, N, S1, dtype=torch.float32)
    for b in range(B):
        s2 = k.shape[2] if actual_kv_len is None else int(actual_kv_len[b])
        q_b = q[b].to(torch.float32)  # [N, S1, D]
        qr_b = q_rope[b].to(torch.float32) if q_rope is not None else None  # [N, S1, R]
        for kv_head in range(N_kv):
            lo = kv_head * N_repeats
            hi = lo + N_repeats
            q_slice = q_b[lo:hi]  # [N_repeats, S1, D]
            k_b = k[b, kv_head, kv_start:kv_start + s2].to(torch.float32)  # [s2, D]
            v_b = v[b, kv_head, kv_start:kv_start + s2].to(torch.float32)  # [s2, D]
            scores = torch.matmul(q_slice, k_b.T)  # [N_repeats, S1, s2]
            if q_rope is not None:
                qr_slice = qr_b[lo:hi]  # [N_repeats, S1, R]
                kr_b = k_rope[b, kv_head, kv_start:kv_start + s2].to(torch.float32)  # [s2, R]
                scores = scores + torch.matmul(qr_slice, kr_b.T)
            scores = scores * scale
            p = torch.softmax(scores, dim=-1)  # [N_repeats, S1, s2]
            o_ref[b, lo:hi] = torch.matmul(p, v_b)  # [N_repeats, S1, D]
            lse_ref[b, lo:hi] = torch.logsumexp(scores, dim=-1)  # [N_repeats, S1]
    if return_lse:
        return o_ref, lse_ref
    return o_ref
