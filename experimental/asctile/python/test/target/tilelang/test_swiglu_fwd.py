# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""AscTile SwiGLU forward with expert layouts, routing weights, and clamp counters.

The input's last dimension is split into two halves:
``out = silu(x_left) * x_right * optional_weight``. Padding rows are computed;
expert metadata restricts only the counters to real tokens.

Reference: https://gitcode.com/cann/ops-tilelang/blob/master/src/cann_ops_tilelang/quant/swiglu_forward_kernel.py
"""

from typing import Optional, Tuple

import os

import pytest
import torch

from asc.experimental import asctile
from asc.runtime import config as runtime_config


@asctile.jit(vf_fusion=True)
def swiglu_forward_kernel(
    x_ptr: asctile.GlobalAddress,
    out_ptr: asctile.GlobalAddress,
    psum_ptr: asctile.GlobalAddress,
    topk_ptr: asctile.GlobalAddress,
    count_ptr: asctile.GlobalAddress,
    lanes_ptr: asctile.GlobalAddress,
    num_tokens: int,
    routed_scaling_factor: float,
    clamp_value: float,
    neg_clamp_value: float,
    HIDDEN: asctile.ConstExpr[int],
    NUM_EXPERTS: asctile.ConstExpr[int],
    ALIGNMENT: asctile.ConstExpr[int],
    WITH_WEIGHT: asctile.ConstExpr[bool],
    WITH_ROUTED_SCALING: asctile.ConstExpr[bool],
    HAS_CLAMP: asctile.ConstExpr[bool],
    COUNT_CLAMP: asctile.ConstExpr[bool],
    HAS_PSUM: asctile.ConstExpr[bool],
    OUT_BF16: asctile.ConstExpr[bool],
    L2_X: asctile.ConstExpr[bool],
    L2_OUT: asctile.ConstExpr[bool],
):
    # Streaming x/out can bypass L2; shared metadata and atomic counters keep it enabled.
    # ConstExpr flags produce a separate kernel for each caching policy.
    x_gm = asctile.global_tensor(x_ptr, [num_tokens, 2 * HIDDEN], l2_cache=L2_X)
    out_gm = asctile.global_tensor(out_ptr, [num_tokens, HIDDEN], l2_cache=L2_OUT)
    if WITH_WEIGHT:
        topk_gm = asctile.global_tensor(topk_ptr, [num_tokens])

    # Loop-invariant expert layout data. Expert e occupies rows [align_up(psum[e-1]), psum[e]).
    # ``starts``/``ends`` cover experts 1..NUM_EXPERTS-1; expert 0 ends at ``p0`` and starts at row 0.
    if HAS_PSUM and COUNT_CLAMP:
        psum_gm = asctile.global_tensor(psum_ptr, [NUM_EXPERTS])
        p0 = asctile.copy_in(psum_gm, [0], [1])
        if NUM_EXPERTS > 1:
            starts = asctile.copy_in(psum_gm, [0], [NUM_EXPERTS - 1])
            ends = asctile.copy_in(psum_gm, [1], [NUM_EXPERTS - 1])
            starts = (starts + (ALIGNMENT - 1)) / ALIGNMENT * ALIGNMENT

    if COUNT_CLAMP:
        # Pack four per-core counters into one 32-byte atomic tile; only lanes 0-3 are used.
        lanes_gm = asctile.global_tensor(lanes_ptr, [8])
        lane_ids = asctile.copy_in(lanes_gm, [0], [8])
        # Accumulate clamp counters element-wise and reduce once per core after the row loop.
        # The valid-element counter also supports count-without-clamp mode.
        acc3 = asctile.zeros([1, 1], asctile.int32)
        if HAS_CLAMP:
            acc0_vec = asctile.zeros([1, HIDDEN], asctile.int32)
            acc1_vec = asctile.zeros([1, HIDDEN], asctile.int32)
            acc2_vec = asctile.zeros([1, HIDDEN], asctile.int32)

    for t in range(asctile.block_idx(), num_tokens, asctile.block_num()):
        xl = asctile.copy_in(x_gm, [t, 0], [1, HIDDEN]).to(asctile.float32)
        xr = asctile.copy_in(x_gm, [t, HIDDEN], [1, HIDDEN]).to(asctile.float32)

        # valid01 is 1 on rows belonging to a real (non-padding) token.
        if HAS_PSUM and COUNT_CLAMP:
            v0 = asctile.where(p0 > t, 1, 0)
            if NUM_EXPERTS > 1:
                vr = asctile.where(starts <= t, 1, 0) * asctile.where(ends > t, 1, 0)
                # 2D shape is required: ReduceSum supports only AR/RA patterns on this device.
                vr = asctile.reshape(vr, 1, NUM_EXPERTS - 1)
                valid = v0 + asctile.reduce_sum(vr, 1, keep_dims=True)
            else:
                valid = v0
            valid01 = asctile.where(valid > 0, 1, 0)

        if HAS_CLAMP and COUNT_CLAMP:
            # Count pre-clamp values; valid01 excludes padding rows from the counters.
            if HAS_PSUM:
                acc0_vec = acc0_vec + asctile.where(xl > clamp_value, valid01, 0)
                acc1_vec = acc1_vec + asctile.where(xr > clamp_value, valid01, 0)
                acc2_vec = acc2_vec + asctile.where(xr < neg_clamp_value, valid01, 0)
            else:
                acc0_vec = acc0_vec + asctile.where(xl > clamp_value, 1, 0)
                acc1_vec = acc1_vec + asctile.where(xr > clamp_value, 1, 0)
                acc2_vec = acc2_vec + asctile.where(xr < neg_clamp_value, 1, 0)

        if HAS_CLAMP:
            xl = asctile.minimum(xl, clamp_value)
            xr = asctile.maximum(asctile.minimum(xr, clamp_value), neg_clamp_value)

        # silu(xl) * xr = xl / (1 + exp(-xl)) * xr
        val = xl / (asctile.exp(-xl) + 1.0) * xr
        if WITH_WEIGHT:
            w = asctile.copy_in(topk_gm, [t], [1])
            if WITH_ROUTED_SCALING:
                w = w * routed_scaling_factor
            val = val * w

        if OUT_BF16:
            val = val.to(asctile.bfloat16)
        asctile.copy_out(val, out_gm, [t, 0])

        if COUNT_CLAMP:
            if HAS_PSUM:
                acc3 = acc3 + valid01 * HIDDEN
            else:
                acc3 = acc3 + HIDDEN

    if COUNT_CLAMP:
        count_gm = asctile.global_tensor(count_ptr, [8])
        if HAS_CLAMP:
            # One full-width reduction per counter per core (instead of one per row).
            acc0 = asctile.reduce_sum(acc0_vec, 1, keep_dims=True)
            acc1 = asctile.reduce_sum(acc1_vec, 1, keep_dims=True)
            acc2 = asctile.reduce_sum(acc2_vec, 1, keep_dims=True)
            # Single [8] tile holding [acc0, acc1, acc2, acc3, 0, 0, 0, 0].
            partials = (asctile.where(lane_ids == 0, 1, 0) * asctile.reshape(acc0, 1) +
                        asctile.where(lane_ids == 1, 1, 0) * asctile.reshape(acc1, 1) +
                        asctile.where(lane_ids == 2, 1, 0) * asctile.reshape(acc2, 1))
        else:
            partials = asctile.zeros([8], asctile.int32)
        partials = partials + asctile.where(lane_ids == 3, 1, 0) * asctile.reshape(acc3, 1)
        asctile.atomic_add(partials, count_gm, [0])


def generate_psum_layout(counts: Tuple[int, ...], alignment: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Build ``psum`` and a real-token mask for an aligned expert layout.

    ``psum[e]`` is the aligned prefix of previous experts plus the current raw count.
    The expanded buffer holds the aligned total, so each expert block is padded to ``alignment``.
    """
    aligned = [(c + alignment - 1) // alignment * alignment for c in counts]
    prefix = 0
    psum_vals = []
    for count, aligned_count in zip(counts, aligned):
        psum_vals.append(prefix + count)
        prefix += aligned_count
    psum = torch.tensor(psum_vals, dtype=torch.int32)
    num_tokens = max(sum(aligned), 1)
    mask = torch.zeros(num_tokens, dtype=torch.bool)
    prev = 0
    for end in psum.tolist():
        begin = (prev + alignment - 1) // alignment * alignment
        if end > begin:
            mask[begin:end] = True
        prev = end
    return psum, mask, num_tokens


def generate_psum_layout_random(
    num_send_tokens: int,
    num_topk: int,
    num_experts: int,
    num_ep_ranks: int,
    alignment: int,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Generate a random top-k routing layout for the local rank's experts.

    Only picks whose global expert index belongs to the local rank contribute to its counts.
    """
    if num_send_tokens == 0:
        return torch.zeros((num_experts, ), dtype=torch.int32), torch.empty((0, ), dtype=torch.bool), 0
    scores = torch.rand((num_send_tokens * num_ep_ranks, num_experts * num_ep_ranks), dtype=torch.bfloat16)
    topk_idx = torch.topk(scores, k=num_topk, dim=-1, sorted=False).indices
    del scores  # free the large score tensor before building the layout
    valid_topk = topk_idx[topk_idx < num_experts]
    counts = torch.bincount(valid_topk, minlength=num_experts)
    aligned_counts = (counts + alignment - 1) // alignment * alignment
    prefix_sum = torch.cumsum(aligned_counts, dim=0, dtype=torch.int32)
    num_tokens = int(prefix_sum[-1])
    mask = torch.zeros(num_tokens, dtype=torch.bool)
    for count, offset in zip(counts.tolist(), [0] + prefix_sum.tolist()):
        if count > 0:
            mask[offset:offset + count] = 1
    psum = (prefix_sum - aligned_counts + counts).to(torch.int32)
    return psum, mask, num_tokens


def swiglu_launch_args(
    x: torch.Tensor,
    psum: Optional[torch.Tensor] = None,
    topk_weights: Optional[torch.Tensor] = None,
    routed_scaling_factor: Optional[float] = None,
    clamp_value: Optional[float] = None,
    clamped_count: Optional[torch.Tensor] = None,
    out_bf16: bool = True,
    alignment: int = 8,
    core_num: int = 4,
    l2_x: bool = True,
    l2_out: bool = True,
) -> Tuple[Tuple, torch.Tensor, int]:
    """Prepare the kernel arguments and the output tensor once, so the kernel can be relaunched
    cheaply (e.g. inside a profiling loop). Returns ``(args, out, core_num)``."""
    num_tokens, hidden2 = x.shape
    hidden = hidden2 // 2
    assert hidden % 64 == 0, f"hidden must be a multiple of 64, got {hidden}"
    # An empty psum tensor is treated as no expert layout.
    has_psum = psum is not None and psum.numel() > 0
    num_experts = psum.shape[0] if has_psum else 0
    with_weight = topk_weights is not None
    has_clamp = clamp_value is not None
    count_clamp = clamped_count is not None
    assert not count_clamp or has_clamp, "clamped_count requires clamp_value"

    out = torch.empty((num_tokens, hidden), dtype=torch.bfloat16 if out_bf16 else torch.float32)
    dummy_i = torch.zeros(1, dtype=torch.int32)
    dummy_f = torch.zeros(1, dtype=torch.float32)
    # clamped_count has 8 elements (32-byte atomic store granularity); only the first 4 are used.
    # lanes is a constant arange used to place the counters into the atomic store tile.
    count_arg = clamped_count if count_clamp else torch.zeros(8, dtype=torch.int32)
    lanes = torch.arange(8, dtype=torch.int32)
    args = (
        x,
        out,
        psum if has_psum else dummy_i,
        topk_weights if with_weight else dummy_f,
        count_arg,
        lanes,
        num_tokens,
        routed_scaling_factor if with_weight and routed_scaling_factor is not None else 1.0,
        clamp_value if has_clamp else 0.0,
        -clamp_value if has_clamp else 0.0,
        hidden,
        num_experts,
        alignment,
        with_weight,
        routed_scaling_factor is not None,
        has_clamp,
        count_clamp,
        has_psum,
        out_bf16,
        l2_x,
        l2_out,
    )
    return args, out, core_num


def swiglu_launch(
    x: torch.Tensor,
    psum: Optional[torch.Tensor] = None,
    topk_weights: Optional[torch.Tensor] = None,
    routed_scaling_factor: Optional[float] = None,
    clamp_value: Optional[float] = None,
    clamped_count: Optional[torch.Tensor] = None,
    out_bf16: bool = True,
    alignment: int = 8,
    core_num: int = 4,
    l2_x: bool = True,
    l2_out: bool = True,
) -> torch.Tensor:
    args, out, core_num = swiglu_launch_args(x, psum, topk_weights, routed_scaling_factor, clamp_value, clamped_count,
                                             out_bf16, alignment, core_num, l2_x, l2_out)
    swiglu_forward_kernel[core_num](*args)
    return out


def swiglu_reference(
    x: torch.Tensor,
    psum: Optional[torch.Tensor] = None,
    topk_weights: Optional[torch.Tensor] = None,
    routed_scaling_factor: Optional[float] = None,
    clamp_value: Optional[float] = None,
    clamped_count: Optional[torch.Tensor] = None,
    out_bf16: bool = True,
    alignment: int = 8,
) -> torch.Tensor:
    """PyTorch reference for SwiGLU and its optional clamp counters."""
    num_tokens, hidden2 = x.shape
    hidden = hidden2 // 2
    x32 = x.float()
    xl, xr = x32[:, :hidden], x32[:, hidden:]

    mask = None
    if psum is not None:
        mask = torch.zeros(num_tokens, dtype=torch.bool)
        prev = 0
        for end in psum.tolist():
            begin = (prev + alignment - 1) // alignment * alignment
            if end > begin:
                mask[begin:end] = True
            prev = end

    if clamp_value is not None and clamped_count is not None:
        if mask is not None:
            clamped_count[0] += (xl > clamp_value)[mask].sum()
            clamped_count[1] += (xr > clamp_value)[mask].sum()
            clamped_count[2] += (xr < -clamp_value)[mask].sum()
            clamped_count[3] += mask.sum() * hidden
        else:
            clamped_count[0] += (xl > clamp_value).sum()
            clamped_count[1] += (xr > clamp_value).sum()
            clamped_count[2] += (xr < -clamp_value).sum()
            clamped_count[3] += num_tokens * hidden

    if clamp_value is not None:
        xl = torch.clamp(xl, max=clamp_value)
        xr = torch.clamp(xr, min=-clamp_value, max=clamp_value)

    out = xl / (1.0 + torch.exp(-xl)) * xr
    if topk_weights is not None:
        weights = topk_weights
        if routed_scaling_factor is not None:
            weights = weights * routed_scaling_factor
        out = out * weights.unsqueeze(1)
    return out.to(torch.bfloat16 if out_bf16 else torch.float32)


def assert_swiglu_close(out: torch.Tensor, ref: torch.Tensor, out_bf16: bool):
    """Check dtype, shape, and bytes, then fall back to dtype-specific numerical tolerances."""
    assert out.dtype == ref.dtype, f"output dtypes differ: {out.dtype} vs {ref.dtype}"
    assert out.shape == ref.shape, f"output shapes differ: {out.shape} vs {ref.shape}"
    out_bytes = out.contiguous().flatten().view(torch.uint8)
    ref_bytes = ref.contiguous().flatten().view(torch.uint8)
    if not torch.equal(out_bytes, ref_bytes):
        if out_bf16:
            torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)
        else:
            torch.testing.assert_close(out, ref, rtol=1e-3, atol=1e-4)


def run_swiglu_case(
    hidden: int,
    psum: Optional[torch.Tensor],
    num_tokens: int,
    alignment: int,
    with_weight: bool,
    routed_scaling_factor: Optional[float],
    clamp_value: Optional[float],
    out_bf16: bool,
    core_num: int = 4,
    seed: int = 0,
    verify: bool = True,
    profiler=None,
    runs: int = 1,
    l2_x: bool = True,
    l2_out: bool = True,
):
    """Run the kernel on the given expert layout and compare against the PyTorch reference.
    ``verify=False`` (compile-only mode) skips the reference computation and the checks. With a real
    ``profiler`` (``--profile`` on an NPU backend) the kernel is launched ``runs`` times inside
    ``profiler.profile()`` and the result of the last launch is verified."""
    torch.manual_seed(seed)
    x = torch.randn((num_tokens, 2 * hidden), dtype=torch.bfloat16)
    topk = torch.randn((num_tokens, ), dtype=torch.float32) if with_weight else None
    count_clamp = clamp_value is not None

    count = torch.zeros(8, dtype=torch.int32) if count_clamp else None
    args, out, core_num = swiglu_launch_args(x, psum, topk, routed_scaling_factor, clamp_value, count, out_bf16,
                                             alignment, core_num, l2_x, l2_out)
    profiled = verify and profiler is not None
    if profiled:
        with profiler.profile():
            for run_idx in range(runs):
                swiglu_forward_kernel[core_num](*args)
    else:
        swiglu_forward_kernel[core_num](*args)
    if not verify:
        return
    ref_count = torch.zeros(4, dtype=torch.int64)
    ref = swiglu_reference(x, psum, topk, routed_scaling_factor, clamp_value, ref_count, out_bf16, alignment)
    assert_swiglu_close(out, ref, out_bf16)
    if count_clamp:
        # The atomic counters accumulate over every launch into the same buffer, so with a profiling
        # loop (``runs`` launches) the expected totals scale by the number of launches.
        launches = runs if profiled else 1
        assert torch.equal(count[:4], ref_count.to(torch.int32) * launches)


def run_swiglu_test(
    hidden: int,
    counts: Tuple[int, ...],
    alignment: int,
    with_weight: bool,
    routed_scaling_factor: Optional[float],
    clamp_value: Optional[float],
    out_bf16: bool,
    core_num: int = 4,
    seed: int = 0,
    verify: bool = True,
    profiler=None,
    runs: int = 1,
    l2_x: bool = True,
    l2_out: bool = True,
):
    if counts:
        psum, mask, num_tokens = generate_psum_layout(counts, alignment)
    else:
        psum, num_tokens = None, 13
    run_swiglu_case(
        hidden,
        psum,
        num_tokens,
        alignment,
        with_weight,
        routed_scaling_factor,
        clamp_value,
        out_bf16,
        core_num=core_num,
        seed=seed,
        verify=verify,
        profiler=profiler,
        runs=runs,
        l2_x=l2_x,
        l2_out=l2_out,
    )


# Original benchmark matrix with 72 vector-core blocks.
# E2M1 entries are skipped until AscTile supports FP4 output and casting.
# (send, topk, experts, ep_ranks, hidden, with_weight, rsf, clamp, fmt, npc)
E2M1_SKIP = pytest.mark.skip(reason="fp4 (e2m1): no fp4 dtype/cast support in asctile")
ORIG_CONFIGS = [
    (4001, 6, 32, 8, 2048, False, None, 0.5, "bf16", None),
    (4001, 8, 4, 64, 2048, False, None, 0.5, "bf16", None),
    (4001, 6, 32, 8, 3584, False, None, 0.5, "bf16", None),
    (4001, 8, 4, 64, 3584, False, None, 0.5, "bf16", None),
    pytest.param(4001, 6, 32, 8, 2048, False, None, 0.5, "e2m1", 32, marks=E2M1_SKIP),
    pytest.param(4001, 6, 32, 8, 2048, False, None, 0.5, "e2m1", 128, marks=E2M1_SKIP),
    pytest.param(4001, 8, 4, 64, 2048, False, None, 0.5, "e2m1", 32, marks=E2M1_SKIP),
    pytest.param(4001, 8, 4, 64, 2048, False, None, 0.5, "e2m1", 128, marks=E2M1_SKIP),
    pytest.param(4001, 6, 32, 8, 3584, False, None, 0.5, "e2m1", 32, marks=E2M1_SKIP),
    pytest.param(4001, 6, 32, 8, 3584, False, None, 0.5, "e2m1", 128, marks=E2M1_SKIP),
    pytest.param(4001, 8, 4, 64, 3584, False, None, 0.5, "e2m1", 32, marks=E2M1_SKIP),
    pytest.param(4001, 8, 4, 64, 3584, False, None, 0.5, "e2m1", 128, marks=E2M1_SKIP),
    (4001, 6, 32, 8, 2048, False, None, 0.5, "fp32", None),
    (4001, 8, 4, 64, 2048, False, None, 0.5, "fp32", None),
    (4001, 6, 32, 8, 3584, False, None, 0.5, "fp32", None),
    (4001, 8, 4, 64, 3584, False, None, 0.5, "fp32", None),
    (4001, 6, 32, 8, 2048, True, 2.5, None, "bf16", None),
    (4001, 8, 4, 64, 2048, True, 2.5, None, "bf16", None),
    (4001, 6, 32, 8, 3584, True, 2.5, None, "bf16", None),
    (4001, 8, 4, 64, 3584, True, 2.5, None, "bf16", None),
    pytest.param(4001, 6, 32, 8, 2048, True, 2.5, None, "e2m1", 32, marks=E2M1_SKIP),
    pytest.param(4001, 6, 32, 8, 2048, True, 2.5, None, "e2m1", 128, marks=E2M1_SKIP),
    pytest.param(4001, 8, 4, 64, 2048, True, 2.5, None, "e2m1", 32, marks=E2M1_SKIP),
    pytest.param(4001, 8, 4, 64, 2048, True, 2.5, None, "e2m1", 128, marks=E2M1_SKIP),
    pytest.param(4001, 6, 32, 8, 3584, True, 2.5, None, "e2m1", 32, marks=E2M1_SKIP),
    pytest.param(4001, 6, 32, 8, 3584, True, 2.5, None, "e2m1", 128, marks=E2M1_SKIP),
    pytest.param(4001, 8, 4, 64, 3584, True, 2.5, None, "e2m1", 32, marks=E2M1_SKIP),
    pytest.param(4001, 8, 4, 64, 3584, True, 2.5, None, "e2m1", 128, marks=E2M1_SKIP),
    (4001, 6, 32, 8, 2048, True, 2.5, None, "fp32", None),
    (4001, 8, 4, 64, 2048, True, 2.5, None, "fp32", None),
    (4001, 6, 32, 8, 3584, True, 2.5, None, "fp32", None),
    (4001, 8, 4, 64, 3584, True, 2.5, None, "fp32", None),
]


@pytest.mark.parametrize("send,topk,experts,ep_ranks,hidden,with_weight,rsf,clamp,fmt,npc", ORIG_CONFIGS)
def test_swiglu_fwd_orig_shapes(backend, compile_only, profiler, runs, send, topk, experts, ep_ranks, hidden,
                                with_weight, rsf, clamp, fmt, npc):
    if fmt == "e2m1":
        pytest.skip("fp4 (e2m1) per-token cast variant is not implementable in asctile: no fp4 dtype/cast support")
    if backend == runtime_config.Backend.Model and not compile_only:
        pytest.skip("original level-0 shapes are too slow on the software model; use --compile-only or a real device")
    torch.manual_seed(0)
    psum, mask, num_tokens = generate_psum_layout_random(send, topk, experts, ep_ranks, alignment=256)
    # SWIGLU_L2_X=0 / SWIGLU_L2_OUT=0 select L2-bypass kernel specializations.
    l2_x = os.environ.get("SWIGLU_L2_X", "1") != "0"
    l2_out = os.environ.get("SWIGLU_L2_OUT", "1") != "0"
    run_swiglu_case(
        hidden,
        psum,
        num_tokens,
        256,
        with_weight,
        rsf,
        clamp,
        fmt == "bf16",
        core_num=72,
        seed=1,
        verify=not compile_only,
        # compile-only launches are dry runs: there is nothing to profile.
        profiler=profiler if not compile_only else None,
        runs=runs,
        l2_x=l2_x,
        l2_out=l2_out,
    )
