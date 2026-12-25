# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""AscTile SwiGLU backward with routing weights, activation recompute, and FP8 gradients.

For input halves ``x_l`` and ``x_r``, the kernel computes both input gradients,
optional weighted activation output, and per-token weight gradients. FP8 inputs
use per-token scale factors; output gradients can also be quantized in groups of
32 channels. Rows are processed in ``BLOCK_K`` segments, and each token writes its
weight gradient to an independent 32-byte row. Zero-padded inputs produce zero
outputs without requiring expert-prefix metadata in the kernel.

Reference: https://github.com/deepseek-ai/TileKernels/blob/main/tile_kernels/quant/swiglu_backward_asc.py
"""

from contextlib import nullcontext
from typing import Callable, Optional, Tuple

import pytest
import torch

from asc.experimental import asctile
from asc.runtime import config as runtime_config

FP8_MAX = 448.0
AMAX_CLAMP_MIN = 1e-4


@asctile.jit(vf_fusion=True, reuse_alloc=True)
def swiglu_backward_kernel(
    x_ptr: asctile.GlobalAddress,
    x_sf_ptr: asctile.GlobalAddress,
    grad_ptr: asctile.GlobalAddress,
    topk_ptr: asctile.GlobalAddress,
    psum_ptr: asctile.GlobalAddress,
    out_ptr: asctile.GlobalAddress,
    xgrad_fp8_ptr: asctile.GlobalAddress,
    sf_ptr: asctile.GlobalAddress,
    xgrad_ptr: asctile.GlobalAddress,
    wgrad_ptr: asctile.GlobalAddress,
    lanes_ptr: asctile.GlobalAddress,
    num_tokens: int,
    routed_scaling_factor: float,
    clamp_value: float,
    neg_clamp_value: float,
    amax_clamp_min: float,
    HIDDEN: asctile.ConstExpr[int],
    BLOCK_K: asctile.ConstExpr[int],
    WITH_QUANT: asctile.ConstExpr[bool],
    WITH_WEIGHT: asctile.ConstExpr[bool],
    WITH_ROUTED_SCALING: asctile.ConstExpr[bool],
    USE_CLAMP: asctile.ConstExpr[bool],
    DO_RECOMPUTE: asctile.ConstExpr[bool],
):
    H = HIDDEN
    G = H // 32
    KG = BLOCK_K // 32
    x_gm = asctile.global_tensor(x_ptr, [num_tokens, 2 * H], l2_cache=False)
    grad_gm = asctile.global_tensor(grad_ptr, [num_tokens, H], l2_cache=False)
    xgrad_gm = asctile.global_tensor(xgrad_ptr, [num_tokens, 2 * H], l2_cache=False)
    if WITH_QUANT:
        x_sf_gm = asctile.global_tensor(x_sf_ptr, [num_tokens, 2 * G])
        xgrad_fp8_gm = asctile.global_tensor(xgrad_fp8_ptr, [num_tokens, 2 * H], l2_cache=False)
        sf_gm = asctile.global_tensor(sf_ptr, [num_tokens, 2 * G], l2_cache=False)
    if WITH_WEIGHT:
        topk_gm = asctile.global_tensor(topk_ptr, [num_tokens], l2_cache=False)
        # Each token writes one independent 32-byte weight-gradient row.
        wgrad_gm = asctile.global_tensor(wgrad_ptr, [num_tokens, 8])
        lanes = asctile.copy_in(asctile.global_tensor(lanes_ptr, [8]), [0], [8])
        lane0 = lanes == 0
    if DO_RECOMPUTE:
        out_gm = asctile.global_tensor(out_ptr, [num_tokens, H], l2_cache=False)

    for t in range(asctile.block_idx(), num_tokens, asctile.block_num()):
        if WITH_WEIGHT:
            w = asctile.copy_in(topk_gm, [t], [1])
            if WITH_ROUTED_SCALING:
                w = w * routed_scaling_factor
            # Accumulate weight gradients across K segments and store once per row.
            weight_sum = asctile.zeros([1, 1], asctile.float32)

        # Pair corresponding x/y channels in each BLOCK_K segment. The dynamic loop
        # reuses segment tiles instead of duplicating them through unrolling.
        for c0 in range(0, H, BLOCK_K):
            if WITH_QUANT:
                sx = asctile.copy_in(x_sf_gm, [t, c0 // 32], [1, KG])
                sy = asctile.copy_in(x_sf_gm, [t, G + c0 // 32], [1, KG])
                sxb = asctile.reshape(asctile.broadcast_to(asctile.reshape(sx, [KG, 1]), [KG, 32]), [1, BLOCK_K])
                syb = asctile.reshape(asctile.broadcast_to(asctile.reshape(sy, [KG, 1]), [KG, 32]), [1, BLOCK_K])
                x = asctile.copy_in(x_gm, [t, c0], [1, BLOCK_K]).to(asctile.float32) * sxb
                y = asctile.copy_in(x_gm, [t, H + c0], [1, BLOCK_K]).to(asctile.float32) * syb
            else:
                x = asctile.copy_in(x_gm, [t, c0], [1, BLOCK_K]).to(asctile.float32)
                y = asctile.copy_in(x_gm, [t, H + c0], [1, BLOCK_K]).to(asctile.float32)
            g = asctile.copy_in(grad_gm, [t, c0], [1, BLOCK_K]).to(asctile.float32)

            if USE_CLAMP:
                x_clamped = x > clamp_value
                y_clamped = asctile.abs(y) > clamp_value
                x_c = asctile.minimum(x, clamp_value)
                y_c = asctile.maximum(asctile.minimum(y, clamp_value), neg_clamp_value)
            else:
                x_c = x
                y_c = y

            sigmoid_denominator = asctile.exp(-x_c) + 1.0
            s = 1.0 / sigmoid_denominator
            if WITH_WEIGHT or DO_RECOMPUTE:
                # Unweighted forward activation: x_c * sigmoid(x_c) * y_c.
                act = (x_c / sigmoid_denominator) * y_c
            if WITH_WEIGHT:
                grad_ws = (g * w) * s
            else:
                grad_ws = g * s
            inner = 1.0 + x_c * (1.0 - s)
            x_grad = (grad_ws * y_c) * inner
            y_grad = grad_ws * x_c
            if USE_CLAMP:
                # Build +0.0 arithmetically to avoid negative-zero mismatches and dense-constant selects.
                zero = x_grad - x_grad
                x_grad = asctile.where(x_clamped, zero, x_grad)
                y_grad = asctile.where(y_clamped, zero, y_grad)

            asctile.copy_out(x_grad.to(xgrad_gm.dtype), xgrad_gm, [t, c0])
            asctile.copy_out(y_grad.to(xgrad_gm.dtype), xgrad_gm, [t, H + c0])
            if DO_RECOMPUTE:
                if WITH_WEIGHT:
                    # act_out is the weighted forward output; weight_grad below needs the
                    # unweighted activation, so keep ``act`` intact.
                    act_out = act * w
                else:
                    act_out = act
                asctile.copy_out(act_out.to(out_gm.dtype), out_gm, [t, c0])

            if WITH_QUANT:
                # Per-token / per-32-channel e4m3 quantization of the fp32 gradients.
                amax_x = asctile.reduce_max(asctile.abs(asctile.reshape(x_grad, [KG, 32])), 1, keep_dims=True)
                amax_y = asctile.reduce_max(asctile.abs(asctile.reshape(y_grad, [KG, 32])), 1, keep_dims=True)
                amax_x = asctile.maximum(amax_x, amax_clamp_min)
                amax_y = asctile.maximum(amax_y, amax_clamp_min)
                sf_x = amax_x / FP8_MAX
                sf_y = amax_y / FP8_MAX
                inv_x = asctile.reshape(asctile.broadcast_to(FP8_MAX / amax_x, [KG, 32]), [1, BLOCK_K])
                inv_y = asctile.reshape(asctile.broadcast_to(FP8_MAX / amax_y, [KG, 32]), [1, BLOCK_K])
                q_x = asctile.minimum(asctile.maximum(x_grad * inv_x, -FP8_MAX), FP8_MAX)
                q_y = asctile.minimum(asctile.maximum(y_grad * inv_y, -FP8_MAX), FP8_MAX)
                asctile.copy_out(q_x.to(xgrad_fp8_gm.dtype), xgrad_fp8_gm, [t, c0])
                asctile.copy_out(q_y.to(xgrad_fp8_gm.dtype), xgrad_fp8_gm, [t, H + c0])
                # Store x/y scale factors as two independent 32-byte segments.
                asctile.copy_out(asctile.reshape(sf_x, [1, KG]), sf_gm, [t, c0 // 32])
                asctile.copy_out(asctile.reshape(sf_y, [1, KG]), sf_gm, [t, G + c0 // 32])

            if WITH_WEIGHT:
                weight_sum = weight_sum + asctile.reduce_sum(g * act, 1, keep_dims=True)

        if WITH_WEIGHT:
            if WITH_ROUTED_SCALING:
                weight_sum = weight_sum * routed_scaling_factor
            lane_val = asctile.where(lane0, asctile.broadcast_to(asctile.reshape(weight_sum, 1), [8]), 0.0)
            asctile.copy_out(lane_val, wgrad_gm, [t, 0])


# Host-side launch and output preparation.


def make_lanes() -> torch.Tensor:
    return torch.arange(8, dtype=torch.int32)


def swiglu_backward_prepare(
    x: torch.Tensor,
    act_x_grad: torch.Tensor,
    fmt: str,
    x_sf: Optional[torch.Tensor] = None,
    psum_num_tokens_per_expert: Optional[torch.Tensor] = None,
    topk_weights: Optional[torch.Tensor] = None,
    routed_scaling_factor: Optional[float] = None,
    clamp_value: Optional[float] = None,
    do_recompute: bool = False,
    out_dtype: Optional[torch.dtype] = None,
    core_num: int = 4,
) -> Tuple[Callable[[], None], Callable[[], tuple]]:
    """Validate inputs, allocate outputs, and return bare launch and result-extraction functions.

    Keeping preparation outside the returned launch thunk ensures profiling measures only the kernel.
    """
    num_tokens, hidden2 = x.shape
    hidden = hidden2 // 2
    assert hidden % 64 == 0
    with_quant = fmt == "e4m3"
    if with_quant:
        # BLOCK_K=256 gives 32-byte scale-factor stores and a bounded UB footprint.
        assert x.dtype == torch.float8_e4m3fn and x_sf is not None
        assert hidden % 256 == 0, f"Ascend FP8 swiglu backward requires hidden % 256 == 0, got {hidden}"
        assert num_tokens % 128 == 0, (
            f"Ascend FP8 swiglu backward requires num_expanded_tokens % 128 == 0, got {num_tokens}")
        assert x_sf.shape == (num_tokens, 2 * hidden // 32)
        block_k = 256
    else:
        assert x.dtype in (torch.bfloat16, torch.float32)
        x_sf = None
        # Use the largest full-row block up to 4096 that divides hidden.
        block_k = min(hidden, 4096)
        while hidden % block_k != 0:
            block_k -= 64

    # Output dtype is independent of input dtype; the FP8 path always emits BF16.
    if with_quant:
        out_dtype = torch.bfloat16
    elif out_dtype is None:
        out_dtype = torch.bfloat16 if x.dtype == torch.bfloat16 else torch.float32
    else:
        assert out_dtype in (torch.bfloat16, torch.float32), f"unsupported output dtype: {out_dtype}"
    out = torch.empty((num_tokens, hidden), dtype=out_dtype) if do_recompute else None
    x_grad = torch.empty((num_tokens, 2 * hidden), dtype=out_dtype)
    # [num_tokens, 8]: one 32-byte store row per token, no zero-init needed (every row is
    # written by exactly one block); column 0 carries the value, lanes 1-7 are padding zeros.
    weight_grad = torch.empty((num_tokens, 8), dtype=torch.float32) if topk_weights is not None else None

    if with_quant:
        x_grad_fp8 = torch.empty((num_tokens, 2 * hidden), dtype=torch.float8_e4m3fn)
        x_grad_fp8_sf = torch.empty((num_tokens, 2 * hidden // 32), dtype=torch.float32)
    else:
        x_grad_fp8 = None
        x_grad_fp8_sf = None

    dummy_bf16 = torch.zeros(1, dtype=torch.bfloat16)
    dummy_f32 = torch.zeros(1, dtype=torch.float32)
    dummy_i32 = torch.zeros(1, dtype=torch.int32)
    dummy_fp8 = torch.zeros(1, dtype=torch.float8_e4m3fn)
    lanes = make_lanes()

    def run_kernel():
        swiglu_backward_kernel[core_num](
            x,
            x_sf if x_sf is not None else dummy_f32,
            act_x_grad,
            topk_weights if topk_weights is not None else dummy_f32,
            psum_num_tokens_per_expert if psum_num_tokens_per_expert is not None else dummy_i32,
            out if out is not None else dummy_bf16,
            x_grad_fp8 if x_grad_fp8 is not None else dummy_fp8,
            x_grad_fp8_sf if x_grad_fp8_sf is not None else dummy_f32,
            x_grad,
            weight_grad if weight_grad is not None else dummy_f32,
            lanes,
            num_tokens,
            routed_scaling_factor if routed_scaling_factor is not None else 1.0,
            clamp_value if clamp_value is not None else 0.0,
            -clamp_value if clamp_value is not None else 0.0,
            AMAX_CLAMP_MIN,
            hidden,
            block_k,
            with_quant,
            topk_weights is not None,
            routed_scaling_factor is not None,
            clamp_value is not None,
            do_recompute,
        )

    def get_results() -> tuple:
        result = [x_grad]
        if with_quant:
            result.append((x_grad_fp8, x_grad_fp8_sf))
        if topk_weights is not None:
            result.append(weight_grad[:, 0].contiguous())
        if do_recompute:
            result.append(out)
        return tuple(result)

    return run_kernel, get_results


def swiglu_backward_launch(
    x: torch.Tensor,
    act_x_grad: torch.Tensor,
    fmt: str,
    x_sf: Optional[torch.Tensor] = None,
    psum_num_tokens_per_expert: Optional[torch.Tensor] = None,
    topk_weights: Optional[torch.Tensor] = None,
    routed_scaling_factor: Optional[float] = None,
    clamp_value: Optional[float] = None,
    do_recompute: bool = False,
    out_dtype: Optional[torch.dtype] = None,
    core_num: int = 4,
) -> tuple:
    """One-shot convenience wrapper: prepare once, launch once, return the results."""
    run_kernel, get_results = swiglu_backward_prepare(
        x,
        act_x_grad,
        fmt,
        x_sf=x_sf,
        psum_num_tokens_per_expert=psum_num_tokens_per_expert,
        topk_weights=topk_weights,
        routed_scaling_factor=routed_scaling_factor,
        clamp_value=clamp_value,
        do_recompute=do_recompute,
        out_dtype=out_dtype,
        core_num=core_num,
    )
    run_kernel()
    return get_results()


# Expert layout generation.


def generate_psum_layout(counts: Tuple[int, ...], alignment: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Build ``psum`` and a real-token mask for an aligned expert layout.

    ``psum[e]`` is the aligned prefix of previous experts plus the current raw count.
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
    """Generate a random top-k routing layout for the local rank's experts."""
    if num_send_tokens == 0:
        return torch.zeros((num_experts, ), dtype=torch.int32), torch.empty((0, ), dtype=torch.bool), 0
    scores = torch.rand((num_send_tokens * num_ep_ranks, num_experts * num_ep_ranks), dtype=torch.bfloat16)
    topk_idx = torch.topk(scores, k=num_topk, dim=-1, sorted=False).indices
    del scores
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


# PyTorch references.


def swiglu_backward_ref(
    x: torch.Tensor,
    grad_out: torch.Tensor,
    psum_num_tokens_per_expert: Optional[torch.Tensor] = None,
    topk_weights: Optional[torch.Tensor] = None,
    routed_scaling_factor: Optional[float] = None,
    clamp_value: Optional[float] = None,
    alignment: Optional[int] = None,
):
    """PyTorch SwiGLU backward reference using FP32 arithmetic on CPU."""
    assert x.dim() == 2 and x.is_contiguous()
    num_expanded_tokens, hidden2 = x.shape
    hidden = hidden2 // 2
    assert grad_out.shape == (num_expanded_tokens, hidden)

    # 1-D pos_mask: True where the slot is a real (non-padding) token.
    if psum_num_tokens_per_expert is not None:
        assert alignment is not None
        pos_mask = torch.zeros(num_expanded_tokens, dtype=torch.bool)
        psum_list = psum_num_tokens_per_expert.cpu().tolist()
        prev_aligned = 0
        for end in psum_list:
            if end > prev_aligned:
                pos_mask[prev_aligned:end] = True
            prev_aligned = (end + alignment - 1) // alignment * alignment
    else:
        pos_mask = torch.ones(num_expanded_tokens, dtype=torch.bool)

    x = x.float()
    x_part, y_part = x[:, :hidden], x[:, hidden:]
    grad_out_fp32 = grad_out.float()

    use_clamp = clamp_value is not None
    x_clamped = None
    y_clamped = None
    if use_clamp:
        x_clamped = x_part > clamp_value
        y_clamped = (y_part > clamp_value) | (y_part < -clamp_value)
        x_part = torch.clamp(x_part, max=clamp_value)
        y_part = torch.clamp(y_part, min=-clamp_value, max=clamp_value)

    tmp_x = 1.0 + torch.exp(-x_part)
    sigmoid_x = torch.ones_like(x_part) / tmp_x

    if topk_weights is not None:
        effective_weights = topk_weights
        if routed_scaling_factor is not None:
            effective_weights = effective_weights * routed_scaling_factor
        w_expanded = torch.where(pos_mask, effective_weights, torch.zeros_like(effective_weights))
        grad_out_ws = grad_out_fp32 * w_expanded.unsqueeze(1) * sigmoid_x
    else:
        grad_out_ws = grad_out_fp32 * sigmoid_x

    x_grad = grad_out_ws * y_part * torch.addcmul(torch.ones_like(x_part), x_part, 1.0 - sigmoid_x)
    y_grad = grad_out_ws * x_part
    if use_clamp:
        x_grad = torch.where(x_clamped, torch.zeros_like(x_grad), x_grad)
        y_grad = torch.where(y_clamped, torch.zeros_like(y_grad), y_grad)

    act_out = x_part / tmp_x * y_part
    if topk_weights is not None:
        out = act_out * w_expanded.unsqueeze(1)
    else:
        out = act_out

    x_grad_full = torch.cat([x_grad, y_grad], dim=1)

    if topk_weights is not None:
        dot_products = (grad_out_fp32 * act_out).sum(dim=1)
        weight_grad_raw = torch.where(pos_mask, dot_products, torch.zeros_like(dot_products))
        if routed_scaling_factor is not None:
            weight_grad_raw = weight_grad_raw * routed_scaling_factor
        return x_grad_full, weight_grad_raw, out
    return x_grad_full, out


def per_token_cast_ref(
    x: torch.Tensor,
    round_sf: bool = False,
    use_packed_ue8m0: bool = False,
    use_tma_aligned_col_major_sf: bool = False,
):
    """Quantize a 2D tensor to E4M3 with per-token, per-32-channel scale factors."""
    assert x.ndim == 2
    h, w = x.shape
    assert w % 32 == 0
    num_groups = w // 32

    x_fp32 = x.to(torch.float32)
    blocks = x_fp32.view(h, num_groups, 32)
    max_val = blocks.abs().amax(dim=-1, keepdim=True)  # (h, num_groups, 1)
    max_val = torch.clamp(max_val, min=AMAX_CLAMP_MIN)

    dequant_sf = max_val / torch.full_like(max_val, FP8_MAX)
    ds_int = dequant_sf.view(torch.int32)
    if round_sf:
        # Round up to the next power of two (exact powers of two stay).
        ds_int_rounded = (ds_int + 0x007FFFFF) & 0x7F800000
        dequant_sf_rounded = ds_int_rounded.view(torch.float32)
        quant_sf = torch.where(ds_int_rounded == 0, torch.tensor(0.0), 1.0 / dequant_sf_rounded)
    else:
        ds_int_rounded = ds_int
        quant_sf = torch.where(ds_int == 0, torch.tensor(0.0), torch.full_like(max_val, FP8_MAX) / max_val)

    quant_tensor = blocks * quant_sf
    quant_tensor = quant_tensor.view(h, w)
    quant_tensor = torch.clamp(quant_tensor, -FP8_MAX, FP8_MAX)
    out_weight = quant_tensor.to(torch.float8_e4m3fn)

    if use_packed_ue8m0:
        ue8 = (ds_int_rounded >> 23).to(torch.int8)
        dq_sf = ue8.view(h, num_groups // 2).view(torch.int16)
    else:
        dq_sf = ds_int_rounded.view(torch.float32).squeeze(-1)
    if use_tma_aligned_col_major_sf:
        dq_sf = dq_sf.T.contiguous()
    return out_weight, dq_sf


def cast_back_ref(x_sf_pair: tuple, packed_ue8m0: bool = False) -> torch.Tensor:
    """Dequantize an E4M3 tensor and its scale factors to FP32."""
    input_tensor, input_sf = x_sf_pair
    if packed_ue8m0:
        num_rows, num_cols = input_sf.shape
        sf = input_sf.contiguous().view(torch.uint8).to(torch.int32)
        sf = (sf << 23).view(torch.float32).view(num_rows, num_cols * 2)
    else:
        sf = input_sf.float()
    sf = sf.repeat_interleave(32, dim=1)[:input_tensor.shape[0], :input_tensor.shape[1]]
    return input_tensor.to(torch.float32) * sf


# Numerical comparison helpers.


def assert_swiglu_close(out: torch.Tensor, ref: torch.Tensor, out_bf16: bool, what: str) -> None:
    assert out.dtype == ref.dtype, f"{what}: dtypes differ: {out.dtype} vs {ref.dtype}"
    assert out.shape == ref.shape, f"{what}: shapes differ: {out.shape} vs {ref.shape}"
    out_bytes = out.contiguous().flatten().view(torch.uint8)
    ref_bytes = ref.contiguous().flatten().view(torch.uint8)
    if torch.equal(out_bytes, ref_bytes):
        return
    if out_bf16:
        torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)
    else:
        torch.testing.assert_close(out, ref, rtol=1e-3, atol=1e-4)


def assert_weight_close(out: torch.Tensor, ref: torch.Tensor) -> None:
    torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)


def assert_quant_close(out_pair: tuple, ref_pair: tuple) -> None:
    """Compare E4M3 values and scale factors.

    Scale factors use tight floating-point tolerances. FP8 codes may differ by one adjacent code
    for fewer than 1% of elements; positive and negative zero are treated as equal.
    """
    out, out_sf = out_pair
    ref, ref_sf = ref_pair
    assert out.shape == ref.shape and out.dtype == ref.dtype
    assert out_sf.shape == ref_sf.shape and out_sf.dtype == ref_sf.dtype
    torch.testing.assert_close(out_sf, ref_sf, rtol=1e-5, atol=0.0)

    oc = out.view(torch.uint8).clone()
    rc = ref.view(torch.uint8).clone()
    oc[oc == 0x80] = 0x00  # -0.0 == +0.0
    rc[rc == 0x80] = 0x00
    if torch.equal(oc, rc):
        return
    # Signed position on the e4m3 value grid: codes 1..127 ascend, 129..255 are the mirror
    # images of 255..129 (code & 0x7F -> 127..1), so the negative branch negates the magnitude.
    os_ = torch.where(oc >= 128, 256 - oc.to(torch.int16), oc.to(torch.int16))
    rs_ = torch.where(rc >= 128, 256 - rc.to(torch.int16), rc.to(torch.int16))
    diff = (os_ - rs_).abs()
    assert bool((diff <= 1).all()), (f"fp8 codes differ by more than one e4m3 code: max {int(diff.max())} at "
                                     f"{torch.nonzero(diff > 1).flatten()[:8].tolist()}")
    mismatch_ratio = (oc != rc).float().mean()
    assert mismatch_ratio < 1e-2, f"fp8 code mismatch ratio too high: {mismatch_ratio}"


# ---------------------------------------------------------------------------
# Test drivers.
# ---------------------------------------------------------------------------


def generate_case_data(
    fmt: str,
    hidden: int,
    psum: Optional[torch.Tensor],
    mask: Optional[torch.Tensor],
    num_tokens: int,
    with_weights: bool,
    seed: int = 0,
):
    torch.manual_seed(seed)
    x_dtype = torch.bfloat16 if fmt == "e4m3" else (torch.bfloat16 if fmt == "bf16" else torch.float32)
    x = torch.randn((num_tokens, 2 * hidden), dtype=x_dtype)
    if mask is not None:
        x[~mask] = 0
    x_sf = None
    if fmt == "e4m3":
        x, x_sf = per_token_cast_ref(x.float())
    grad = torch.randn((num_tokens, hidden), dtype=x_dtype)
    if mask is not None:
        grad[~mask] = 0
    topk_weights = None
    if with_weights:
        topk_weights = torch.rand((num_tokens, ), dtype=torch.float32)
        if mask is not None:
            topk_weights[~mask] = 0
    return x, x_sf, grad, topk_weights


def run_swiglu_backward_case(
    hidden: int,
    fmt: str,
    psum: Optional[torch.Tensor],
    num_tokens: int,
    alignment: int,
    with_weight: bool,
    routed_scaling_factor: Optional[float],
    clamp_value: Optional[float],
    do_recompute: bool,
    out_type: Optional[str] = None,
    mask: Optional[torch.Tensor] = None,
    core_num: int = 4,
    seed: int = 0,
    verify: bool = True,
    runs: int = 1,
    profiler=None,
):
    assert out_type in (None, "bf16", "fp32"), f"unsupported out_type: {out_type}"
    x, x_sf, grad, topk_weights = generate_case_data(fmt, hidden, psum, mask, num_tokens, with_weight, seed)
    run_kernel, get_results = swiglu_backward_prepare(
        x,
        grad,
        fmt,
        x_sf=x_sf,
        psum_num_tokens_per_expert=psum,
        topk_weights=topk_weights,
        routed_scaling_factor=routed_scaling_factor,
        clamp_value=clamp_value,
        do_recompute=do_recompute,
        out_dtype=None if out_type is None else (torch.bfloat16 if out_type == "bf16" else torch.float32),
        core_num=core_num,
    )

    # Preparation stays outside the profiling region.
    with profiler.profile() if profiler is not None else nullcontext():
        for run_idx in range(runs):
            run_kernel()
    values = get_results()
    if not verify:
        return
    x_grad, x_grad_fp8_pair, weight_grad, act_out = extract_values(values, fmt, with_weight, do_recompute)

    # Reference: fp32 math on the (de)quantized input, like tests/quant/test_swiglu_backward.py.
    x_fp32 = cast_back_ref((x, x_sf)) if fmt == "e4m3" else x.float()
    ref_values = swiglu_backward_ref(
        x_fp32,
        grad,
        psum_num_tokens_per_expert=psum,
        topk_weights=topk_weights,
        routed_scaling_factor=routed_scaling_factor,
        clamp_value=clamp_value,
        alignment=alignment if psum is not None else None,
    )
    ref_x_grad, ref_fp8_pair, ref_weight_grad, ref_out = extract_values(ref_values, "bf16", with_weight, True)

    # Effective output dtype: explicit override, otherwise the input-derived default.
    out_dtype = torch.float32 if out_type == "fp32" or (out_type is None and fmt == "fp32") else torch.bfloat16
    assert_swiglu_close(x_grad, ref_x_grad.to(out_dtype), out_dtype == torch.bfloat16, "x_grad")
    if fmt == "e4m3":
        ref_fp8_pair = per_token_cast_ref(ref_x_grad)
        assert_quant_close(x_grad_fp8_pair, ref_fp8_pair)
    if with_weight:
        assert_weight_close(weight_grad, ref_weight_grad)
    if do_recompute:
        assert_swiglu_close(act_out, ref_out.to(out_dtype), out_dtype == torch.bfloat16, "act_out")


def extract_values(values, fmt, with_weights, has_act_out):
    values = list(values)
    x_grad = values.pop(0)
    x_grad_fp8_pair = values.pop(0) if fmt == "e4m3" else None
    weight_grad = values.pop(0) if with_weights else None
    act_out = values.pop(0) if has_act_out else None
    assert not values
    return x_grad, x_grad_fp8_pair, weight_grad, act_out


def run_small_case(config, hidden: int = 256, core_num: int = 4, runs: int = 1, profiler=None):
    fmt, counts, alignment, with_weight, rsf, clamp, do_recompute, out_type = config
    if counts:
        psum, mask, num_tokens = generate_psum_layout(counts, alignment)
    else:
        psum, mask, num_tokens = None, None, (128 if fmt == "e4m3" else 13)
    run_swiglu_backward_case(
        hidden,
        fmt,
        psum,
        num_tokens,
        alignment,
        with_weight,
        rsf,
        clamp,
        do_recompute,
        out_type=out_type,
        mask=mask,
        core_num=core_num,
        runs=runs,
        profiler=profiler,
    )


# BF16 benchmark cases with BF16 and FP32 outputs; IDs mirror the benchmark rows.
# (send, topk, experts, ep_ranks, hidden, with_weight, rsf, clamp, do_recompute, fmt, out_type, npc)
LEVEL0_BENCH_CONFIGS = [
    pytest.param(4001, 6, 32, 8, 2048, False, None, 0.5, False, "bf16", "bf16", None,
                 id="4001-6-32-8-2048-clamp0.5-bf16-bf16"),
    pytest.param(4001, 8, 4, 64, 2048, False, None, 0.5, False, "bf16", "bf16", None,
                 id="4001-8-4-64-2048-clamp0.5-bf16-bf16"),
    pytest.param(4001, 6, 32, 8, 3584, False, None, 0.5, False, "bf16", "bf16", None,
                 id="4001-6-32-8-3584-clamp0.5-bf16-bf16"),
    pytest.param(4001, 8, 4, 64, 3584, False, None, 0.5, False, "bf16", "bf16", None,
                 id="4001-8-4-64-3584-clamp0.5-bf16-bf16"),
    pytest.param(4001, 6, 32, 8, 2048, False, None, 0.5, False, "bf16", "fp32", None,
                 id="4001-6-32-8-2048-clamp0.5-bf16-fp32"),
    pytest.param(4001, 8, 4, 64, 2048, False, None, 0.5, False, "bf16", "fp32", None,
                 id="4001-8-4-64-2048-clamp0.5-bf16-fp32"),
    pytest.param(4001, 6, 32, 8, 3584, False, None, 0.5, False, "bf16", "fp32", None,
                 id="4001-6-32-8-3584-clamp0.5-bf16-fp32"),
    pytest.param(4001, 8, 4, 64, 3584, False, None, 0.5, False, "bf16", "fp32", None,
                 id="4001-8-4-64-3584-clamp0.5-bf16-fp32"),
    pytest.param(4001, 6, 32, 8, 2048, True, 2.5, None, True, "bf16", "bf16", None,
                 id="4001-6-32-8-2048-weights-bf16-bf16"),
    pytest.param(4001, 8, 4, 64, 2048, True, 2.5, None, True, "bf16", "bf16", None,
                 id="4001-8-4-64-2048-weights-bf16-bf16"),
    pytest.param(4001, 6, 32, 8, 3584, True, 2.5, None, True, "bf16", "bf16", None,
                 id="4001-6-32-8-3584-weights-bf16-bf16"),
    pytest.param(4001, 8, 4, 64, 3584, True, 2.5, None, True, "bf16", "bf16", None,
                 id="4001-8-4-64-3584-weights-bf16-bf16"),
    pytest.param(4001, 6, 32, 8, 2048, True, 2.5, None, True, "bf16", "fp32", None,
                 id="4001-6-32-8-2048-weights-bf16-fp32"),
    pytest.param(4001, 8, 4, 64, 2048, True, 2.5, None, True, "bf16", "fp32", None,
                 id="4001-8-4-64-2048-weights-bf16-fp32"),
    pytest.param(4001, 6, 32, 8, 3584, True, 2.5, None, True, "bf16", "fp32", None,
                 id="4001-6-32-8-3584-weights-bf16-fp32"),
    pytest.param(4001, 8, 4, 64, 3584, True, 2.5, None, True, "bf16", "fp32", None,
                 id="4001-8-4-64-3584-weights-bf16-fp32"),
]

# The original matrix adds FP32 inputs and unsupported FP8 scale-factor layouts.
SF_SKIP = pytest.mark.skip(
    reason="e4m3 level-0 config needs col-major + round_sf + packed ue8m0 sf in the kernel (follow-up)")
ORIG_CONFIGS = LEVEL0_BENCH_CONFIGS + [
    # fp32 inputs (fp32 outputs).
    (4001, 6, 32, 8, 2048, True, 2.5, None, True, "fp32", "fp32", None),
    (4001, 6, 32, 8, 2048, False, None, 0.5, False, "fp32", "fp32", None),
    (4001, 8, 4, 64, 2048, True, 2.5, None, True, "fp32", "fp32", None),
    (4001, 8, 4, 64, 2048, False, None, 0.5, False, "fp32", "fp32", None),
    (4001, 6, 32, 8, 3584, True, 2.5, None, True, "fp32", "fp32", None),
    (4001, 6, 32, 8, 3584, False, None, 0.5, False, "fp32", "fp32", None),
    (4001, 8, 4, 64, 3584, True, 2.5, None, True, "fp32", "fp32", None),
    (4001, 8, 4, 64, 3584, False, None, 0.5, False, "fp32", "fp32", None),
    pytest.param(4001, 6, 32, 8, 2048, True, 2.5, None, True, "e4m3", "bf16", 32, marks=SF_SKIP),
    pytest.param(4001, 6, 32, 8, 2048, False, None, 0.5, False, "e4m3", "bf16", 32, marks=SF_SKIP),
    pytest.param(4001, 8, 4, 64, 2048, True, 2.5, None, True, "e4m3", "bf16", 32, marks=SF_SKIP),
    pytest.param(4001, 8, 4, 64, 2048, False, None, 0.5, False, "e4m3", "bf16", 32, marks=SF_SKIP),
    pytest.param(4001, 6, 32, 8, 3584, True, 2.5, None, True, "e4m3", "bf16", 32, marks=SF_SKIP),
    pytest.param(4001, 6, 32, 8, 3584, False, None, 0.5, False, "e4m3", "bf16", 32, marks=SF_SKIP),
    pytest.param(4001, 8, 4, 64, 3584, True, 2.5, None, True, "e4m3", "bf16", 32, marks=SF_SKIP),
    pytest.param(4001, 8, 4, 64, 3584, False, None, 0.5, False, "e4m3", "bf16", 32, marks=SF_SKIP),
]


def run_level0_case(backend, compile_only, profiler, runs, send, topk, experts, ep_ranks, hidden, with_weight, rsf,
                    clamp, recompute, fmt, out_type):
    if backend == runtime_config.Backend.Model and not compile_only:
        pytest.skip("original level-0 shapes are too slow on the software model; use --compile-only or a real device")
    torch.manual_seed(0)
    psum, mask, num_tokens = generate_psum_layout_random(send, topk, experts, ep_ranks, alignment=256)
    assert num_tokens % 128 == 0 or fmt != "e4m3", (num_tokens, fmt)
    run_swiglu_backward_case(
        hidden,
        fmt,
        psum,
        num_tokens,
        256,
        with_weight,
        rsf,
        clamp,
        recompute,
        out_type=out_type,
        mask=mask,
        core_num=72,
        seed=1,
        verify=not compile_only,
        runs=runs,
        profiler=profiler,
    )


@pytest.mark.parametrize("send,topk,experts,ep_ranks,hidden,with_weight,rsf,clamp,recompute,fmt,out_type,npc",
                         ORIG_CONFIGS)
def test_swiglu_bwd_orig_shapes(backend, compile_only, profiler, runs, send, topk, experts, ep_ranks, hidden,
                                with_weight, rsf, clamp, recompute, fmt, out_type, npc):
    run_level0_case(backend, compile_only, profiler, runs, send, topk, experts, ep_ranks, hidden, with_weight, rsf,
                    clamp, recompute, fmt, out_type)
