# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""AscTile fused RMSNorm forward with residual, weight, RSTD, and FP8 outputs.

The kernel flattens batch dimensions into rows, normalizes each row in FP32 as
``rstd = rsqrt(mean(x * x) + eps)``, and applies optional weight and output scaling.
Partial row tiles use ``real_shape``; quantization is performed per 32-channel group.

Reference: https://github.com/deepseek-ai/TileKernels/blob/main/tile_kernels/quant/norm_forward_asc.py
"""

from contextlib import nullcontext

from asc.experimental import asctile
import pytest
import torch

E4M3_MAX = 448.0
CLAMP_MIN = 1e-4
SF_BLOCK = 32
HIDDEN_ALIGN = 256
# Sentinel values used to detect out-of-bounds row writes in padded output allocations.
SENTINELS = {torch.float32: -9876.5, torch.bfloat16: -9876.5, torch.float8_e4m3fn: -448.0, torch.int8: -100}


def check_tail_untouched(tensor: torch.Tensor, num_rows: int) -> None:
    """Assert the kernel never wrote the padded rows past num_rows."""
    tail = tensor[num_rows:]
    if tail.numel() == 0:
        return
    sentinel = torch.full(tail.shape, SENTINELS[tensor.dtype], dtype=tensor.dtype)
    assert torch.equal(tail.float(), sentinel.float()), \
        f"kernel wrote out-of-bounds rows past num_rows={num_rows} into a {tensor.dtype} output"


def check_untouched(tensor: torch.Tensor) -> None:
    """Assert the kernel never touched this output of a disabled feature."""
    sentinel = torch.full(tensor.shape, SENTINELS[tensor.dtype], dtype=tensor.dtype)
    assert torch.equal(tensor.float(), sentinel.float()), \
        f"kernel wrote the output of a disabled feature ({tensor.dtype} tensor)"


@asctile.jit(reuse_alloc=True, vf_fusion=True)
def norm_forward_kernel(x_ptr: asctile.GlobalAddress, weight_ptr: asctile.GlobalAddress,
                        residual_ptr: asctile.GlobalAddress, out_ptr: asctile.GlobalAddress,
                        out_sf_ptr: asctile.GlobalAddress, out_bf16_ptr: asctile.GlobalAddress,
                        rstd_ptr: asctile.GlobalAddress, residual_out_ptr: asctile.GlobalAddress, num_rows: int,
                        hidden: asctile.ConstExpr, eps: asctile.ConstExpr, out_scale: asctile.ConstExpr,
                        with_weight: asctile.ConstExpr, with_residual: asctile.ConstExpr, with_rstd: asctile.ConstExpr,
                        with_out_bf16: asctile.ConstExpr, with_sf: asctile.ConstExpr, use_ue8m0: asctile.ConstExpr,
                        ub_factor: asctile.ConstExpr):
    """Fused RMSNorm with optional residual/weight and FP8 e4m3 quantization; see norm_forward_golden."""
    num_alloc = asctile.ceildiv(num_rows, ub_factor) * ub_factor
    num_groups = hidden // SF_BLOCK
    x_gm = asctile.global_tensor(x_ptr, [num_rows, hidden])
    out_gm = asctile.global_tensor(out_ptr, [num_alloc, hidden])
    # SF scale factors are stored flattened (1D) to avoid the 32-byte 2D alignment limit at small hidden.
    out_sf_gm = asctile.global_tensor(out_sf_ptr, [num_alloc * num_groups])
    out_bf16_gm = asctile.global_tensor(out_bf16_ptr, [num_alloc, hidden])
    rstd_gm = asctile.global_tensor(rstd_ptr, [num_alloc])
    residual_gm = asctile.global_tensor(residual_ptr, [num_rows, hidden])
    residual_out_gm = asctile.global_tensor(residual_out_ptr, [num_alloc, hidden])
    if with_weight:
        weight_gm = asctile.global_tensor(weight_ptr, [hidden])
        # Load and broadcast the scaled weight once per core, outside the tile loop.
        w32 = asctile.copy_in(weight_gm, [0], [hidden]).to(asctile.float32)
        wb = asctile.broadcast_to(w32 * out_scale, [ub_factor, hidden])
    num_tiles = asctile.ceildiv(num_rows, ub_factor)
    loop_num = asctile.ceildiv(num_tiles, asctile.block_num())
    for i in asctile.range(loop_num):
        tile = asctile.block_idx() + i * asctile.block_num()
        if tile < num_tiles:
            row_base = tile * ub_factor
            cur_rows = num_rows - row_base
            cur_rows = ub_factor if cur_rows > ub_factor else cur_rows
            x = asctile.copy_in(x_gm, [row_base, 0], [ub_factor, hidden], real_shape=[cur_rows, hidden], pad_value=0.0)
            # Without quantization the norm output is written back in the input dtype (bf16 or fp32).
            x_dtype = x.dtype
            if with_residual:
                # The reference adds the residual in the input dtype and writes the sum back out.
                residual = asctile.copy_in(residual_gm, [row_base, 0], [ub_factor, hidden],
                                           real_shape=[cur_rows, hidden], pad_value=0.0)
                x = x + residual
                asctile.copy_out(x, residual_out_gm, [row_base, 0], real_shape=[cur_rows, hidden])
            xf = x.to(asctile.float32)
            rstd = asctile.rsqrt(asctile.reduce_sum(xf * xf, 1, keep_dims=True) * (1.0 / hidden) + eps)
            if with_rstd:
                asctile.copy_out(rstd.reshape([ub_factor]), rstd_gm, [row_base], real_shape=[cur_rows])
            if with_weight:
                y = xf * rstd * wb
            else:
                y = xf * rstd * out_scale
            if with_sf:
                # Per-(1, 32)-group scale factors rounded to a power of two (reference round_sf path).
                yr = y.reshape([ub_factor, num_groups, SF_BLOCK])
                amax = asctile.reduce_max(asctile.abs(yr), 2, keep_dims=True)
                clamped = asctile.maximum(amax, CLAMP_MIN)
                expnt = asctile.ceil(asctile.log2(clamped * (1.0 / E4M3_MAX)))
                inv = asctile.exp2(asctile.negative(expnt))
                quantized = (yr * inv).to(asctile.float8_e4m3fn, asctile.RoundMode.Rint).reshape([ub_factor, hidden])
                asctile.copy_out(quantized, out_gm, [row_base, 0], real_shape=[cur_rows, hidden])
                if use_ue8m0:
                    # ue8m0 scale factor: the exponent byte (uint8 bit pattern stored as int8).
                    # f32 -> i8 is not a supported cast; go through f16 (the byte value is exact there).
                    # The f16 -> i8 cast saturates at 127, so wrap bytes above 127 (expnt > 0) in the
                    # float domain to reproduce the reference's exponent-bit extraction.
                    byte = expnt + 127.0
                    byte = asctile.where(asctile.greater(byte, 127.5), byte - 256.0, byte)
                    sf_bytes = byte.to(asctile.float16, asctile.RoundMode.Rint).to(
                        asctile.int8, asctile.RoundMode.Rint).reshape([ub_factor * num_groups])
                    asctile.copy_out(sf_bytes, out_sf_gm, [row_base * num_groups], real_shape=[cur_rows * num_groups])
                else:
                    sf = asctile.exp2(expnt).reshape([ub_factor * num_groups])
                    asctile.copy_out(sf, out_sf_gm, [row_base * num_groups], real_shape=[cur_rows * num_groups])
            else:
                asctile.copy_out(y.to(x_dtype), out_gm, [row_base, 0], real_shape=[cur_rows, hidden])
            if with_out_bf16:
                # Unquantized bf16 copy of y for consumers that cannot take FP8.
                asctile.copy_out(y.to(asctile.bfloat16), out_bf16_gm, [row_base, 0], real_shape=[cur_rows, hidden])


def get_ub_factor(hidden: int) -> int:
    """Return rows per tile, using fewer rows as hidden size grows to bound UB usage.

    At least two rows are required so RSTD stores use the multi-element DMA path rather than
    sharing a 32-byte scalar-write granule between adjacent cores.
    """
    return max(2, 8192 // hidden)


def assert_mixed_close(actual: torch.Tensor, golden: torch.Tensor, rtol: float, atol: float, max_abs_error_limit: float,
                       label: str) -> None:
    """Mixed tolerance check: |actual - golden| <= atol + rtol * |golden| per element."""
    actual = actual.float()
    golden = golden.float()
    error = (actual - golden).abs()
    matched = error <= (atol + rtol * golden.abs())
    matched_ratio = matched.float().mean().item()
    max_abs_error = error.max().item()
    assert matched_ratio >= 0.99, f"{label}: matched_ratio={matched_ratio:.6f} < 0.99, max_abs_error={max_abs_error}"
    assert max_abs_error <= max_abs_error_limit, f"{label}: max_abs_error={max_abs_error} > {max_abs_error_limit}"


def assert_norm_forward_close(actual: dict, golden: dict, with_sf: bool) -> None:
    """Compare kernel outputs against the golden with the ops precision standard tolerances."""
    if with_sf:
        # Dequantize (broadcast SF over each 32-element group) and compare with FP8 E4M3 tolerances.
        actual_q = actual["out"].float().reshape(*actual["out"].shape[:-1], -1, SF_BLOCK)
        golden_q = golden["out"].float().reshape(*golden["out"].shape[:-1], -1, SF_BLOCK)
        if actual["out_sf"].dtype == torch.int8:
            # UE8M0 bytes must match exactly and decode as exp2(byte - 127).
            assert torch.equal(actual["out_sf"], golden["out_sf"]), "out_sf (ue8m0 bytes) mismatch"
            actual_sf = torch.exp2(actual["out_sf"].float() - 127).unsqueeze(-1)
            golden_sf = torch.exp2(golden["out_sf"].float() - 127).unsqueeze(-1)
        else:
            actual_sf = actual["out_sf"].float().unsqueeze(-1)
            golden_sf = golden["out_sf"].float().unsqueeze(-1)
            assert_mixed_close(actual["out_sf"], golden["out_sf"], 9.77e-4, 1.53e-5, 1e-2, "out_sf")
        assert_mixed_close(actual_q * actual_sf, golden_q * golden_sf, 0.25, 0.0625, 4.0, "out (dequantized)")
    else:
        assert_mixed_close(actual["out"], golden["out"], 1.56e-2, 1.56e-2, 1.0, "out (bf16)")
    if "out_bf16" in golden:
        assert_mixed_close(actual["out_bf16"], golden["out_bf16"], 1.56e-2, 1.56e-2, 1.0, "out_bf16")
    if "rstd" in golden:
        assert_mixed_close(actual["rstd"], golden["rstd"], 9.77e-4, 1.53e-5, 1e-2, "rstd")
    if "residual_out" in golden:
        assert_mixed_close(actual["residual_out"], golden["residual_out"], 1.56e-2, 1.56e-2, 1.0, "residual_out")


def norm_forward_golden(x: torch.Tensor, weight, residual, with_weight: bool = False, with_residual: bool = False,
                        with_rstd: bool = False, with_out_bf16: bool = False, with_sf: bool = False,
                        use_ue8m0: bool = False, out_scale: float = 1.0, eps: float = 1e-6) -> dict:
    """PyTorch golden replicating the reference semantics (FP32 math, input-dtype rounding where the kernel rounds)."""
    hidden = x.shape[-1]
    x2d = x.reshape(-1, hidden)
    if with_residual:
        # The reference adds the residual in the input dtype: torch elementwise adds upcast to
        # FP32 and round back, so this is bitwise equal to the kernel's dtype-native add.
        x_eff = (x2d.float() + residual.reshape(-1, hidden).float()).to(x.dtype)
    else:
        x_eff = x2d
    xf = x_eff.float()
    square_sum = (xf * xf).sum(-1, keepdim=True)
    rstd = torch.rsqrt(square_sum / hidden + eps)
    y = xf * rstd
    if with_weight:
        y = y * (weight.float() * out_scale)
    else:
        y = y * out_scale
    out = {}
    if with_residual:
        out["residual_out"] = x_eff.reshape(x.shape[:-1] + (hidden, ))
    if with_rstd:
        out["rstd"] = rstd.reshape(x.shape[:-1])
    if with_out_bf16:
        out["out_bf16"] = y.to(torch.bfloat16).reshape(x.shape[:-1] + (hidden, ))
    if with_sf:
        num_groups = hidden // SF_BLOCK
        yr = y.reshape(-1, num_groups, SF_BLOCK)
        amax = yr.abs().amax(dim=-1, keepdim=True)
        clamped = amax.clamp_min(CLAMP_MIN)
        # Multiply by the reciprocal (as the kernel and the reference do) to avoid a 1-ulp
        # boundary discrepancy against the NPU arithmetic.
        expnt = torch.ceil(torch.log2(clamped * (1.0 / E4M3_MAX)))
        sf = torch.exp2(expnt)
        quantized = (yr * torch.exp2(-expnt)).to(torch.float8_e4m3fn)
        out["out"] = quantized.reshape(x.shape[:-1] + (hidden, ))
        if use_ue8m0:
            out["out_sf"] = (expnt + 127).to(torch.int8).reshape(x.shape[:-1] + (num_groups, ))
        else:
            out["out_sf"] = sf.reshape(x.shape[:-1] + (num_groups, ))
    else:
        out["out"] = y.to(x.dtype).reshape(x.shape[:-1] + (hidden, ))
    return out


def norm_forward_launch(x: torch.Tensor, weight, residual, with_weight: bool = False, with_residual: bool = False,
                        with_rstd: bool = False, with_out_bf16: bool = False, with_sf: bool = False,
                        use_ue8m0: bool = False, out_scale: float = 1.0, eps: float = 1e-6, core_num: int = 16,
                        runs: int = 1, profiler=None, compile_only: bool = False) -> dict:
    """Allocate sentinel-padded outputs, flatten batch to [M, H] and launch the asctile kernel.

    With ``runs`` > 1 the kernel is launched repeatedly inside ``profiler.profile()`` (when a
    profiler is given) to collect performance data, like the target/ tests do. The outputs are
    deterministic, so repeated launches do not affect the correctness checks. With ``compile_only``
    the launches are dry runs, so sentinel and result validation is skipped.
    """
    hidden = x.shape[-1]
    assert hidden % HIDDEN_ALIGN == 0, f"hidden must be a multiple of {HIDDEN_ALIGN}, got {hidden}"
    num_rows = x.numel() // hidden
    num_groups = hidden // SF_BLOCK
    ub_factor = get_ub_factor(hidden)
    num_alloc = ((num_rows + ub_factor - 1) // ub_factor) * ub_factor
    x2d = x.reshape(num_rows, hidden).contiguous()
    residual2d = residual.reshape(num_rows, hidden).contiguous() if residual is not None else x2d
    weight_arg = weight.contiguous() if weight is not None else x2d

    def alloc_padded(shape_tail, dtype):
        """Allocate an output with sentinel-filled padding rows past num_rows."""
        tensor = torch.full((num_alloc, ) + shape_tail, SENTINELS[dtype], dtype=dtype)
        return tensor

    out = alloc_padded((hidden, ), torch.float8_e4m3fn if with_sf else x.dtype)
    out_sf = alloc_padded((num_groups, ), torch.int8 if use_ue8m0 else torch.float32)
    out_bf16 = alloc_padded((hidden, ), torch.bfloat16)
    rstd = alloc_padded((), torch.float32)
    residual_out = alloc_padded((hidden, ), x.dtype)
    outputs = (out, out_sf, out_bf16, rstd, residual_out)
    with (profiler.profile() if profiler is not None else nullcontext()):
        for run_idx in range(runs):
            norm_forward_kernel[core_num](x2d, weight_arg, residual2d, out, out_sf, out_bf16, rstd, residual_out,
                                          num_rows, hidden, eps, out_scale, with_weight, with_residual, with_rstd,
                                          with_out_bf16, with_sf, use_ue8m0, ub_factor)
    if compile_only:
        return {}
    for tensor in outputs:
        check_tail_untouched(tensor, num_rows)
    # Outputs of disabled features must be completely untouched, not just in the padding rows.
    if not with_sf:
        check_untouched(out_sf)
    if not with_out_bf16:
        check_untouched(out_bf16)
    if not with_rstd:
        check_untouched(rstd)
    if not with_residual:
        check_untouched(residual_out)
    result = {}
    batch_shape = x.shape[:-1]
    if with_residual:
        result["residual_out"] = residual_out[:num_rows].reshape(batch_shape + (hidden, ))
    if with_rstd:
        result["rstd"] = rstd[:num_rows].reshape(batch_shape)
    if with_out_bf16:
        result["out_bf16"] = out_bf16[:num_rows].reshape(batch_shape + (hidden, ))
    result["out"] = out[:num_rows].reshape(batch_shape + (hidden, ))
    if with_sf:
        result["out_sf"] = out_sf[:num_rows].reshape(batch_shape + (num_groups, ))
    return result


# Core benchmark cases without quantization; output uses the input dtype.
CASES = [
    (False, True, torch.bfloat16, 4096, 512),
    (False, True, torch.bfloat16, 4096, 8001),
    (False, True, torch.bfloat16, 5120, 512),
    (False, True, torch.bfloat16, 5120, 8001),
    (False, True, torch.bfloat16, 7168, 512),
    (False, True, torch.bfloat16, 7168, 8001),
    (True, False, torch.bfloat16, 4096, 512),
    (True, False, torch.bfloat16, 4096, 8001),
    (False, True, torch.float32, 4096, 512),
    (False, True, torch.float32, 4096, 8001),
    (False, True, torch.float32, 5120, 512),
    (True, False, torch.float32, 4096, 8001),
    (True, False, torch.float32, 5120, 512),
    (True, False, torch.float32, 5120, 8001),
    (True, False, torch.float32, 7168, 512),
    (True, False, torch.float32, 7168, 8001),
]


@pytest.mark.parametrize("has_residual, with_rstd, dtype, hidden, num_tokens", CASES)
def test_norm_fwd_tilekernels_core(profiler, runs, compile_only, has_residual, with_rstd, dtype, hidden, num_tokens):
    torch.manual_seed(0)
    x = torch.randn(num_tokens, hidden, dtype=dtype)
    weight = torch.randn(hidden, dtype=dtype)
    residual = torch.randn(num_tokens, hidden, dtype=dtype) if has_residual else None
    kwargs = dict(with_weight=True, with_residual=has_residual, with_rstd=with_rstd)
    res = norm_forward_launch(x, weight, residual, core_num=72, runs=runs, profiler=profiler, compile_only=compile_only,
                              **kwargs)
    if compile_only:
        return
    golden = norm_forward_golden(x, weight, residual, **kwargs)
    # Use tight RSTD tolerances and require residual_out to be bitwise equal.
    torch.testing.assert_close(res["out"], golden["out"])
    if with_rstd:
        torch.testing.assert_close(res["rstd"], golden["rstd"], rtol=2e-6, atol=1e-7)
    if has_residual:
        assert torch.equal(res["residual_out"], golden["residual_out"]), "residual_out is not bitwise equal"
