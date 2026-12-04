# Copyright (c) 2026 AISS Group, Harbin Institute of Technology.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Generate input-independent HF RoPE constants with PyAsc on the NPU."""
import torch

import asc
import asc.lib.runtime as rt
import asc.runtime.config as config

from qwen3_pyasc.runtime.launch import launch
from qwen3_pyasc.model.scheduling import HF_MAX_CONTEXT


@asc.jit(kernel_type=config.KernelType.AIV_ONLY, insert_sync=False, auto_sync=False)
def _hf_rope_tables_kernel(inverse: asc.GlobalAddress, cosine: asc.GlobalAddress, sine: asc.GlobalAddress, rows: int,
                           half: asc.ConstExpr[int]):
    freq_gm, cos_gm, sin_gm = asc.GlobalTensor(), asc.GlobalTensor(), asc.GlobalTensor()
    freq_gm.set_global_buffer(inverse)
    cos_gm.set_global_buffer(cosine)
    sin_gm.set_global_buffer(sine)
    freq = asc.LocalTensor(asc.float32, asc.TPosition.VECIN, 0, half)
    angles = asc.LocalTensor(asc.float32, asc.TPosition.VECCALC, half * 4, half)
    co = asc.LocalTensor(asc.float32, asc.TPosition.VECOUT, half * 8, half)
    si = asc.LocalTensor(asc.float32, asc.TPosition.VECOUT, half * 12, half)
    scratch = asc.LocalTensor(asc.uint8, asc.TPosition.VECCALC, half * 16, 32768)
    asc.data_copy(freq, freq_gm, count=half)
    asc.set_flag(asc.HardEvent.MTE2_V)
    asc.wait_flag(asc.HardEvent.MTE2_V)
    for row in asc.range(asc.get_block_idx(), rows, asc.get_block_num()):
        asc.muls(angles, freq, row.cast(asc.float32), count=half)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.adv.cos(co, angles, count=half, temp_buffer=scratch)
        asc.pipe_barrier(asc.PipeID.PIPE_V)
        asc.adv.sin(si, angles, count=half, temp_buffer=scratch)
        asc.set_flag(asc.HardEvent.V_MTE3)
        asc.wait_flag(asc.HardEvent.V_MTE3)
        asc.data_copy(cos_gm[row * half * 2:], co, count=half)
        asc.data_copy(cos_gm[row * half * 2 + half:], co, count=half)
        asc.data_copy(sin_gm[row * half * 2:], si, count=half)
        asc.data_copy(sin_gm[row * half * 2 + half:], si, count=half)
        asc.set_flag(asc.HardEvent.MTE3_V)
        asc.wait_flag(asc.HardEvent.MTE3_V)


def prepare_hf_tables_npu(inverse, rows, device):
    device = torch.device(device)
    if inverse.device.type != 'cpu' or inverse.dtype != torch.float32 or inverse.ndim != 1:
        raise ValueError('HF RoPE frequencies must be a CPU FP32 vector')
    half = inverse.numel()
    if device.type != 'npu' or not 1 <= rows <= HF_MAX_CONTEXT or half != 64:
        raise ValueError(f'NPU HF RoPE requires D128 and context length in [1,{HF_MAX_CONTEXT}]')
    device_index = torch.npu.current_device() if device.index is None else device.index
    if rt.current_device() != device_index:
        raise ValueError('RoPE device must match the active PyAsc runtime device')
    frequencies = inverse.to(device)
    cosine = torch.empty((rows, 2 * half), dtype=torch.float32, device=device)
    sine = torch.empty_like(cosine)
    launch(_hf_rope_tables_kernel, min(32, rows), device, frequencies, cosine, sine, rows, half)
    return cosine, sine
