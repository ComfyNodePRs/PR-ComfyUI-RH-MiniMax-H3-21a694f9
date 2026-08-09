"""MiniMax H3 SageAttention adapter for long, strided packed sequences.

The Triton quantizers in this module are derived from the official
SageAttention ``quant_per_thread.py`` implementation.  They are modified to
promote sequence-row offsets to int64 before multiplying by the input stride.
That prevents 32-bit address overflow for H3's long, non-contiguous fused-QKV
views.  The surrounding adapter keeps tensors in NHD layout and quantizes V to
FP8, matching SageAttention's Ada/Blackwell CUDA kernels.

Copyright (c) 2024 SageAttention team.
Modifications copyright (c) 2026 RunningHub.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _quant_query_per_thread_int8_i64_kernel(
    input_ptr,
    output_ptr,
    scale_ptr,
    length,
    stride_input_batch,
    stride_input_head,
    stride_input_sequence,
    stride_output_batch,
    stride_output_head,
    stride_output_sequence,
    stride_scale_batch,
    stride_scale_head,
    channels: tl.constexpr,
    block: tl.constexpr,
):
    block_id = tl.program_id(0) // 8
    thread_id = tl.program_id(0) % 8
    head_id = tl.program_id(1)
    batch_id = tl.program_id(2)

    sequence_offsets = block_id * block + tl.arange(0, block // 8) * 8 + thread_id
    channel_offsets = tl.arange(0, channels)
    # H3 fused-QKV views have a 21504-element row stride.  Cast the row index
    # before multiplication so Triton cannot wrap at 2^31 elements.
    sequence_offsets_i64 = sequence_offsets.to(tl.int64)
    input_offsets = (
        batch_id * stride_input_batch
        + head_id * stride_input_head
        + sequence_offsets_i64[:, None] * stride_input_sequence
        + channel_offsets[None, :]
    )
    output_offsets = (
        batch_id * stride_output_batch
        + head_id * stride_output_head
        + sequence_offsets_i64[:, None] * stride_output_sequence
        + channel_offsets[None, :]
    )
    scale_offsets = (
        batch_id * stride_scale_batch
        + head_id * stride_scale_head
        + block_id * 8
        + thread_id
    )

    values = tl.load(
        input_ptr + input_offsets,
        mask=sequence_offsets[:, None] < length,
    ).to(tl.float32)
    scale = tl.max(tl.abs(values)) / 127.0 + 0.0000001
    quantized = values / scale
    quantized += 0.5 * tl.where(quantized >= 0, 1, -1)
    tl.store(
        output_ptr + output_offsets,
        quantized.to(tl.int8),
        mask=sequence_offsets[:, None] < length,
    )
    tl.store(scale_ptr + scale_offsets, scale)


@triton.jit
def _quant_key_per_thread_int8_i64_kernel(
    input_ptr,
    output_ptr,
    scale_ptr,
    length,
    stride_input_batch,
    stride_input_head,
    stride_input_sequence,
    stride_output_batch,
    stride_output_head,
    stride_output_sequence,
    stride_scale_batch,
    stride_scale_head,
    channels: tl.constexpr,
    block: tl.constexpr,
):
    block_id = tl.program_id(0) // 4
    thread_id = tl.program_id(0) % 4
    head_id = tl.program_id(1)
    batch_id = tl.program_id(2)

    sequence_offsets_0 = (
        block_id * block + tl.arange(0, block // 8) * 8 + thread_id * 2
    )
    sequence_offsets_1 = sequence_offsets_0 + 1
    channel_offsets = tl.arange(0, channels)
    sequence_offsets_0_i64 = sequence_offsets_0.to(tl.int64)
    sequence_offsets_1_i64 = sequence_offsets_1.to(tl.int64)

    input_base = batch_id * stride_input_batch + head_id * stride_input_head
    output_base = batch_id * stride_output_batch + head_id * stride_output_head
    input_offsets_0 = (
        input_base
        + sequence_offsets_0_i64[:, None] * stride_input_sequence
        + channel_offsets[None, :]
    )
    input_offsets_1 = (
        input_base
        + sequence_offsets_1_i64[:, None] * stride_input_sequence
        + channel_offsets[None, :]
    )
    output_offsets_0 = (
        output_base
        + sequence_offsets_0_i64[:, None] * stride_output_sequence
        + channel_offsets[None, :]
    )
    output_offsets_1 = (
        output_base
        + sequence_offsets_1_i64[:, None] * stride_output_sequence
        + channel_offsets[None, :]
    )
    scale_offsets = (
        batch_id * stride_scale_batch
        + head_id * stride_scale_head
        + block_id * 4
        + thread_id
    )

    values_0 = tl.load(
        input_ptr + input_offsets_0,
        mask=sequence_offsets_0[:, None] < length,
    ).to(tl.float32)
    values_1 = tl.load(
        input_ptr + input_offsets_1,
        mask=sequence_offsets_1[:, None] < length,
    ).to(tl.float32)
    scale = max(tl.max(tl.abs(values_0)), tl.max(tl.abs(values_1))) / 127.0
    scale += 0.0000001
    quantized_0 = values_0 / scale
    quantized_1 = values_1 / scale
    quantized_0 += 0.5 * tl.where(quantized_0 >= 0, 1, -1)
    quantized_1 += 0.5 * tl.where(quantized_1 >= 0, 1, -1)
    tl.store(
        output_ptr + output_offsets_0,
        quantized_0.to(tl.int8),
        mask=sequence_offsets_0[:, None] < length,
    )
    tl.store(
        output_ptr + output_offsets_1,
        quantized_1.to(tl.int8),
        mask=sequence_offsets_1[:, None] < length,
    )
    tl.store(scale_ptr + scale_offsets, scale)


def _per_thread_int8_i64(
    query: torch.Tensor,
    key: torch.Tensor,
    *,
    query_block: int = 128,
    query_warp: int = 32,
    key_block: int = 64,
    key_warp: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize NHD Q/K while keeping all sequence address math int64-safe."""

    batch, query_length, query_heads, head_dim = query.shape
    key_batch, key_length, key_heads, key_head_dim = key.shape
    if key_batch != batch or key_head_dim != head_dim:
        raise ValueError("MiniMax H3 Sage Q/K shapes are incompatible")

    query_int8 = torch.empty_like(query, dtype=torch.int8)
    key_int8 = torch.empty_like(key, dtype=torch.int8)
    query_scale = torch.empty(
        (
            batch,
            query_heads,
            (query_length + query_block - 1)
            // query_block
            * (query_block // query_warp)
            * 8,
        ),
        device=query.device,
        dtype=torch.float32,
    )
    key_scale = torch.empty(
        (
            batch,
            key_heads,
            (key_length + key_block - 1)
            // key_block
            * (key_block // key_warp)
            * 4,
        ),
        device=key.device,
        dtype=torch.float32,
    )

    query_grid = (
        (query_length + query_block - 1)
        // query_block
        * (query_block // query_warp)
        * 8,
        query_heads,
        batch,
    )
    _quant_query_per_thread_int8_i64_kernel[query_grid](
        query,
        query_int8,
        query_scale,
        query_length,
        query.stride(0),
        query.stride(2),
        query.stride(1),
        query_int8.stride(0),
        query_int8.stride(2),
        query_int8.stride(1),
        query_scale.stride(0),
        query_scale.stride(1),
        channels=head_dim,
        block=query_warp,
    )

    key_grid = (
        (key_length + key_block - 1)
        // key_block
        * (key_block // key_warp)
        * 4,
        key_heads,
        batch,
    )
    _quant_key_per_thread_int8_i64_kernel[key_grid](
        key,
        key_int8,
        key_scale,
        key_length,
        key.stride(0),
        key.stride(2),
        key.stride(1),
        key_int8.stride(0),
        key_int8.stride(2),
        key_int8.stride(1),
        key_scale.stride(0),
        key_scale.stride(1),
        channels=head_dim,
        block=key_warp,
    )
    return query_int8, query_scale, key_int8, key_scale


def _validate_h3_qkv(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
) -> tuple[int, int]:
    if not query.is_cuda:
        raise RuntimeError("MiniMax H3 SageAttention requires CUDA tensors")
    if query.device != key.device or query.device != value.device:
        raise ValueError("MiniMax H3 Sage Q/K/V must use the same CUDA device")
    if query.dtype not in {torch.float16, torch.bfloat16}:
        raise TypeError("MiniMax H3 Sage Q/K/V must be float16 or bfloat16")
    if query.dtype != key.dtype or query.dtype != value.dtype:
        raise TypeError("MiniMax H3 Sage Q/K/V must use the same dtype")
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError("MiniMax H3 Sage Q/K/V must be 4D NHD tensors")
    if query.shape != key.shape or query.shape != value.shape:
        raise ValueError("MiniMax H3 Sage Q/K/V shapes must match")
    if query.shape[-1] != 128:
        raise ValueError(
            f"MiniMax H3 Sage expects head_dim=128, got {query.shape[-1]}"
        )
    if query.stride(-1) != 1 or key.stride(-1) != 1 or value.stride(-1) != 1:
        raise ValueError("MiniMax H3 Sage Q/K/V last dimensions must be contiguous")
    return torch.cuda.get_device_capability(query.device)


def sageattn_int64_nhd_fp8_v(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    softmax_scale: float,
) -> torch.Tensor:
    """Run the validated H3 Sage path on Ada or Blackwell.

    Ada uses the official per-thread Triton quantizer with int64-safe row
    offsets.  Blackwell uses SageAttention's CUDA per-warp quantizer because
    Triton per-thread quantization is not supported there.  Both paths keep
    NHD layout and use FP8 V.
    """

    capability = _validate_h3_qkv(query, key, value)
    if capability not in {(8, 9), (12, 0), (12, 1)}:
        raise RuntimeError(
            "MiniMax H3 int64 NHD + FP8 V Sage path supports sm89, sm120, "
            f"and sm121; got sm{capability[0]}{capability[1]}"
        )

    try:
        from sageattention import core as sage_core
    except ImportError as exc:
        raise RuntimeError(
            "MiniMax H3 SageAttention backend requires sageattention"
        ) from exc

    torch.cuda.set_device(value.device)
    kernel_module = getattr(sage_core, "sm89_compile", None)
    if kernel_module is None:
        raise RuntimeError("SageAttention was built without the sm89 FP8 kernels")

    plus_kernel = getattr(
        kernel_module,
        "qk_int8_sv_f8_accum_f16_fuse_v_scale_attn_inst_buf",
        None,
    )
    cuda_version = tuple(sage_core.get_cuda_version())
    use_plus_kernel = plus_kernel is not None and cuda_version >= (12, 8)
    quant_v_scale_max = 2.25 if use_plus_kernel else 448.0

    if capability == (8, 9):
        # The centered K view is not reused after this segment.  Centering it
        # in place avoids another full-length BF16 allocation at the VRAM peak.
        key.sub_(key.mean(dim=1, keepdim=True))
        query_int8, query_scale, key_int8, key_scale = _per_thread_int8_i64(
            query, key
        )
        quant_granularity = 3  # per thread
    else:
        key_mean = key.mean(dim=1, keepdim=True)
        (
            query_int8,
            query_scale,
            key_int8,
            key_scale,
        ) = sage_core.per_warp_int8_cuda(
            query,
            key,
            key_mean,
            tensor_layout="NHD",
            BLKQ=128,
            WARPQ=32,
            BLKK=64,
        )
        quant_granularity = 2  # per warp

    value_fp8, value_scale, _ = sage_core.per_channel_fp8(
        value,
        tensor_layout="NHD",
        scale_max=quant_v_scale_max,
        smooth_v=False,
    )
    output = torch.empty_like(query_int8, dtype=query.dtype)
    kernel_args = (
        query_int8,
        key_int8,
        value_fp8,
        output,
        query_scale,
        key_scale,
        value_scale,
        0,  # NHD
        0,  # non-causal
        quant_granularity,
        float(softmax_scale),
        0,  # no LSE output
    )
    if use_plus_kernel:
        plus_kernel(*kernel_args)
    else:
        fallback_name = (
            "qk_int8_sv_f8_accum_f32_fuse_v_scale_attn_inst_buf"
            if capability == (8, 9)
            else "qk_int8_sv_f8_accum_f32_fuse_v_scale_attn"
        )
        fallback_kernel = getattr(
            kernel_module,
            fallback_name,
            None,
        )
        if fallback_kernel is None:
            raise RuntimeError(
                "SageAttention was built without an FP8 accumulation kernel"
            )
        fallback_kernel(*kernel_args)
    return output
