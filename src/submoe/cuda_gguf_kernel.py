"""
Real GGML-Byte Single-Path CUDA Kernel for SubMoE-Splice.

Directly executes raw quantized GGUF bytes (Q4_K, IQ4_XS, Q3_K, Q2_K, IQ2_S, IQ2_XS,
IQ2_XXS, IQ3_S, IQ3_XXS, IQ1_S, IQ1_M) produced by `ZeroRequantRowSplicer` using
official `ggml-cuda/vecdotq.cuh` DP4A device functions — NO simulated INT4/INT2 proxy,
NO dequantize-to-BF16 shortcut.

Both accuracy (PPL / generation / lm-eval) and wall-clock speed (tok/s, batch B=1..32,
4 GB VRAM-cap offload) execute through this exact same compiled CUDA extension.
"""

from __future__ import annotations

import os
from typing import Optional

CPP_SOURCE = r"""
#include <torch/extension.h>
#include <cstdint>

extern "C" {
void launch_quantize_q8_1(const float * x, uint8_t * y, int num_blocks);
void launch_spliced_gate_up(
    const uint8_t * x_q8_1, const int32_t * topk_idx,
    const uint8_t * wg_hot, const uint8_t * wu_hot,
    const uint8_t * wg_cold, const uint8_t * wu_cold,
    const int16_t * hot_idx, const int16_t * cold_idx,
    float * z_unperm, int64_t * skip_cnt,
    int hot_type, int cold_type, int hot_rb, int cold_rb,
    int T, int d_model, int d_ff, int n_hot, int n_cold, int top_k, float tau
);
void launch_dense_gate_up(
    const uint8_t * x_q8_1, const int32_t * topk_idx,
    const uint8_t * wg, const uint8_t * wu,
    float * z_out, float * g_out,
    int qtype, int rb, int T, int d_model, int d_ff, int top_k
);
void launch_tensor_splice_gate_up(
    const uint8_t * x_q8_1, const int32_t * topk_idx,
    const uint8_t * wg, const uint8_t * wu,
    float * z_out, int64_t * skip_cnt,
    int gate_type, int up_type, int gate_rb, int up_rb,
    int T, int d_model, int d_ff, int top_k, float tau
);
void launch_down_accum(
    const uint8_t * z_q8_1, const int32_t * topk_idx, const float * topk_w,
    const uint8_t * w_down, float * out,
    int down_type, int down_rb, int T, int d_model, int d_ff, int top_k
);
void launch_dualskip_gguf_gate_up(
    const uint8_t * x_q8_1, const int32_t * topk_idx,
    const uint8_t * wg, const uint8_t * wu,
    int16_t * act_idx, float * act_z, int32_t * act_cnt, int64_t * skip_cnt,
    int gate_type, int up_type, int gate_rb, int up_rb,
    int T, int d_model, int d_ff, int top_k, float tau
);
void launch_wdown_col_compact_nf3(
    const int32_t * topk_idx, const float * topk_w,
    const uint8_t * wd_lo2, const uint8_t * wd_hi1, const void * sd_col,
    const int16_t * act_idx, const float * act_z, const int32_t * act_cnt,
    float * out, int T, int top_k, int d_model, int d_ff
);
}

torch::Tensor quantize_q8_1(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dtype() == torch::kFloat32);
    const int64_t numel = x.numel();
    TORCH_CHECK(numel % 32 == 0);
    const int num_blocks = (int)(numel / 32);
    auto out = torch::empty({num_blocks * 36}, x.options().dtype(torch::kUInt8));
    launch_quantize_q8_1(x.data_ptr<float>(), out.data_ptr<uint8_t>(), num_blocks);
    return out;
}

torch::Tensor spliced_moe_forward(
    torch::Tensor x_fp32,
    torch::Tensor topk_idx,
    torch::Tensor topk_w,
    torch::Tensor wg_hot,
    torch::Tensor wu_hot,
    torch::Tensor wg_cold,
    torch::Tensor wu_cold,
    torch::Tensor w_down,
    torch::Tensor hot_idx,
    torch::Tensor cold_idx,
    int64_t hot_type,
    int64_t cold_type,
    int64_t down_type,
    double tau,
    c10::optional<torch::Tensor> skip_cnt_opt
) {
    const int T = (int)x_fp32.size(0);
    const int d_model = (int)x_fp32.size(1);
    const int top_k = (int)topk_idx.size(1);
    const int n_hot = (int)wg_hot.size(1);
    const int n_cold = (int)wg_cold.size(1);
    const int d_ff = n_hot + n_cold;
    const int hot_rb = (int)wg_hot.size(2);
    const int cold_rb = (int)wg_cold.size(2);
    const int down_rb = (int)w_down.size(2);

    auto x_q = quantize_q8_1(x_fp32);
    auto z_unperm = torch::empty({T * top_k, d_ff}, x_fp32.options());
    int64_t * skip_ptr = skip_cnt_opt.has_value() ? skip_cnt_opt.value().data_ptr<int64_t>() : nullptr;

    launch_spliced_gate_up(
        x_q.data_ptr<uint8_t>(), topk_idx.data_ptr<int32_t>(),
        wg_hot.data_ptr<uint8_t>(), wu_hot.data_ptr<uint8_t>(),
        wg_cold.data_ptr<uint8_t>(), wu_cold.data_ptr<uint8_t>(),
        hot_idx.data_ptr<int16_t>(), cold_idx.data_ptr<int16_t>(),
        z_unperm.data_ptr<float>(), skip_ptr,
        (int)hot_type, (int)cold_type, hot_rb, cold_rb,
        T, d_model, d_ff, n_hot, n_cold, top_k, (float)tau
    );

    auto z_q = quantize_q8_1(z_unperm);
    auto out = torch::empty({T, d_model}, x_fp32.options());
    launch_down_accum(
        z_q.data_ptr<uint8_t>(), topk_idx.data_ptr<int32_t>(), topk_w.data_ptr<float>(),
        w_down.data_ptr<uint8_t>(), out.data_ptr<float>(),
        (int)down_type, down_rb, T, d_model, d_ff, top_k
    );
    return out;
}

torch::Tensor dense_moe_forward(
    torch::Tensor x_fp32,
    torch::Tensor topk_idx,
    torch::Tensor topk_w,
    torch::Tensor wg,
    torch::Tensor wu,
    torch::Tensor w_down,
    int64_t gu_type,
    int64_t down_type,
    c10::optional<torch::Tensor> z_capture_opt,
    c10::optional<torch::Tensor> g_capture_opt
) {
    const int T = (int)x_fp32.size(0);
    const int d_model = (int)x_fp32.size(1);
    const int top_k = (int)topk_idx.size(1);
    const int d_ff = (int)wg.size(1);
    const int gu_rb = (int)wg.size(2);
    const int down_rb = (int)w_down.size(2);

    auto x_q = quantize_q8_1(x_fp32);
    auto z_out = z_capture_opt.has_value() ? z_capture_opt.value() : torch::empty({T * top_k, d_ff}, x_fp32.options());
    float * g_ptr = g_capture_opt.has_value() ? g_capture_opt.value().data_ptr<float>() : nullptr;

    launch_dense_gate_up(
        x_q.data_ptr<uint8_t>(), topk_idx.data_ptr<int32_t>(),
        wg.data_ptr<uint8_t>(), wu.data_ptr<uint8_t>(),
        z_out.data_ptr<float>(), g_ptr,
        (int)gu_type, gu_rb, T, d_model, d_ff, top_k
    );

    auto z_q = quantize_q8_1(z_out);
    auto out = torch::empty({T, d_model}, x_fp32.options());
    launch_down_accum(
        z_q.data_ptr<uint8_t>(), topk_idx.data_ptr<int32_t>(), topk_w.data_ptr<float>(),
        w_down.data_ptr<uint8_t>(), out.data_ptr<float>(),
        (int)down_type, down_rb, T, d_model, d_ff, top_k
    );
    return out;
}

torch::Tensor tensor_splice_moe_forward(
    torch::Tensor x_fp32,
    torch::Tensor topk_idx,
    torch::Tensor topk_w,
    torch::Tensor wg,
    torch::Tensor wu,
    torch::Tensor w_down,
    int64_t gate_type,
    int64_t up_type,
    int64_t down_type,
    double tau,
    c10::optional<torch::Tensor> skip_cnt_opt
) {
    const int T = (int)x_fp32.size(0);
    const int d_model = (int)x_fp32.size(1);
    const int top_k = (int)topk_idx.size(1);
    const int d_ff = (int)wg.size(1);
    const int gate_rb = (int)wg.size(2);
    const int up_rb = (int)wu.size(2);
    const int down_rb = (int)w_down.size(2);

    auto x_q = quantize_q8_1(x_fp32);
    auto z_out = torch::empty({T * top_k, d_ff}, x_fp32.options());
    int64_t * skip_ptr = skip_cnt_opt.has_value() ? skip_cnt_opt.value().data_ptr<int64_t>() : nullptr;

    launch_tensor_splice_gate_up(
        x_q.data_ptr<uint8_t>(), topk_idx.data_ptr<int32_t>(),
        wg.data_ptr<uint8_t>(), wu.data_ptr<uint8_t>(),
        z_out.data_ptr<float>(), skip_ptr,
        (int)gate_type, (int)up_type, gate_rb, up_rb,
        T, d_model, d_ff, top_k, (float)tau
    );

    auto z_q = quantize_q8_1(z_out);
    auto out = torch::empty({T, d_model}, x_fp32.options());
    launch_down_accum(
        z_q.data_ptr<uint8_t>(), topk_idx.data_ptr<int32_t>(), topk_w.data_ptr<float>(),
        w_down.data_ptr<uint8_t>(), out.data_ptr<float>(),
        (int)down_type, down_rb, T, d_model, d_ff, top_k
    );
    return out;
}

torch::Tensor dualskip_nf3_gguf_forward(
    torch::Tensor x_fp32,
    torch::Tensor topk_idx,
    torch::Tensor topk_w,
    torch::Tensor wg,
    torch::Tensor wu,
    torch::Tensor wd_lo2,
    torch::Tensor wd_hi1,
    torch::Tensor sd_col,
    int64_t gate_type,
    int64_t up_type,
    double tau,
    c10::optional<torch::Tensor> skip_cnt_opt
) {
    const int T = (int)x_fp32.size(0);
    const int d_model = (int)x_fp32.size(1);
    const int top_k = (int)topk_idx.size(1);
    const int d_ff = (int)wg.size(1);
    const int gate_rb = (int)wg.size(2);
    const int up_rb = (int)wu.size(2);

    auto x_q = quantize_q8_1(x_fp32);
    auto act_idx = torch::empty({T * top_k, d_ff}, x_fp32.options().dtype(torch::kInt16));
    auto act_z   = torch::empty({T * top_k, d_ff}, x_fp32.options());
    auto act_cnt = torch::zeros({T * top_k}, x_fp32.options().dtype(torch::kInt32));
    auto out     = torch::zeros({T, d_model}, x_fp32.options());
    int64_t * skip_ptr = skip_cnt_opt.has_value() ? skip_cnt_opt.value().data_ptr<int64_t>() : nullptr;

    launch_dualskip_gguf_gate_up(
        x_q.data_ptr<uint8_t>(), topk_idx.data_ptr<int32_t>(),
        wg.data_ptr<uint8_t>(), wu.data_ptr<uint8_t>(),
        act_idx.data_ptr<int16_t>(), act_z.data_ptr<float>(), act_cnt.data_ptr<int32_t>(), skip_ptr,
        (int)gate_type, (int)up_type, gate_rb, up_rb,
        T, d_model, d_ff, top_k, (float)tau
    );
    launch_wdown_col_compact_nf3(
        topk_idx.data_ptr<int32_t>(), topk_w.data_ptr<float>(),
        wd_lo2.data_ptr<uint8_t>(), wd_hi1.data_ptr<uint8_t>(), sd_col.data_ptr(),
        act_idx.data_ptr<int16_t>(), act_z.data_ptr<float>(), act_cnt.data_ptr<int32_t>(),
        out.data_ptr<float>(), T, top_k, d_model, d_ff
    );
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("quantize_q8_1", &quantize_q8_1, "Quantize FP32 to GGML block_q8_1");
    m.def("spliced_moe_forward", &spliced_moe_forward, "1-Launch Fused Spliced GGML MoE Forward (real bytes + Cold-Only Gate-Skip + z_unperm)");
    m.def("dense_moe_forward", &dense_moe_forward, "1-Launch Fused Dense GGML MoE Forward (real bytes)");
    m.def("tensor_splice_moe_forward", &tensor_splice_moe_forward, "Zero-Permutation Whole-Tensor Splice + Uniform Gate-Skip GGML MoE Forward (T2 / T_SKIP)");
    m.def("dualskip_nf3_gguf_forward", &dualskip_nf3_gguf_forward, "v3.0 Single-Path Real GGUF Gate/Up + Bit-Packed 3-bit NF3-ALS Column-Major W_down Dual-Skip");
}
"""

CUDA_SOURCE = r"""
#undef __CUDA_NO_HALF_OPERATORS__
#undef __CUDA_NO_HALF_CONVERSIONS__
#undef __CUDA_NO_BFLOAT16_CONVERSIONS__
#undef __CUDA_NO_HALF2_OPERATORS__

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>

// Official llama.cpp / ggml-cuda headers (zero re-implementation of K/IQ grid tables!)
#include "ggml-common.h"
#include "common.cuh"
#include "quantize-types.cuh"
#include "vecdotq.cuh"

static_assert(sizeof(block_q8_1) == 36, "Unexpected block_q8_1 size");

// ---------------------------------------------------------------------------
// Helper: Exact GGML block_q8_1 quantization (32 floats -> 36 bytes)
// ---------------------------------------------------------------------------
__global__ void submoe_quantize_q8_1_kernel(
    const float * __restrict__ x,
    block_q8_1 * __restrict__ y,
    int num_blocks
) {
    const int blk = blockIdx.x * blockDim.y + threadIdx.y;
    if (blk >= num_blocks) return;
    const int lane = threadIdx.x;

    const float v = x[blk * QK8_1 + lane];
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
    }
    const float d = amax / 127.0f;
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q = __float2int_rn(v * inv_d);
    const int8_t q8 = (int8_t)max(-127, min(127, q));

    int sum_q = (int)q8;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_q += __shfl_xor_sync(0xffffffff, sum_q, off);
    }

    y[blk].qs[lane] = q8;
    if (lane == 0) {
        y[blk].ds = make_half2(__float2half(d), __float2half(d * (float)sum_q));
    }
}

// ---------------------------------------------------------------------------
// Generic Warp-Level Dot Product over ANY GGML K/IQ Quant Type (256-elem blocks)
// ---------------------------------------------------------------------------
template <ggml_type T, int VDR>
__device__ __forceinline__ float warp_vec_dot_q_impl(
    const void * __restrict__ row_ptr,
    const block_q8_1 * __restrict__ y_q8_1,
    int blocks_per_row,
    int lane
) {
    constexpr int qk = ggml_cuda_type_traits<T>::qk;
    constexpr int qi = ggml_cuda_type_traits<T>::qi;
    constexpr int lanes_per_blk = qi / VDR;
    constexpr int blks_per_iter = 32 / lanes_per_blk;

    float acc = 0.0f;
    const int kqs = VDR * (lane % lanes_per_blk);
    for (int kbx = lane / lanes_per_blk; kbx < blocks_per_row; kbx += blks_per_iter) {
        const block_q8_1 * y_blk = y_q8_1 + kbx * (qk / QK8_1);
        if constexpr (T == GGML_TYPE_Q2_K)    acc += vec_dot_q2_K_q8_1(row_ptr, y_blk, kbx, kqs);
        if constexpr (T == GGML_TYPE_Q3_K)    acc += vec_dot_q3_K_q8_1(row_ptr, y_blk, kbx, kqs);
        if constexpr (T == GGML_TYPE_Q4_K)    acc += vec_dot_q4_K_q8_1(row_ptr, y_blk, kbx, kqs);
        if constexpr (T == GGML_TYPE_Q5_K)    acc += vec_dot_q5_K_q8_1(row_ptr, y_blk, kbx, kqs);
        if constexpr (T == GGML_TYPE_Q6_K)    acc += vec_dot_q6_K_q8_1(row_ptr, y_blk, kbx, kqs);
        if constexpr (T == GGML_TYPE_IQ2_XXS) acc += vec_dot_iq2_xxs_q8_1(row_ptr, y_blk, kbx, kqs);
        if constexpr (T == GGML_TYPE_IQ2_XS)  acc += vec_dot_iq2_xs_q8_1(row_ptr, y_blk, kbx, kqs);
        if constexpr (T == GGML_TYPE_IQ2_S)   acc += vec_dot_iq2_s_q8_1(row_ptr, y_blk, kbx, kqs);
        if constexpr (T == GGML_TYPE_IQ3_XXS) acc += vec_dot_iq3_xxs_q8_1(row_ptr, y_blk, kbx, kqs);
        if constexpr (T == GGML_TYPE_IQ3_S)   acc += vec_dot_iq3_s_q8_1(row_ptr, y_blk, kbx, kqs);
        if constexpr (T == GGML_TYPE_IQ1_S)   acc += vec_dot_iq1_s_q8_1(row_ptr, y_blk, kbx, kqs);
        if constexpr (T == GGML_TYPE_IQ1_M)   acc += vec_dot_iq1_m_q8_1(row_ptr, y_blk, kbx, kqs);
        if constexpr (T == GGML_TYPE_IQ4_XS)  acc += vec_dot_iq4_xs_q8_1(row_ptr, y_blk, kbx, kqs);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xffffffff, acc, off);
    }
    return acc;
}

__device__ __forceinline__ float warp_vec_dot_dispatch(
    int ggml_tid,
    const void * __restrict__ row_ptr,
    const block_q8_1 * __restrict__ y_q8_1,
    int blocks_per_row,
    int lane
) {
    switch (ggml_tid) {
        case GGML_TYPE_Q2_K:    return warp_vec_dot_q_impl<GGML_TYPE_Q2_K,    VDR_Q2_K_Q8_1_MMVQ>(row_ptr, y_q8_1, blocks_per_row, lane);
        case GGML_TYPE_Q3_K:    return warp_vec_dot_q_impl<GGML_TYPE_Q3_K,    VDR_Q3_K_Q8_1_MMVQ>(row_ptr, y_q8_1, blocks_per_row, lane);
        case GGML_TYPE_Q4_K:    return warp_vec_dot_q_impl<GGML_TYPE_Q4_K,    VDR_Q4_K_Q8_1_MMVQ>(row_ptr, y_q8_1, blocks_per_row, lane);
        case GGML_TYPE_Q5_K:    return warp_vec_dot_q_impl<GGML_TYPE_Q5_K,    VDR_Q5_K_Q8_1_MMVQ>(row_ptr, y_q8_1, blocks_per_row, lane);
        case GGML_TYPE_Q6_K:    return warp_vec_dot_q_impl<GGML_TYPE_Q6_K,    VDR_Q6_K_Q8_1_MMVQ>(row_ptr, y_q8_1, blocks_per_row, lane);
        case GGML_TYPE_IQ2_XXS: return warp_vec_dot_q_impl<GGML_TYPE_IQ2_XXS, VDR_IQ2_XXS_Q8_1_MMVQ>(row_ptr, y_q8_1, blocks_per_row, lane);
        case GGML_TYPE_IQ2_XS:  return warp_vec_dot_q_impl<GGML_TYPE_IQ2_XS,  VDR_IQ2_XS_Q8_1_MMVQ>(row_ptr, y_q8_1, blocks_per_row, lane);
        case GGML_TYPE_IQ2_S:   return warp_vec_dot_q_impl<GGML_TYPE_IQ2_S,   VDR_IQ2_S_Q8_1_MMVQ>(row_ptr, y_q8_1, blocks_per_row, lane);
        case GGML_TYPE_IQ3_XXS: return warp_vec_dot_q_impl<GGML_TYPE_IQ3_XXS, VDR_IQ3_XXS_Q8_1_MMVQ>(row_ptr, y_q8_1, blocks_per_row, lane);
        case GGML_TYPE_IQ3_S:   return warp_vec_dot_q_impl<GGML_TYPE_IQ3_S,   VDR_IQ3_S_Q8_1_MMVQ>(row_ptr, y_q8_1, blocks_per_row, lane);
        case GGML_TYPE_IQ1_S:   return warp_vec_dot_q_impl<GGML_TYPE_IQ1_S,   VDR_IQ1_S_Q8_1_MMVQ>(row_ptr, y_q8_1, blocks_per_row, lane);
        case GGML_TYPE_IQ1_M:   return warp_vec_dot_q_impl<GGML_TYPE_IQ1_M,   VDR_IQ1_M_Q8_1_MMVQ>(row_ptr, y_q8_1, blocks_per_row, lane);
        case GGML_TYPE_IQ4_XS:  return warp_vec_dot_q_impl<GGML_TYPE_IQ4_XS,  VDR_IQ4_XS_Q8_1_MMVQ>(row_ptr, y_q8_1, blocks_per_row, lane);
        default: return 0.0f;
    }
}

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + __expf(-x));
}

__global__ void submoe_spliced_gate_up_kernel(
    const block_q8_1 * __restrict__ x_q8_1,
    const int32_t    * __restrict__ topk_idx,
    const uint8_t    * __restrict__ wg_hot,
    const uint8_t    * __restrict__ wu_hot,
    const uint8_t    * __restrict__ wg_cold,
    const uint8_t    * __restrict__ wu_cold,
    const int16_t    * __restrict__ hot_idx,
    const int16_t    * __restrict__ cold_idx,
    float            * __restrict__ z_unperm,
    int64_t          * __restrict__ skip_cnt,
    int hot_type, int cold_type, int hot_rb, int cold_rb,
    int d_model, int d_ff, int n_hot, int n_cold, int top_k, float tau
) {
    const int n = blockIdx.x * blockDim.y + threadIdx.y;
    const int pair = blockIdx.y;
    if (n >= d_ff) return;

    const int lane = threadIdx.x;
    const int tok = pair / top_k;
    const int e = topk_idx[pair];
    const int blocks_k = d_model / 256;
    const block_q8_1 * x_tok = x_q8_1 + (int64_t)tok * (d_model / QK8_1);

    if (n < n_hot) {
        const int64_t off = ((int64_t)e * n_hot + n) * hot_rb;
        const float g = warp_vec_dot_dispatch(hot_type, wg_hot + off, x_tok, blocks_k, lane);
        const float u = warp_vec_dot_dispatch(hot_type, wu_hot + off, x_tok, blocks_k, lane);
        if (lane == 0) {
            const int orig = (int)hot_idx[(int64_t)e * n_hot + n];
            z_unperm[(int64_t)pair * d_ff + orig] = silu_f(g) * u;
        }
    } else {
        const int c = n - n_hot;
        const int64_t off = ((int64_t)e * n_cold + c) * cold_rb;
        const float g = warp_vec_dot_dispatch(cold_type, wg_cold + off, x_tok, blocks_k, lane);
        const float sg = silu_f(g);
        if (tau > 0.0f && fabsf(sg) < tau) {
            if (lane == 0) {
                const int orig = (int)cold_idx[(int64_t)e * n_cold + c];
                z_unperm[(int64_t)pair * d_ff + orig] = 0.0f;
                if (skip_cnt != nullptr) {
                    atomicAdd((unsigned long long *)skip_cnt, 1ULL);
                }
            }
            return;
        }
        const float u = warp_vec_dot_dispatch(cold_type, wu_cold + off, x_tok, blocks_k, lane);
        if (lane == 0) {
            const int orig = (int)cold_idx[(int64_t)e * n_cold + c];
            z_unperm[(int64_t)pair * d_ff + orig] = sg * u;
        }
    }
}

__global__ void submoe_dense_gate_up_kernel(
    const block_q8_1 * __restrict__ x_q8_1,
    const int32_t    * __restrict__ topk_idx,
    const uint8_t    * __restrict__ wg,
    const uint8_t    * __restrict__ wu,
    float            * __restrict__ z_out,
    float            * __restrict__ g_out,
    int qtype, int rb, int d_model, int d_ff, int top_k
) {
    const int n = blockIdx.x * blockDim.y + threadIdx.y;
    const int pair = blockIdx.y;
    if (n >= d_ff) return;

    const int lane = threadIdx.x;
    const int tok = pair / top_k;
    const int e = topk_idx[pair];
    const int blocks_k = d_model / 256;
    const block_q8_1 * x_tok = x_q8_1 + (int64_t)tok * (d_model / QK8_1);

    const int64_t off = ((int64_t)e * d_ff + n) * rb;
    const float g = warp_vec_dot_dispatch(qtype, wg + off, x_tok, blocks_k, lane);
    const float u = warp_vec_dot_dispatch(qtype, wu + off, x_tok, blocks_k, lane);
    if (lane == 0) {
        const float sg = silu_f(g);
        z_out[(int64_t)pair * d_ff + n] = sg * u;
        if (g_out != nullptr) {
            g_out[(int64_t)pair * d_ff + n] = sg;
        }
    }
}

__global__ void submoe_tensor_splice_gate_up_kernel(
    const block_q8_1 * __restrict__ x_q8_1,
    const int32_t    * __restrict__ topk_idx,
    const uint8_t    * __restrict__ wg,
    const uint8_t    * __restrict__ wu,
    float            * __restrict__ z_out,
    int64_t          * __restrict__ skip_cnt,
    int gate_type, int up_type, int gate_rb, int up_rb,
    int d_model, int d_ff, int top_k, float tau
) {
    const int n = blockIdx.x * blockDim.y + threadIdx.y;
    const int pair = blockIdx.y;
    if (n >= d_ff) return;

    const int lane = threadIdx.x;
    const int tok = pair / top_k;
    const int e = topk_idx[pair];
    const int blocks_k = d_model / 256;
    const block_q8_1 * x_tok = x_q8_1 + (int64_t)tok * (d_model / QK8_1);

    const int64_t row_idx = (int64_t)e * d_ff + n;
    const float g = warp_vec_dot_dispatch(gate_type, wg + row_idx * gate_rb, x_tok, blocks_k, lane);
    const float sg = silu_f(g);
    if (tau > 0.0f && fabsf(sg) < tau) {
        if (lane == 0) {
            z_out[(int64_t)pair * d_ff + n] = 0.0f;
            if (skip_cnt != nullptr) {
                atomicAdd((unsigned long long *)skip_cnt, 1ULL);
            }
        }
        return;
    }
    const float u = warp_vec_dot_dispatch(up_type, wu + row_idx * up_rb, x_tok, blocks_k, lane);
    if (lane == 0) {
        z_out[(int64_t)pair * d_ff + n] = sg * u;
    }
}

__global__ void submoe_down_accum_kernel(
    const block_q8_1 * __restrict__ z_q8_1,
    const int32_t    * __restrict__ topk_idx,
    const float      * __restrict__ topk_w,
    const uint8_t    * __restrict__ w_down,
    float            * __restrict__ out,
    int down_type, int down_rb, int d_model, int d_ff, int top_k
) {
    const int m = blockIdx.x * blockDim.y + threadIdx.y;
    const int tok = blockIdx.y;
    if (m >= d_model) return;

    const int lane = threadIdx.x;
    const int blocks_dff = d_ff / 256;
    const int z_stride = d_ff / QK8_1;

    float total = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const int pair = tok * top_k + k;
        const int e = topk_idx[pair];
        const float rw = topk_w[pair];
        const int64_t off = ((int64_t)e * d_model + m) * down_rb;
        const float dot = warp_vec_dot_dispatch(down_type, w_down + off, z_q8_1 + (int64_t)pair * z_stride, blocks_dff, lane);
        total += rw * dot;
    }
    if (lane == 0) {
        out[(int64_t)tok * d_model + m] = total;
    }
}

// ---------------------------------------------------------------------------
// v3.0 Single-Path Real GGUF Gate/Up + Bit-Packed 3-bit NF3-ALS Col-Major W_down
// ---------------------------------------------------------------------------
__constant__ float c_submoe_nf3_lut[8] = {
    -1.0f, -0.618489f, -0.351807f, -0.115723f,
     0.115723f, 0.351807f, 0.618489f, 1.0f
};

__global__ void submoe_dualskip_gguf_gate_up_kernel(
    const block_q8_1 * __restrict__ x_q8_1,
    const int32_t    * __restrict__ topk_idx,
    const uint8_t    * __restrict__ wg,
    const uint8_t    * __restrict__ wu,
    int16_t          * __restrict__ act_idx,
    float            * __restrict__ act_z,
    int32_t          * __restrict__ act_cnt,
    int64_t          * __restrict__ skip_cnt,
    int gate_type, int up_type, int gate_rb, int up_rb,
    int d_model, int d_ff, int top_k, float tau
) {
    const int n = blockIdx.x * blockDim.y + threadIdx.y;
    const int pair = blockIdx.y;
    if (n >= d_ff) return;

    const int lane = threadIdx.x;
    const int tok = pair / top_k;
    const int e = topk_idx[pair];
    const int blocks_k = d_model / 256;
    const block_q8_1 * x_tok = x_q8_1 + (int64_t)tok * (d_model / QK8_1);

    const int64_t row_idx = (int64_t)e * d_ff + n;
    const float g = warp_vec_dot_dispatch(gate_type, wg + row_idx * gate_rb, x_tok, blocks_k, lane);
    const float sg = silu_f(g);
    if (tau > 0.0f && fabsf(sg) < tau) {
        if (lane == 0 && skip_cnt != nullptr) {
            atomicAdd((unsigned long long *)skip_cnt, 1ULL);
        }
        return;
    }
    const float u = warp_vec_dot_dispatch(up_type, wu + row_idx * up_rb, x_tok, blocks_k, lane);
    if (lane == 0) {
        const int pos = atomicAdd(&act_cnt[pair], 1);
        act_idx[(int64_t)pair * d_ff + pos] = (int16_t)n;
        act_z[(int64_t)pair * d_ff + pos] = sg * u;
    }
}

__global__ void submoe_wdown_col_compact_nf3_kernel(
    const int32_t * __restrict__ topk_idx,
    const float   * __restrict__ topk_w,
    const uint8_t * __restrict__ wd_lo2,
    const uint8_t * __restrict__ wd_hi1,
    const half    * __restrict__ sd_col,
    const int16_t * __restrict__ act_idx,
    const float   * __restrict__ act_z,
    const int32_t * __restrict__ act_cnt,
    float         * __restrict__ out,
    int top_k, int d_model, int d_ff, int split_n
) {
    const int byte_m = blockIdx.x * blockDim.x + threadIdx.x;
    const int dm4  = d_model >> 2;
    const int dm8  = d_model >> 3;
    const int dm32 = d_model >> 5;
    if (byte_m >= dm4) return;
    const int grp32 = byte_m >> 3;
    const int hi_byte = byte_m >> 1;
    const uint32_t hi_shift = (uint32_t)((byte_m & 1) << 2);

    const float lut_reg = c_submoe_nf3_lut[threadIdx.x & 7];

    const int blk_y = blockIdx.y;
    const int split_id = blk_y % split_n;
    const int pair = blk_y / split_n;
    const int tok = pair / top_k;

    const int e = topk_idx[pair];
    const float rw = topk_w[pair];
    const int cnt = act_cnt[pair];
    const int i_start = (cnt * split_id) / split_n;
    const int i_end   = (cnt * (split_id + 1)) / split_n;

    const int16_t * idx_p = act_idx + (int64_t)pair * d_ff;
    const float   * z_p   = act_z + (int64_t)pair * d_ff;

    const int64_t e_base_lo = (int64_t)e * d_ff * dm4 + byte_m;
    const int64_t e_base_hi = (int64_t)e * d_ff * dm8 + hi_byte;
    const int64_t e_base_s  = (int64_t)e * d_ff * dm32 + grp32;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int i = i_start; i < i_end; ++i) {
        const int n = (int)idx_p[i];
        const float zv = rw * z_p[i] * __half2float(sd_col[e_base_s + (int64_t)n * dm32]);
        const uint32_t p = (uint32_t)wd_lo2[e_base_lo + (int64_t)n * dm4];
        const uint32_t h = ((uint32_t)wd_hi1[e_base_hi + (int64_t)n * dm8]) >> hi_shift;

        a0 += zv * __shfl_sync(0xffffffff, lut_reg, (int)((p & 3u) | ((h & 1u) << 2)), 8);
        a1 += zv * __shfl_sync(0xffffffff, lut_reg, (int)(((p >> 2) & 3u) | (((h >> 1) & 1u) << 2)), 8);
        a2 += zv * __shfl_sync(0xffffffff, lut_reg, (int)(((p >> 4) & 3u) | (((h >> 2) & 1u) << 2)), 8);
        a3 += zv * __shfl_sync(0xffffffff, lut_reg, (int)(((p >> 6) & 3u) | (((h >> 3) & 1u) << 2)), 8);
    }

    float * o = out + (int64_t)tok * d_model + (byte_m << 2);
    atomicAdd(&o[0], a0); atomicAdd(&o[1], a1); atomicAdd(&o[2], a2); atomicAdd(&o[3], a3);
}

extern "C" {
void launch_quantize_q8_1(const float * x, uint8_t * y, int num_blocks) {
    dim3 block(32, 4);
    dim3 grid((num_blocks + 3) / 4);
    submoe_quantize_q8_1_kernel<<<grid, block>>>(x, reinterpret_cast<block_q8_1 *>(y), num_blocks);
}

void launch_spliced_gate_up(
    const uint8_t * x_q8_1, const int32_t * topk_idx,
    const uint8_t * wg_hot, const uint8_t * wu_hot,
    const uint8_t * wg_cold, const uint8_t * wu_cold,
    const int16_t * hot_idx, const int16_t * cold_idx,
    float * z_unperm, int64_t * skip_cnt,
    int hot_type, int cold_type, int hot_rb, int cold_rb,
    int T, int d_model, int d_ff, int n_hot, int n_cold, int top_k, float tau
) {
    dim3 blk(32, 4);
    dim3 grd((d_ff + 3) / 4, T * top_k);
    submoe_spliced_gate_up_kernel<<<grd, blk>>>(
        reinterpret_cast<const block_q8_1 *>(x_q8_1), topk_idx,
        wg_hot, wu_hot, wg_cold, wu_cold, hot_idx, cold_idx,
        z_unperm, skip_cnt, hot_type, cold_type, hot_rb, cold_rb,
        d_model, d_ff, n_hot, n_cold, top_k, tau
    );
}

void launch_dense_gate_up(
    const uint8_t * x_q8_1, const int32_t * topk_idx,
    const uint8_t * wg, const uint8_t * wu,
    float * z_out, float * g_out,
    int qtype, int rb, int T, int d_model, int d_ff, int top_k
) {
    dim3 blk(32, 4);
    dim3 grd((d_ff + 3) / 4, T * top_k);
    submoe_dense_gate_up_kernel<<<grd, blk>>>(
        reinterpret_cast<const block_q8_1 *>(x_q8_1), topk_idx,
        wg, wu, z_out, g_out, qtype, rb, d_model, d_ff, top_k
    );
}

void launch_tensor_splice_gate_up(
    const uint8_t * x_q8_1, const int32_t * topk_idx,
    const uint8_t * wg, const uint8_t * wu,
    float * z_out, int64_t * skip_cnt,
    int gate_type, int up_type, int gate_rb, int up_rb,
    int T, int d_model, int d_ff, int top_k, float tau
) {
    dim3 blk(32, 4);
    dim3 grd((d_ff + 3) / 4, T * top_k);
    submoe_tensor_splice_gate_up_kernel<<<grd, blk>>>(
        reinterpret_cast<const block_q8_1 *>(x_q8_1), topk_idx,
        wg, wu, z_out, skip_cnt, gate_type, up_type, gate_rb, up_rb,
        d_model, d_ff, top_k, tau
    );
}

void launch_down_accum(
    const uint8_t * z_q8_1, const int32_t * topk_idx, const float * topk_w,
    const uint8_t * w_down, float * out,
    int down_type, int down_rb, int T, int d_model, int d_ff, int top_k
) {
    dim3 blk(32, 4);
    dim3 grd((d_model + 3) / 4, T);
    submoe_down_accum_kernel<<<grd, blk>>>(
        reinterpret_cast<const block_q8_1 *>(z_q8_1), topk_idx, topk_w,
        w_down, out, down_type, down_rb, d_model, d_ff, top_k
    );
}

void launch_dualskip_gguf_gate_up(
    const uint8_t * x_q8_1, const int32_t * topk_idx,
    const uint8_t * wg, const uint8_t * wu,
    int16_t * act_idx, float * act_z, int32_t * act_cnt, int64_t * skip_cnt,
    int gate_type, int up_type, int gate_rb, int up_rb,
    int T, int d_model, int d_ff, int top_k, float tau
) {
    dim3 blk(32, 4);
    dim3 grd((d_ff + 3) / 4, T * top_k);
    submoe_dualskip_gguf_gate_up_kernel<<<grd, blk>>>(
        reinterpret_cast<const block_q8_1 *>(x_q8_1), topk_idx,
        wg, wu, act_idx, act_z, act_cnt, skip_cnt,
        gate_type, up_type, gate_rb, up_rb, d_model, d_ff, top_k, tau
    );
}

void launch_wdown_col_compact_nf3(
    const int32_t * topk_idx, const float * topk_w,
    const uint8_t * wd_lo2, const uint8_t * wd_hi1, const void * sd_col,
    const int16_t * act_idx, const float * act_z, const int32_t * act_cnt,
    float * out, int T, int top_k, int d_model, int d_ff
) {
    const int split_n = (T <= 32) ? 2 : 1;
    dim3 blk(128);
    dim3 grd(((d_model >> 2) + 127) / 128, T * top_k * split_n);
    submoe_wdown_col_compact_nf3_kernel<<<grd, blk>>>(
        topk_idx, topk_w, wd_lo2, wd_hi1, (const half *)sd_col,
        act_idx, act_z, act_cnt, out, top_k, d_model, d_ff, split_n
    );
}
}
"""


def build_cuda_gguf_extension(llama_cpp_root: str, build_dir: Optional[str] = None, verbose: bool = False):
    """
    JIT-compiles `submoe_gguf_cuda` directly against official `llama.cpp` ggml-cuda headers.
    Requires `nvcc` and `llama_cpp_root` containing `ggml/include`, `ggml/src`, `ggml/src/ggml-cuda`.
    """
    from torch.utils.cpp_extension import load_inline

    inc_dirs = [
        os.path.join(llama_cpp_root, "ggml", "include"),
        os.path.join(llama_cpp_root, "ggml", "src"),
        os.path.join(llama_cpp_root, "ggml", "src", "ggml-cuda"),
    ]
    for d in inc_dirs:
        if not os.path.isdir(d):
            raise FileNotFoundError(f"Missing llama.cpp header dir: {d}")

    return load_inline(
        name="submoe_gguf_cuda",
        cpp_sources=CPP_SOURCE,
        cuda_sources=CUDA_SOURCE,
        extra_include_paths=inc_dirs,
        extra_cuda_cflags=[
            "-O3", "--use_fast_math", "-DGGML_USE_CUDA",
            "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__",
            "-U__CUDA_NO_BFLOAT16_CONVERSIONS__", "-U__CUDA_NO_HALF2_OPERATORS__",
        ],
        build_directory=build_dir,
        verbose=verbose,
    )
