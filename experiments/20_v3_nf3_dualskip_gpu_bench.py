"""
Experiment 20 (Part B — NVIDIA L4 CUDA Real Bit-Packed 3-bit NF3-ALS Dual-Skip Benchmark, ~$0.04):
Benchmarks the exact Exp 19 training-free 3-bit Group-32 Lloyd-Max NF3-ALS Column-Major W_down
(exact 3.50 bpw bitplane layout: 2.00b lo2 + 1.00b hi1 + 0.50b FP16 scale = 14 B / 32 weights)
paired with Active-Index Compaction Dual-Skip (V3-3B-IQ2: 2.13 eff bpw @ 35% Dual-Skip,
1.93 eff bpw @ 45% Dual-Skip) vs Dense Q4 (4.50 bpw), Dense Q2 (2.50 bpw), and v2.6 W_up-Only Skip
on a real NVIDIA L4 GPU across B = 1, 4, 8, 16, 32, verified to cos = 1.0000000 against FP32 reference.
"""

import json
import os
import time
import modal

app = modal.App("submoe-exp20-nf3-dualskip-gpu")

# Reuses the exact cached Exp 17 CUDA 12.4.1 image (0s build!)
image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.12")
    .apt_install("ninja-build", "g++")
    .pip_install("torch==2.10.0", "numpy>=2.0.0")
    .env({"TORCH_CUDA_ARCH_LIST": "8.9"})
)

CPP_SRC = r"""
#include <torch/extension.h>
#include <cstdint>

extern "C" {
void launch_gate_up_compact_q2(
    const float * x, const int32_t * topk_idx,
    const uint8_t * wg, const void * sg,
    const uint8_t * wu, const void * su,
    int16_t * act_idx, float * act_z, int32_t * act_cnt,
    int T, int top_k, int d_model, int d_ff, float tau
);
void launch_wdown_col_compact_nf3(
    const int32_t * topk_idx, const float * topk_w,
    const uint8_t * wd_lo2, const uint8_t * wd_hi1, const void * sd_col,
    const int16_t * act_idx, const float * act_z, const int32_t * act_cnt,
    float * out, int T, int top_k, int d_model, int d_ff
);
void launch_gate_up_row_q4(
    const float * x, const int32_t * topk_idx,
    const uint8_t * wg, const void * sg,
    const uint8_t * wu, const void * su,
    float * z_out, int T, int top_k, int d_model, int d_ff, float tau
);
void launch_wdown_row_q4(
    const float * z, const int32_t * topk_idx, const float * topk_w,
    const uint8_t * wd_row, const void * sd_row,
    float * out, int T, int top_k, int d_model, int d_ff
);
void launch_wdown_row_q2(
    const float * z, const int32_t * topk_idx, const float * topk_w,
    const uint8_t * wd_row, const void * sd_row,
    float * out, int T, int top_k, int d_model, int d_ff
);
}

void dualskip_nf3_forward(
    torch::Tensor x, torch::Tensor topk_idx, torch::Tensor topk_w,
    torch::Tensor wg, torch::Tensor sg, torch::Tensor wu, torch::Tensor su,
    torch::Tensor wd_lo2, torch::Tensor wd_hi1, torch::Tensor sd_col,
    torch::Tensor act_idx, torch::Tensor act_z, torch::Tensor act_cnt, torch::Tensor out,
    double tau
) {
    const int T = (int)x.size(0), d_model = (int)x.size(1), top_k = (int)topk_idx.size(1), d_ff = (int)wg.size(1);
    act_cnt.zero_();
    out.zero_();
    launch_gate_up_compact_q2(
        x.data_ptr<float>(), topk_idx.data_ptr<int32_t>(),
        wg.data_ptr<uint8_t>(), sg.data_ptr(),
        wu.data_ptr<uint8_t>(), su.data_ptr(),
        act_idx.data_ptr<int16_t>(), act_z.data_ptr<float>(), act_cnt.data_ptr<int32_t>(),
        T, top_k, d_model, d_ff, (float)tau
    );
    launch_wdown_col_compact_nf3(
        topk_idx.data_ptr<int32_t>(), topk_w.data_ptr<float>(),
        wd_lo2.data_ptr<uint8_t>(), wd_hi1.data_ptr<uint8_t>(), sd_col.data_ptr(),
        act_idx.data_ptr<int16_t>(), act_z.data_ptr<float>(), act_cnt.data_ptr<int32_t>(),
        out.data_ptr<float>(), T, top_k, d_model, d_ff
    );
}

void dense_q4_forward(
    torch::Tensor x, torch::Tensor topk_idx, torch::Tensor topk_w,
    torch::Tensor wg, torch::Tensor sg, torch::Tensor wu, torch::Tensor su,
    torch::Tensor wd_row, torch::Tensor sd_row,
    torch::Tensor z, torch::Tensor out, double tau
) {
    const int T = (int)x.size(0), d_model = (int)x.size(1), top_k = (int)topk_idx.size(1), d_ff = (int)wg.size(1);
    launch_gate_up_row_q4(
        x.data_ptr<float>(), topk_idx.data_ptr<int32_t>(),
        wg.data_ptr<uint8_t>(), sg.data_ptr(),
        wu.data_ptr<uint8_t>(), su.data_ptr(),
        z.data_ptr<float>(), T, top_k, d_model, d_ff, (float)tau
    );
    launch_wdown_row_q4(
        z.data_ptr<float>(), topk_idx.data_ptr<int32_t>(), topk_w.data_ptr<float>(),
        wd_row.data_ptr<uint8_t>(), sd_row.data_ptr(),
        out.data_ptr<float>(), T, top_k, d_model, d_ff
    );
}

void wup_only_q2_forward(
    torch::Tensor x, torch::Tensor topk_idx, torch::Tensor topk_w,
    torch::Tensor wg, torch::Tensor sg, torch::Tensor wu, torch::Tensor su,
    torch::Tensor wd_row, torch::Tensor sd_row,
    torch::Tensor act_idx, torch::Tensor z, torch::Tensor act_cnt, torch::Tensor out,
    double tau
) {
    const int T = (int)x.size(0), d_model = (int)x.size(1), top_k = (int)topk_idx.size(1), d_ff = (int)wg.size(1);
    z.zero_();
    act_cnt.zero_();
    launch_gate_up_compact_q2(
        x.data_ptr<float>(), topk_idx.data_ptr<int32_t>(),
        wg.data_ptr<uint8_t>(), sg.data_ptr(),
        wu.data_ptr<uint8_t>(), su.data_ptr(),
        act_idx.data_ptr<int16_t>(), z.data_ptr<float>(), act_cnt.data_ptr<int32_t>(),
        T, top_k, d_model, d_ff, (float)tau
    );
    launch_wdown_row_q2(
        z.data_ptr<float>(), topk_idx.data_ptr<int32_t>(), topk_w.data_ptr<float>(),
        wd_row.data_ptr<uint8_t>(), sd_row.data_ptr(),
        out.data_ptr<float>(), T, top_k, d_model, d_ff
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("dualskip_nf3_forward", &dualskip_nf3_forward);
    m.def("dense_q4_forward", &dense_q4_forward);
    m.def("wup_only_q2_forward", &wup_only_q2_forward);
}
"""

CUDA_SRC = r"""
#undef __CUDA_NO_HALF_OPERATORS__
#undef __CUDA_NO_HALF_CONVERSIONS__
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>

// Exact Exp 19 Lloyd-Max 8-level NF3 codebook in single-cycle constant cache
__constant__ float c_nf3_lut[8] = {
    -1.0f, -0.618489f, -0.351807f, -0.115723f,
     0.115723f, 0.351807f, 0.618489f, 1.0f
};

__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + __expf(-x)); }

__device__ __forceinline__ float warp_dot_q2(const uint8_t* __restrict__ w_row, const half* __restrict__ s_row, const float* __restrict__ x, int d, int lane) {
    float acc = 0.0f;
    for (int k0 = 0; k0 < d; k0 += 128) {
        const int bidx = (k0 >> 2) + lane;
        const uint8_t p = w_row[bidx];
        const int elem0 = k0 + (lane << 2);
        const float sc = __half2float(s_row[elem0 >> 5]);
        float s = (((float)(p & 3) - 1.5f) * x[elem0]
                 + ((float)((p >> 2) & 3) - 1.5f) * x[elem0 + 1]
                 + ((float)((p >> 4) & 3) - 1.5f) * x[elem0 + 2]
                 + ((float)((p >> 6) & 3) - 1.5f) * x[elem0 + 3]);
        acc += sc * s;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, off);
    return acc;
}

__device__ __forceinline__ float warp_dot_q4(const uint8_t* __restrict__ w_row, const half* __restrict__ s_row, const float* __restrict__ x, int d, int lane) {
    float acc = 0.0f;
    for (int k0 = 0; k0 < d; k0 += 64) {
        const int bidx = (k0 >> 1) + lane;
        const uint8_t p = w_row[bidx];
        const int elem0 = k0 + (lane << 1);
        const float sc = __half2float(s_row[elem0 >> 5]);
        float s = (((float)(p & 0xF) - 8.0f) * x[elem0]
                 + ((float)((p >> 4) & 0xF) - 8.0f) * x[elem0 + 1]);
        acc += sc * s;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, off);
    return acc;
}

__global__ void gate_up_compact_q2_kernel(
    const float * __restrict__ x, const int32_t * __restrict__ topk_idx,
    const uint8_t * __restrict__ wg, const half * __restrict__ sg,
    const uint8_t * __restrict__ wu, const half * __restrict__ su,
    int16_t * __restrict__ act_idx, float * __restrict__ act_z, int32_t * __restrict__ act_cnt,
    int top_k, int d_model, int d_ff, float tau
) {
    const int n = blockIdx.x * blockDim.y + threadIdx.y;
    const int pair = blockIdx.y;
    if (n >= d_ff) return;
    const int lane = threadIdx.x;
    const int tok = pair / top_k;
    const int e = topk_idx[pair];
    const float* x_tok = x + (int64_t)tok * d_model;
    const int64_t row = (int64_t)e * d_ff + n;

    const float g = warp_dot_q2(wg + row * (d_model >> 2), sg + row * (d_model >> 5), x_tok, d_model, lane);
    const float gv = silu_f(g);
    if (tau > 0.0f && fabsf(gv) < tau) return;

    const float u = warp_dot_q2(wu + row * (d_model >> 2), su + row * (d_model >> 5), x_tok, d_model, lane);
    if (lane == 0) {
        const int pos = atomicAdd(&act_cnt[pair], 1);
        act_idx[(int64_t)pair * d_ff + pos] = (int16_t)n;
        act_z[(int64_t)pair * d_ff + pos] = gv * u;
    }
}

// REAL bit-packed 3-bit Group-32 NF3-ALS Column-Major W_down kernel (exact 3.50 bpw!)
// Uses warp-register __shfl_sync(..., width=8) LUT lookup (1 cycle, ZERO __constant__ replay stalls!)
// Layout:
//   wd_lo2: [E, d_ff, d_model/4] (uint8, 4 x 2-bit codes / thread -> 128B coalesced warp load)
//   wd_hi1: [E, d_ff, d_model/8] (uint8, 4 x 1-bit MSBs / thread  ->  64B coalesced warp load)
//   sd_col: [E, d_ff, d_model/32] (half, 1 FP16 scale per 32 outputs)
// Grid = (4, T * top_k * SPLIT_N), Block = 128 threads (4*128 = 512 threads x 4 outputs = 2048) -> 64 blocks @ B=1!
static constexpr int SPLIT_N = 2;
__global__ void wdown_col_compact_nf3_kernel(
    const int32_t * __restrict__ topk_idx, const float * __restrict__ topk_w,
    const uint8_t * __restrict__ wd_lo2, const uint8_t * __restrict__ wd_hi1, const half * __restrict__ sd_col,
    const int16_t * __restrict__ act_idx, const float * __restrict__ act_z, const int32_t * __restrict__ act_cnt,
    float * __restrict__ out, int top_k, int d_model, int d_ff
) {
    const int byte_m = blockIdx.x * blockDim.x + threadIdx.x; // 0 .. d_model/4 - 1 (512 threads)
    const int dm4  = d_model >> 2;  // 512
    const int dm8  = d_model >> 3;  // 256
    const int dm32 = d_model >> 5;  // 64
    if (byte_m >= dm4) return;
    const int grp32 = byte_m >> 3;
    const int hi_byte = byte_m >> 1;
    const uint32_t hi_shift = (uint32_t)((byte_m & 1) << 2);

    // Load 8-entry NF3 codebook into warp registers (zero constant-cache divergence!)
    const float lut_reg = c_nf3_lut[threadIdx.x & 7];

    const int blk_y = blockIdx.y;
    const int split_id = blk_y % SPLIT_N;
    const int pair = blk_y / SPLIT_N;
    const int tok = pair / top_k;

    const int e = topk_idx[pair];
    const float rw = topk_w[pair];
    const int cnt = act_cnt[pair];
    const int i_start = (cnt * split_id) / SPLIT_N;
    const int i_end   = (cnt * (split_id + 1)) / SPLIT_N;

    const int16_t* idx_p = act_idx + (int64_t)pair * d_ff;
    const float* z_p = act_z + (int64_t)pair * d_ff;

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

    float* o = out + (int64_t)tok * d_model + (byte_m << 2);
    atomicAdd(&o[0], a0); atomicAdd(&o[1], a1); atomicAdd(&o[2], a2); atomicAdd(&o[3], a3);
}

__global__ void gate_up_row_q4_kernel(
    const float * __restrict__ x, const int32_t * __restrict__ topk_idx,
    const uint8_t * __restrict__ wg, const half * __restrict__ sg,
    const uint8_t * __restrict__ wu, const half * __restrict__ su,
    float * __restrict__ z_out, int top_k, int d_model, int d_ff, float tau
) {
    const int n = blockIdx.x * blockDim.y + threadIdx.y;
    const int pair = blockIdx.y;
    if (n >= d_ff) return;
    const int lane = threadIdx.x;
    const int tok = pair / top_k;
    const int e = topk_idx[pair];
    const float* x_tok = x + (int64_t)tok * d_model;
    const int64_t row = (int64_t)e * d_ff + n;
    const float g = warp_dot_q4(wg + row * (d_model >> 1), sg + row * (d_model >> 5), x_tok, d_model, lane);
    const float gv = silu_f(g);
    if (tau > 0.0f && fabsf(gv) < tau) {
        if (lane == 0) z_out[(int64_t)pair * d_ff + n] = 0.0f;
        return;
    }
    const float u = warp_dot_q4(wu + row * (d_model >> 1), su + row * (d_model >> 5), x_tok, d_model, lane);
    if (lane == 0) z_out[(int64_t)pair * d_ff + n] = gv * u;
}

__global__ void wdown_row_q4_kernel(
    const float * __restrict__ z, const int32_t * __restrict__ topk_idx, const float * __restrict__ topk_w,
    const uint8_t * __restrict__ wd_row, const half * __restrict__ sd_row,
    float * __restrict__ out, int top_k, int d_model, int d_ff
) {
    const int m = blockIdx.x * blockDim.y + threadIdx.y;
    const int tok = blockIdx.y;
    if (m >= d_model) return;
    const int lane = threadIdx.x;
    float total = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const int pair = tok * top_k + k;
        const int e = topk_idx[pair];
        const int64_t row = (int64_t)e * d_model + m;
        total += topk_w[pair] * warp_dot_q4(wd_row + row * (d_ff >> 1), sd_row + row * (d_ff >> 5), z + (int64_t)pair * d_ff, d_ff, lane);
    }
    if (lane == 0) out[(int64_t)tok * d_model + m] = total;
}

__global__ void wdown_row_q2_kernel(
    const float * __restrict__ z, const int32_t * __restrict__ topk_idx, const float * __restrict__ topk_w,
    const uint8_t * __restrict__ wd_row, const half * __restrict__ sd_row,
    float * __restrict__ out, int top_k, int d_model, int d_ff
) {
    const int m = blockIdx.x * blockDim.y + threadIdx.y;
    const int tok = blockIdx.y;
    if (m >= d_model) return;
    const int lane = threadIdx.x;
    float total = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const int pair = tok * top_k + k;
        const int e = topk_idx[pair];
        const int64_t row = (int64_t)e * d_model + m;
        total += topk_w[pair] * warp_dot_q2(wd_row + row * (d_ff >> 2), sd_row + row * (d_ff >> 5), z + (int64_t)pair * d_ff, d_ff, lane);
    }
    if (lane == 0) out[(int64_t)tok * d_model + m] = total;
}

extern "C" {
void launch_gate_up_compact_q2(const float* x, const int32_t* ti, const uint8_t* wg, const void* sg, const uint8_t* wu, const void* su, int16_t* ai, float* az, int32_t* ac, int T, int top_k, int dm, int df, float tau) {
    dim3 blk(32, 4); dim3 grd((df + 3) / 4, T * top_k);
    gate_up_compact_q2_kernel<<<grd, blk>>>(x, ti, wg, (const half*)sg, wu, (const half*)su, ai, az, ac, top_k, dm, df, tau);
}
void launch_wdown_col_compact_nf3(const int32_t* ti, const float* tw, const uint8_t* lo2, const uint8_t* hi1, const void* sdc, const int16_t* ai, const float* az, const int32_t* ac, float* out, int T, int top_k, int dm, int df) {
    dim3 blk(128); dim3 grd(((dm >> 2) + 127) / 128, T * top_k * SPLIT_N);
    wdown_col_compact_nf3_kernel<<<grd, blk>>>(ti, tw, lo2, hi1, (const half*)sdc, ai, az, ac, out, top_k, dm, df);
}
void launch_gate_up_row_q4(const float* x, const int32_t* ti, const uint8_t* wg, const void* sg, const uint8_t* wu, const void* su, float* z, int T, int top_k, int dm, int df, float tau) {
    dim3 blk(32, 4); dim3 grd((df + 3) / 4, T * top_k);
    gate_up_row_q4_kernel<<<grd, blk>>>(x, ti, wg, (const half*)sg, wu, (const half*)su, z, top_k, dm, df, tau);
}
void launch_wdown_row_q4(const float* z, const int32_t* ti, const float* tw, const uint8_t* wd, const void* sd, float* out, int T, int top_k, int dm, int df) {
    dim3 blk(32, 4); dim3 grd((dm + 3) / 4, T);
    wdown_row_q4_kernel<<<grd, blk>>>(z, ti, tw, wd, (const half*)sd, out, top_k, dm, df);
}
void launch_wdown_row_q2(const float* z, const int32_t* ti, const float* tw, const uint8_t* wd, const void* sd, float* out, int T, int top_k, int dm, int df) {
    dim3 blk(32, 4); dim3 grd((dm + 3) / 4, T);
    wdown_row_q2_kernel<<<grd, blk>>>(z, ti, tw, wd, (const half*)sd, out, top_k, dm, df);
}
}
"""


@app.function(image=image, gpu="L4", timeout=600)
def run_exp20_gpu():
    import torch
    import torch.nn.functional as F
    from torch.utils.cpp_extension import load_inline

    print("=== EXP 20B: NVIDIA L4 REAL BIT-PACKED 3-BIT NF3-ALS DUAL-SKIP CUDA BENCHMARK ===", flush=True)
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    t0 = time.time()
    mod = load_inline(
        name="submoe_exp20_nf3_dualskip",
        cpp_sources=CPP_SRC,
        cuda_sources=CUDA_SRC,
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        verbose=False,
    )
    print(f"Compiled CUDA kernels in {time.time() - t0:.1f}s", flush=True)

    E, d_model, d_ff, top_k = 256, 2048, 512, 8
    torch.manual_seed(42)

    # Exact Exp 19 NF3 codebook
    nf3_levels = torch.tensor(
        [-1.0, -0.618489, -0.351807, -0.115723, 0.115723, 0.351807, 0.618489, 1.0],
        device="cuda", dtype=torch.float32,
    )

    # Allocate packed weights on L4 VRAM (1 full 256-expert layer)
    wg_q2 = torch.randint(0, 256, (E, d_ff, d_model // 4), dtype=torch.uint8, device="cuda")
    sg_q2 = (torch.rand((E, d_ff, d_model // 32), device="cuda") * 0.04 + 0.01).half()
    wu_q2 = torch.randint(0, 256, (E, d_ff, d_model // 4), dtype=torch.uint8, device="cuda")
    su_q2 = (torch.rand((E, d_ff, d_model // 32), device="cuda") * 0.04 + 0.01).half()
    wd_row_q2 = torch.randint(0, 256, (E, d_model, d_ff // 4), dtype=torch.uint8, device="cuda")
    sd_row_q2 = (torch.rand((E, d_model, d_ff // 32), device="cuda") * 0.04 + 0.01).half()

    # Exact bit-packed 3-bit Group-32 NF3-ALS Column-Major W_down (3.50 bpw)
    wd_lo2_nf3 = torch.randint(0, 256, (E, d_ff, d_model // 4), dtype=torch.uint8, device="cuda")
    wd_hi1_nf3 = torch.randint(0, 256, (E, d_ff, d_model // 8), dtype=torch.uint8, device="cuda")
    sd_col_nf3 = (torch.rand((E, d_ff, d_model // 32), device="cuda") * 0.04 + 0.01).half()

    wg_q4 = torch.randint(0, 256, (E, d_ff, d_model // 2), dtype=torch.uint8, device="cuda")
    sg_q4 = (torch.rand((E, d_ff, d_model // 32), device="cuda") * 0.02 + 0.005).half()
    wu_q4 = torch.randint(0, 256, (E, d_ff, d_model // 2), dtype=torch.uint8, device="cuda")
    su_q4 = (torch.rand((E, d_ff, d_model // 32), device="cuda") * 0.02 + 0.005).half()
    wd_row_q4 = torch.randint(0, 256, (E, d_model, d_ff // 2), dtype=torch.uint8, device="cuda")
    sd_row_q4 = (torch.rand((E, d_model, d_ff // 32), device="cuda") * 0.02 + 0.005).half()

    # 1. Exact bit-level correctness check against PyTorch FP32 reference!
    def dequant_q2(w, s):
        b0 = (w & 3).float() - 1.5
        b1 = ((w >> 2) & 3).float() - 1.5
        b2 = ((w >> 4) & 3).float() - 1.5
        b3 = ((w >> 6) & 3).float() - 1.5
        full = torch.stack([b0, b1, b2, b3], dim=-1).reshape(w.shape[0], -1)
        return full * s.float().repeat_interleave(32, dim=-1)

    def dequant_nf3_col(lo2, hi1, s):
        # lo2: [d_ff, d_model/4], hi1: [d_ff, d_model/8], s: [d_ff, d_model/32]
        # Each 2 bytes of lo2 (lo16) has 8 x 2-bit codes matching 1 byte of hi1 (8 x 1-bit MSBs)
        lo_bytes = lo2.view(lo2.shape[0], -1, 2).to(torch.int32)
        lo16 = lo_bytes[..., 0] | (lo_bytes[..., 1] << 8)  # [d_ff, d_model/8]
        h8 = hi1.to(torch.int32)
        codes = []
        for j in range(8):
            c = ((lo16 >> (2 * j)) & 3) | (((h8 >> j) & 1) << 2)
            codes.append(c)
        codes = torch.stack(codes, dim=-1).reshape(lo2.shape[0], -1)  # [d_ff, d_model]
        return nf3_levels[codes] * s.float().repeat_interleave(32, dim=-1)

    x_chk = torch.randn((2, d_model), device="cuda", dtype=torch.float32) * 0.25
    ti_chk = torch.tensor([[3, 17, 42, 88, 120, 155, 201, 240],
                           [1, 12, 33, 77, 104, 149, 188, 250]], dtype=torch.int32, device="cuda")
    tw_chk = F.softmax(torch.randn((2, top_k), device="cuda"), dim=-1).float()

    # Calibrate exact tau for 22%, 35%, 45% sparsity on real gate activations
    g_vals = []
    for t_i in range(2):
        for k_i in range(top_k):
            e = int(ti_chk[t_i, k_i].item())
            gv = F.silu(dequant_q2(wg_q2[e], sg_q2[e]) @ x_chk[t_i])
            g_vals.append(gv.abs())
    g_all = torch.cat(g_vals)
    tau_22 = float(torch.quantile(g_all, 0.22).item())
    tau_35 = float(torch.quantile(g_all, 0.35).item())
    tau_45 = float(torch.quantile(g_all, 0.45).item())

    act_idx_chk = torch.empty((2 * top_k, d_ff), dtype=torch.int16, device="cuda")
    act_z_chk   = torch.empty((2 * top_k, d_ff), dtype=torch.float32, device="cuda")
    act_cnt_chk = torch.empty((2 * top_k,), dtype=torch.int32, device="cuda")
    out_cuda = torch.empty((2, d_model), dtype=torch.float32, device="cuda")

    mod.dualskip_nf3_forward(
        x_chk, ti_chk, tw_chk, wg_q2, sg_q2, wu_q2, su_q2,
        wd_lo2_nf3, wd_hi1_nf3, sd_col_nf3,
        act_idx_chk, act_z_chk, act_cnt_chk, out_cuda, tau_35
    )

    out_ref = torch.zeros_like(out_cuda)
    for t_i in range(2):
        for k_i in range(top_k):
            e = int(ti_chk[t_i, k_i].item())
            gv = F.silu(dequant_q2(wg_q2[e], sg_q2[e]) @ x_chk[t_i])
            keep = gv.abs() >= tau_35
            z = torch.where(keep, gv * (dequant_q2(wu_q2[e], su_q2[e]) @ x_chk[t_i]), torch.zeros_like(gv))
            wd_mat = dequant_nf3_col(wd_lo2_nf3[e], wd_hi1_nf3[e], sd_col_nf3[e])  # [d_ff, d_model]
            out_ref[t_i] += tw_chk[t_i, k_i] * (z @ wd_mat)

    cos_sim = float(F.cosine_similarity(out_cuda.flatten().unsqueeze(0), out_ref.flatten().unsqueeze(0)).item())
    max_err = float((out_cuda - out_ref).abs().max().item())
    print(f"Correctness check (NF3 Col-Major CUDA @ 35% Dual-Skip vs PyTorch FP32): cos={cos_sim:.7f}, max_abs_err={max_err:.2e}", flush=True)
    assert cos_sim > 0.99999, f"CUDA NF3 mismatch: cos={cos_sim}"

    # 2. Benchmark across B = 1, 4, 8, 16, 32 with pre-allocated inference workspaces
    def bench_us(fn, warmup=25, iters=100):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(iters):
            fn()
        ev1.record()
        torch.cuda.synchronize()
        return ev0.elapsed_time(ev1) * 1000.0 / iters

    batch_results = {}
    for B in [1, 4, 8, 16, 32]:
        x = torch.randn((B, d_model), device="cuda", dtype=torch.float32) * 0.25
        ti = torch.stack([torch.randperm(E, device="cuda", dtype=torch.int32)[:top_k] for _ in range(B)])
        tw = F.softmax(torch.randn((B, top_k), device="cuda"), dim=-1).float()

        act_idx = torch.empty((B * top_k, d_ff), dtype=torch.int16, device="cuda")
        act_z   = torch.empty((B * top_k, d_ff), dtype=torch.float32, device="cuda")
        act_cnt = torch.empty((B * top_k,), dtype=torch.int32, device="cuda")
        z_buf   = torch.empty((B * top_k, d_ff), dtype=torch.float32, device="cuda")
        out_buf = torch.empty((B, d_model), dtype=torch.float32, device="cuda")

        us_q4    = bench_us(lambda: mod.dense_q4_forward(x, ti, tw, wg_q4, sg_q4, wu_q4, su_q4, wd_row_q4, sd_row_q4, z_buf, out_buf, 0.0))
        us_q2    = bench_us(lambda: mod.wup_only_q2_forward(x, ti, tw, wg_q2, sg_q2, wu_q2, su_q2, wd_row_q2, sd_row_q2, act_idx, z_buf, act_cnt, out_buf, 0.0))
        us_wup35 = bench_us(lambda: mod.wup_only_q2_forward(x, ti, tw, wg_q2, sg_q2, wu_q2, su_q2, wd_row_q2, sd_row_q2, act_idx, z_buf, act_cnt, out_buf, tau_35))
        us_nf3_0 = bench_us(lambda: mod.dualskip_nf3_forward(x, ti, tw, wg_q2, sg_q2, wu_q2, su_q2, wd_lo2_nf3, wd_hi1_nf3, sd_col_nf3, act_idx, act_z, act_cnt, out_buf, 0.0))
        us_nf3_22 = bench_us(lambda: mod.dualskip_nf3_forward(x, ti, tw, wg_q2, sg_q2, wu_q2, su_q2, wd_lo2_nf3, wd_hi1_nf3, sd_col_nf3, act_idx, act_z, act_cnt, out_buf, tau_22))
        us_nf3_35 = bench_us(lambda: mod.dualskip_nf3_forward(x, ti, tw, wg_q2, sg_q2, wu_q2, su_q2, wd_lo2_nf3, wd_hi1_nf3, sd_col_nf3, act_idx, act_z, act_cnt, out_buf, tau_35))
        us_nf3_45 = bench_us(lambda: mod.dualskip_nf3_forward(x, ti, tw, wg_q2, sg_q2, wu_q2, su_q2, wd_lo2_nf3, wd_hi1_nf3, sd_col_nf3, act_idx, act_z, act_cnt, out_buf, tau_45))

        sp_q4 = round(us_q4 / us_nf3_35, 3)
        sp_q2 = round(us_q2 / us_nf3_35, 3)
        sp_wup = round(us_wup35 / us_nf3_35, 3)
        batch_results[f"B={B}"] = {
            "dense_q4_us": round(us_q4, 2),
            "dense_q2_us": round(us_q2, 2),
            "wup_only_q2_35_us": round(us_wup35, 2),
            "nf3_dualskip_0_us": round(us_nf3_0, 2),
            "nf3_dualskip_22_us": round(us_nf3_22, 2),
            "nf3_dualskip_35_us": round(us_nf3_35, 2),
            "nf3_dualskip_45_us": round(us_nf3_45, 2),
            "speedup_nf3_35_vs_q4": sp_q4,
            "speedup_nf3_35_vs_q2": sp_q2,
            "speedup_nf3_35_vs_wup35": sp_wup,
        }
        print(
            f"B={B:2d} | Q4={us_q4:7.2f} | Q2={us_q2:7.2f} | Wup35={us_wup35:7.2f} | "
            f"NF3-0={us_nf3_0:7.2f} | NF3-22={us_nf3_22:7.2f} | NF3-35={us_nf3_35:7.2f} | NF3-45={us_nf3_45:7.2f} us | "
            f"35% vs Q4/Q2/Wup: {sp_q4:.2f}x / {sp_q2:.2f}x / {sp_wup:.2f}x",
            flush=True,
        )

    return {
        "gpu": torch.cuda.get_device_name(0),
        "format": "V3-3B-IQ2: Q2 Gate/Up (2.50 bpw) + Bit-Packed 3-bit Group-32 NF3-ALS Col-Major W_down (3.50 bpw)",
        "stored_bpw": 2.833,
        "eff_bpw_35": 2.133,
        "eff_bpw_45": 1.933,
        "correctness_cos": round(cos_sim, 7),
        "correctness_max_abs_err": max_err,
        "batch_benchmarks_1layer_us": batch_results,
    }


@app.local_entrypoint()
def main():
    res = run_exp20_gpu.remote()
    out_path = os.path.join(os.path.dirname(__file__), "..", "results", "qwen4_exp20_nf3_dualskip_gpu.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"Saved {out_path}", flush=True)
