"""
Experiment 17 (Stage 2 — GPU CUDA Active-Index Compaction Dual-Skip Go/No-Go Gate, ~$0.03 on L4):
Tests whether v3.0 Active-Index Compaction + Coalesced Column-Major W_down Dual-Skip
(skipping BOTH W_up[n] AND W_down_col[n] with ZERO warp divergence and 100% coalesced
128-byte loads!) actually beats Dense Q4, Dense Q2, and v2.6 W_up-Only Skip on a real
NVIDIA L4 GPU at B=1 and B=1..32!
"""

import json
import os
import time
import modal

app = modal.App("submoe-exp17-v3-dualskip-gpu-gate")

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
void launch_wdown_col_compact_q2(
    const int32_t * topk_idx, const float * topk_w,
    const uint8_t * wd_col, const void * sd_col,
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

torch::Tensor dualskip_q2_forward(
    torch::Tensor x, torch::Tensor topk_idx, torch::Tensor topk_w,
    torch::Tensor wg, torch::Tensor sg, torch::Tensor wu, torch::Tensor su,
    torch::Tensor wd_col, torch::Tensor sd_col, double tau
) {
    const int T = (int)x.size(0), d_model = (int)x.size(1), top_k = (int)topk_idx.size(1), d_ff = (int)wg.size(1);
    auto act_idx = torch::empty({T * top_k, d_ff}, x.options().dtype(torch::kInt16));
    auto act_z   = torch::empty({T * top_k, d_ff}, x.options());
    auto act_cnt = torch::zeros({T * top_k}, x.options().dtype(torch::kInt32));
    auto out     = torch::zeros({T, d_model}, x.options());

    launch_gate_up_compact_q2(
        x.data_ptr<float>(), topk_idx.data_ptr<int32_t>(),
        wg.data_ptr<uint8_t>(), sg.data_ptr(),
        wu.data_ptr<uint8_t>(), su.data_ptr(),
        act_idx.data_ptr<int16_t>(), act_z.data_ptr<float>(), act_cnt.data_ptr<int32_t>(),
        T, top_k, d_model, d_ff, (float)tau
    );
    launch_wdown_col_compact_q2(
        topk_idx.data_ptr<int32_t>(), topk_w.data_ptr<float>(),
        wd_col.data_ptr<uint8_t>(), sd_col.data_ptr(),
        act_idx.data_ptr<int16_t>(), act_z.data_ptr<float>(), act_cnt.data_ptr<int32_t>(),
        out.data_ptr<float>(), T, top_k, d_model, d_ff
    );
    return out;
}

torch::Tensor dense_q4_forward(
    torch::Tensor x, torch::Tensor topk_idx, torch::Tensor topk_w,
    torch::Tensor wg, torch::Tensor sg, torch::Tensor wu, torch::Tensor su,
    torch::Tensor wd_row, torch::Tensor sd_row, double tau
) {
    const int T = (int)x.size(0), d_model = (int)x.size(1), top_k = (int)topk_idx.size(1), d_ff = (int)wg.size(1);
    auto z = torch::empty({T * top_k, d_ff}, x.options());
    auto out = torch::empty({T, d_model}, x.options());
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
    return out;
}

torch::Tensor wup_only_q2_forward(
    torch::Tensor x, torch::Tensor topk_idx, torch::Tensor topk_w,
    torch::Tensor wg, torch::Tensor sg, torch::Tensor wu, torch::Tensor su,
    torch::Tensor wd_row, torch::Tensor sd_row, double tau
) {
    const int T = (int)x.size(0), d_model = (int)x.size(1), top_k = (int)topk_idx.size(1), d_ff = (int)wg.size(1);
    auto z = torch::zeros({T * top_k, d_ff}, x.options());
    auto act_idx = torch::empty({T * top_k, d_ff}, x.options().dtype(torch::kInt16));
    auto act_cnt = torch::zeros({T * top_k}, x.options().dtype(torch::kInt32));
    auto out = torch::empty({T, d_model}, x.options());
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
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("dualskip_q2_forward", &dualskip_q2_forward);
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

__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + __expf(-x)); }

// Group-32 Q2 dot product (32 threads = 1 warp; each lane handles 2 elements per 64-elem stride -> 8B per group of 32!)
// Pack layout: w[row, d_model/4], s[row, d_model/32] (exact 2.50 bpw!)
__device__ __forceinline__ float warp_dot_q2(const uint8_t* __restrict__ w_row, const half* __restrict__ s_row, const float* __restrict__ x, int d, int lane) {
    float acc = 0.0f;
    // Each lane reads 1 byte (4 weights) at a time -> 32 lanes = 128 weights = 4 groups of 32!
    for (int k0 = 0; k0 < d; k0 += 128) {
        const int bidx = (k0 >> 2) + lane; // coalesced 32-byte read!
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

// Group-32 Q4 dot product (exact 4.50 bpw: w[row, d/2], s[row, d/32])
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

// Kernel 1 (v3.0): Gate + Conditional Up + Active-Index Compaction (ZERO z_unperm!)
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
    if (tau > 0.0f && fabsf(gv) < tau) return; // SKIP BOTH W_up AND W_down!

    const float u = warp_dot_q2(wu + row * (d_model >> 2), su + row * (d_model >> 5), x_tok, d_model, lane);
    if (lane == 0) {
        const int pos = atomicAdd(&act_cnt[pair], 1);
        act_idx[(int64_t)pair * d_ff + pos] = (int16_t)n;
        act_z[(int64_t)pair * d_ff + pos] = gv * u;
    }
}

// Kernel 2 (v3.0 FIXED — Full SM Occupancy via Expert + Split-N Parallelism!):
// Grid = (4, T * top_k * SPLIT_N) -> at B=1: 4 * 8 * 2 = 64 blocks saturating all 58 SMs on L4!
// Zero warp divergence, 100% coalesced 128B loads, and ONLY 1 atomicAdd per thread OUTSIDE the loop!
static constexpr int SPLIT_N = 2;
__global__ void wdown_col_compact_q2_kernel(
    const int32_t * __restrict__ topk_idx, const float * __restrict__ topk_w,
    const uint8_t * __restrict__ wd_col, const half * __restrict__ sd_col,
    const int16_t * __restrict__ act_idx, const float * __restrict__ act_z, const int32_t * __restrict__ act_cnt,
    float * __restrict__ out, int top_k, int d_model, int d_ff
) {
    const int byte_m = blockIdx.x * blockDim.x + threadIdx.x; // 0 .. d_model/4 - 1 (512 threads)
    const int dm4 = d_model >> 2;
    const int dm32 = d_model >> 5;
    if (byte_m >= dm4) return;
    const int grp_m = byte_m >> 3;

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
    const int64_t e_base_w = (int64_t)e * d_ff * dm4 + byte_m;
    const int64_t e_base_s = (int64_t)e * d_ff * dm32 + grp_m;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int i = i_start; i < i_end; ++i) {
        const int n = (int)idx_p[i];
        const float zv = rw * z_p[i] * __half2float(sd_col[e_base_s + (int64_t)n * dm32]);
        const uint8_t p = wd_col[e_base_w + (int64_t)n * dm4];
        a0 += zv * ((float)(p & 3) - 1.5f);
        a1 += zv * ((float)((p >> 2) & 3) - 1.5f);
        a2 += zv * ((float)((p >> 4) & 3) - 1.5f);
        a3 += zv * ((float)((p >> 6) & 3) - 1.5f);
    }
    const int m0 = byte_m << 2;
    float* o = out + (int64_t)tok * d_model + m0;
    atomicAdd(&o[0], a0);
    atomicAdd(&o[1], a1);
    atomicAdd(&o[2], a2);
    atomicAdd(&o[3], a3);
}

// Reference Row-Major Q4 Gate+Up & W_down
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
void launch_wdown_col_compact_q2(const int32_t* ti, const float* tw, const uint8_t* wdc, const void* sdc, const int16_t* ai, const float* az, const int32_t* ac, float* out, int T, int top_k, int dm, int df) {
    dim3 blk(128); dim3 grd(((dm >> 2) + 127) / 128, T * top_k * SPLIT_N);
    wdown_col_compact_q2_kernel<<<grd, blk>>>(ti, tw, wdc, (const half*)sdc, ai, az, ac, out, top_k, dm, df);
}
void launch_gate_up_row_q4(const float* x, const int32_t* ti, const uint8_t* wg, const void* sg, const uint8_t* wu, const void* su, float* z, int T, int top_k, int dm, int df, float tau) {
    dim3 blk(32, 4); dim3 grd((df + 3) / 4, T * top_k);
    gate_up_row_q4_kernel<<<grd, blk>>>(x, ti, wg, (const half*)sg, wu, (const half*)su, z, top_k, dm, df, tau);
}
void launch_wdown_row_q4(const float* z, const int32_t* ti, const float* tw, const uint8_t* wdr, const void* sdr, float* out, int T, int top_k, int dm, int df) {
    dim3 blk(32, 4); dim3 grd((dm + 3) / 4, T);
    wdown_row_q4_kernel<<<grd, blk>>>(z, ti, tw, wdr, (const half*)sdr, out, top_k, dm, df);
}
void launch_wdown_row_q2(const float* z, const int32_t* ti, const float* tw, const uint8_t* wdr, const void* sdr, float* out, int T, int top_k, int dm, int df) {
    dim3 blk(32, 4); dim3 grd((dm + 3) / 4, T);
    wdown_row_q2_kernel<<<grd, blk>>>(z, ti, tw, wdr, (const half*)sdr, out, top_k, dm, df);
}
}
"""


@app.function(image=image, gpu="L4", timeout=600)
def run_gpu_gate():
    import torch
    import torch.nn.functional as F
    from torch.utils.cpp_extension import load_inline

    t0 = time.time()
    ext = load_inline(
        name="submoe_v3_dualskip_gate",
        cpp_sources=CPP_SRC,
        cuda_sources=CUDA_SRC,
        extra_cuda_cflags=["-O3", "--use_fast_math", "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__"],
        verbose=False,
    )
    print(f"=== EXP 17 STAGE 2: GPU CUDA ACTIVE-INDEX COMPACTION DUAL-SKIP GATE ({torch.cuda.get_device_name(0)}) ===", flush=True)
    print(f"Compiled in {time.time() - t0:.1f}s", flush=True)

    E, D, N, K = 256, 2048, 512, 8
    torch.manual_seed(42)
    # Allocate full 256-expert layer weights (exact Qwen4-35B-A3B layer footprint!)
    wg2 = torch.randint(0, 256, (E, N, D // 4), dtype=torch.uint8, device="cuda")
    sg2 = (torch.ones((E, N, D // 32), dtype=torch.float16, device="cuda") * 0.02)
    wu2 = torch.randint(0, 256, (E, N, D // 4), dtype=torch.uint8, device="cuda")
    su2 = (torch.ones((E, N, D // 32), dtype=torch.float16, device="cuda") * 0.02)
    wd2_col = torch.randint(0, 256, (E, N, D // 4), dtype=torch.uint8, device="cuda")
    sd2_col = (torch.ones((E, N, D // 32), dtype=torch.float16, device="cuda") * 0.02)
    wd2_row = torch.randint(0, 256, (E, D, N // 4), dtype=torch.uint8, device="cuda")
    sd2_row = (torch.ones((E, D, N // 32), dtype=torch.float16, device="cuda") * 0.02)

    wg4 = torch.randint(0, 256, (E, N, D // 2), dtype=torch.uint8, device="cuda")
    sg4 = (torch.ones((E, N, D // 32), dtype=torch.float16, device="cuda") * 0.01)
    wu4 = torch.randint(0, 256, (E, N, D // 2), dtype=torch.uint8, device="cuda")
    su4 = (torch.ones((E, N, D // 32), dtype=torch.float16, device="cuda") * 0.01)
    wd4_row = torch.randint(0, 256, (E, D, N // 2), dtype=torch.uint8, device="cuda")
    sd4_row = (torch.ones((E, D, N // 32), dtype=torch.float16, device="cuda") * 0.01)

    # Exactness verification at tau=0 (unpack wg2, wu2, wd2_col in PyTorch FP32 and check cosine sim == 1.0!)
    x1 = torch.randn((1, D), dtype=torch.float32, device="cuda") * 0.5
    ti1 = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=torch.int32, device="cuda")
    tw1 = torch.full((1, K), 1.0 / K, dtype=torch.float32, device="cuda")

    def unpack_q2(w, s):
        # w: [e, rows, cols/4], s: [e, rows, cols/32]
        q0 = ((w & 3).float() - 1.5)
        q1 = (((w >> 2) & 3).float() - 1.5)
        q2 = (((w >> 4) & 3).float() - 1.5)
        q3 = (((w >> 6) & 3).float() - 1.5)
        q = torch.stack([q0, q1, q2, q3], dim=-1).reshape(w.shape[0], w.shape[1], -1)
        return q * s.float().repeat_interleave(32, dim=-1)

    y_cuda = ext.dualskip_q2_forward(x1, ti1, tw1, wg2, sg2, wu2, su2, wd2_col, sd2_col, 0.0)
    wg_f = unpack_q2(wg2[:8], sg2[:8])
    wu_f = unpack_q2(wu2[:8], su2[:8])
    wdc_f = unpack_q2(wd2_col[:8], sd2_col[:8])  # [8, N, D]
    y_ref = torch.zeros((1, D), device="cuda")
    for k in range(8):
        g = F.silu(x1 @ wg_f[k].T)
        u = x1 @ wu_f[k].T
        y_ref += (1.0 / K) * ((g * u) @ wdc_f[k])
    cos = float(F.cosine_similarity(y_cuda, y_ref).item())
    max_err = float((y_cuda - y_ref).abs().max().item())
    print(f"Exactness Check (dualskip_q2_forward @ tau=0 vs FP32): cos={cos:.7f}, max_err={max_err:.2e}", flush=True)
    assert cos > 0.99999

    # Calibrate exact taus for 22%, 35%, 45% sparsity on real gate distribution
    g_all = F.silu(x1 @ wg_f.reshape(-1, D).T).abs().reshape(-1)
    taus = {sp: float(torch.quantile(g_all, sp).item()) for sp in [0.22, 0.35, 0.45]}
    print(f"Calibrated taus: {taus}", flush=True)

    # Benchmark across B = 1, 2, 4, 8, 16, 32 (per-layer us AND 40-layer ms!)
    def time_us(fn, warmup=15, iters=100):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(iters):
            fn()
        ev1.record()
        torch.cuda.synchronize()
        return round(ev0.elapsed_time(ev1) * 1000.0 / iters, 2)

    results = []
    print("\nBatch | Dense Q4 (us) | Dense Q2 Row (us) | Wup-Skip 35% (us) | v3 DualSkip 0% | v3 DualSkip 22% | v3 DualSkip 35% | v3 DualSkip 45% | v3(35%) vs Q4 / Q2", flush=True)
    print("-" * 145, flush=True)
    for bs in [1, 2, 4, 8, 16, 32]:
        xb = torch.randn((bs, D), dtype=torch.float32, device="cuda") * 0.5
        tib = torch.randint(0, E, (bs, K), dtype=torch.int32, device="cuda")
        twb = torch.full((bs, K), 1.0 / K, dtype=torch.float32, device="cuda")

        t_q4 = time_us(lambda: ext.dense_q4_forward(xb, tib, twb, wg4, sg4, wu4, su4, wd4_row, sd4_row, 0.0))
        t_q2 = time_us(lambda: ext.wup_only_q2_forward(xb, tib, twb, wg2, sg2, wu2, su2, wd2_row, sd2_row, 0.0))
        t_wup35 = time_us(lambda: ext.wup_only_q2_forward(xb, tib, twb, wg2, sg2, wu2, su2, wd2_row, sd2_row, taus[0.35]))
        t_ds0 = time_us(lambda: ext.dualskip_q2_forward(xb, tib, twb, wg2, sg2, wu2, su2, wd2_col, sd2_col, 0.0))
        t_ds22 = time_us(lambda: ext.dualskip_q2_forward(xb, tib, twb, wg2, sg2, wu2, su2, wd2_col, sd2_col, taus[0.22]))
        t_ds35 = time_us(lambda: ext.dualskip_q2_forward(xb, tib, twb, wg2, sg2, wu2, su2, wd2_col, sd2_col, taus[0.35]))
        t_ds45 = time_us(lambda: ext.dualskip_q2_forward(xb, tib, twb, wg2, sg2, wu2, su2, wd2_col, sd2_col, taus[0.45]))
        row = {
            "batch": bs, "q4_us": t_q4, "q2_row_us": t_q2, "wup_skip_35_us": t_wup35,
            "v3_dualskip_0_us": t_ds0, "v3_dualskip_22_us": t_ds22,
            "v3_dualskip_35_us": t_ds35, "v3_dualskip_45_us": t_ds45,
            "v3_35_vs_q4": round(t_q4 / t_ds35, 2), "v3_35_vs_q2": round(t_q2 / t_ds35, 2),
        }
        results.append(row)
        print(f"B={bs:2d}  | {t_q4:10.2f}    | {t_q2:14.2f}    | {t_wup35:14.2f}    | {t_ds0:14.2f} | {t_ds22:15.2f} | {t_ds35:15.2f} | {t_ds45:15.2f} | {t_q4/t_ds35:5.2f}x / {t_q2/t_ds35:5.2f}x", flush=True)

    return {"gpu": torch.cuda.get_device_name(0), "cos_exact": cos, "results": results}


@app.local_entrypoint()
def main():
    res = run_gpu_gate.remote()
    out_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "qwen4_exp17_v3_dualskip_gate.json")
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"Saved {out_path}")
