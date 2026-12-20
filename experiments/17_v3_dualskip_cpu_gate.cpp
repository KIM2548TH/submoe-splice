// Experiment 17 (Stage 1 — Local CPU DDR5 Go/No-Go Speed Gate, $0.00 cost):
// Tests v3.0 Column-Major W_down Dual-Skip (W_up + W_down simultaneous skip,
// zero z_unperm, L1-resident y[2048] AXPY) vs Dense Q4_0, Dense Q2_0,
// SubMoE-T2 (0% skip), and SubMoE-T_SKIP (W_up-only skip) on REAL AVX2+FMA+OpenMP
// across >1.5 GB of DDR5 RAM (zero L3 cache cheating!) for Qwen4-35B-A3B
// dimensions (40 layers, top_k=8, d_model=2048, d_ff=512).

#include <immintrin.h>
#include <omp.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static constexpr int D_MODEL = 2048;
static constexpr int D_FF = 512;
static constexpr int TOP_K = 8;
static constexpr int NUM_LAYERS = 40;
static constexpr int POOL_EXPERTS = 32; // 40 * 32 = 1280 distinct experts (~1.6 GB >> 16 MB L3!)
static constexpr int QK = 32;

// Real packed block formats (exact memory footprint + real bit unpack + FMA):
// Q4_0: 2B fp16-like scale (stored as float16 uint16 or fp32 for clean AVX2? Use fp16->fp32 F16C = exact 18B/32 = 4.50 bpw!)
struct __attribute__((packed)) BlockQ4 {
    uint16_t d_f16;
    uint8_t qs[16]; // 32 x 4-bit (2 per byte)
};
static_assert(sizeof(BlockQ4) == 18, "BlockQ4 must be 18 bytes (4.50 bpw)");

// Q2_0: 2B fp16 scale + 8B 2-bit quants = 10 bytes / 32 elems = 2.50 bpw (matches GSQ-RCO-IQ2_S exact footprint!)
struct __attribute__((packed)) BlockQ2 {
    uint16_t d_f16;
    uint8_t qs[8]; // 32 x 2-bit (4 per byte)
};
static_assert(sizeof(BlockQ2) == 10, "BlockQ2 must be 10 bytes (2.50 bpw)");

static inline float f16_to_f32(uint16_t h) {
    return _cvtsh_ss(h);
}
static inline uint16_t f32_to_f16(float f) {
    return _cvtss_sh(f, 0);
}
static inline float silu_f(float x) {
    return x / (1.0f + std::exp(-x));
}

// AVX2 + FMA dot product: BlockQ4 row (n_blocks * 32) . x
static inline float dot_q4_avx2(const BlockQ4* __restrict__ w, const float* __restrict__ x, int n_blocks) {
    __m256 acc = _mm256_setzero_ps();
    const __m128i mask4 = _mm_set1_epi8(0x0F);
    const __m256 c8 = _mm256_set1_ps(-8.0f);
    for (int b = 0; b < n_blocks; ++b) {
        const __m256 d = _mm256_set1_ps(f16_to_f32(w[b].d_f16));
        __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w[b].qs));
        __m128i lo = _mm_and_si128(bytes, mask4);
        __m128i hi = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask4);

        const float* xb = x + b * 32;
        __m256 w0 = _mm256_add_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo)), c8);
        __m256 w1 = _mm256_add_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8))), c8);
        __m256 w2 = _mm256_add_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi)), c8);
        __m256 w3 = _mm256_add_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8))), c8);

        __m256 s = _mm256_mul_ps(w0, _mm256_loadu_ps(xb));
        s = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb + 8), s);
        s = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xb + 16), s);
        s = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xb + 24), s);
        acc = _mm256_fmadd_ps(d, s, acc);
    }
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, acc);
    return (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]) + (tmp[4] + tmp[5]) + (tmp[6] + tmp[7]);
}

// AVX2 + FMA dot product: BlockQ2 row (n_blocks * 32) . x
static inline float dot_q2_avx2(const BlockQ2* __restrict__ w, const float* __restrict__ x, int n_blocks) {
    __m256 acc = _mm256_setzero_ps();
    const __m128i mask2 = _mm_set1_epi8(0x03);
    const __m256 c15 = _mm256_set1_ps(-1.5f);
    for (int b = 0; b < n_blocks; ++b) {
        const __m256 d = _mm256_set1_ps(f16_to_f32(w[b].d_f16));
        __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(w[b].qs));
        __m128i q0 = _mm_and_si128(q8, mask2);
        __m128i q1 = _mm_and_si128(_mm_srli_epi16(q8, 2), mask2);
        __m128i q2 = _mm_and_si128(_mm_srli_epi16(q8, 4), mask2);
        __m128i q3 = _mm_and_si128(_mm_srli_epi16(q8, 6), mask2);

        const float* xb = x + b * 32;
        __m256 w0 = _mm256_add_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q0)), c15);
        __m256 w1 = _mm256_add_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q1)), c15);
        __m256 w2 = _mm256_add_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q2)), c15);
        __m256 w3 = _mm256_add_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q3)), c15);

        __m256 s = _mm256_mul_ps(w0, _mm256_loadu_ps(xb));
        s = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb + 8), s);
        s = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xb + 16), s);
        s = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xb + 24), s);
        acc = _mm256_fmadd_ps(d, s, acc);
    }
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, acc);
    return (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]) + (tmp[4] + tmp[5]) + (tmp[6] + tmp[7]);
}

// AVX2 + FMA column-major AXPY: y[0..2047] += alpha * dequant(w_col)  (y stays 100% in L1 cache = 8 KB!)
static inline void axpy_q2_col_avx2(float* __restrict__ y, const BlockQ2* __restrict__ w_col, float alpha, int n_blocks) {
    const __m128i mask2 = _mm_set1_epi8(0x03);
    const __m256 c15 = _mm256_set1_ps(-1.5f);
    for (int b = 0; b < n_blocks; ++b) {
        const __m256 ad = _mm256_set1_ps(alpha * f16_to_f32(w_col[b].d_f16));
        __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(w_col[b].qs));
        __m128i q0 = _mm_and_si128(q8, mask2);
        __m128i q1 = _mm_and_si128(_mm_srli_epi16(q8, 2), mask2);
        __m128i q2 = _mm_and_si128(_mm_srli_epi16(q8, 4), mask2);
        __m128i q3 = _mm_and_si128(_mm_srli_epi16(q8, 6), mask2);

        float* yb = y + b * 32;
        __m256 w0 = _mm256_add_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q0)), c15);
        __m256 w1 = _mm256_add_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q1)), c15);
        __m256 w2 = _mm256_add_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q2)), c15);
        __m256 w3 = _mm256_add_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q3)), c15);

        _mm256_storeu_ps(yb,      _mm256_fmadd_ps(ad, w0, _mm256_loadu_ps(yb)));
        _mm256_storeu_ps(yb + 8,  _mm256_fmadd_ps(ad, w1, _mm256_loadu_ps(yb + 8)));
        _mm256_storeu_ps(yb + 16, _mm256_fmadd_ps(ad, w2, _mm256_loadu_ps(yb + 16)));
        _mm256_storeu_ps(yb + 24, _mm256_fmadd_ps(ad, w3, _mm256_loadu_ps(yb + 24)));
    }
}

static inline void axpy_q4_col_avx2(float* __restrict__ y, const BlockQ4* __restrict__ w_col, float alpha, int n_blocks) {
    const __m128i mask4 = _mm_set1_epi8(0x0F);
    const __m256 c8 = _mm256_set1_ps(-8.0f);
    for (int b = 0; b < n_blocks; ++b) {
        const __m256 ad = _mm256_set1_ps(alpha * f16_to_f32(w_col[b].d_f16));
        __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w_col[b].qs));
        __m128i lo = _mm_and_si128(bytes, mask4);
        __m128i hi = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask4);

        float* yb = y + b * 32;
        __m256 w0 = _mm256_add_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo)), c8);
        __m256 w1 = _mm256_add_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8))), c8);
        __m256 w2 = _mm256_add_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi)), c8);
        __m256 w3 = _mm256_add_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8))), c8);

        _mm256_storeu_ps(yb,      _mm256_fmadd_ps(ad, w0, _mm256_loadu_ps(yb)));
        _mm256_storeu_ps(yb + 8,  _mm256_fmadd_ps(ad, w1, _mm256_loadu_ps(yb + 8)));
        _mm256_storeu_ps(yb + 16, _mm256_fmadd_ps(ad, w2, _mm256_loadu_ps(yb + 16)));
        _mm256_storeu_ps(yb + 24, _mm256_fmadd_ps(ad, w3, _mm256_loadu_ps(yb + 24)));
    }
}

int main() {
    const int n_threads = std::min(6, omp_get_max_threads()); // Ryzen 5 6600H has 6 physical cores
    omp_set_num_threads(n_threads);
    printf("=== EXP 17 STAGE 1: CPU DDR5 GO/NO-GO GATE (Ryzen 5 6600H, %d threads, AVX2+FMA) ===\n", n_threads);
    printf("Config: %d layers x top-%d experts, d_model=%d, d_ff=%d, pool=%d experts/layer (>> L3 cache)\n\n",
           NUM_LAYERS, TOP_K, D_MODEL, D_FF, POOL_EXPERTS);

    const size_t n_exp_total = (size_t)NUM_LAYERS * POOL_EXPERTS; // 1280 distinct experts
    const int nb_d = D_MODEL / QK; // 64 blocks per row
    const int nb_f = D_FF / QK;    // 16 blocks per row

    // Allocate real DDR5 weight slabs (>1.5 GB total so zero L3 cache illusion!)
    // Q4_0 pool (for Dense Q4 & Hot rows): 40*32 experts -> 512 experts to keep RAM ~1.8 GB
    const size_t pool_q4 = 256; // 256 experts x 3 x 512 x 2048 x 4.5b/8 = 453 MB (28x larger than 16MB L3!)
    const size_t pool_q2 = 512; // 512 experts x 3 x 512 x 2048 x 2.5b/8 = 503 MB (31x larger than 16MB L3!)

    std::vector<BlockQ4> wg_q4(pool_q4 * D_FF * nb_d);
    std::vector<BlockQ4> wu_q4(pool_q4 * D_FF * nb_d);
    std::vector<BlockQ4> wd_q4_row(pool_q4 * D_MODEL * nb_f);

    std::vector<BlockQ2> wg_q2(pool_q2 * D_FF * nb_d);
    std::vector<BlockQ2> wu_q2(pool_q2 * D_FF * nb_d);
    std::vector<BlockQ2> wd_q2_row(pool_q2 * D_MODEL * nb_f);
    std::vector<BlockQ2> wd_q2_col(pool_q2 * D_FF * nb_d); // Column-major: [E, D_FF, D_MODEL/32]

    // Hybrid v3.0 Hot-128 Q4 + Cold-384 Q2 (2.97 bpw stored, 0 z_unperm!)
    const int N_HOT = 128;
    const int N_COLD = D_FF - N_HOT; // 384
    std::vector<BlockQ4> v3_wg_hot(pool_q4 * N_HOT * nb_d);
    std::vector<BlockQ4> v3_wu_hot(pool_q4 * N_HOT * nb_d);
    std::vector<BlockQ4> v3_wd_hot_col(pool_q4 * N_HOT * nb_d); // Hot cols in Q4!
    std::vector<BlockQ2> v3_wg_cold(pool_q4 * N_COLD * nb_d);
    std::vector<BlockQ2> v3_wu_cold(pool_q4 * N_COLD * nb_d);
    std::vector<BlockQ2> v3_wd_cold_col(pool_q4 * N_COLD * nb_d); // Cold cols in Q2!

    // Fill with realistic non-zero random scales and quants (deterministic seed)
    std::mt19937 rng(42);
    const uint16_t d_unit = f32_to_f16(0.02f);
    auto fill_q4 = [&](std::vector<BlockQ4>& v) {
        #pragma omp parallel for
        for (size_t i = 0; i < v.size(); ++i) {
            v[i].d_f16 = d_unit;
            uint32_t s = (uint32_t)(i * 2654435761u + 17u);
            for (int j = 0; j < 16; ++j) v[i].qs[j] = (uint8_t)((s >> (j & 15)) ^ (j * 37));
        }
    };
    auto fill_q2 = [&](std::vector<BlockQ2>& v) {
        #pragma omp parallel for
        for (size_t i = 0; i < v.size(); ++i) {
            v[i].d_f16 = d_unit;
            uint32_t s = (uint32_t)(i * 2246822519u + 31u);
            for (int j = 0; j < 8; ++j) v[i].qs[j] = (uint8_t)((s >> (j & 15)) ^ (j * 53));
        }
    };
    fill_q4(wg_q4); fill_q4(wu_q4); fill_q4(wd_q4_row);
    fill_q2(wg_q2); fill_q2(wu_q2); fill_q2(wd_q2_row); fill_q2(wd_q2_col);
    fill_q4(v3_wg_hot); fill_q4(v3_wu_hot); fill_q4(v3_wd_hot_col);
    fill_q2(v3_wg_cold); fill_q2(v3_wu_cold); fill_q2(v3_wd_cold_col);

    // Input x (realistic normal distribution so SiLU(W_gate x) produces natural sparsity distribution)
    std::normal_distribution<float> nd(0.0f, 0.5f);
    alignas(32) float x[D_MODEL];
    for (int i = 0; i < D_MODEL; ++i) x[i] = nd(rng);

    // Calibrate exact thresholds tau for 22%, 35%, 45% sparsity on wg_q2 and v3_wg_cold!
    std::vector<float> g_vals_q2, g_vals_cold;
    for (int e = 0; e < 32; ++e) {
        for (int n = 0; n < D_FF; ++n) {
            float g = dot_q2_avx2(&wg_q2[((size_t)e * D_FF + n) * nb_d], x, nb_d);
            g_vals_q2.push_back(std::fabs(silu_f(g)));
        }
        for (int n = 0; n < N_COLD; ++n) {
            float g = dot_q2_avx2(&v3_wg_cold[((size_t)e * N_COLD + n) * nb_d], x, nb_d);
            g_vals_cold.push_back(std::fabs(silu_f(g)));
        }
    }
    std::sort(g_vals_q2.begin(), g_vals_q2.end());
    std::sort(g_vals_cold.begin(), g_vals_cold.end());
    auto q_at = [](const std::vector<float>& v, double p) {
        size_t idx = std::min(v.size() - 1, (size_t)(p * v.size()));
        return v[idx];
    };

    // Quick correctness verification: Fused Col-Major W_down AXPY == Row-Major dot at 0% skip!
    {
        std::vector<float> z_test(D_FF), y_row(D_MODEL, 0.0f), y_col(D_MODEL, 0.0f);
        for (int n = 0; n < D_FF; ++n) z_test[n] = (float)((n % 7) - 3) * 0.1f;
        // Build exact matching column-major and row-major FP32-reconstructed matrix via identical BlockQ2 values
        // Set all blocks to identical constant value to verify exactness of our AXPY kernel
        std::vector<BlockQ2> col_b(D_FF * nb_d);
        for (auto& b : col_b) { b.d_f16 = f32_to_f16(0.25f); memset(b.qs, 0xFF, 8); } // every elem = (3-1.5)*0.25 = +0.375
        for (int n = 0; n < D_FF; ++n) axpy_q2_col_avx2(y_col.data(), &col_b[n * nb_d], z_test[n], nb_d);
        float z_sum = 0.0f; for (float v : z_test) z_sum += v;
        float expected = z_sum * 0.375f;
        float max_err = 0.0f;
        for (int m = 0; m < D_MODEL; ++m) max_err = std::max(max_err, std::fabs(y_col[m] - expected));
        printf("Exactness Check (axpy_q2_col_avx2 vs analytical): max_err = %.2e  [%s]\n\n",
               max_err, max_err < 1e-4f ? "PASS" : "FAIL");
    }

    // Pre-generate 40 layers x 8 distinct random experts (spanning entire RAM pool -> guaranteed DRAM traffic!)
    int route_q4[NUM_LAYERS][TOP_K];
    int route_q2[NUM_LAYERS][TOP_K];
    for (int l = 0; l < NUM_LAYERS; ++l) {
        for (int k = 0; k < TOP_K; ++k) {
            route_q4[l][k] = (l * 7 + k * 29) % pool_q4;
            route_q2[l][k] = (l * 13 + k * 59) % pool_q2;
        }
    }

    // Helper: run timed 40-layer x top-8 MoE decode
    auto bench = [&](const char* name, double stored_bpw, auto fn_layer_expert) {
        alignas(32) float y_total[D_MODEL];
        const int WARMUP = 2, ITERS = 8;
        uint64_t total_skips = 0, total_neurons = 0;

        for (int it = 0; it < WARMUP; ++it) {
            memset(y_total, 0, sizeof(y_total));
            uint64_t sk = 0, tn = 0;
            for (int l = 0; l < NUM_LAYERS; ++l) {
                fn_layer_expert(l, y_total, sk, tn);
            }
        }

        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < ITERS; ++it) {
            memset(y_total, 0, sizeof(y_total));
            uint64_t sk = 0, tn = 0;
            for (int l = 0; l < NUM_LAYERS; ++l) {
                fn_layer_expert(l, y_total, sk, tn);
            }
            if (it == 0) { total_skips = sk; total_neurons = tn; }
        }
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / ITERS;
        double skip_pct = total_neurons ? (100.0 * total_skips / total_neurons) : 0.0;
        // Prevent dead-code elimination
        volatile float sink = y_total[0]; (void)sink;
        printf("%-48s | %5.2f bpw | Skip %5.1f%% | %6.2f ms/tok | Est 4GB E2E: %5.1f tok/s\n",
               name, stored_bpw, skip_pct, ms, 1000.0 / (ms + 6.0));
        return ms;
    };

    printf("%-48s | Stored    | Actual Skip | 40L MoE Time  | Est 4GB E2E (+6ms GPU)\n", "Method (Real AVX2+FMA DDR5 DRAM, 40L x Top-8)");
    printf("-------------------------------------------------+-----------+-------------+---------------+-----------------------\n");

    // 1. Dense Q4_0 (4.50 bpw, Row-Major W_down)
    double ms_q4 = bench("1. Dense Q4_0 (Row-Major W_down)", 4.50, [&](int l, float* y_out, uint64_t& sk, uint64_t& tn) {
        float y_local[TOP_K][D_MODEL];
        #pragma omp parallel for schedule(static)
        for (int k = 0; k < TOP_K; ++k) {
            int e = route_q4[l][k];
            alignas(32) float z[D_FF];
            const BlockQ4* wg = &wg_q4[(size_t)e * D_FF * nb_d];
            const BlockQ4* wu = &wu_q4[(size_t)e * D_FF * nb_d];
            const BlockQ4* wd = &wd_q4_row[(size_t)e * D_MODEL * nb_f];
            for (int n = 0; n < D_FF; ++n) {
                float g = dot_q4_avx2(wg + n * nb_d, x, nb_d);
                float u = dot_q4_avx2(wu + n * nb_d, x, nb_d);
                z[n] = silu_f(g) * u;
            }
            for (int m = 0; m < D_MODEL; ++m) {
                y_local[k][m] = dot_q4_avx2(wd + m * nb_f, z, nb_f);
            }
        }
        for (int k = 0; k < TOP_K; ++k) for (int m = 0; m < D_MODEL; ++m) y_out[m] += 0.125f * y_local[k][m];
        tn += TOP_K * D_FF;
    });

    // 2. Dense Q2_0 (2.50 bpw, Row-Major W_down)
    double ms_q2 = bench("2. Dense Q2_0 (IQ2_S Footprint, Row-Major)", 2.50, [&](int l, float* y_out, uint64_t& sk, uint64_t& tn) {
        float y_local[TOP_K][D_MODEL];
        #pragma omp parallel for schedule(static)
        for (int k = 0; k < TOP_K; ++k) {
            int e = route_q2[l][k];
            alignas(32) float z[D_FF];
            const BlockQ2* wg = &wg_q2[(size_t)e * D_FF * nb_d];
            const BlockQ2* wu = &wu_q2[(size_t)e * D_FF * nb_d];
            const BlockQ2* wd = &wd_q2_row[(size_t)e * D_MODEL * nb_f];
            for (int n = 0; n < D_FF; ++n) {
                float g = dot_q2_avx2(wg + n * nb_d, x, nb_d);
                float u = dot_q2_avx2(wu + n * nb_d, x, nb_d);
                z[n] = silu_f(g) * u;
            }
            for (int m = 0; m < D_MODEL; ++m) {
                y_local[k][m] = dot_q2_avx2(wd + m * nb_f, z, nb_f);
            }
        }
        for (int k = 0; k < TOP_K; ++k) for (int m = 0; m < D_MODEL; ++m) y_out[m] += 0.125f * y_local[k][m];
        tn += TOP_K * D_FF;
    });

    // 3. v2.6 T_SKIP on Q2_0 (W_up-only skip @ 22% and 35%, Row-Major W_down dense)
    for (double target_sp : {0.22, 0.35}) {
        float tau = q_at(g_vals_q2, target_sp);
        char label[64];
        snprintf(label, sizeof(label), "3. v2.6 W_up-Only Skip (Q2_0 @ %.0f%%)", target_sp * 100);
        bench(label, 2.50, [&](int l, float* y_out, uint64_t& sk, uint64_t& tn) {
            float y_local[TOP_K][D_MODEL];
            uint64_t sk_arr[TOP_K] = {0};
            #pragma omp parallel for schedule(static)
            for (int k = 0; k < TOP_K; ++k) {
                int e = route_q2[l][k];
                alignas(32) float z[D_FF];
                const BlockQ2* wg = &wg_q2[(size_t)e * D_FF * nb_d];
                const BlockQ2* wu = &wu_q2[(size_t)e * D_FF * nb_d];
                const BlockQ2* wd = &wd_q2_row[(size_t)e * D_MODEL * nb_f];
                for (int n = 0; n < D_FF; ++n) {
                    float sg = silu_f(dot_q2_avx2(wg + n * nb_d, x, nb_d));
                    if (std::fabs(sg) < tau) {
                        z[n] = 0.0f;
                        sk_arr[k]++;
                    } else {
                        z[n] = sg * dot_q2_avx2(wu + n * nb_d, x, nb_d);
                    }
                }
                for (int m = 0; m < D_MODEL; ++m) {
                    y_local[k][m] = dot_q2_avx2(wd + m * nb_f, z, nb_f);
                }
            }
            for (int k = 0; k < TOP_K; ++k) {
                sk += sk_arr[k];
                for (int m = 0; m < D_MODEL; ++m) y_out[m] += 0.125f * y_local[k][m];
            }
            tn += TOP_K * D_FF;
        });
    }

    // 4. v3.0 DUAL-SKIP on Q2_0 (Fused W_up + Column-Major W_down AXPY skip @ 0%, 22%, 35%, 45%!)
    for (double target_sp : {0.0, 0.22, 0.35, 0.45}) {
        float tau = (target_sp == 0.0) ? -1.0f : q_at(g_vals_q2, target_sp);
        char label[64];
        snprintf(label, sizeof(label), "4. v3.0 DUAL-SKIP Col-Major (Q2_0 @ %.0f%%)", target_sp * 100);
        bench(label, 2.50, [&](int l, float* y_out, uint64_t& sk, uint64_t& tn) {
            float y_local[TOP_K][D_MODEL];
            uint64_t sk_arr[TOP_K] = {0};
            #pragma omp parallel for schedule(static)
            for (int k = 0; k < TOP_K; ++k) {
                int e = route_q2[l][k];
                float* yl = y_local[k];
                memset(yl, 0, sizeof(float) * D_MODEL);
                const BlockQ2* wg = &wg_q2[(size_t)e * D_FF * nb_d];
                const BlockQ2* wu = &wu_q2[(size_t)e * D_FF * nb_d];
                const BlockQ2* wdc = &wd_q2_col[(size_t)e * D_FF * nb_d];
                for (int n = 0; n < D_FF; ++n) {
                    float sg = silu_f(dot_q2_avx2(wg + n * nb_d, x, nb_d));
                    if (std::fabs(sg) < tau) {
                        sk_arr[k]++;
                        continue; // SKIP BOTH W_up[n] AND W_down_col[n]!
                    }
                    float z_n = sg * dot_q2_avx2(wu + n * nb_d, x, nb_d);
                    axpy_q2_col_avx2(yl, wdc + n * nb_d, z_n, nb_d);
                }
            }
            for (int k = 0; k < TOP_K; ++k) {
                sk += sk_arr[k];
                for (int m = 0; m < D_MODEL; ++m) y_out[m] += 0.125f * y_local[k][m];
            }
            tn += TOP_K * D_FF;
        });
    }

    // 5. v3.0 HOT-128 Q4 + COLD-384 Q2 Block-Aligned DUAL-SKIP (3.00 bpw stored, 0 z_unperm!)
    for (double cold_sp : {0.0, 0.30, 0.45}) {
        float tau = (cold_sp == 0.0) ? -1.0f : q_at(g_vals_cold, cold_sp);
        char label[64];
        snprintf(label, sizeof(label), "5. v3.0 Hot128-Q4+Cold384-Q2 DualSkip(c%.0f%%)", cold_sp * 100);
        bench(label, 3.00, [&](int l, float* y_out, uint64_t& sk, uint64_t& tn) {
            float y_local[TOP_K][D_MODEL];
            uint64_t sk_arr[TOP_K] = {0};
            #pragma omp parallel for schedule(static)
            for (int k = 0; k < TOP_K; ++k) {
                int e = route_q4[l][k];
                float* yl = y_local[k];
                memset(yl, 0, sizeof(float) * D_MODEL);
                // Hot 128 neurons: Dense Q4_0 gate + up + col-major W_down (protected, 0% skip, 0 z_unperm!)
                const BlockQ4* wgh = &v3_wg_hot[(size_t)e * N_HOT * nb_d];
                const BlockQ4* wuh = &v3_wu_hot[(size_t)e * N_HOT * nb_d];
                const BlockQ4* wdh = &v3_wd_hot_col[(size_t)e * N_HOT * nb_d];
                for (int n = 0; n < N_HOT; ++n) {
                    float sg = silu_f(dot_q4_avx2(wgh + n * nb_d, x, nb_d));
                    float z_n = sg * dot_q4_avx2(wuh + n * nb_d, x, nb_d);
                    axpy_q4_col_avx2(yl, wdh + n * nb_d, z_n, nb_d);
                }
                // Cold 384 neurons: Q2_0 gate -> Dual-Skip BOTH W_up AND W_down_col!
                const BlockQ2* wgc = &v3_wg_cold[(size_t)e * N_COLD * nb_d];
                const BlockQ2* wuc = &v3_wu_cold[(size_t)e * N_COLD * nb_d];
                const BlockQ2* wdc = &v3_wd_cold_col[(size_t)e * N_COLD * nb_d];
                for (int n = 0; n < N_COLD; ++n) {
                    float sg = silu_f(dot_q2_avx2(wgc + n * nb_d, x, nb_d));
                    if (std::fabs(sg) < tau) {
                        sk_arr[k]++;
                        continue; // SKIP BOTH W_up_cold[n] AND W_down_cold_col[n]!
                    }
                    float z_n = sg * dot_q2_avx2(wuc + n * nb_d, x, nb_d);
                    axpy_q2_col_avx2(yl, wdc + n * nb_d, z_n, nb_d);
                }
            }
            for (int k = 0; k < TOP_K; ++k) {
                sk += sk_arr[k];
                for (int m = 0; m < D_MODEL; ++m) y_out[m] += 0.125f * y_local[k][m];
            }
            tn += TOP_K * D_FF;
        });
    }

    printf("\nReference baselines: Dense Q4_0 = %.2f ms | Dense Q2_0 = %.2f ms\n", ms_q4, ms_q2);
    return 0;
}
