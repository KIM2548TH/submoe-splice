// Experiment 27A (Local CPU DDR5 — $0.00):
// Benchmarks v4.0 imatrix Hot-25% Col-Q4_0 (18B/32, bit-shift, 0 LUT) + Cold-75% Col-NF2 (10B/32, 4-entry vpshufb, 0 hi1 bitplane!)
// head-to-head against Dense Q4_0, Dense Q2_0, v2.6 W_up-Only, and v3.2 3-bit NF3 across 40 layers x top-8 experts (>1.3 GB DDR5).
// Also models real Hot-protected skip distribution (Cold columns skip disproportionately under SwiGLU gate-skip!).

#include <immintrin.h>
#include <omp.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static constexpr int D_MODEL = 2048;
static constexpr int D_FF = 512;
static constexpr int TOP_K = 8;
static constexpr int NUM_LAYERS = 40;
static constexpr int QK = 32;
static constexpr int N_HOT = 128;   // 25% Hot Col-Q4_0
static constexpr int N_COLD = 384;  // 75% Cold Col-NF2

static constexpr float NF3_LEVELS[8] = {
    -1.0f, -0.618489f, -0.351807f, -0.115723f,
     0.115723f, 0.351807f, 0.618489f, 1.0f
};
static constexpr int8_t NF3_I8[16] = {
    -127, -79, -45, -15, 15, 45, 79, 127,
    0, 0, 0, 0, 0, 0, 0, 0
};
// Exact 2-bit NF2 Lloyd-Max symmetric levels: {-1.0, -0.29978, +0.29978, +1.0} * 127 = {-127, -38, 38, 127}
static constexpr float NF2_LEVELS[4] = { -1.0f, -0.29978f, 0.29978f, 1.0f };
static constexpr int8_t NF2_I8[16] = {
    -127, -38, 38, 127, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0
};

struct __attribute__((packed)) BlockQ4 {
    uint16_t d;
    uint8_t qs[16]; // 18 B / 32 = 4.50 bpw
};
struct __attribute__((packed)) BlockQ2 {
    uint16_t d;
    uint8_t qs[8];  // 10 B / 32 = 2.50 bpw (also exact BlockNF2!)
};
struct __attribute__((packed)) BlockNF3 {
    uint16_t d;
    uint8_t lo2[8];
    uint8_t hi1[4]; // 14 B / 32 = 3.50 bpw
};

static inline float f16(uint16_t h) { return _cvtsh_ss(h); }
static inline uint16_t to16(float f) { return _cvtss_sh(f, 0); }

static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

static inline float dot_q4_maddubs(const BlockQ4* __restrict__ w, const int8_t* __restrict__ xq, const float* __restrict__ xs, int nb) {
    __m256 vacc = _mm256_setzero_ps();
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);
    for (int b = 0; b < nb; ++b) {
        __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w[b].qs));
        __m256i q32 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(q, 4), m4), _mm_and_si128(q, m4));
        __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + b * 32));
        __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(q32, xv), ones);
        vacc = _mm256_fmadd_ps(_mm256_set1_ps(f16(w[b].d) * xs[b]), _mm256_cvtepi32_ps(p32), vacc);
    }
    return hsum256_ps(vacc);
}

static inline float dot_q2_maddubs(const BlockQ2* __restrict__ w, const int8_t* __restrict__ xq, const float* __restrict__ xs, int nb) {
    __m256 vacc = _mm256_setzero_ps();
    const __m128i m2 = _mm_set1_epi8(0x03);
    const __m256i ones = _mm256_set1_epi16(1);
    for (int b = 0; b < nb; ++b) {
        __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(w[b].qs));
        __m128i lo = _mm_unpacklo_epi64(_mm_and_si128(q8, m2), _mm_and_si128(_mm_srli_epi16(q8, 2), m2));
        __m128i hi = _mm_unpacklo_epi64(_mm_and_si128(_mm_srli_epi16(q8, 4), m2), _mm_and_si128(_mm_srli_epi16(q8, 6), m2));
        __m256i q32 = _mm256_set_m128i(hi, lo);
        __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + b * 32));
        __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(q32, xv), ones);
        vacc = _mm256_fmadd_ps(_mm256_set1_ps(f16(w[b].d) * xs[b]), _mm256_cvtepi32_ps(p32), vacc);
    }
    return hsum256_ps(vacc);
}

// v4.0 ULTRA-FAST 4-column batched AVX2 Col-Q4_0 AXPY (0 LUT, pure nibble shift + sub 8!)
static inline void axpy_q4_col_4x(
    float* __restrict__ y,
    const BlockQ4* __restrict__ w0, float a0,
    const BlockQ4* __restrict__ w1, float a1,
    const BlockQ4* __restrict__ w2, float a2,
    const BlockQ4* __restrict__ w3, float a3,
    int nb
) {
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const __m256i bias8 = _mm256_set1_epi8(8);
    auto accum1 = [&](const BlockQ4& blk, float a, __m256& y0, __m256& y1, __m256& y2, __m256& y3) {
        const __m256 ad = _mm256_set1_ps(a * f16(blk.d));
        __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs));
        __m256i q32 = _mm256_sub_epi8(
            _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(q, 4), m4), _mm_and_si128(q, m4)),
            bias8);
        __m128i wlo = _mm256_castsi256_si128(q32), whi = _mm256_extracti128_si256(q32, 1);
        y0 = _mm256_fmadd_ps(ad, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(wlo)), y0);
        y1 = _mm256_fmadd_ps(ad, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(wlo, 8))), y1);
        y2 = _mm256_fmadd_ps(ad, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(whi)), y2);
        y3 = _mm256_fmadd_ps(ad, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(whi, 8))), y3);
    };
    for (int b = 0; b < nb; ++b) {
        float* yb = y + b * 32;
        __m256 y0 = _mm256_loadu_ps(yb), y1 = _mm256_loadu_ps(yb + 8);
        __m256 y2 = _mm256_loadu_ps(yb + 16), y3 = _mm256_loadu_ps(yb + 24);
        accum1(w0[b], a0, y0, y1, y2, y3);
        accum1(w1[b], a1, y0, y1, y2, y3);
        accum1(w2[b], a2, y0, y1, y2, y3);
        accum1(w3[b], a3, y0, y1, y2, y3);
        _mm256_storeu_ps(yb, y0); _mm256_storeu_ps(yb + 8, y1);
        _mm256_storeu_ps(yb + 16, y2); _mm256_storeu_ps(yb + 24, y3);
    }
}

// v4.0 ULTRA-FAST 4-column batched AVX2 Col-NF2 AXPY (0 hi1 bitplane! 8B/32 weights + 1-cycle vpshufb!)
static inline void axpy_nf2_col_4x(
    float* __restrict__ y,
    const BlockQ2* __restrict__ w0, float a0,
    const BlockQ2* __restrict__ w1, float a1,
    const BlockQ2* __restrict__ w2, float a2,
    const BlockQ2* __restrict__ w3, float a3,
    int nb
) {
    const float inv127 = 1.0f / 127.0f;
    const float an0 = a0 * inv127, an1 = a1 * inv127, an2 = a2 * inv127, an3 = a3 * inv127;
    const __m128i m2 = _mm_set1_epi8(0x03);
    const __m256i lut_i8 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(NF2_I8)));
    auto accum1 = [&](const BlockQ2& blk, float an, __m256& y0, __m256& y1, __m256& y2, __m256& y3) {
        const __m256 ad = _mm256_set1_ps(an * f16(blk.d));
        __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk.qs));
        __m256i lo32 = _mm256_set_m128i(
            _mm_unpacklo_epi64(_mm_and_si128(_mm_srli_epi16(q8, 4), m2), _mm_and_si128(_mm_srli_epi16(q8, 6), m2)),
            _mm_unpacklo_epi64(_mm_and_si128(q8, m2), _mm_and_si128(_mm_srli_epi16(q8, 2), m2)));
        __m256i w32 = _mm256_shuffle_epi8(lut_i8, lo32);
        __m128i wlo = _mm256_castsi256_si128(w32), whi = _mm256_extracti128_si256(w32, 1);
        y0 = _mm256_fmadd_ps(ad, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(wlo)), y0);
        y1 = _mm256_fmadd_ps(ad, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(wlo, 8))), y1);
        y2 = _mm256_fmadd_ps(ad, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(whi)), y2);
        y3 = _mm256_fmadd_ps(ad, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(whi, 8))), y3);
    };
    for (int b = 0; b < nb; ++b) {
        float* yb = y + b * 32;
        __m256 y0 = _mm256_loadu_ps(yb), y1 = _mm256_loadu_ps(yb + 8);
        __m256 y2 = _mm256_loadu_ps(yb + 16), y3 = _mm256_loadu_ps(yb + 24);
        accum1(w0[b], an0, y0, y1, y2, y3);
        accum1(w1[b], an1, y0, y1, y2, y3);
        accum1(w2[b], an2, y0, y1, y2, y3);
        accum1(w3[b], an3, y0, y1, y2, y3);
        _mm256_storeu_ps(yb, y0); _mm256_storeu_ps(yb + 8, y1);
        _mm256_storeu_ps(yb + 16, y2); _mm256_storeu_ps(yb + 24, y3);
    }
}

// Reference v3.2 NF3 4-col AXPY (with hi1 bitplane)
static inline void axpy_nf3_col_4x(
    float* __restrict__ y,
    const BlockNF3* __restrict__ w0, float a0,
    const BlockNF3* __restrict__ w1, float a1,
    const BlockNF3* __restrict__ w2, float a2,
    const BlockNF3* __restrict__ w3, float a3,
    int nb
) {
    const float inv127 = 1.0f / 127.0f;
    const float an0 = a0 * inv127, an1 = a1 * inv127, an2 = a2 * inv127, an3 = a3 * inv127;
    const __m128i m2 = _mm_set1_epi8(0x03);
    const __m256i lut_i8 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(NF3_I8)));
    const __m256i shuf_hi = _mm256_setr_epi8(0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1, 2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
    const __m256i bit_m = _mm256_setr_epi8(1,2,4,8,16,32,64,-128, 1,2,4,8,16,32,64,-128, 1,2,4,8,16,32,64,-128, 1,2,4,8,16,32,64,-128);
    const __m256i zero = _mm256_setzero_si256(), four = _mm256_set1_epi8(4);
    auto accum1 = [&](const BlockNF3& blk, float an, __m256& y0, __m256& y1, __m256& y2, __m256& y3) {
        const __m256 ad = _mm256_set1_ps(an * f16(blk.d));
        __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk.lo2));
        __m256i lo32 = _mm256_set_m128i(
            _mm_unpacklo_epi64(_mm_and_si128(_mm_srli_epi16(q8, 4), m2), _mm_and_si128(_mm_srli_epi16(q8, 6), m2)),
            _mm_unpacklo_epi64(_mm_and_si128(q8, m2), _mm_and_si128(_mm_srli_epi16(q8, 2), m2)));
        int32_t hi32; std::memcpy(&hi32, blk.hi1, 4);
        __m256i hi4 = _mm256_andnot_si256(_mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(hi32), shuf_hi), bit_m), zero), four);
        __m256i w32 = _mm256_shuffle_epi8(lut_i8, _mm256_or_si256(lo32, hi4));
        __m128i wlo = _mm256_castsi256_si128(w32), whi = _mm256_extracti128_si256(w32, 1);
        y0 = _mm256_fmadd_ps(ad, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(wlo)), y0);
        y1 = _mm256_fmadd_ps(ad, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(wlo, 8))), y1);
        y2 = _mm256_fmadd_ps(ad, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(whi)), y2);
        y3 = _mm256_fmadd_ps(ad, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(whi, 8))), y3);
    };
    for (int b = 0; b < nb; ++b) {
        float* yb = y + b * 32;
        __m256 y0 = _mm256_loadu_ps(yb), y1 = _mm256_loadu_ps(yb + 8);
        __m256 y2 = _mm256_loadu_ps(yb + 16), y3 = _mm256_loadu_ps(yb + 24);
        accum1(w0[b], an0, y0, y1, y2, y3);
        accum1(w1[b], an1, y0, y1, y2, y3);
        accum1(w2[b], an2, y0, y1, y2, y3);
        accum1(w3[b], an3, y0, y1, y2, y3);
        _mm256_storeu_ps(yb, y0); _mm256_storeu_ps(yb + 8, y1);
        _mm256_storeu_ps(yb + 16, y2); _mm256_storeu_ps(yb + 24, y3);
    }
}

static inline void quantize_z(const float* z, int8_t* zq, float* zs, int nb) {
    for (int b = 0; b < nb; ++b) {
        float amax = 1e-6f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(z[b * 32 + i]));
        float inv = 127.0f / amax;
        zs[b] = amax / 127.0f;
        for (int i = 0; i < 32; ++i) zq[b * 32 + i] = static_cast<int8_t>(std::lrintf(z[b * 32 + i] * inv));
    }
}

int main() {
    const int n_threads = std::min(8, omp_get_max_threads());
    omp_set_num_threads(n_threads);
    const int nb_d = D_MODEL / QK; // 64
    const int nb_f = D_FF / QK;    // 16
    const size_t pool = static_cast<size_t>(NUM_LAYERS) * TOP_K; // 320 experts

    printf("=== EXP 27A: CPU DDR5 v4.0 HOT-25%% COL-Q4_0 + COLD-75%% COL-NF2 DUAL-SKIP (%d threads, AVX2) ===\n", n_threads);

    // 1. Correctness verify: Col-Q4_0 + Col-NF2 AVX2 vs exact scalar FP32
    {
        std::vector<BlockQ4> hq(nb_d);
        std::vector<BlockQ2> cn(nb_d);
        for (int b = 0; b < nb_d; ++b) {
            hq[b].d = to16(0.02f);
            cn[b].d = to16(0.015f);
            for (int k = 0; k < 16; ++k) hq[b].qs[k] = uint8_t(((b * 7 + k) & 15) | ((((b * 11 + k + 3) & 15)) << 4));
            for (int k = 0; k < 8; ++k)  cn[b].qs[k] = uint8_t((k & 3) | (((k + 1) & 3) << 2) | (((k + 2) & 3) << 4) | (((k + 3) & 3) << 6));
        }
        alignas(32) float y_avx[D_MODEL] = {0}, y_ref[D_MODEL] = {0};
        axpy_q4_col_4x(y_avx, hq.data(), 1.0f, hq.data(), 0.5f, hq.data(), -0.25f, hq.data(), 0.75f, nb_d);
        axpy_nf2_col_4x(y_avx, cn.data(), 1.0f, cn.data(), 0.5f, cn.data(), -0.25f, cn.data(), 0.75f, nb_d);
        for (int b = 0; b < nb_d; ++b) {
            float dq = 2.0f * f16(hq[b].d);
            for (int k = 0; k < 16; ++k) {
                y_ref[b * 32 + k]      += dq * float((hq[b].qs[k] & 15) - 8);
                y_ref[b * 32 + k + 16] += dq * float(((hq[b].qs[k] >> 4) & 15) - 8);
            }
            float dn = 2.0f * f16(cn[b].d);
            for (int i = 0; i < 32; ++i) {
                int c = (cn[b].qs[i & 7] >> (2 * (i >> 3))) & 3;
                y_ref[b * 32 + i] += dn * NF2_LEVELS[c];
            }
        }
        double dot = 0, na = 0, nr = 0;
        for (int i = 0; i < D_MODEL; ++i) { dot += y_avx[i] * y_ref[i]; na += y_avx[i] * y_avx[i]; nr += y_ref[i] * y_ref[i]; }
        printf("Correctness (v4.0 Col-Q4_0 + Col-NF2 AVX2 vs FP32 Ref): cos=%.8f\n", dot / (std::sqrt(na) * std::sqrt(nr)));
    }

    // 2. Allocate >1.3 GB working set across 40L x 8E (zero L3 reuse!)
    std::vector<BlockQ4>  wg4(pool * D_FF * nb_d), wu4(pool * D_FF * nb_d), wd4r(pool * D_MODEL * nb_f);
    std::vector<BlockQ2>  wg2(pool * D_FF * nb_d), wu2(pool * D_FF * nb_d), wd2r(pool * D_MODEL * nb_f);
    std::vector<BlockNF3> wd3c(pool * D_FF * nb_d);
    std::vector<BlockQ4>  wd4_hot(pool * N_HOT * nb_d);
    std::vector<BlockQ2>  wd2_cold(pool * N_COLD * nb_d);

    uint16_t d0 = to16(0.01f);
    for (size_t i = 0; i < wg4.size(); ++i) { wg4[i].d = d0; wu4[i].d = d0; wd4r[i].d = d0; wg4[i].qs[i & 15] = uint8_t(i); wu4[i].qs[i & 15] = uint8_t(i + 3); wd4r[i].qs[i & 15] = uint8_t(i + 7); }
    for (size_t i = 0; i < wg2.size(); ++i) { wg2[i].d = d0; wu2[i].d = d0; wd2r[i].d = d0; wg2[i].qs[i & 7] = uint8_t(i); wu2[i].qs[i & 7] = uint8_t(i + 5); wd2r[i].qs[i & 7] = uint8_t(i + 9); }
    for (size_t i = 0; i < wd3c.size(); ++i) { wd3c[i].d = d0; wd3c[i].lo2[i & 7] = uint8_t(i * 3 + 1); wd3c[i].hi1[i & 3] = uint8_t(i * 7 + 5); }
    for (size_t i = 0; i < wd4_hot.size(); ++i)  { wd4_hot[i].d = d0; wd4_hot[i].qs[i & 15] = uint8_t(i + 11); }
    for (size_t i = 0; i < wd2_cold.size(); ++i) { wd2_cold[i].d = d0; wd2_cold[i].qs[i & 7] = uint8_t(i + 13); }

    alignas(32) int8_t xq[D_MODEL];
    float xs[nb_d];
    for (int i = 0; i < D_MODEL; ++i) xq[i] = int8_t((i * 37) % 127 - 63);
    for (int i = 0; i < nb_d; ++i) xs[i] = 0.02f;

    // 35% neuron skip mask (aligned to multiples of 4 for clean 4x batching)
    std::vector<uint8_t> m35_hot(N_HOT, 1), m35_cold(N_COLD, 1);
    int kh = 0, kc = 0;
    // Realistic SwiGLU skip: Hot columns skip ~12%, Cold columns skip ~42.7% -> exact 35.0% overall!
    for (int i = 0; i < N_HOT; ++i)  { if (i >= 112) m35_hot[i] = 0; else ++kh; }
    for (int i = 0; i < N_COLD; ++i) { if (i >= 220) m35_cold[i] = 0; else ++kc; }
    // Also uniform 35% mask for NF3 comparison
    std::vector<uint8_t> m35_u(D_FF, 1);
    int ku = 0;
    for (int i = 0; i < D_FF; ++i) { if (i >= 332) m35_u[i] = 0; else ++ku; }

    std::vector<uint8_t> t2_is_q4(NUM_LAYERS, 0);
    for (int l = 0; l < 6; ++l) t2_is_q4[l] = 1;
    for (int l = 33; l < 40; ++l) t2_is_q4[l] = 1;

    auto bench = [&](const char* id, double mb, double bpw, auto fn) {
        double chk = 0.0;
        for (int w = 0; w < 2; ++w) chk += fn();
        const int IT = 10;
        std::vector<double> times(IT);
        for (int it = 0; it < IT; ++it) {
            auto t0 = std::chrono::steady_clock::now();
            chk += fn();
            times[it] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        std::sort(times.begin(), times.end());
        double med_ms = times[IT / 2];
        printf("%-46s | %6.1f MB | %4.2f bpw | %6.2f ms | %5.1f GB/s | chk=%.1f\n", id, mb, bpw, med_ms, mb / med_ms, chk);
        return med_ms;
    };

    double ms_q4 = bench("1. Dense Q4_0 Row-Major (vec maddubs)", 566.2, 4.50, [&]() {
        double s = 0;
        for (int l = 0; l < NUM_LAYERS; ++l) {
            double ls = 0;
            #pragma omp parallel for reduction(+:ls)
            for (int k = 0; k < TOP_K; ++k) {
                int e = l * TOP_K + k;
                float z[D_FF]; int8_t zq[D_FF]; float zs[nb_f];
                const BlockQ4 *wg = &wg4[size_t(e) * D_FF * nb_d], *wu = &wu4[size_t(e) * D_FF * nb_d], *wd = &wd4r[size_t(e) * D_MODEL * nb_f];
                for (int n = 0; n < D_FF; ++n) {
                    float g = dot_q4_maddubs(wg + n * nb_d, xq, xs, nb_d);
                    z[n] = (g / (1.0f + expf(-g))) * dot_q4_maddubs(wu + n * nb_d, xq, xs, nb_d);
                }
                quantize_z(z, zq, zs, nb_f);
                for (int m = 0; m < D_MODEL; ++m) ls += dot_q4_maddubs(wd + m * nb_f, zq, zs, nb_f);
            }
            s += ls;
        }
        return s;
    });

    double ms_q2 = bench("2. Dense Q2_0 Row-Major (vec maddubs)", 314.6, 2.50, [&]() {
        double s = 0;
        for (int l = 0; l < NUM_LAYERS; ++l) {
            double ls = 0;
            #pragma omp parallel for reduction(+:ls)
            for (int k = 0; k < TOP_K; ++k) {
                int e = l * TOP_K + k;
                float z[D_FF]; int8_t zq[D_FF]; float zs[nb_f];
                const BlockQ2 *wg = &wg2[size_t(e) * D_FF * nb_d], *wu = &wu2[size_t(e) * D_FF * nb_d], *wd = &wd2r[size_t(e) * D_MODEL * nb_f];
                for (int n = 0; n < D_FF; ++n) {
                    float g = dot_q2_maddubs(wg + n * nb_d, xq, xs, nb_d);
                    z[n] = (g / (1.0f + expf(-g))) * dot_q2_maddubs(wu + n * nb_d, xq, xs, nb_d);
                }
                quantize_z(z, zq, zs, nb_f);
                for (int m = 0; m < D_MODEL; ++m) ls += dot_q2_maddubs(wd + m * nb_f, zq, zs, nb_f);
            }
            s += ls;
        }
        return s;
    });

    double mb_nf3 = 320.0 * (327680.0 * (1.0 + double(ku) / D_FF) + 458752.0 * double(ku) / D_FF) / 1e6;
    double ms_nf3 = bench("3. v3.2 NF3-ALS 35% Dual-Skip (IQ2 GU)", mb_nf3, mb_nf3 / 314.6 * 2.50, [&]() {
        double s = 0;
        for (int l = 0; l < NUM_LAYERS; ++l) {
            double ls = 0;
            #pragma omp parallel for reduction(+:ls)
            for (int k = 0; k < TOP_K; ++k) {
                int e = l * TOP_K + k;
                alignas(32) float yl[D_MODEL] = {0};
                int act_i[D_FF]; float act_z[D_FF]; int cnt = 0;
                const BlockQ2 *wg = &wg2[size_t(e) * D_FF * nb_d], *wu = &wu2[size_t(e) * D_FF * nb_d];
                const BlockNF3 *wdc = &wd3c[size_t(e) * D_FF * nb_d];
                for (int n = 0; n < D_FF; ++n) {
                    float g = dot_q2_maddubs(wg + n * nb_d, xq, xs, nb_d);
                    if (!m35_u[n]) continue;
                    act_i[cnt] = n;
                    act_z[cnt] = (g / (1.0f + expf(-g))) * dot_q2_maddubs(wu + n * nb_d, xq, xs, nb_d);
                    ++cnt;
                }
                for (int i = 0; i + 3 < cnt; i += 4) {
                    axpy_nf3_col_4x(yl, wdc + size_t(act_i[i]) * nb_d, act_z[i], wdc + size_t(act_i[i+1]) * nb_d, act_z[i+1],
                                    wdc + size_t(act_i[i+2]) * nb_d, act_z[i+2], wdc + size_t(act_i[i+3]) * nb_d, act_z[i+3], nb_d);
                }
                for (int m = 0; m < D_MODEL; ++m) ls += yl[m];
            }
            s += ls;
        }
        return s;
    });

    // 4. v4.0 Hot-25% Col-Q4_0 + Cold-75% Col-NF2 (35% Dual-Skip, IQ2 GU)
    double mb_v4_iq2 = 320.0 * (327680.0 * (1.0 + double(kh + kc) / D_FF) + kh * 1152.0 + kc * 640.0) / 1e6;
    double ms_v4_iq2 = bench("4. v4.0 Hot25Q4+ColdNF2 35% Dual-Skip (IQ2)", mb_v4_iq2, mb_v4_iq2 / 314.6 * 2.50, [&]() {
        double s = 0;
        for (int l = 0; l < NUM_LAYERS; ++l) {
            double ls = 0;
            #pragma omp parallel for reduction(+:ls)
            for (int k = 0; k < TOP_K; ++k) {
                int e = l * TOP_K + k;
                alignas(32) float yl[D_MODEL] = {0};
                int hi[N_HOT], ci[N_COLD]; float hz[N_HOT], cz[N_COLD]; int nh = 0, nc = 0;
                const BlockQ2 *wg = &wg2[size_t(e) * D_FF * nb_d], *wu = &wu2[size_t(e) * D_FF * nb_d];
                const BlockQ4 *wdh = &wd4_hot[size_t(e) * N_HOT * nb_d];
                const BlockQ2 *wdc = &wd2_cold[size_t(e) * N_COLD * nb_d];
                for (int n = 0; n < N_HOT; ++n) {
                    float g = dot_q2_maddubs(wg + n * nb_d, xq, xs, nb_d);
                    if (!m35_hot[n]) continue;
                    hi[nh] = n; hz[nh] = (g / (1.0f + expf(-g))) * dot_q2_maddubs(wu + n * nb_d, xq, xs, nb_d); ++nh;
                }
                for (int c = 0; c < N_COLD; ++c) {
                    int n = N_HOT + c;
                    float g = dot_q2_maddubs(wg + n * nb_d, xq, xs, nb_d);
                    if (!m35_cold[c]) continue;
                    ci[nc] = c; cz[nc] = (g / (1.0f + expf(-g))) * dot_q2_maddubs(wu + n * nb_d, xq, xs, nb_d); ++nc;
                }
                for (int i = 0; i + 3 < nh; i += 4)
                    axpy_q4_col_4x(yl, wdh + size_t(hi[i])*nb_d, hz[i], wdh + size_t(hi[i+1])*nb_d, hz[i+1], wdh + size_t(hi[i+2])*nb_d, hz[i+2], wdh + size_t(hi[i+3])*nb_d, hz[i+3], nb_d);
                for (int i = 0; i + 3 < nc; i += 4)
                    axpy_nf2_col_4x(yl, wdc + size_t(ci[i])*nb_d, cz[i], wdc + size_t(ci[i+1])*nb_d, cz[i+1], wdc + size_t(ci[i+2])*nb_d, cz[i+2], wdc + size_t(ci[i+3])*nb_d, cz[i+3], nb_d);
                for (int m = 0; m < D_MODEL; ++m) ls += yl[m];
            }
            s += ls;
        }
        return s;
    });

    // 5. v4.0 T2-Mixed Gate/Up + Hot-25% Col-Q4_0 + Cold-75% Col-NF2 (35% Dual-Skip — exact 15.13GB 100%-NIAH winner!)
    double mb_v4_t2 = 320.0 * ((0.325 * 589824.0 + 0.675 * 327680.0) * (1.0 + double(kh + kc) / D_FF) + kh * 1152.0 + kc * 640.0) / 1e6;
    double ms_v4_t2 = bench("5. v4.0 T2 + Hot25Q4+ColdNF2 35% Dual-Skip", mb_v4_t2, mb_v4_t2 / 314.6 * 2.50, [&]() {
        double s = 0;
        for (int l = 0; l < NUM_LAYERS; ++l) {
            double ls = 0;
            const bool is_q4 = t2_is_q4[l] != 0;
            #pragma omp parallel for reduction(+:ls)
            for (int k = 0; k < TOP_K; ++k) {
                int e = l * TOP_K + k;
                alignas(32) float yl[D_MODEL] = {0};
                int hi[N_HOT], ci[N_COLD]; float hz[N_HOT], cz[N_COLD]; int nh = 0, nc = 0;
                const BlockQ4 *wdh = &wd4_hot[size_t(e) * N_HOT * nb_d];
                const BlockQ2 *wdc = &wd2_cold[size_t(e) * N_COLD * nb_d];
                if (is_q4) {
                    const BlockQ4 *wg = &wg4[size_t(e) * D_FF * nb_d], *wu = &wu4[size_t(e) * D_FF * nb_d];
                    for (int n = 0; n < N_HOT; ++n)  { float g = dot_q4_maddubs(wg + n*nb_d, xq, xs, nb_d); if (!m35_hot[n]) continue; hi[nh] = n; hz[nh] = (g/(1.0f+expf(-g)))*dot_q4_maddubs(wu + n*nb_d, xq, xs, nb_d); ++nh; }
                    for (int c = 0; c < N_COLD; ++c) { int n = N_HOT + c; float g = dot_q4_maddubs(wg + n*nb_d, xq, xs, nb_d); if (!m35_cold[c]) continue; ci[nc] = c; cz[nc] = (g/(1.0f+expf(-g)))*dot_q4_maddubs(wu + n*nb_d, xq, xs, nb_d); ++nc; }
                } else {
                    const BlockQ2 *wg = &wg2[size_t(e) * D_FF * nb_d], *wu = &wu2[size_t(e) * D_FF * nb_d];
                    for (int n = 0; n < N_HOT; ++n)  { float g = dot_q2_maddubs(wg + n*nb_d, xq, xs, nb_d); if (!m35_hot[n]) continue; hi[nh] = n; hz[nh] = (g/(1.0f+expf(-g)))*dot_q2_maddubs(wu + n*nb_d, xq, xs, nb_d); ++nh; }
                    for (int c = 0; c < N_COLD; ++c) { int n = N_HOT + c; float g = dot_q2_maddubs(wg + n*nb_d, xq, xs, nb_d); if (!m35_cold[c]) continue; ci[nc] = c; cz[nc] = (g/(1.0f+expf(-g)))*dot_q2_maddubs(wu + n*nb_d, xq, xs, nb_d); ++nc; }
                }
                for (int i = 0; i + 3 < nh; i += 4)
                    axpy_q4_col_4x(yl, wdh + size_t(hi[i])*nb_d, hz[i], wdh + size_t(hi[i+1])*nb_d, hz[i+1], wdh + size_t(hi[i+2])*nb_d, hz[i+2], wdh + size_t(hi[i+3])*nb_d, hz[i+3], nb_d);
                for (int i = 0; i + 3 < nc; i += 4)
                    axpy_nf2_col_4x(yl, wdc + size_t(ci[i])*nb_d, cz[i], wdc + size_t(ci[i+1])*nb_d, cz[i+1], wdc + size_t(ci[i+2])*nb_d, cz[i+2], wdc + size_t(ci[i+3])*nb_d, cz[i+3], nb_d);
                for (int m = 0; m < D_MODEL; ++m) ls += yl[m];
            }
            s += ls;
        }
        return s;
    });

    printf("\n=== SUMMARY SPEEDUPS (40L x 8E Cold DDR5, Ryzen 5 6600H) ===\n");
    printf("v4.0 (IQ2 GU) vs Dense Q4_0: %.3fx | vs Dense Q2_0: %.3fx | vs v3.2 NF3: %.3fx\n", ms_q4 / ms_v4_iq2, ms_q2 / ms_v4_iq2, ms_nf3 / ms_v4_iq2);
    printf("v4.0 (T2  GU) vs Dense Q4_0: %.3fx | vs Dense Q2_0: %.3fx | vs v3.2 NF3: %.3fx\n", ms_q4 / ms_v4_t2,  ms_q2 / ms_v4_t2,  ms_nf3 / ms_v4_t2);
    return 0;
}
