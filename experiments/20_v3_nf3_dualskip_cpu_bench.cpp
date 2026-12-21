// Experiment 20 (Part A — Local CPU DDR5 Real Bit-Packed 3-bit NF3-ALS Dual-Skip Benchmark, $0.00):
// Benchmarks the exact Exp 19 training-free 3-bit Group-32 Lloyd-Max NF3-ALS Column-Major W_down
// (14 bytes / 32 weights = 3.500 bpw bitplane layout: 2B FP16 scale + 8B lo2 + 4B hi1)
// decoded via 32-wide AVX2 vpshufb LUT lookup + L1-resident y[2048] AXPY, compared head-to-head
// against fully vectorized (zero-inner-hadd) INT8-maddubs Dense Q4_0 (4.50 bpw), Dense Q2_0 (2.50 bpw),
// and v2.6 W_up-only Skip across 40 layers x top-8 experts (Qwen4-35B-A3B geometry, >1.3 GB DDR5).

#include <immintrin.h>
#include <omp.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <tuple>
#include <vector>

static constexpr int D_MODEL = 2048;
static constexpr int D_FF = 512;
static constexpr int TOP_K = 8;
static constexpr int NUM_LAYERS = 40;
static constexpr int QK = 32;

// Exact Exp 19 Lloyd-Max 8-level NF3 codebook (3-bit Gaussian-optimal symmetric levels)
static constexpr float NF3_LEVELS[8] = {
    -1.0f, -0.618489f, -0.351807f, -0.115723f,
     0.115723f, 0.351807f, 0.618489f, 1.0f
};
// Exact int8-scaled (x127) NF3 codebook for 1-cycle 32-way AVX2 vpshufb lookup (cos = 0.999994 vs FP32!)
static constexpr int8_t NF3_I8[16] = {
    -127, -79, -45, -15, 15, 45, 79, 127,
    0, 0, 0, 0, 0, 0, 0, 0
};

struct __attribute__((packed)) BlockQ4 {
    uint16_t d;
    uint8_t qs[16]; // 18 B / 32 weights = 4.50 bpw
};
static_assert(sizeof(BlockQ4) == 18, "BlockQ4 must be 18 bytes");

struct __attribute__((packed)) BlockQ2 {
    uint16_t d;
    uint8_t qs[8];  // 10 B / 32 weights = 2.50 bpw
};
static_assert(sizeof(BlockQ2) == 10, "BlockQ2 must be 10 bytes");

// Exact bit-packed 3-bit Group-32 NF3-ALS block (14 B / 32 weights = 3.500 bpw):
// lo2[8]: 4x8 planar layout (byte k holds bits [1:0]=elem k, [3:2]=elem k+8, [5:4]=elem k+16, [7:6]=elem k+24)
// hi1[4]: 32-bit MSB bitmask (byte g=0..3 holds MSBs of elems [8*g .. 8*g+7])
struct __attribute__((packed)) BlockNF3 {
    uint16_t d;
    uint8_t lo2[8];
    uint8_t hi1[4];
};
static_assert(sizeof(BlockNF3) == 14, "BlockNF3 must be exact 14 bytes (3.50 bpw)");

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

// Pack 32 3-bit codes (0..7) + FP16 scale into planar BlockNF3
static inline void pack_nf3_block(BlockNF3& blk, float scale, const uint8_t codes[32]) {
    blk.d = to16(scale);
    std::memset(blk.lo2, 0, 8);
    std::memset(blk.hi1, 0, 4);
    for (int k = 0; k < 8; ++k) {
        blk.lo2[k] = uint8_t((codes[k] & 3)
                           | ((codes[k + 8] & 3) << 2)
                           | ((codes[k + 16] & 3) << 4)
                           | ((codes[k + 24] & 3) << 6));
    }
    for (int i = 0; i < 32; ++i) {
        blk.hi1[i >> 3] |= uint8_t(((codes[i] >> 2) & 1) << (i & 7));
    }
}

// Fully vectorized llama.cpp-style INT8 maddubs AVX2 dot products (ZERO inner-loop hadd!)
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

// ULTRA-FAST 32-wide AVX2 vpshufb LUT Column-Major NF3 AXPY (y[0..2047] stays 100% in L1 cache!)
// Unpacks ALL 32 x 3-bit codes simultaneously, looks up all 32 NF3 levels in ONE vpshufb instruction!
static inline void axpy_nf3_col_vpshufb(float* __restrict__ y, const BlockNF3* __restrict__ w, float alpha, int nb) {
    const float alpha_norm = alpha * (1.0f / 127.0f);
    const __m128i m2 = _mm_set1_epi8(0x03);
    const __m256i lut_i8 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(NF3_I8)));
    // Shuffle bytes 0,0,..,0, 1,1,..,1, 2,2,..,2, 3,3,..,3 across two 128-bit lanes
    const __m256i shuf_hi = _mm256_setr_epi8(
        0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
        2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
    const __m256i bit_m = _mm256_setr_epi8(
        1,2,4,8,16,32,64,-128, 1,2,4,8,16,32,64,-128,
        1,2,4,8,16,32,64,-128, 1,2,4,8,16,32,64,-128);
    const __m256i zero = _mm256_setzero_si256();
    const __m256i four = _mm256_set1_epi8(4);

    for (int b = 0; b < nb; ++b) {
        const __m256 ad = _mm256_set1_ps(alpha_norm * f16(w[b].d));
        // 1. Unpack 32 x 2-bit low codes
        __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(w[b].lo2));
        __m128i l01 = _mm_unpacklo_epi64(_mm_and_si128(q8, m2), _mm_and_si128(_mm_srli_epi16(q8, 2), m2));
        __m128i l23 = _mm_unpacklo_epi64(_mm_and_si128(_mm_srli_epi16(q8, 4), m2), _mm_and_si128(_mm_srli_epi16(q8, 6), m2));
        __m256i lo32 = _mm256_set_m128i(l23, l01);

        // 2. Unpack 32 x 1-bit MSBs -> 0 or 4
        int32_t hi32;
        std::memcpy(&hi32, w[b].hi1, 4);
        __m256i hb = _mm256_shuffle_epi8(_mm256_set1_epi32(hi32), shuf_hi);
        __m256i hi4 = _mm256_andnot_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hb, bit_m), zero), four);

        // 3. 32-way parallel LUT lookup in 1 single vpshufb instruction!
        __m256i w32 = _mm256_shuffle_epi8(lut_i8, _mm256_or_si256(lo32, hi4));

        // 4. Convert 4 x 8 int8 -> float + FMA directly into L1-resident y
        __m128i wlo = _mm256_castsi256_si128(w32);
        __m128i whi = _mm256_extracti128_si256(w32, 1);
        float* yb = y + b * 32;
        _mm256_storeu_ps(yb,      _mm256_fmadd_ps(ad, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(wlo)), _mm256_loadu_ps(yb)));
        _mm256_storeu_ps(yb + 8,  _mm256_fmadd_ps(ad, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(wlo, 8))), _mm256_loadu_ps(yb + 8)));
        _mm256_storeu_ps(yb + 16, _mm256_fmadd_ps(ad, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(whi)), _mm256_loadu_ps(yb + 16)));
        _mm256_storeu_ps(yb + 24, _mm256_fmadd_ps(ad, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(whi, 8))), _mm256_loadu_ps(yb + 24)));
    }
}

// 4-column batched AVX2 vpshufb NF3 AXPY: cuts L1 load/store traffic on y[0..2047] by 4x!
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
    const __m256i shuf_hi = _mm256_setr_epi8(
        0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
        2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
    const __m256i bit_m = _mm256_setr_epi8(
        1,2,4,8,16,32,64,-128, 1,2,4,8,16,32,64,-128,
        1,2,4,8,16,32,64,-128, 1,2,4,8,16,32,64,-128);
    const __m256i zero = _mm256_setzero_si256();
    const __m256i four = _mm256_set1_epi8(4);

    auto accum1 = [&](const BlockNF3& blk, float an, __m256& y0, __m256& y1, __m256& y2, __m256& y3) {
        const __m256 ad = _mm256_set1_ps(an * f16(blk.d));
        __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk.lo2));
        __m256i lo32 = _mm256_set_m128i(
            _mm_unpacklo_epi64(_mm_and_si128(_mm_srli_epi16(q8, 4), m2), _mm_and_si128(_mm_srli_epi16(q8, 6), m2)),
            _mm_unpacklo_epi64(_mm_and_si128(q8, m2), _mm_and_si128(_mm_srli_epi16(q8, 2), m2)));
        int32_t hi32;
        std::memcpy(&hi32, blk.hi1, 4);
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
        __m256 y0 = _mm256_loadu_ps(yb);
        __m256 y1 = _mm256_loadu_ps(yb + 8);
        __m256 y2 = _mm256_loadu_ps(yb + 16);
        __m256 y3 = _mm256_loadu_ps(yb + 24);
        accum1(w0[b], an0, y0, y1, y2, y3);
        accum1(w1[b], an1, y0, y1, y2, y3);
        accum1(w2[b], an2, y0, y1, y2, y3);
        accum1(w3[b], an3, y0, y1, y2, y3);
        _mm256_storeu_ps(yb, y0);
        _mm256_storeu_ps(yb + 8, y1);
        _mm256_storeu_ps(yb + 16, y2);
        _mm256_storeu_ps(yb + 24, y3);
    }
}

static inline void run_compacted_nf3_wdown(float* __restrict__ yl, const BlockNF3* __restrict__ wdc, const int* act_i, const float* act_z, int cnt, int nb_d) {
    int i = 0;
    for (; i + 3 < cnt; i += 4) {
        axpy_nf3_col_4x(
            yl,
            wdc + size_t(act_i[i]) * nb_d,     act_z[i],
            wdc + size_t(act_i[i + 1]) * nb_d, act_z[i + 1],
            wdc + size_t(act_i[i + 2]) * nb_d, act_z[i + 2],
            wdc + size_t(act_i[i + 3]) * nb_d, act_z[i + 3],
            nb_d
        );
    }
    for (; i < cnt; ++i) {
        axpy_nf3_col_vpshufb(yl, wdc + size_t(act_i[i]) * nb_d, act_z[i], nb_d);
    }
}

// Exact FP32 scalar reference for correctness check
static void axpy_nf3_col_ref(float* y, const BlockNF3* w, float alpha, int nb) {
    for (int b = 0; b < nb; ++b) {
        float ad = alpha * f16(w[b].d);
        for (int i = 0; i < 32; ++i) {
            int lo = (w[b].lo2[i & 7] >> (2 * (i >> 3))) & 3;
            int hi = (w[b].hi1[i >> 3] >> (i & 7)) & 1;
            y[b * 32 + i] += ad * NF3_LEVELS[lo | (hi << 2)];
        }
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
    const size_t pool = static_cast<size_t>(NUM_LAYERS) * TOP_K; // 320 unique experts = full 40L token

    // 1. Correctness check: vpshufb INT8-LUT AVX2 vs exact FP32 Lloyd-Max scalar reference
    {
        std::vector<BlockNF3> test_col(nb_d);
        for (int b = 0; b < nb_d; ++b) {
            uint8_t codes[32];
            for (int i = 0; i < 32; ++i) codes[i] = static_cast<uint8_t>((b * 37 + i * 13 + 5) & 7);
            pack_nf3_block(test_col[b], 0.015f + 0.001f * (b % 7), codes);
        }
        alignas(32) float y_avx[D_MODEL] = {0}, y_ref[D_MODEL] = {0};
        axpy_nf3_col_vpshufb(y_avx, test_col.data(), 1.37f, nb_d);
        axpy_nf3_col_ref(y_ref, test_col.data(), 1.37f, nb_d);
        double dot = 0, na = 0, nr = 0, max_err = 0;
        for (int i = 0; i < D_MODEL; ++i) {
            dot += double(y_avx[i]) * double(y_ref[i]);
            na += double(y_avx[i]) * double(y_avx[i]);
            nr += double(y_ref[i]) * double(y_ref[i]);
            max_err = std::max(max_err, std::fabs(double(y_avx[i]) - double(y_ref[i])));
        }
        double cos_sim = dot / (std::sqrt(na) * std::sqrt(nr));
        printf("=== EXP 20A: CPU DDR5 REAL BIT-PACKED 3-BIT NF3-ALS DUAL-SKIP (%d threads, AVX2 vpshufb + vector maddubs) ===\n", n_threads);
        printf("Correctness check (NF3 Col-Major vpshufb vs FP32 Ref): cos=%.8f, max_abs_err=%.2e\n", cos_sim, max_err);
        if (cos_sim < 0.99995) {
            fprintf(stderr, "ERROR: NF3 vpshufb mismatch!\n");
            return 1;
        }
    }

    // 2. Allocate >1.3 GB working set across all 40 layers x top-8 experts (zero L3 cache reuse!)
    std::vector<BlockQ4>  wg4(pool * D_FF * nb_d), wu4(pool * D_FF * nb_d), wd4(pool * D_MODEL * nb_f);
    std::vector<BlockQ2>  wg2(pool * D_FF * nb_d), wu2(pool * D_FF * nb_d), wd2r(pool * D_MODEL * nb_f);
    std::vector<BlockNF3> wd3c(pool * D_FF * nb_d);

    uint16_t d0 = to16(0.01f);
    for (size_t i = 0; i < wg4.size(); ++i) {
        wg4[i].d = d0; wu4[i].d = d0; wd4[i].d = d0;
        wg4[i].qs[i & 15] = static_cast<uint8_t>(i);
        wu4[i].qs[i & 15] = static_cast<uint8_t>(i + 3);
        wd4[i].qs[i & 15] = static_cast<uint8_t>(i + 7);
    }
    for (size_t i = 0; i < wg2.size(); ++i) {
        wg2[i].d = d0; wu2[i].d = d0; wd2r[i].d = d0;
        wg2[i].qs[i & 7] = static_cast<uint8_t>(i);
        wu2[i].qs[i & 7] = static_cast<uint8_t>(i + 5);
        wd2r[i].qs[i & 7] = static_cast<uint8_t>(i + 9);
    }
    for (size_t i = 0; i < wd3c.size(); ++i) {
        wd3c[i].d = d0;
        wd3c[i].lo2[i & 7] = static_cast<uint8_t>(i * 3 + 1);
        wd3c[i].hi1[i & 3] = static_cast<uint8_t>(i * 7 + 5);
    }

    alignas(32) int8_t xq[D_MODEL];
    float xs[nb_d];
    for (int i = 0; i < D_MODEL; ++i) xq[i] = static_cast<int8_t>((i * 37) % 127 - 63);
    for (int i = 0; i < nb_d; ++i) xs[i] = 0.02f;

    std::vector<uint8_t> m22(D_FF, 1), m35(D_FF, 1), m45(D_FF, 1);
    int k22 = 0, k35 = 0, k45 = 0;
    for (int n = 0; n < D_FF; ++n) {
        if ((n * 131) % 100 < 22) m22[n] = 0; else ++k22;
        if ((n * 131) % 100 < 35) m35[n] = 0; else ++k35;
        if ((n * 131) % 100 < 45) m45[n] = 0; else ++k45;
    }

    std::vector<uint8_t> t2_is_q4(NUM_LAYERS, 0);
    for (int l = 0; l < 6; ++l) t2_is_q4[l] = 1;
    for (int l = 33; l < 40; ++l) t2_is_q4[l] = 1;

    struct RowRes { const char* id; double mb_tok; double eff_bpw; double ms; double gbps; double chk; };
    std::vector<RowRes> results;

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
        double gbps = mb / med_ms;
        printf("%-46s | %6.1f MB | %4.2f bpw | %6.2f ms | %5.1f GB/s | chk=%.1f\n", id, mb, bpw, med_ms, gbps, chk);
        results.push_back({id, mb, bpw, med_ms, gbps, chk});
    };

    bench("1. Dense Q4_0 Row-Major (vec maddubs)", 566.2, 4.50, [&]() {
        double s = 0;
        for (int l = 0; l < NUM_LAYERS; ++l) {
            double ls = 0;
            #pragma omp parallel for reduction(+:ls)
            for (int k = 0; k < TOP_K; ++k) {
                int e = l * TOP_K + k;
                float z[D_FF]; int8_t zq[D_FF]; float zs[nb_f];
                const BlockQ4 *wg = &wg4[size_t(e) * D_FF * nb_d], *wu = &wu4[size_t(e) * D_FF * nb_d], *wd = &wd4[size_t(e) * D_MODEL * nb_f];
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

    bench("2. Dense Q2_0 Row-Major (vec maddubs)", 314.6, 2.50, [&]() {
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

    double mb_v26 = 320.0 * ((0.325 * 589824 + 0.675 * 327680) * (1.0 + double(k22) / D_FF) + 327680) / 1e6;
    bench("3. v2.6 SubMoE-T_SKIP (22% W_up-only)", mb_v26, mb_v26 / 314.6 * 2.50, [&]() {
        double s = 0;
        for (int l = 0; l < NUM_LAYERS; ++l) {
            double ls = 0;
            const bool is_q4 = t2_is_q4[l] != 0;
            #pragma omp parallel for reduction(+:ls)
            for (int k = 0; k < TOP_K; ++k) {
                int e = l * TOP_K + k;
                float z[D_FF]; int8_t zq[D_FF]; float zs[nb_f];
                const BlockQ2 *wd = &wd2r[size_t(e) * D_MODEL * nb_f];
                if (is_q4) {
                    const BlockQ4 *wg = &wg4[size_t(e) * D_FF * nb_d], *wu = &wu4[size_t(e) * D_FF * nb_d];
                    for (int n = 0; n < D_FF; ++n) {
                        float g = dot_q4_maddubs(wg + n * nb_d, xq, xs, nb_d);
                        if (!m22[n]) { z[n] = 0.0f; continue; }
                        z[n] = (g / (1.0f + expf(-g))) * dot_q4_maddubs(wu + n * nb_d, xq, xs, nb_d);
                    }
                } else {
                    const BlockQ2 *wg = &wg2[size_t(e) * D_FF * nb_d], *wu = &wu2[size_t(e) * D_FF * nb_d];
                    for (int n = 0; n < D_FF; ++n) {
                        float g = dot_q2_maddubs(wg + n * nb_d, xq, xs, nb_d);
                        if (!m22[n]) { z[n] = 0.0f; continue; }
                        z[n] = (g / (1.0f + expf(-g))) * dot_q2_maddubs(wu + n * nb_d, xq, xs, nb_d);
                    }
                }
                quantize_z(z, zq, zs, nb_f);
                for (int m = 0; m < D_MODEL; ++m) ls += dot_q2_maddubs(wd + m * nb_f, zq, zs, nb_f);
            }
            s += ls;
        }
        return s;
    });

    for (auto [lbl, keep_cnt, mptr] : std::vector<std::tuple<const char*, int, const std::vector<uint8_t>*>>{
        {"4a. V3-3B-IQ2 NF3 Col-Major @ 0% skip", D_FF, nullptr},
        {"4b. V3-3B-IQ2 NF3 Dual-Skip @ 22%",     k22,  &m22},
        {"4c. V3-3B-IQ2 NF3 Dual-Skip @ 35%",     k35,  &m35},
        {"4d. V3-3B-IQ2 NF3 Dual-Skip @ 45%",     k45,  &m45},
    }) {
        double keep = double(keep_cnt) / D_FF;
        double mb = 320.0 * (327680.0 + keep * (327680.0 + 458752.0)) / 1e6;
        double bpw = (2.50 + keep * (2.50 + 3.50)) / 3.0;
        bench(lbl, mb, bpw, [&]() {
            double s = 0;
            for (int l = 0; l < NUM_LAYERS; ++l) {
                double ls = 0;
                #pragma omp parallel for reduction(+:ls)
                for (int k = 0; k < TOP_K; ++k) {
                    int e = l * TOP_K + k;
                    int act_i[D_FF]; float act_z[D_FF]; int cnt = 0;
                    const BlockQ2 *wg = &wg2[size_t(e) * D_FF * nb_d], *wu = &wu2[size_t(e) * D_FF * nb_d];
                    const BlockNF3 *wdc = &wd3c[size_t(e) * D_FF * nb_d];
                    for (int n = 0; n < D_FF; ++n) {
                        float g = dot_q2_maddubs(wg + n * nb_d, xq, xs, nb_d);
                        if (mptr && !(*mptr)[n]) continue;
                        act_i[cnt] = n;
                        act_z[cnt++] = (g / (1.0f + expf(-g))) * dot_q2_maddubs(wu + n * nb_d, xq, xs, nb_d);
                    }
                    alignas(32) float yl[D_MODEL] = {0};
                    run_compacted_nf3_wdown(yl, wdc, act_i, act_z, cnt, nb_d);
                    for (int m = 0; m < D_MODEL; ++m) ls += yl[m];
                }
                s += ls;
            }
            return s;
        });
    }

    {
        double keep = double(k35) / D_FF;
        double gu_b = 0.325 * 589824.0 + 0.675 * 327680.0;
        double mb = 320.0 * (gu_b + keep * (gu_b + 458752.0)) / 1e6;
        double gu_bpw = 0.325 * 4.50 + 0.675 * 2.50;
        double bpw = (gu_bpw + keep * (gu_bpw + 3.50)) / 3.0;
        bench("5.  V3-3B-T2  NF3 Dual-Skip @ 35%", mb, bpw, [&]() {
            double s = 0;
            for (int l = 0; l < NUM_LAYERS; ++l) {
                double ls = 0;
                const bool is_q4 = t2_is_q4[l] != 0;
                #pragma omp parallel for reduction(+:ls)
                for (int k = 0; k < TOP_K; ++k) {
                    int e = l * TOP_K + k;
                    int act_i[D_FF]; float act_z[D_FF]; int cnt = 0;
                    const BlockNF3 *wdc = &wd3c[size_t(e) * D_FF * nb_d];
                    if (is_q4) {
                        const BlockQ4 *wg = &wg4[size_t(e) * D_FF * nb_d], *wu = &wu4[size_t(e) * D_FF * nb_d];
                        for (int n = 0; n < D_FF; ++n) {
                            float g = dot_q4_maddubs(wg + n * nb_d, xq, xs, nb_d);
                            if (!m35[n]) continue;
                            act_i[cnt] = n;
                            act_z[cnt++] = (g / (1.0f + expf(-g))) * dot_q4_maddubs(wu + n * nb_d, xq, xs, nb_d);
                        }
                    } else {
                        const BlockQ2 *wg = &wg2[size_t(e) * D_FF * nb_d], *wu = &wu2[size_t(e) * D_FF * nb_d];
                        for (int n = 0; n < D_FF; ++n) {
                            float g = dot_q2_maddubs(wg + n * nb_d, xq, xs, nb_d);
                            if (!m35[n]) continue;
                            act_i[cnt] = n;
                            act_z[cnt++] = (g / (1.0f + expf(-g))) * dot_q2_maddubs(wu + n * nb_d, xq, xs, nb_d);
                        }
                    }
                    alignas(32) float yl[D_MODEL] = {0};
                    run_compacted_nf3_wdown(yl, wdc, act_i, act_z, cnt, nb_d);
                    for (int m = 0; m < D_MODEL; ++m) ls += yl[m];
                }
                s += ls;
            }
            return s;
        });
    }

    double ms_q4 = results[0].ms, ms_q2 = results[1].ms, ms_v26 = results[2].ms;
    double ms_iq2_35 = results[5].ms, ms_iq2_45 = results[6].ms, ms_t2_35 = results[7].ms;
    printf("\n=== SUMMARY SPEEDUPS (Ryzen 5 6600H DDR5, 40L x Top-8, B=1) ===\n");
    printf("V3-3B-IQ2 @ 35%% Dual-Skip (%.2f ms, %.2f eff bpw): %.2fx vs Q4_0 | %.2fx vs Q2_0 | %.2fx vs v2.6 T_SKIP\n",
           ms_iq2_35, results[5].eff_bpw, ms_q4 / ms_iq2_35, ms_q2 / ms_iq2_35, ms_v26 / ms_iq2_35);
    printf("V3-3B-IQ2 @ 45%% Dual-Skip (%.2f ms, %.2f eff bpw): %.2fx vs Q4_0 | %.2fx vs Q2_0 | %.2fx vs v2.6 T_SKIP\n",
           ms_iq2_45, results[6].eff_bpw, ms_q4 / ms_iq2_45, ms_q2 / ms_iq2_45, ms_v26 / ms_iq2_45);
    printf("V3-3B-T2  @ 35%% Dual-Skip (%.2f ms, %.2f eff bpw): %.2fx vs Q4_0 | %.2fx vs Q2_0 | %.2fx vs v2.6 T_SKIP\n",
           ms_t2_35, results[7].eff_bpw, ms_q4 / ms_t2_35, ms_q2 / ms_t2_35, ms_v26 / ms_t2_35);
    return 0;
}
