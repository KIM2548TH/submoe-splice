// Experiment 29 (CPU, AVX2): v4.0 with integer W_down accumulation.
//
// Exp 27 widens every W_down weight to fp32 before multiplying. Here W_down columns are combined two at a time
// with maddubs into int16 and converted to fp32 once per 32 hot / 24 cold columns. Bytes read are unchanged:
// the fp16 block scales are only stored next to each other instead of inside each block.
// Row dot products fold the block scale into madd_epi16. The dense Q4/Q2 baselines get the same treatment, so
// v4.0 is compared with the fastest dense kernel available here, not only with the Exp 27 one.
// Unlike Exp 27, the code offsets are subtracted, leftover columns are not dropped, and the skip mask is scattered.
//
// g++ -O3 -march=native -mavx2 -mfma -mf16c -fopenmp 29_v4_integer_axpy_cpu_bench.cpp -o e29 && ./e29 [threads] [1 = reuse a few experts so the data stays in cache: compute-only time]
#define main exp27_main
#include "27_v4_hotq4_nf2_cpu_avx2_bench.cpp"
#undef main
#include <cstdlib>
#include <random>

static constexpr int NB = D_MODEL / 32, NF = D_FF / 32, NE = NUM_LAYERS * TOP_K;

// Codes and scales stored separately. BYTES = 16 (4-bit) or 8 (2-bit) per block of 32.
template <int BYTES> struct Mat {
    int rows, nb;
    uint8_t* q; uint16_t* d;
    size_t bytes;
    void alloc(int r, int b, uint64_t seed) {
        rows = r; nb = b; bytes = size_t(r) * b * (BYTES + 2);
        q = static_cast<uint8_t*>(std::aligned_alloc(64, (size_t(r) * b * BYTES + 63) / 64 * 64));
        d = static_cast<uint16_t*>(std::aligned_alloc(64, (size_t(r) * b * 2 + 63) / 64 * 64));
        std::mt19937_64 g(seed);
        uint64_t* p = reinterpret_cast<uint64_t*>(q);
        for (size_t i = 0; i < size_t(r) * b * BYTES / 8; ++i) p[i] = g();
        for (size_t i = 0; i < size_t(r) * b; ++i) d[i] = to16(0.005f + 0.01f * float(g() & 1023) / 1023.0f);
    }
};
using M4 = Mat<16>; using M2 = Mat<8>;

// One broadcast, one variable shift, one mask: same element order as the Exp 27 blocks.
template <int BYTES> static inline __m256i unpack(const uint8_t* p) {
    if constexpr (BYTES == 16)
        return _mm256_and_si256(_mm256_srlv_epi64(_mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))),
                                                  _mm256_setr_epi64x(0, 0, 4, 4)), _mm256_set1_epi8(15));
    else
        return _mm256_and_si256(_mm256_srlv_epi64(_mm256_broadcastq_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p))),
                                                  _mm256_setr_epi64x(0, 2, 4, 6)), _mm256_set1_epi8(3));
}

// value = (code - OFF) * d. 2-bit gate/up use evenly spaced codes; 2-bit W_down uses the NF2 levels below.
template <int BYTES> static constexpr float row_off() { return BYTES == 16 ? 8.0f : 1.5f; }

// Row dot product. xs = activation block scales, xsum = sum of the int8 activations in each block.
template <int BYTES> static inline float dot_row(const uint8_t* q, const uint16_t* d, const int8_t* xq, const float* xs, const float* xsum, int nb) {
    constexpr float K = BYTES == 16 ? 4000.0f : 20000.0f; // 64 blocks cannot overflow int32
    alignas(32) float v[NB]; alignas(32) int16_t c[NB];
    __m256 mx = _mm256_set1_ps(1e-30f), bias = _mm256_setzero_ps();
    const __m256 absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    for (int b = 0; b < nb; b += 8) {
        __m256 t = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(d + b))), _mm256_loadu_ps(xs + b));
        _mm256_store_ps(v + b, t);
        mx = _mm256_max_ps(mx, _mm256_and_ps(t, absm));
        bias = _mm256_fmadd_ps(t, _mm256_loadu_ps(xsum + b), bias);
    }
    alignas(32) float mm[8]; _mm256_store_ps(mm, mx);
    float m = mm[0]; for (int i = 1; i < 8; ++i) m = std::max(m, mm[i]);
    const __m256 k = _mm256_set1_ps(K / m);
    for (int b = 0; b < nb; b += 16) {
        __m256i a = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_load_ps(v + b), k));
        __m256i e = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_load_ps(v + b + 8), k));
        _mm256_store_si256(reinterpret_cast<__m256i*>(c + b), _mm256_permute4x64_epi64(_mm256_packs_epi32(a, e), 0xD8));
    }
    __m256i acc = _mm256_setzero_si256();
    for (int b = 0; b < nb; ++b)
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(
            _mm256_maddubs_epi16(unpack<BYTES>(q + b * BYTES), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + b * 32))),
            _mm256_set1_epi16(c[b])));
    return hsum256_ps(_mm256_cvtepi32_ps(acc)) * (m / K) - row_off<BYTES>() * hsum256_ps(bias);
}

// NF2 levels -1, -0.3, 0.3, 1 as integers: code -> {0, 7, 13, 20}, offset 10, unit d/10. (Exp 26b used 0.29978.)
// Adds a group of columns to y. int16 sums wrap, which is harmless because the offset-corrected sum always fits:
// hot 8*127*32 and cold 10*127*24 are both below 32767.
template <int BYTES> static inline void axpy_group(float* y, const uint8_t* q, const uint16_t* d, const int* col, const float* z, int n) {
    constexpr int GMAX = BYTES == 16 ? 32 : 24;
    constexpr int OFF = BYTES == 16 ? 8 : 10;
    constexpr float UNIT = BYTES == 16 ? 1.0f : 0.1f;
    alignas(32) float v[GMAX][NB], mx[NB], inv[NB], sc[NB];
    alignas(32) int8_t c[GMAX][NB];
    alignas(32) int32_t cs[NB];
    alignas(32) uint16_t pr[GMAX / 2][NB];
    const __m256 absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    for (int b = 0; b < NB; b += 8) _mm256_store_ps(mx + b, _mm256_set1_ps(1e-30f));
    for (int i = 0; i < n; ++i) {
        const __m256 a = _mm256_set1_ps(z[i] * UNIT);
        const uint16_t* dc = d + size_t(col[i]) * NB;
        for (int b = 0; b < NB; b += 8) {
            __m256 t = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(dc + b))), a);
            _mm256_store_ps(v[i] + b, t);
            _mm256_store_ps(mx + b, _mm256_max_ps(_mm256_load_ps(mx + b), _mm256_and_ps(t, absm)));
        }
    }
    for (int b = 0; b < NB; b += 8) {
        __m256 m = _mm256_load_ps(mx + b);
        _mm256_store_ps(inv + b, _mm256_div_ps(_mm256_set1_ps(127.0f), m));
        _mm256_store_ps(sc + b, _mm256_mul_ps(m, _mm256_set1_ps(1.0f / 127.0f)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(cs + b), _mm256_setzero_si256());
    }
    const __m256i fix = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for (int i = 0; i < n; ++i)
        for (int b = 0; b < NB; b += 32) {
            __m256i t[4];
            for (int j = 0; j < 4; ++j) {
                t[j] = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_load_ps(v[i] + b + 8 * j), _mm256_load_ps(inv + b + 8 * j)));
                __m256i* s = reinterpret_cast<__m256i*>(cs + b + 8 * j);
                _mm256_store_si256(s, _mm256_add_epi32(_mm256_load_si256(s), t[j]));
            }
            _mm256_store_si256(reinterpret_cast<__m256i*>(c[i] + b), _mm256_permutevar8x32_epi32(
                _mm256_packs_epi16(_mm256_packs_epi32(t[0], t[1]), _mm256_packs_epi32(t[2], t[3])), fix));
        }
    const int np = (n + 1) / 2;
    if (n & 1) std::memset(c[n], 0, NB);
    for (int p = 0; p < np; ++p)
        for (int b = 0; b < NB; ++b) pr[p][b] = uint16_t(uint8_t(c[2 * p][b])) | uint16_t(uint16_t(uint8_t(c[2 * p + 1][b])) << 8);
    const uint8_t* cp[GMAX];
    for (int i = 0; i < 2 * np; ++i) cp[i] = q + size_t(col[i < n ? i : n - 1]) * NB * BYTES;

    const __m256i lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 7, 13, 20, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0));
    for (int b = 0; b < NB; ++b) {
        __m256i lo = _mm256_set1_epi16(int16_t(-OFF * cs[b])), hi = lo;
        for (int p = 0; p < np; ++p) {
            __m256i a = unpack<BYTES>(cp[2 * p] + b * BYTES), e = unpack<BYTES>(cp[2 * p + 1] + b * BYTES);
            if constexpr (BYTES == 8) { a = _mm256_shuffle_epi8(lut, a); e = _mm256_shuffle_epi8(lut, e); }
            const __m256i k = _mm256_set1_epi16(int16_t(pr[p][b]));
            lo = _mm256_add_epi16(lo, _mm256_maddubs_epi16(_mm256_unpacklo_epi8(a, e), k));
            hi = _mm256_add_epi16(hi, _mm256_maddubs_epi16(_mm256_unpackhi_epi8(a, e), k));
        }
        const __m256 s = _mm256_set1_ps(sc[b]);
        float* yb = y + b * 32;
        auto put = [&](float* o, __m128i w) { _mm256_storeu_ps(o, _mm256_fmadd_ps(s, _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(w)), _mm256_loadu_ps(o))); };
        put(yb, _mm256_castsi256_si128(lo)); put(yb + 8, _mm256_castsi256_si128(hi));
        put(yb + 16, _mm256_extracti128_si256(lo, 1)); put(yb + 24, _mm256_extracti128_si256(hi, 1));
    }
}
template <int BYTES> static inline void axpy_all(float* y, const Mat<BYTES>& m, const int* col, const float* z, int n) {
    constexpr int G = BYTES == 16 ? 32 : 24;
    for (int i = 0; i < n; i += G) axpy_group<BYTES>(y, m.q, m.d, col + i, z + i, std::min(G, n - i));
}

struct Act { alignas(32) int8_t q[D_MODEL]; alignas(32) float s[NB], sum[NB]; };
static void quant_act(const float* x, int8_t* q, float* s, float* sum, int nb) {
    quantize_z(x, q, s, nb);
    for (int b = 0; b < nb; ++b) { int t = 0; for (int i = 0; i < 32; ++i) t += q[b * 32 + i]; sum[b] = float(t); }
}
static inline float silu(float g) { return g / (1.0f + expf(-g)); }

template <int BYTES> static void dense_expert(const Mat<BYTES>& g, const Mat<BYTES>& u, const Mat<BYTES>& dn, const Act& x, float* y) {
    float z[D_FF]; alignas(32) int8_t zq[D_FF]; alignas(32) float zs[NF], zsum[NF];
    for (int n = 0; n < D_FF; ++n)
        z[n] = silu(dot_row<BYTES>(g.q + size_t(n) * NB * BYTES, g.d + n * NB, x.q, x.s, x.sum, NB)) *
               dot_row<BYTES>(u.q + size_t(n) * NB * BYTES, u.d + n * NB, x.q, x.s, x.sum, NB);
    quant_act(z, zq, zs, zsum, NF);
    for (int m = 0; m < D_MODEL; ++m) y[m] = dot_row<BYTES>(dn.q + size_t(m) * NF * BYTES, dn.d + m * NF, zq, zs, zsum, NF);
}
// Skipped rows and columns defeat the hardware prefetcher. The gate already says which up row and W_down column come
// next, so with PF they are requested while the previous phase is still running. No extra bytes are read.
// Measured slower on both the Ryzen 5 6600H and the 9950X, so PF is kept only as a comparison.
static inline void fetch(const void* p, size_t bytes) {
    const char* c = static_cast<const char*>(p);
    for (size_t i = 0; i < bytes; i += 64) _mm_prefetch(c + i, _MM_HINT_T1);
}
// keep[n] stands in for |silu(gate)| >= tau so that every method skips the same, controlled share of neurons.
template <int BYTES, bool PF> static void v4_expert(const Mat<BYTES>& g, const Mat<BYTES>& u, const M4& hot, const M2& cold, const int* slot,
                                           const uint8_t* keep, const Act& x, float* y) {
    int hi[N_HOT], ci[N_COLD], id[D_FF], nh = 0, nc = 0, na = 0; float hz[N_HOT], cz[N_COLD], ga[D_FF];
    for (int n = 0; n < D_FF; ++n) {
        float a = silu(dot_row<BYTES>(g.q + size_t(n) * NB * BYTES, g.d + n * NB, x.q, x.s, x.sum, NB));
        if (keep[n]) { id[na] = n; ga[na++] = a; if (PF) fetch(u.q + size_t(n) * NB * BYTES, NB * BYTES); }
    }
    for (int i = 0; i < na; ++i) {
        const int n = id[i];
        if (PF) { if (slot[n] < N_HOT) fetch(hot.q + size_t(slot[n]) * NB * 16, NB * 16); else fetch(cold.q + size_t(slot[n] - N_HOT) * NB * 8, NB * 8); }
        const float z = ga[i] * dot_row<BYTES>(u.q + size_t(n) * NB * BYTES, u.d + n * NB, x.q, x.s, x.sum, NB);
        if (slot[n] < N_HOT) { hi[nh] = slot[n]; hz[nh++] = z; } else { ci[nc] = slot[n] - N_HOT; cz[nc++] = z; }
    }
    std::memset(y, 0, D_MODEL * sizeof(float));
    axpy_all<16>(y, hot, hi, hz, nh);
    axpy_all<8>(y, cold, ci, cz, nc);
}

template <int BYTES> static double val(const Mat<BYTES>& m, int r, int i, bool nf2) {
    const uint8_t* p = m.q + (size_t(r) * m.nb + i / 32) * BYTES; const int k = i % 32;
    const int c = BYTES == 16 ? (p[k & 15] >> (4 * (k >> 4))) & 15 : (p[k & 7] >> (2 * (k >> 3))) & 3;
    static const double L[4] = {-1.0, -0.3, 0.3, 1.0};
    return (nf2 ? L[c] : c - double(row_off<BYTES>())) * f16(m.d[size_t(r) * m.nb + i / 32]);
}
// Error against plain float64 arithmetic with unquantized activations.
static void report(const char* id, const float* y, const std::vector<double>& r) {
    double e = 0, n = 0, a = 0, dot = 0;
    for (int i = 0; i < D_MODEL; ++i) { e += (y[i] - r[i]) * (y[i] - r[i]); n += r[i] * r[i]; a += double(y[i]) * y[i]; dot += y[i] * r[i]; }
    printf("check %-22s cos=%.6f  relative error=%.3f%%\n", id, dot / std::sqrt(a * n), 100 * std::sqrt(e / n));
}

#ifndef EXP29_AS_LIB
int main(int argc, char** argv) {
    const int nt = argc > 1 ? std::atoi(argv[1]) : std::min(8, omp_get_max_threads());
    const bool cached = argc > 2 && std::atoi(argv[2]) == 1;
    auto isq4 = [](int l) { return l < 6 || l >= 33; }; // same T2 layout as Exp 27
    omp_set_num_threads(nt);
    std::vector<M4> g4(NE), u4(NE), d4(NE), hot(NE); std::vector<M2> g2(NE), u2(NE), d2(NE), cold(NE);
    std::vector<BlockQ4> og(size_t(NE) * D_FF * NB), ou(og.size()), od(size_t(NE) * D_MODEL * NF);
    std::vector<int> slot(size_t(NE) * D_FF); std::vector<uint8_t> kA(size_t(NE) * D_FF), kB(kA.size());
    #pragma omp parallel for
    for (int e = 0; e < NE; ++e) {
        g4[e].alloc(D_FF, NB, 10 * e + 1); u4[e].alloc(D_FF, NB, 10 * e + 2); d4[e].alloc(D_MODEL, NF, 10 * e + 3); hot[e].alloc(N_HOT, NB, 10 * e + 4);
        g2[e].alloc(D_FF, NB, 10 * e + 5); u2[e].alloc(D_FF, NB, 10 * e + 6); d2[e].alloc(D_MODEL, NF, 10 * e + 7); cold[e].alloc(N_COLD, NB, 10 * e + 8);
        for (size_t i = 0; i < size_t(D_FF) * NB; ++i) {
            BlockQ4 &a = og[size_t(e) * D_FF * NB + i], &b = ou[size_t(e) * D_FF * NB + i], &c = od[size_t(e) * D_FF * NB + i];
            a.d = g4[e].d[i]; b.d = u4[e].d[i]; c.d = d4[e].d[i];
            std::memcpy(a.qs, g4[e].q + 16 * i, 16); std::memcpy(b.qs, u4[e].q + 16 * i, 16); std::memcpy(c.qs, d4[e].q + 16 * i, 16);
        }
        std::mt19937 r(e + 1); int p[D_FF]; for (int n = 0; n < D_FF; ++n) p[n] = n;
        std::shuffle(p, p + D_FF, r); for (int n = 0; n < D_FF; ++n) slot[size_t(e) * D_FF + n] = p[n];
        std::uniform_real_distribution<float> U(0, 1);
        for (int n = 0; n < D_FF; ++n) {
            kA[size_t(e) * D_FF + n] = U(r) >= (p[n] < N_HOT ? 0.125f : 0.427f); // Exp 27's assumed split
            kB[size_t(e) * D_FF + n] = U(r) >= 0.35f;                            // hot and cold skipped alike
        }
    }
    std::mt19937 r(7); std::normal_distribution<float> N(0, 1);
    std::vector<float> x(D_MODEL); for (auto& v : x) v = N(r) * 0.3f;
    static Act xa; quant_act(x.data(), xa.q, xa.s, xa.sum, NB);

    { // correctness on expert 0
        std::vector<double> z4(D_FF), z2(D_FF), rq(D_MODEL), rv(D_MODEL); std::vector<float> y(D_MODEL);
        for (int n = 0; n < D_FF; ++n) {
            double a = 0, b = 0, c = 0, d = 0;
            for (int i = 0; i < D_MODEL; ++i) { a += val(g4[0], n, i, 0) * x[i]; b += val(u4[0], n, i, 0) * x[i]; c += val(g2[0], n, i, 0) * x[i]; d += val(u2[0], n, i, 0) * x[i]; }
            z4[n] = a / (1 + std::exp(-a)) * b; z2[n] = c / (1 + std::exp(-c)) * d;
        }
        for (int m = 0; m < D_MODEL; ++m) for (int n = 0; n < D_FF; ++n) {
            rq[m] += val(d4[0], m, n, 0) * z4[n];
            if (kA[n]) rv[m] += z2[n] * (slot[n] < N_HOT ? val(hot[0], slot[n], m, 0) : val(cold[0], slot[n] - N_HOT, m, 1));
        }
        dense_expert<16>(g4[0], u4[0], d4[0], xa, y.data()); report("Q4 fast", y.data(), rq);
        v4_expert<8, true>(g2[0], u2[0], hot[0], cold[0], slot.data(), kA.data(), xa, y.data()); report("v4.0 fast (2-bit GU)", y.data(), rv);
    }

    struct R { const char* id; double mb, ms; }; std::vector<R> res;
    auto run = [&](const char* id, double mb, auto fn) {
        std::vector<double> t;
        for (int it = 0; it < 17; ++it) {
            double s = 0; auto t0 = std::chrono::steady_clock::now();
            for (int l = 0; l < NUM_LAYERS; ++l) {
                #pragma omp parallel for reduction(+:s) schedule(static)
                for (int k = 0; k < TOP_K; ++k) { alignas(32) float y[D_MODEL]; fn(l, cached ? (isq4(l) ? 0 : 10) * TOP_K + k % 4 : l * TOP_K + k, y); s += y[5]; }
            }
            if (it >= 2) t.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            if (s == 12345.0) puts("");
        }
        std::sort(t.begin(), t.end()); res.push_back({id, mb, t[t.size() / 2]});
    };
    auto mbv = [&](const std::vector<uint8_t>& k, bool t2) {
        double b = 0;
        for (int e = 0; e < NE; ++e) for (int n = 0; n < D_FF; ++n) {
            const double row = NB * ((t2 && isq4(e / TOP_K)) ? 18.0 : 10.0);
            b += row; if (k[size_t(e) * D_FF + n]) b += row + NB * (slot[size_t(e) * D_FF + n] < N_HOT ? 18.0 : 10.0);
        }
        return b / 1e6;
    };
    run("Q4 dense, Exp 27 kernel", 566.2, [&](int, int e, float* y) {
        float z[D_FF]; int8_t zq[D_FF]; float zs[NF];
        for (int n = 0; n < D_FF; ++n) z[n] = silu(dot_q4_maddubs(&og[(size_t(e) * D_FF + n) * NB], xa.q, xa.s, NB)) * dot_q4_maddubs(&ou[(size_t(e) * D_FF + n) * NB], xa.q, xa.s, NB);
        quantize_z(z, zq, zs, NF);
        for (int m = 0; m < D_MODEL; ++m) y[m] = dot_q4_maddubs(&od[(size_t(e) * D_MODEL + m) * NF], zq, zs, NF);
    });
    run("Q4 dense, fast", 566.2, [&](int, int e, float* y) { dense_expert<16>(g4[e], u4[e], d4[e], xa, y); });
    run("Q2 dense, fast", 314.6, [&](int, int e, float* y) { dense_expert<8>(g2[e], u2[e], d2[e], xa, y); });
    auto v4 = [&](const std::vector<uint8_t>& k, bool t2, auto pf) { return [&, t2](int l, int e, float* y) {
        const int* sl = &slot[size_t(e) * D_FF]; const uint8_t* kp = &k[size_t(e) * D_FF];
        if (t2 && isq4(l)) v4_expert<16, decltype(pf)::value>(g4[e], u4[e], hot[e], cold[e], sl, kp, xa, y); else v4_expert<8, decltype(pf)::value>(g2[e], u2[e], hot[e], cold[e], sl, kp, xa, y); }; };
    const std::true_type P; const std::false_type NP;
    run("v4.0 T2, skip 12/43", mbv(kA, true), v4(kA, true, NP));
    run("v4.0 T2, skip 12/43, prefetch", mbv(kA, true), v4(kA, true, P));
    run("v4.0 T2, skip 35/35", mbv(kB, true), v4(kB, true, NP));
    run("v4.0 T2, skip 35/35, prefetch", mbv(kB, true), v4(kB, true, P));
    run("v4.0 2-bit GU, 12/43, prefetch", mbv(kA, false), v4(kA, false, P));

    const double best = std::min(res[0].ms, res[1].ms);
    printf("threads=%d%s\n", nt, cached ? " (data in cache; GB/s is not memory speed)" : "");
    for (auto& a : res) printf("%-31s | %6.1f MB | %6.2f ms | %5.1f GB/s | %.2fx vs best Q4\n", a.id, a.mb, a.ms, a.mb / a.ms, best / a.ms);
}
#endif
