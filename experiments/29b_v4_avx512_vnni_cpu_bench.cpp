// Experiment 29b (CPU, AVX-512 + VNNI): v4.0 Integer AXPY upgraded to 512-bit ZMM registers.
//
// Builds directly on Experiment 29 (`29_v4_integer_axpy_cpu_bench.cpp`) and benchmarks
// AVX2 vs 512-bit AVX-512 side-by-side in the same binary on the exact same buffers.
//
// Compile (Intel Rocket Lake / Ice Lake / Sapphire Rapids / Zen 4):
//   g++ -O3 -march=native -mavx512f -mavx512bw -mavx512vl -mavx512dq -mavx512vnni -mfma -mf16c -fopenmp \
//       29b_v4_avx512_vnni_cpu_bench.cpp -o e29b_avx512
// Run:
//   ./e29b_avx512 [threads] [0=cold DRAM | 1=L2 cached compute-only]
#define EXP29_AS_LIB
#include "29_v4_integer_axpy_cpu_bench.cpp"
#undef EXP29_AS_LIB

#if !defined(__AVX512F__) || !defined(__AVX512BW__)
#error "Compile with -mavx512f -mavx512bw -mavx512vl -mavx512dq -mavx512vnni"
#endif

// Unpacks 2 consecutive 32-element blocks (64 elements total) into a single __m512i
// matching Exp 29's exact element order in both 256-bit halves.
template <int BYTES> static inline __m512i unpack512_2x(const uint8_t* p0, const uint8_t* p1) {
    if constexpr (BYTES == 16) {
        const __m256i v0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p0)));
        const __m256i v1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p1)));
        const __m512i v = _mm512_inserti64x4(_mm512_castsi256_si512(v0), v1, 1);
        const __m512i sh = _mm512_setr_epi64(0, 0, 4, 4, 0, 0, 4, 4);
        return _mm512_and_si512(_mm512_srlv_epi64(v, sh), _mm512_set1_epi8(15));
    } else {
        const __m256i v0 = _mm256_broadcastq_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p0)));
        const __m256i v1 = _mm256_broadcastq_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p1)));
        const __m512i v = _mm512_inserti64x4(_mm512_castsi256_si512(v0), v1, 1);
        const __m512i sh = _mm512_setr_epi64(0, 2, 4, 6, 0, 2, 4, 6);
        return _mm512_and_si512(_mm512_srlv_epi64(v, sh), _mm512_set1_epi8(3));
    }
}

static inline __m512i broadcast_pair_epi16(int16_t lo_val, int16_t hi_val) {
    return _mm512_inserti64x4(
        _mm512_castsi256_si512(_mm256_set1_epi16(lo_val)),
        _mm256_set1_epi16(hi_val),
        1);
}

// 512-bit row dot product: processes 2 blocks (64 weights) per iteration.
// Note: keeps Exp 29's exact per-block int16 scale folding (zero int16 overflow, cos > 0.9999).
template <int BYTES> static inline float dot_row_avx512(const uint8_t* q, const uint16_t* d, const int8_t* xq, const float* xs, const float* xsum, int nb) {
    constexpr float K = BYTES == 16 ? 4000.0f : 20000.0f;
    alignas(64) float v[NB];
    alignas(64) int16_t c[NB];
    __m512 mx = _mm512_set1_ps(1e-30f), bias = _mm512_setzero_ps();
    for (int b = 0; b < nb; b += 16) {
        const __m512 t = _mm512_mul_ps(
            _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(d + b))),
            _mm512_loadu_ps(xs + b));
        _mm512_store_ps(v + b, t);
        mx = _mm512_max_ps(mx, _mm512_abs_ps(t));
        bias = _mm512_fmadd_ps(t, _mm512_loadu_ps(xsum + b), bias);
    }
    const float m = _mm512_reduce_max_ps(mx);
    const __m512 k = _mm512_set1_ps(K / m);
    for (int b = 0; b < nb; b += 16) {
        const __m512i a = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_load_ps(v + b), k));
        _mm256_store_si256(reinterpret_cast<__m256i*>(c + b), _mm512_cvtsepi32_epi16(a));
    }
    __m512i acc = _mm512_setzero_si512();
    for (int b = 0; b < nb; b += 2) {
        const __m512i u = unpack512_2x<BYTES>(q + b * BYTES, q + (b + 1) * BYTES);
        const __m512i x = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xq + b * 32));
        const __m512i p = _mm512_maddubs_epi16(u, x);
        acc = _mm512_add_epi32(acc, _mm512_madd_epi16(p, broadcast_pair_epi16(c[b], c[b + 1])));
    }
    return _mm512_reduce_add_ps(_mm512_cvtepi32_ps(acc)) * (m / K) - row_off<BYTES>() * _mm512_reduce_add_ps(bias);
}

// 512-bit column-major integer AXPY: processes 2 blocks (64 output rows of D_MODEL) simultaneously.
// Uses 64-wide _mm512_shuffle_epi8 for NF2 codebook lookup in a single instruction.
template <int BYTES> static inline void axpy_group_avx512(float* y, const uint8_t* q, const uint16_t* d, const int* col, const float* z, int n) {
    constexpr int GMAX = BYTES == 16 ? 32 : 24;
    constexpr int OFF = BYTES == 16 ? 8 : 10;
    constexpr float UNIT = BYTES == 16 ? 1.0f : 0.1f;
    alignas(64) float v[GMAX][NB], mx[NB], inv[NB], sc[NB];
    alignas(64) int8_t c[GMAX][NB];
    alignas(64) int32_t cs[NB];
    alignas(64) uint16_t pr[GMAX / 2][NB];

    for (int b = 0; b < NB; b += 16) _mm512_store_ps(mx + b, _mm512_set1_ps(1e-30f));
    for (int i = 0; i < n; ++i) {
        const __m512 a = _mm512_set1_ps(z[i] * UNIT);
        const uint16_t* dc = d + size_t(col[i]) * NB;
        for (int b = 0; b < NB; b += 16) {
            const __m512 t = _mm512_mul_ps(
                _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dc + b))), a);
            _mm512_store_ps(v[i] + b, t);
            _mm512_store_ps(mx + b, _mm512_max_ps(_mm512_load_ps(mx + b), _mm512_abs_ps(t)));
        }
    }
    for (int b = 0; b < NB; b += 16) {
        const __m512 m = _mm512_load_ps(mx + b);
        _mm512_store_ps(inv + b, _mm512_div_ps(_mm512_set1_ps(127.0f), m));
        _mm512_store_ps(sc + b, _mm512_mul_ps(m, _mm512_set1_ps(1.0f / 127.0f)));
        _mm512_store_si512(reinterpret_cast<__m512i*>(cs + b), _mm512_setzero_si512());
    }
    for (int i = 0; i < n; ++i) {
        for (int b = 0; b < NB; b += 16) {
            const __m512i t = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_load_ps(v[i] + b), _mm512_load_ps(inv + b)));
            const __m512i prev = _mm512_load_si512(reinterpret_cast<const __m512i*>(cs + b));
            _mm512_store_si512(reinterpret_cast<__m512i*>(cs + b), _mm512_add_epi32(prev, t));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(c[i] + b), _mm512_cvtsepi32_epi8(t));
        }
    }
    const int np = (n + 1) / 2;
    if (n & 1) std::memset(c[n], 0, NB);
    for (int p = 0; p < np; ++p)
        for (int b = 0; b < NB; ++b)
            pr[p][b] = uint16_t(uint8_t(c[2 * p][b])) | uint16_t(uint16_t(uint8_t(c[2 * p + 1][b])) << 8);

    const uint8_t* cp[GMAX];
    for (int i = 0; i < 2 * np; ++i) cp[i] = q + size_t(col[i < n ? i : n - 1]) * NB * BYTES;

    const __m128i lut128 = _mm_setr_epi8(0, 7, 13, 20, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m512i lut512 = _mm512_broadcast_i32x4(lut128);

    for (int b = 0; b < NB; b += 2) {
        __m512i lo = broadcast_pair_epi16(int16_t(-OFF * cs[b]), int16_t(-OFF * cs[b + 1]));
        __m512i hi = lo;
        for (int p = 0; p < np; ++p) {
            __m512i a = unpack512_2x<BYTES>(cp[2 * p] + b * BYTES, cp[2 * p] + (b + 1) * BYTES);
            __m512i e = unpack512_2x<BYTES>(cp[2 * p + 1] + b * BYTES, cp[2 * p + 1] + (b + 1) * BYTES);
            if constexpr (BYTES == 8) {
                a = _mm512_shuffle_epi8(lut512, a);
                e = _mm512_shuffle_epi8(lut512, e);
            }
            const __m512i k = broadcast_pair_epi16(int16_t(pr[p][b]), int16_t(pr[p][b + 1]));
            lo = _mm512_add_epi16(lo, _mm512_maddubs_epi16(_mm512_unpacklo_epi8(a, e), k));
            hi = _mm512_add_epi16(hi, _mm512_maddubs_epi16(_mm512_unpackhi_epi8(a, e), k));
        }
        auto flush_blk = [&](int blk, __m256i lo_b, __m256i hi_b) {
            const __m256 s = _mm256_set1_ps(sc[blk]);
            float* yb = y + blk * 32;
            auto put = [&](float* o, __m128i w) {
                _mm256_storeu_ps(o, _mm256_fmadd_ps(s, _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(w)), _mm256_loadu_ps(o)));
            };
            put(yb, _mm256_castsi256_si128(lo_b));
            put(yb + 8, _mm256_castsi256_si128(hi_b));
            put(yb + 16, _mm256_extracti128_si256(lo_b, 1));
            put(yb + 24, _mm256_extracti128_si256(hi_b, 1));
        };
        flush_blk(b, _mm512_castsi512_si256(lo), _mm512_castsi512_si256(hi));
        flush_blk(b + 1, _mm512_extracti64x4_epi64(lo, 1), _mm512_extracti64x4_epi64(hi, 1));
    }
}

template <int BYTES> static inline void axpy_all_avx512(float* y, const Mat<BYTES>& m, const int* col, const float* z, int n) {
    constexpr int G = BYTES == 16 ? 32 : 24;
    for (int i = 0; i < n; i += G) axpy_group_avx512<BYTES>(y, m.q, m.d, col + i, z + i, std::min(G, n - i));
}

template <int BYTES> static void dense_expert_avx512(const Mat<BYTES>& g, const Mat<BYTES>& u, const Mat<BYTES>& dn, const Act& x, float* y) {
    float z[D_FF];
    alignas(64) int8_t zq[D_FF];
    alignas(64) float zs[NF], zsum[NF];
    for (int n = 0; n < D_FF; ++n)
        z[n] = silu(dot_row_avx512<BYTES>(g.q + size_t(n) * NB * BYTES, g.d + n * NB, x.q, x.s, x.sum, NB)) *
               dot_row_avx512<BYTES>(u.q + size_t(n) * NB * BYTES, u.d + n * NB, x.q, x.s, x.sum, NB);
    quant_act(z, zq, zs, zsum, NF);
    for (int m = 0; m < D_MODEL; ++m)
        y[m] = dot_row_avx512<BYTES>(dn.q + size_t(m) * NF * BYTES, dn.d + m * NF, zq, zs, zsum, NF);
}

template <int BYTES> static void v4_expert_avx512(const Mat<BYTES>& g, const Mat<BYTES>& u, const M4& hot, const M2& cold, const int* slot,
                                                  const uint8_t* keep, const Act& x, float* y) {
    int hi[N_HOT], ci[N_COLD], id[D_FF], nh = 0, nc = 0, na = 0;
    float hz[N_HOT], cz[N_COLD], ga[D_FF];
    for (int n = 0; n < D_FF; ++n) {
        float a = silu(dot_row_avx512<BYTES>(g.q + size_t(n) * NB * BYTES, g.d + n * NB, x.q, x.s, x.sum, NB));
        if (keep[n]) { id[na] = n; ga[na++] = a; }
    }
    for (int i = 0; i < na; ++i) {
        const int n = id[i];
        const float z = ga[i] * dot_row_avx512<BYTES>(u.q + size_t(n) * NB * BYTES, u.d + n * NB, x.q, x.s, x.sum, NB);
        if (slot[n] < N_HOT) { hi[nh] = slot[n]; hz[nh++] = z; }
        else { ci[nc] = slot[n] - N_HOT; cz[nc++] = z; }
    }
    std::memset(y, 0, D_MODEL * sizeof(float));
    axpy_all_avx512<16>(y, hot, hi, hz, nh);
    axpy_all_avx512<8>(y, cold, ci, cz, nc);
}

int main(int argc, char** argv) {
    const int nt = argc > 1 ? std::atoi(argv[1]) : std::min(8, omp_get_max_threads());
    const bool cached = argc > 2 && std::atoi(argv[2]) == 1;
    auto isq4 = [](int l) { return l < 6 || l >= 33; };
    omp_set_num_threads(nt);

    std::vector<M4> g4(NE), u4(NE), d4(NE), hot(NE);
    std::vector<M2> g2(NE), u2(NE), d2(NE), cold(NE);
    std::vector<int> slot(size_t(NE) * D_FF);
    std::vector<uint8_t> kA(size_t(NE) * D_FF), kB(kA.size());

    #pragma omp parallel for
    for (int e = 0; e < NE; ++e) {
        g4[e].alloc(D_FF, NB, 10 * e + 1);
        u4[e].alloc(D_FF, NB, 10 * e + 2);
        d4[e].alloc(D_MODEL, NF, 10 * e + 3);
        hot[e].alloc(N_HOT, NB, 10 * e + 4);
        g2[e].alloc(D_FF, NB, 10 * e + 5);
        u2[e].alloc(D_FF, NB, 10 * e + 6);
        d2[e].alloc(D_MODEL, NF, 10 * e + 7);
        cold[e].alloc(N_COLD, NB, 10 * e + 8);
        std::mt19937 r(e + 1);
        int p[D_FF];
        for (int n = 0; n < D_FF; ++n) p[n] = n;
        std::shuffle(p, p + D_FF, r);
        for (int n = 0; n < D_FF; ++n) slot[size_t(e) * D_FF + n] = p[n];
        std::uniform_real_distribution<float> U(0, 1);
        for (int n = 0; n < D_FF; ++n) {
            kA[size_t(e) * D_FF + n] = U(r) >= (p[n] < N_HOT ? 0.125f : 0.427f);
            kB[size_t(e) * D_FF + n] = U(r) >= 0.35f;
        }
    }

    std::mt19937 r(7);
    std::normal_distribution<float> N(0, 1);
    std::vector<float> x(D_MODEL);
    for (auto& v : x) v = N(r) * 0.3f;
    static Act xa;
    quant_act(x.data(), xa.q, xa.s, xa.sum, NB);

    { // Exact FP64 correctness verification on Expert 0
        std::vector<double> z4(D_FF), z2(D_FF), rq(D_MODEL), rv(D_MODEL);
        std::vector<float> y(D_MODEL);
        for (int n = 0; n < D_FF; ++n) {
            double a = 0, b = 0, c = 0, d = 0;
            for (int i = 0; i < D_MODEL; ++i) {
                a += val(g4[0], n, i, 0) * x[i];
                b += val(u4[0], n, i, 0) * x[i];
                c += val(g2[0], n, i, 0) * x[i];
                d += val(u2[0], n, i, 0) * x[i];
            }
            z4[n] = a / (1 + std::exp(-a)) * b;
            z2[n] = c / (1 + std::exp(-c)) * d;
        }
        for (int m = 0; m < D_MODEL; ++m)
            for (int n = 0; n < D_FF; ++n) {
                rq[m] += val(d4[0], m, n, 0) * z4[n];
                if (kA[n]) rv[m] += z2[n] * (slot[n] < N_HOT ? val(hot[0], slot[n], m, 0) : val(cold[0], slot[n] - N_HOT, m, 1));
            }
        dense_expert<16>(g4[0], u4[0], d4[0], xa, y.data()); report("Q4 AVX2", y.data(), rq);
        dense_expert_avx512<16>(g4[0], u4[0], d4[0], xa, y.data()); report("Q4 AVX-512", y.data(), rq);
        v4_expert<8, false>(g2[0], u2[0], hot[0], cold[0], slot.data(), kA.data(), xa, y.data()); report("v4.0 AVX2", y.data(), rv);
        v4_expert_avx512<8>(g2[0], u2[0], hot[0], cold[0], slot.data(), kA.data(), xa, y.data()); report("v4.0 AVX-512", y.data(), rv);
    }

    struct R { const char* id; double mb, ms; };
    std::vector<R> res;
    auto run = [&](const char* id, double mb, auto fn) {
        std::vector<double> t;
        for (int it = 0; it < 17; ++it) {
            double s = 0;
            auto t0 = std::chrono::steady_clock::now();
            for (int l = 0; l < NUM_LAYERS; ++l) {
                #pragma omp parallel for reduction(+:s) schedule(static)
                for (int k = 0; k < TOP_K; ++k) {
                    alignas(64) float y[D_MODEL];
                    fn(l, cached ? (isq4(l) ? 0 : 10) * TOP_K + k % 4 : l * TOP_K + k, y);
                    s += y[5];
                }
            }
            if (it >= 2) t.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            if (s == 12345.0) puts("");
        }
        std::sort(t.begin(), t.end());
        res.push_back({id, mb, t[t.size() / 2]});
    };
    auto mbv = [&](const std::vector<uint8_t>& k, bool t2) {
        double b = 0;
        for (int e = 0; e < NE; ++e)
            for (int n = 0; n < D_FF; ++n) {
                const double row = NB * ((t2 && isq4(e / TOP_K)) ? 18.0 : 10.0);
                b += row;
                if (k[size_t(e) * D_FF + n]) b += row + NB * (slot[size_t(e) * D_FF + n] < N_HOT ? 18.0 : 10.0);
            }
        return b / 1e6;
    };

    run("Q4 dense (AVX2 fast)", 566.2, [&](int, int e, float* y) { dense_expert<16>(g4[e], u4[e], d4[e], xa, y); });
    run("Q4 dense (AVX-512)", 566.2, [&](int, int e, float* y) { dense_expert_avx512<16>(g4[e], u4[e], d4[e], xa, y); });
    run("Q2 dense (AVX-512)", 314.6, [&](int, int e, float* y) { dense_expert_avx512<8>(g2[e], u2[e], d2[e], xa, y); });

    auto v4_a2 = [&](const std::vector<uint8_t>& k, bool t2) {
        return [&, t2](int l, int e, float* y) {
            const int* sl = &slot[size_t(e) * D_FF];
            const uint8_t* kp = &k[size_t(e) * D_FF];
            if (t2 && isq4(l)) v4_expert<16, false>(g4[e], u4[e], hot[e], cold[e], sl, kp, xa, y);
            else v4_expert<8, false>(g2[e], u2[e], hot[e], cold[e], sl, kp, xa, y);
        };
    };
    auto v4_a5 = [&](const std::vector<uint8_t>& k, bool t2) {
        return [&, t2](int l, int e, float* y) {
            const int* sl = &slot[size_t(e) * D_FF];
            const uint8_t* kp = &k[size_t(e) * D_FF];
            if (t2 && isq4(l)) v4_expert_avx512<16>(g4[e], u4[e], hot[e], cold[e], sl, kp, xa, y);
            else v4_expert_avx512<8>(g2[e], u2[e], hot[e], cold[e], sl, kp, xa, y);
        };
    };

    run("v4.0 T2 12/43 (AVX2)", mbv(kA, true), v4_a2(kA, true));
    run("v4.0 T2 12/43 (AVX-512)", mbv(kA, true), v4_a5(kA, true));
    run("v4.0 T2 35/35 (AVX2)", mbv(kB, true), v4_a2(kB, true));
    run("v4.0 T2 35/35 (AVX-512)", mbv(kB, true), v4_a5(kB, true));
    run("v4.0 2-bit GU 12/43 (AVX-512)", mbv(kA, false), v4_a5(kA, false));

    const double q4_best = std::min(res[0].ms, res[1].ms);
    printf("threads=%d%s\n", nt, cached ? " (data in cache; GB/s is not memory speed)" : "");
    for (auto& a : res)
        printf("%-31s | %6.1f MB | %6.2f ms | %5.1f GB/s | %.2fx vs best Q4\n", a.id, a.mb, a.ms, a.mb / a.ms, q4_best / a.ms);
    return 0;
}
