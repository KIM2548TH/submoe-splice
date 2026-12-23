// mkdown BF16_DIR IMAT T2_GGUF_or_- OUT_DIR VARIANT : W_down quantized exactly as experiments/26b, stored row-major as Q8_0 only to carry the values
#include "ggml.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>
static const int E = 256, M = 2048, F = 512;
static void nf(float * w, const float * lv, int n, int it) { // one block of 32
    float mids[8], s = 0; for (int i = 0; i + 1 < n; ++i) mids[i] = .5f * (lv[i] + lv[i + 1]);
    for (int i = 0; i < 32; ++i) s = std::max(s, std::fabs(w[i])); s = std::max(s, 1e-7f); float q[32];
    for (int k = 0; k <= it; ++k) { float a = 0, b = 0; for (int i = 0; i < 32; ++i) { int c = 0; const float x = w[i] / s; while (c < n - 1 && mids[c] < x) ++c; q[i] = lv[c]; a += w[i] * q[i]; b += q[i] * q[i]; } if (k < it) s = a / std::max(b, 1e-7f); }
    for (int i = 0; i < 32; ++i) w[i] = q[i] * s;
}
static void q4(float * w) { float m = 1e-7f; for (int i = 0; i < 32; ++i) m = std::max(m, std::fabs(w[i])); const float d = m / 7.5f; for (int i = 0; i < 32; ++i) w[i] = (std::clamp(std::nearbyint(w[i] / d + 8.0f), 0.0f, 15.0f) - 8.0f) * d; }
int main(int, char ** a) {
    const std::string V = a[4]; const float L3[8] = {-1, -.618489f, -.351807f, -.115723f, .115723f, .351807f, .618489f, 1}, L2[4] = {-1, -.29978f, .29978f, 1};
    std::vector<float> im(size_t(40) * E * F); std::ifstream(a[2], std::ios::binary).read((char *) im.data(), im.size() * 4);
    for (int l = 0; l < 40; ++l) {
        std::vector<ggml_bf16_t> b(size_t(E) * M * F); std::ifstream f(std::string(a[1]) + "/" + std::to_string(l) + ".bf16", std::ios::binary); f.read((char *) b.data(), b.size() * 2); if (!f) { printf("missing %d\n", l); return 1; }
        std::vector<char> out(ggml_row_size(GGML_TYPE_Q8_0, F) * M * E); double e2 = 0, s2 = 0, c2 = 0;
        #pragma omp parallel for reduction(+:e2,s2,c2)
        for (int e = 0; e < E; ++e) {
            std::vector<float> w(M * F), c(M * F), r(M * F); ggml_bf16_to_fp32_row(&b[size_t(e) * M * F], w.data(), M * F);
            for (int m = 0; m < M; ++m) for (int j = 0; j < F; ++j) c[j * M + m] = w[m * F + j];
            std::vector<int> id(F); std::iota(id.begin(), id.end(), 0); const float * z = &im[(size_t(l) * E + e) * F]; std::stable_sort(id.begin(), id.end(), [&](int x, int y) { return z[x] > z[y]; });
            std::vector<char> hot(F, 0); if (V == "v40") for (int k = 0; k < 128; ++k) hot[id[k]] = 1;
            for (int j = 0; j < F; ++j) for (int g = 0; g < M; g += 32) { float * p = &c[j * M + g]; if (V == "v32") nf(p, L3, 8, 2); else if (V == "v40") { if (hot[j]) q4(p); else nf(p, L2, 4, 3); } }
            for (int m = 0; m < M; ++m) for (int j = 0; j < F; ++j) r[m * F + j] = c[j * M + m];
            char * o = &out[ggml_row_size(GGML_TYPE_Q8_0, F) * M * e]; ggml_quantize_chunk(GGML_TYPE_Q8_0, r.data(), o, 0, M, F, nullptr);
            std::vector<float> k(M * F); ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(o, k.data(), M * F);
            for (int i = 0; i < M * F; ++i) { e2 += (w[i] - r[i]) * (w[i] - r[i]); s2 += w[i] * w[i]; c2 += (k[i] - r[i]) * (k[i] - r[i]); }
        }
        std::ofstream(std::string(a[3]) + "/blk." + std::to_string(l) + ".ffn_down_exps.weight.bin", std::ios::binary).write(out.data(), out.size());
        printf("%s layer %d: quantization error %.4f, Q8_0 carrier adds %.6f (relative squared)\n", V.c_str(), l, e2 / s2, c2 / s2); fflush(stdout);
    }
}
