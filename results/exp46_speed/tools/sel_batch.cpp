// Exp 46h: what a TRAINED selector could give. sel* = rank-64 int8 predictor (2048x64 per layer shared by the 8 experts + 512x64 per expert) replaces the gate read,
// then exact gate/up of the kept rows and (1-skip) of down. Timing only: the predictor holds random numbers, no quality claim. *_fp = selection itself is free (ids known).
// Exp 46e: same as Exp 46b but R tokens go through each loaded expert (R = tokens per expert, large batch = large R); every token has its own input and its own skip pattern.
// Exp 46b: wall-clock of the expert work of one token on a CPU, real GGUF tensors, llama.cpp's own vec_dot kernels.
// skip_batch CPU_LIB.so MODEL.gguf THREADS R... ; every "token" = 40 layers x 8 random experts, one expert per task.
// down is stored row-major in GGUF, so skipping its inputs is not possible without a new file layout: the *_ideal rows below
// charge only (1-skip) of down's time, i.e. a perfect column-major kernel with zero overhead. That favours skipping.
#include "ggml.h"
#include "ggml-cpu.h"
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <omp.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>
typedef const ggml_type_traits_cpu * (*tt_t)(ggml_type); static tt_t TT;
struct Ten { const char * p; ggml_type t; size_t row; int nin, nout; };
static std::map<std::string, Ten> load(const char * path) {
    int fd = open(path, O_RDONLY); struct stat st; fstat(fd, &st); char * b = (char *) mmap(0, st.st_size, PROT_READ, MAP_SHARED, fd, 0); size_t o = 4; auto u32 = [&] { uint32_t v; memcpy(&v, b + o, 4); o += 4; return v; }; auto u64 = [&] { uint64_t v; memcpy(&v, b + o, 8); o += 8; return v; };
    auto str = [&] { uint64_t n = u64(); std::string s(b + o, n); o += n; return s; }; u32(); uint64_t nt = u64(), nk = u64(); uint64_t align = 32;
    const int sz[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8}; for (uint64_t i = 0; i < nk; ++i) { std::string k = str(); uint32_t t = u32(); if (t == 8) str(); else if (t == 9) { uint32_t e = u32(); uint64_t n = u64(); if (e == 8) for (uint64_t j = 0; j < n; ++j) str(); else o += n * sz[e]; } else { if (k == "general.alignment") memcpy(&align, b + o, 4), align &= 0xffffffff; o += sz[t]; } }
    struct H { std::string n; uint64_t d[4]; uint32_t t; uint64_t off; }; std::vector<H> h(nt); for (auto & x : h) { x.n = str(); uint32_t d = u32(); for (int i = 0; i < 4; ++i) x.d[i] = i < (int) d ? u64() : 1; x.t = u32(); x.off = u64(); }
    size_t base = (o + align - 1) / align * align; std::map<std::string, Ten> m; for (auto & x : h) if (x.n.find("_exps.weight") != std::string::npos) m[x.n] = {b + base + x.off, (ggml_type) x.t, ggml_row_size((ggml_type) x.t, x.d[0]), (int) x.d[0], (int) x.d[1]};
    return m;
}
static inline void dot(const Ten & w, size_t e, int r, const char * x, float * out) { TT(w.t)->vec_dot(w.nin, out, 0, w.p + (e * w.nout + r) * w.row, 0, x, 0, 1); }
int main(int c, char ** a) {
    void * L = dlopen(a[1], RTLD_NOW | RTLD_GLOBAL); if (!L) { fprintf(stderr, "%s\n", dlerror()); return 1; } TT = (tt_t) dlsym(L, "ggml_get_type_traits_cpu"); ((void (*)()) dlsym(L, "ggml_cpu_init"))();
    auto M = load(a[2]); const int T = atoi(a[3]); omp_set_num_threads(T); std::vector<Ten> G(40), U(40), D(40), P(40);
    for (int l = 0; l < 40; ++l) { auto k = "blk." + std::to_string(l) + "."; G[l] = M.at(k + "ffn_gate_exps.weight"); U[l] = M.at(k + "ffn_up_exps.weight"); D[l] = M.at(k + "ffn_down_exps.weight"); GGML_ASSERT(G[l].nin == 2048 && G[l].nout == 512 && D[l].nin == 512 && D[l].nout == 2048); }
    // separate 2-bit screening plane, stored as Q2_0 so it uses llama.cpp's fastest 2-bit kernel (the simulator's 512 KB lookup table is slower)
    const ggml_type Q2 = (ggml_type) 42; const size_t rq = ggml_row_size(Q2, 2048), tot = rq * 512 * 256 * 40; char * pl = (char *) mmap(0, tot, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    { std::vector<float> f(2048 * 512); std::mt19937 g(1); std::normal_distribution<float> n; for (auto & x : f) x = n(g); std::vector<char> q(rq * 512); ggml_quantize_chunk(Q2, f.data(), q.data(), 0, 512, 2048, nullptr);
#pragma omp parallel for
      for (int i = 0; i < 256 * 40; ++i) memcpy(pl + rq * 512 * i, q.data(), rq * 512); }
    for (int l = 0; l < 40; ++l) P[l] = {pl + rq * 512 * 256 * l, Q2, rq, 2048, 512};
    { volatile char s = 0;
#pragma omp parallel for schedule(dynamic)
      for (int l = 0; l < 120; ++l) { const Ten & t = (l < 40 ? G : l < 80 ? U : D)[l % 40]; size_t n = t.row * t.nout * 256; for (size_t i = 0; i < n; i += 4096) s += t.p[i]; } }
    std::mt19937 g(7); std::normal_distribution<float> nd; const int RM = 64; std::map<int, std::vector<std::vector<char>>> X, H; std::vector<float> x(2048), h(512);
    for (int r = 0; r < RM; ++r) { for (auto & v : x) v = nd(g); for (auto & v : h) v = nd(g);
        for (auto * W : {&G, &U, &P}) for (auto & t : *W) { auto q = TT(t.t)->vec_dot_type; auto & y = X[q]; if ((int) y.size() <= r) { y.emplace_back(ggml_row_size(q, 2048)); TT(q)->from_float(x.data(), y[r].data(), 2048); } }
        for (auto & t : D) { auto q = TT(t.t)->vec_dot_type; auto & y = H[q]; if ((int) y.size() <= r) { y.emplace_back(ggml_row_size(q, 512)); TT(q)->from_float(h.data(), y[r].data(), 512); } } }
    struct Mode { const char * n; float sk; bool sel, fp; }; const Mode MD[] = {{"dense", 0, 0, 0}, {"dual35", .35f, 0, 0}, {"dual35_fp", .35f, 0, 1}, {"dual44_fp", .44f, 0, 1}, {"sel35", .35f, 1, 0}, {"sel35_fp", .35f, 1, 1}, {"sel44", .44f, 1, 0}, {"sel44_fp", .44f, 1, 1}}; const int NM = 8;
    std::vector<int8_t> PB(size_t(256) * 40 * 512 * 64), PA(size_t(40) * 64 * 2048); { std::mt19937 q(3);
      std::vector<int8_t> b(1 << 20); for (auto & v : b) v = int(q() % 255) - 127;
#pragma omp parallel for
      for (size_t i = 0; i < PB.size(); i += b.size()) memcpy(&PB[i], b.data(), std::min(b.size(), PB.size() - i)); for (size_t i = 0; i < PA.size(); ++i) PA[i] = b[i % b.size()]; }
    std::vector<std::vector<int16_t>> X16(RM, std::vector<int16_t>(2048)), Z16(RM, std::vector<int16_t>(64)); for (auto & v : X16) for (auto & w : v) w = int(g() % 255) - 127; for (auto & v : Z16) for (auto & w : v) w = int(g() % 255) - 127;
    auto idot = [](const int8_t * w, const int16_t * v, int n) { int32_t t = 0; for (int i = 0; i < n; ++i) t += int32_t(int16_t(w[i])) * v[i]; return t; };
    for (int ai = 4; ai < c; ++ai) { const int R = atoi(a[ai]), N = std::max(2, 48 / R); std::vector<std::vector<double>> all(NM); std::vector<int> ex(size_t(N) * 40 * 8);
      for (int rep = 0; rep < 4; ++rep) for (int m = 0; m < NM; ++m) {
        for (auto & e : ex) e = g() % 256; const Mode & md = MD[m]; const float sk = md.sk; const int K = 512 - int(512 * sk + .5f), KD = 2048 - int(2048 * sk + .5f); double sink = 0; std::vector<std::vector<int>> FI(16); for (auto & f : FI) { std::vector<int> p(512); for (int j = 0; j < 512; ++j) p[j] = j; std::shuffle(p.begin(), p.end(), g); f.assign(p.begin(), p.begin() + K); std::sort(f.begin(), f.end()); } auto t0 = std::chrono::steady_clock::now();
#pragma omp parallel reduction(+ : sink)
        {
            float z[512], u[512]; float o; std::vector<std::pair<float, int>> q(512); std::vector<int> id(512);
            auto pick = [&] { for (int j = 0; j < 512; ++j) { float v = z[j]; q[j] = {std::fabs(v / (1 + std::exp(-std::clamp(v, -30.f, 30.f)))), j}; } std::nth_element(q.begin(), q.begin() + K, q.end(), [](auto & a, auto & b) { return a.first > b.first; }); for (int j = 0; j < K; ++j) id[j] = q[j].second; std::sort(id.begin(), id.begin() + K); };
            for (int s = 0; s < N * 40; ++s) { const int l = s % 40;
#pragma omp for schedule(static)
              for (int k = 0; k < 8; ++k) { const size_t e = ex[size_t(s) * 8 + k]; for (int r = 0; r < R; ++r) {
                const char * xg = X[TT(G[l].t)->vec_dot_type][r].data(), * xu = X[TT(U[l].t)->vec_dot_type][r].data(), * xp = X[TT(Q2)->vec_dot_type][r].data(), * xd = H[TT(D[l].t)->vec_dot_type][r].data();
                if (md.fp) for (int j = 0; j < K; ++j) id[j] = FI[(r + k + s) % 16][j];
                if (md.sel) { for (int j = 0; j < 8; ++j) sink += idot(&PA[(size_t(l) * 64 + k * 8 + j) * 2048], X16[r].data(), 2048);
                    const int8_t * B = &PB[(size_t(l) * 256 + e) * 512 * 64]; for (int j = 0; j < 512; ++j) z[j] = idot(B + j * 64, Z16[r].data(), 64) * 1e-5f; if (!md.fp) pick();
                    for (int j = 0; j < K; ++j) dot(G[l], e, id[j], xg, u + j); sink += u[0]; }
                else { for (int j = 0; j < 512; ++j) dot(G[l], e, j, xg, z + j); if (m && !md.fp) pick(); }
                if (!m) for (int j = 0; j < 512; ++j) dot(U[l], e, j, xu, u + j); else for (int j = 0; j < K; ++j) dot(U[l], e, id[j], xu, u + j);
                for (int j = 0; j < (m ? KD : 2048); ++j) { dot(D[l], e, j, xd, &o); sink += o; } sink += u[1] + z[2];
              } }
            }
        }
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / N / R; if (rep) all[m].push_back(ms); if (sink == 12345.678) puts("");
      }
      for (auto & v : all) std::sort(v.begin(), v.end()); for (int m = 0; m < NM; ++m) printf("{\"threads\":%d,\"tokens_per_expert\":%d,\"mode\":\"%s\",\"ms_per_token\":%.3f,\"min\":%.3f,\"max\":%.3f,\"speedup_vs_dense\":%.3f}\n", T, R, MD[m].n, all[m][1], all[m][0], all[m][2], all[0][1] / all[m][1]); fflush(stdout); }
}
