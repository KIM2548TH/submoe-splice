// actstat MODEL OUT.jsonl TOKDIR RUN... ; RUN = stats | pos | keep:<share>
// stats   : per routed expert call, how many of its 512 neurons carry the output (contribution of neuron j = |silu(gate_j) * up_j| * ||W_down column j||)
// pos     : really zero every neuron whose gate is <= 0 (what a ReLU would call off), then score PPL
// keep:s  : really zero all but the smallest set of neurons holding share s of that expert's squared contribution, then score PPL
// gate:K / up:K : keep the K neurons with the largest |silu(gate)| (our skip rule) or |up| (FloE, arXiv 2505.05950), zero the rest, then score PPL
// PPL suite and chunking are those of subeval.cpp (57,344 tokens).
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>
extern "C" float submoe_tau[64];
const std::vector<std::pair<std::string, ggml_tensor *>> & llama_internal_get_tensor_map(const llama_model * model);
enum { OFF, STATS, POS, KEEP, TOPG, TOPU }; static int g_k = 512; static int g_mode = OFF, g_lang = 0; static double g_share = 1; static const int NT = 16;
static std::vector<float> g_norm[40], g_buf[40]; static std::vector<int32_t> g_top[40]; static bool g_have[40];
struct Acc { double n = 0, pos = 0, n50 = 0, n90 = 0, n95 = 0, n99 = 0, low = 0, kept = 0; void add(const Acc & o) { n += o.n; pos += o.pos; n50 += o.n50; n90 += o.n90; n95 += o.n95; n99 += o.n99; low += o.low; kept += o.kept; } };
static Acc g_ex[3][40][256]; static long g_hist[3][3][513]; // hist of pos, n90, n99
static bool cb(ggml_tensor * t, bool ask, void *) {
    const bool G = !strncmp(t->name, "ffn_moe_gate-", 13), U = !strncmp(t->name, "ffn_moe_up-", 11), K = !strncmp(t->name, "ffn_moe_topk-", 13);
    if (!G && !U && !K) return !ask;
    if (ask) return g_mode != OFF;
    if (g_mode == OFF) return true;
    const int il = atoi(strrchr(t->name, '-') + 1); if (il >= 40) return true;
    if (K) { std::vector<char> r(ggml_nbytes(t)); ggml_backend_tensor_get(t, r.data(), 0, r.size()); GGML_ASSERT(t->type == GGML_TYPE_I32 && t->ne[0] == 8); g_top[il].resize(8 * t->ne[1]); for (int i = 0; i < t->ne[1]; ++i) for (int k = 0; k < 8; ++k) g_top[il][i * 8 + k] = *(int32_t *) (r.data() + i * t->nb[1] + k * t->nb[0]); g_have[il] = false; return true; }
    GGML_ASSERT(ggml_is_contiguous(t) && t->type == GGML_TYPE_F32 && t->ne[0] == 512);
    std::vector<float> v(ggml_nelements(t)); ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
    if (!g_have[il]) { g_buf[il].swap(v); g_have[il] = true; return true; } // first of the pair (gate, up)
    std::vector<float> & w = g_buf[il]; const float * g = G ? v.data() : w.data(); const float * u = G ? w.data() : v.data(); g_have[il] = false;
    const int S = v.size() / 512; GGML_ASSERT((int) g_top[il].size() == S && w.size() == v.size());
    std::vector<std::vector<Acc>> A(NT, std::vector<Acc>(256)); std::vector<std::vector<long>> H(NT, std::vector<long>(3 * 513, 0)); std::vector<std::thread> th;
    std::vector<char> off(v.size(), 0);
    for (int k = 0; k < NT; ++k) th.emplace_back([&, k] {
        std::vector<std::pair<float, int>> c(512);
        for (int s = k; s < S; s += NT) {
            const int e = g_top[il][s]; const float * nn = &g_norm[il][e * 512]; const float * gs = g + size_t(s) * 512, * us = u + size_t(s) * 512; double tot = 0; Acc a; a.n = 1;
            for (int j = 0; j < 512; ++j) { const float x = gs[j] / (1 + std::exp(-gs[j])) * us[j] * nn[j]; c[j] = {x * x, j}; tot += x * x; a.pos += gs[j] > 0; }
            std::sort(c.begin(), c.end(), [](auto & x, auto & y) { return x.first > y.first; });
            double r = 0; int m = 0; for (int j = 0; j < 512; ++j) { r += c[j].first; if (!a.n50 && r >= .5 * tot) a.n50 = j + 1; if (!a.n90 && r >= .9 * tot) a.n90 = j + 1; if (!a.n95 && r >= .95 * tot) a.n95 = j + 1; if (!a.n99 && r >= .99 * tot) a.n99 = j + 1; if (!m && r >= g_share * tot) m = j + 1; a.low += c[j].first < 1e-4f * c[0].first; }
            if (!m) m = 512;
            if (g_mode == KEEP) { for (int j = m; j < 512; ++j) off[size_t(s) * 512 + c[j].second] = 1; a.kept = m; }
            else if (g_mode == TOPG || g_mode == TOPU) { for (int j = 0; j < 512; ++j) c[j] = {std::fabs(g_mode == TOPG ? gs[j] / (1 + std::exp(-gs[j])) : us[j]), j}; std::nth_element(c.begin(), c.begin() + g_k, c.end(), [](auto & x, auto & y) { return x.first > y.first; }); for (int j = g_k; j < 512; ++j) off[size_t(s) * 512 + c[j].second] = 1; a.kept = g_k; }
            else if (g_mode == POS) { for (int j = 0; j < 512; ++j) off[size_t(s) * 512 + j] = gs[j] <= 0; a.kept = a.pos; } else a.kept = 512;
            A[k][e].add(a); H[k][int(a.pos)]++; H[k][513 + int(a.n90)]++; H[k][1026 + int(a.n99)]++;
        }
    });
    for (auto & x : th) x.join();
    for (int k = 0; k < NT; ++k) { for (int e = 0; e < 256; ++e) g_ex[g_lang][il][e].add(A[k][e]); for (int i = 0; i < 3 * 513; ++i) g_hist[g_lang][i / 513][i % 513] += H[k][i]; }
    if (g_mode != STATS) { for (size_t i = 0; i < v.size(); ++i) if (off[i]) v[i] = 0; ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t)); } // silu(0)=0 and x*0=0, so zeroing either factor removes the neuron
    return true;
}
static std::vector<int32_t> rd(const std::string & p) { std::ifstream f(p, std::ios::binary | std::ios::ate); GGML_ASSERT(f); std::vector<int32_t> v(f.tellg() / 4); f.seekg(0); f.read((char *) v.data(), v.size() * 4); return v; }
static double chunk(llama_context * c, const int32_t * t, int nv, bool score) {
    llama_memory_clear(llama_get_memory(c), true);
    llama_batch b = llama_batch_init(512, 0, 1);
    for (int i = 0; i < 512; ++i) { b.token[i] = t[i]; b.pos[i] = i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = score && i < 511; }
    if (!score) b.logits[511] = 1;
    b.n_tokens = 512; if (llama_decode(c, b)) { fprintf(stderr, "decode failed\n"); exit(1); }
    double nll = 0;
    if (score) {
        const int T = std::max(1u, std::thread::hardware_concurrency() / 2); std::vector<double> r(T, 0); std::vector<std::thread> th; const float * L = llama_get_logits(c);
        for (int k = 0; k < T; ++k) th.emplace_back([&, k] { for (int i = k; i < 511; i += T) { const float * l = L + size_t(i) * nv; float m = *std::max_element(l, l + nv); double s = 0; for (int j = 0; j < nv; ++j) s += std::exp(double(l[j] - m)); r[k] += std::log(s) + m - l[t[i + 1]]; } });
        for (auto & x : th) x.join();
        for (double x : r) nll += x;
    }
    llama_batch_free(b); return nll;
}
int main(int argc, char ** argv) {
    ggml_backend_load_all(); llama_backend_init(); memset(submoe_tau, 0, sizeof submoe_tau);
    auto mp = llama_model_default_params(); mp.n_gpu_layers = 99; llama_model * m = llama_model_load_from_file(argv[1], mp); if (!m) return 1;
    const std::string D = argv[3]; const int nv = llama_vocab_n_tokens(llama_model_get_vocab(m)); FILE * out = fopen(argv[2], "a"); const int lim = getenv("LIMIT") ? atoi(getenv("LIMIT")) : 1000;
    for (auto & kv : llama_internal_get_tensor_map(m)) { int l; if (kv.first.find("ffn_down_exps.weight") == std::string::npos || sscanf(kv.first.c_str(), "blk.%d.", &l) != 1 || l >= 40) continue;
        ggml_tensor * t = kv.second; GGML_ASSERT(t->ne[0] == 512 && t->ne[1] == 2048 && t->ne[2] == 256); std::vector<char> raw(ggml_nbytes(t)); ggml_backend_tensor_get(t, raw.data(), 0, raw.size()); g_norm[l].assign(256 * 512, 0); std::vector<std::thread> th;
        for (int k = 0; k < NT; ++k) th.emplace_back([&, k] { std::vector<float> r(512); for (int e = k; e < 256; e += NT) { float * n = &g_norm[l][e * 512]; for (int i = 0; i < 2048; ++i) { ggml_get_type_traits(t->type)->to_float(raw.data() + e * t->nb[2] + i * t->nb[1], r.data(), 512); for (int j = 0; j < 512; ++j) n[j] += r[j] * r[j]; } for (int j = 0; j < 512; ++j) n[j] = std::sqrt(n[j]); } });
        for (auto & x : th) x.join(); }
    for (int l = 0; l < 40; ++l) GGML_ASSERT(!g_norm[l].empty());
    for (int a = 4; a < argc; ++a) {
        const std::string r = argv[a]; g_mode = r == "stats" ? STATS : r == "pos" ? POS : r.rfind("gate:", 0) == 0 ? TOPG : r.rfind("up:", 0) == 0 ? TOPU : KEEP; if (g_mode >= TOPG) g_k = atoi(r.c_str() + r.find(':') + 1); g_share = g_mode == KEEP ? atof(r.c_str() + 5) : 1; memset((void *) g_ex, 0, sizeof g_ex); memset(g_hist, 0, sizeof g_hist);
        for (auto & x : g_ex) for (auto & y : x) for (auto & z : y) z = Acc();
        auto p = llama_context_default_params(); p.n_ctx = p.n_batch = p.n_ubatch = 512; p.n_seq_max = 1; p.cb_eval = cb; p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED; p.n_threads = p.n_threads_batch = 16; llama_context * c = llama_init_from_model(m, p);
        const auto t0 = std::chrono::steady_clock::now(); fprintf(out, "{\"run\":\"%s\"", r.c_str()); const char * LG[3] = {"en", "py", "th"};
        for (g_lang = 0; g_lang < 3; ++g_lang) { auto t = rd(D + "/" + LG[g_lang] + ".bin"); const int n = std::min<int>(t.size() / 512, lim); double tot = 0; std::string arr; for (int k = 0; k < n; ++k) { const double x = chunk(c, &t[k * 512], nv, true); tot += x; char z[32]; snprintf(z, 32, "%s%.4f", k ? "," : "", x); arr += z; }
            Acc s; for (auto & y : g_ex[g_lang]) for (auto & z : y) s.add(z); const double ppl = std::exp(tot / (n * 511.0));
            fprintf(out, ",\"%s\":{\"ppl\":%.4f,\"calls\":%.0f,\"kept\":%.2f,\"pos\":%.2f,\"n50\":%.2f,\"n90\":%.2f,\"n95\":%.2f,\"n99\":%.2f,\"below1pct\":%.2f,\"nll\":[%s]", LG[g_lang], ppl, s.n, s.kept / s.n, s.pos / s.n, s.n50 / s.n, s.n90 / s.n, s.n95 / s.n, s.n99 / s.n, s.low / s.n, arr.c_str());
            if (g_mode == STATS) { fprintf(out, ",\"experts\":["); for (int l = 0; l < 40; ++l) for (int e = 0; e < 256; ++e) { const Acc & z = g_ex[g_lang][l][e]; fprintf(out, "%s[%d,%d,%.0f,%.1f,%.1f,%.1f,%.1f]", l + e ? "," : "", l, e, z.n, z.n ? z.pos / z.n : 0, z.n ? z.n90 / z.n : 0, z.n ? z.n95 / z.n : 0, z.n ? z.n99 / z.n : 0); } fprintf(out, "],\"hist\":["); for (int h = 0; h < 3; ++h) { fprintf(out, "%s[", h ? "," : ""); for (int i = 0; i < 513; ++i) fprintf(out, "%s%ld", i ? "," : "", g_hist[g_lang][h][i]); fprintf(out, "]"); } fprintf(out, "]"); }
            fprintf(out, "}"); printf("%s %s ppl %.3f kept %.1f/512 | gate>0 %.1f | neurons for 50/90/95/99%%: %.1f %.1f %.1f %.1f\n", r.c_str(), LG[g_lang], ppl, s.kept / s.n, s.pos / s.n, s.n50 / s.n, s.n90 / s.n, s.n95 / s.n, s.n99 / s.n); fflush(stdout); }
        fprintf(out, "}\n"); fflush(out); printf("%s %.0fs\n", r.c_str(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()); fflush(stdout); llama_free(c);
    }
}
