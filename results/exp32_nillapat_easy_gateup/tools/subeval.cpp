// subeval MODEL OUT.jsonl TOKDIR LAZY RUN... ; RUN = name:quantile:override_dir_or_-
// PPL over the Exp 26b 57,344-token suite: 512-token chunks, no BOS, all 511 targets of each chunk scored.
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
static bool g_on = false; static bool g_count = false;
static std::vector<float> g_s[64]; static double g_sk = 0, g_tot = 0;
static bool cb(ggml_tensor * t, bool ask, void *) {
    if (strncmp(t->name, "ffn_moe_gate-", 13) != 0) return !ask;
    if (ask) return g_on;
    if (!g_on) return true;
    const int il = atoi(t->name + 13); if (il >= 40) return true;
    std::vector<float> v(ggml_nelements(t)); GGML_ASSERT(ggml_is_contiguous(t) && t->type == GGML_TYPE_F32);
    ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
    for (size_t i = 0; i < v.size(); i += g_count ? 1 : 4) {
        const float a = std::fabs(v[i] / (1.0f + std::exp(-v[i])));
        if (g_count) { g_sk += a < submoe_tau[il]; g_tot += 1; } else g_s[il].push_back(a);
    }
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
// LM=file.bin: score lm-eval requests (u32 nctx, u32 ncont, tokens); writes OUT_<run>.scores in request order
static void lmscore(llama_model * m, int nv, const std::string & in, const std::string & out, int nseq) {
    const int UB = getenv("UB") ? atoi(getenv("UB")) : 2048; auto v = rd(in); struct Q { const int32_t * t; int c, d; }; std::vector<Q> q; for (size_t i = 0; i < v.size();) { q.push_back({&v[i + 2], v[i], v[i + 1]}); i += 2 + v[i] + v[i + 1]; }
    const int lim = getenv("LMLIMIT") ? atoi(getenv("LMLIMIT")) : 0; if (lim) q.resize(std::min<size_t>(q.size(), lim));
    std::vector<int> o(q.size()); for (size_t i = 0; i < o.size(); ++i) o[i] = i;
    auto len = [&](int i) { return q[i].c + q[i].d - 1; };
    auto same = [&](int a, int b) { return q[a].c == q[b].c && q[a].d == q[b].d && !memcmp(q[a].t, q[b].t, 4 * len(a)); };
    std::sort(o.begin(), o.end(), [&](int a, int b) { if (len(a) != len(b)) return len(a) < len(b); int k = memcmp(q[a].t, q[b].t, 4 * len(a)); if (k) return k < 0; if (q[a].c != q[b].c) return q[a].c < q[b].c; return a < b; });
    auto p = llama_context_default_params(); p.n_ctx = std::max(4096, UB) * (UB < 2048 ? 1 : nseq); p.n_batch = p.n_ubatch = UB; p.n_seq_max = nseq; p.kv_unified = true; p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED; p.n_threads = p.n_threads_batch = std::max(1u, std::thread::hardware_concurrency() / 2);
    llama_context * c = llama_init_from_model(m, p); GGML_ASSERT(c); std::vector<double> lp(q.size()); std::vector<char> gr(q.size());
    llama_batch b = llama_batch_init(UB, 0, 1);
    for (size_t i = 0; i < o.size();) {
        std::vector<std::vector<int>> g; int n = 0; std::vector<int> first; b.n_tokens = 0; int no = 0;
        while (i < o.size() && ((!g.empty() && same(g.back()[0], o[i])) || ((int) g.size() < nseq && n + len(o[i]) <= UB))) {
            if (!g.empty() && same(g.back()[0], o[i])) { g.back().push_back(o[i++]); continue; }
            const Q & r = q[o[i]]; first.push_back(no);
            for (int k = 0; k < len(o[i]); ++k, ++n) { b.token[n] = r.t[k]; b.pos[n] = k; b.n_seq_id[n] = 1; b.seq_id[n][0] = g.size(); b.logits[n] = k >= r.c - 1; no += k >= r.c - 1; }
            g.push_back({o[i++]});
        }
        GGML_ASSERT(n > 0); b.n_tokens = n; llama_memory_clear(llama_get_memory(c), true); if (llama_decode(c, b)) { fprintf(stderr, "decode failed\n"); exit(1); }
        const float * L = llama_get_logits(c); std::vector<std::thread> th;
        for (size_t s = 0; s < g.size(); ++s) th.emplace_back([&, s] {
            const int d = q[g[s][0]].d;
            for (int k = 0; k < d; ++k) { const float * l = L + size_t(first[s] + k) * nv; const int am = std::max_element(l, l + nv) - l; double z = 0; for (int j = 0; j < nv; ++j) z += std::exp(double(l[j] - l[am])); for (int r : g[s]) { const int t = q[r].t[q[r].c + k]; if (!k) { lp[r] = 0; gr[r] = 1; } lp[r] += l[t] - l[am] - std::log(z); gr[r] &= t == am; } }
        });
        for (auto & x : th) x.join();
    }
    llama_batch_free(b); llama_free(c); FILE * f = fopen(out.c_str(), "w"); for (size_t i = 0; i < q.size(); ++i) fprintf(f, "%d %d %.6f %d\n", q[i].c, q[i].d, lp[i], gr[i]); fclose(f);
}
int main(int argc, char ** argv) {
    ggml_backend_load_all(); llama_backend_init();
    auto mp = llama_model_default_params(); mp.n_gpu_layers = 99; if (getenv("CMOE")) { static llama_model_tensor_buft_override o[2] = {{"_exps", ggml_backend_cpu_buffer_type()}, {nullptr, nullptr}}; mp.tensor_buft_overrides = o; }
    llama_model * m = llama_model_load_from_file(argv[1], mp); if (!m) return 1;
    const std::string D = argv[3]; const int nv = llama_vocab_n_tokens(llama_model_get_vocab(m)); FILE * out = fopen(argv[2], "a");
    const int lim = getenv("LIMIT") ? atoi(getenv("LIMIT")) : 1000;
    auto ctx = [&] { auto p = llama_context_default_params(); p.n_ctx = 512; p.n_batch = p.n_ubatch = 512; p.n_seq_max = 1; p.cb_eval = cb; p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED; p.n_threads = p.n_threads_batch = std::max(1u, std::thread::hardware_concurrency() / 2); return llama_init_from_model(m, p); };
    std::vector<float> q[64]; bool cal = false;
    for (int a = 5; a < argc; ++a) {
        std::string r = argv[a]; auto i = r.find(':'), j = r.rfind(':'); std::string name = r.substr(0, i), dir = r.substr(j + 1); const float f = std::stof(r.substr(i + 1, j - i - 1));
        const auto t0 = std::chrono::steady_clock::now(); int nset = 0;
        if (dir != "-") for (auto & kv : llama_internal_get_tensor_map(m)) {
            std::ifstream w(dir + "/" + kv.first + ".bin", std::ios::binary | std::ios::ate); if (!w) continue;
            std::vector<char> d(w.tellg()); w.seekg(0); w.read(d.data(), d.size()); GGML_ASSERT(d.size() == ggml_nbytes(kv.second)); ggml_backend_tensor_set(kv.second, d.data(), 0, d.size()); ++nset;
        }
        memset(submoe_tau, 0, sizeof submoe_tau);
        if (f > 0) {
            if (!cal) { // thresholds: quantiles of |silu(gate)| on 8 WikiText-2 validation chunks, unskipped
                llama_context * c = ctx(); auto t = rd(D + "/cal.bin"); g_on = true; g_count = false; for (int k = 0; k < std::min(8, lim); ++k) chunk(c, &t[k * 512], nv, false); g_on = false; llama_free(c); cal = true;
                for (int l = 0; l < 40; ++l) { std::sort(g_s[l].begin(), g_s[l].end()); if (g_s[l].empty()) { fprintf(stderr, "no gate samples at %d\n", l); return 1; } }
            }
            for (int l = 0; l < 40; ++l) submoe_tau[l] = g_s[l][size_t(f * g_s[l].size())];
        }
        if (getenv("LM")) { const auto l0 = std::chrono::steady_clock::now(); const std::string o = std::string(argv[2]) + "_" + name + ".scores"; lmscore(m, nv, getenv("LM"), o, getenv("NSEQ") ? atoi(getenv("NSEQ")) : 16); printf("%s lm-eval requests scored %.0fs\n", name.c_str(), std::chrono::duration<double>(std::chrono::steady_clock::now() - l0).count()); fflush(stdout); continue; }
        llama_context * c = ctx(); g_sk = g_tot = 0; std::string js = "{\"run\":\"" + name + "\",\"model\":\"" + argv[1] + "\",\"q\":" + std::to_string(f) + ",\"tensors_replaced\":" + std::to_string(nset);
        for (const char * s : {"en", "py", "th"}) {
            auto t = rd(D + "/" + s + ".bin"); const int n = std::min<int>(t.size() / 512, lim); double tot = 0; std::string arr;
            for (int k = 0; k < n; ++k) { g_on = f > 0 && k % 8 == 0; g_count = true; double v = chunk(c, &t[k * 512], nv, true); g_on = false; tot += v; char z[32]; snprintf(z, 32, "%s%.4f", k ? "," : "", v); arr += z; }
            js += std::string(",\"") + s + "\":" + std::to_string(std::exp(tot / (n * 511.0))) + ",\"" + s + "_nll\":[" + arr + "]"; printf("%s %s ppl %.3f (%d chunks)\n", name.c_str(), s, std::exp(tot / (n * 511.0)), n); fflush(stdout);
        }
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        js += ",\"skip_pct\":" + std::to_string(g_tot ? 100 * g_sk / g_tot : 0) + ",\"sec\":" + std::to_string(sec) + "}"; fprintf(out, "%s\n", js.c_str()); fflush(out); printf("%s skip %.2f%% %.0fs\n", name.c_str(), g_tot ? 100 * g_sk / g_tot : 0, sec); llama_free(c);
    }
}
