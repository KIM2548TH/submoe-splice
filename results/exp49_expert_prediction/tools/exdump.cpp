// exdump MODEL OUTDIR TOKDIR : which 8 experts every token uses in each of the 40 layers, plus a free guess for the next layers:
// the router of layer l+k applied to the router input of layer l (k = 0..4; k = 0 must reproduce the real choice, that is the self check).
// top_LANG.bin  u8 [chunk][layer][512][8]      pred_LANG.bin u8 [chunk][layer l][512][5][32], best first (layers past 39 are 0)
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <string>
#include <thread>
#include <vector>
#include <unistd.h>
const std::vector<std::pair<std::string, ggml_tensor *>> & llama_internal_get_tensor_map(const llama_model * model);
static const int NL = 40, NE = 256, D = 2048, S = 512, K = 5, P = 32; static std::vector<float> R[NL], H[NL]; static std::vector<uint8_t> T(NL * S * 8);
static bool cb(ggml_tensor * t, bool ask, void *) {
    const bool G = !strncmp(t->name, "ffn_moe_logits-", 15), O = !strncmp(t->name, "ffn_moe_topk-", 13);
    if (!G && !O) return !ask;
    if (ask) return true;
    const int il = atoi(strrchr(t->name, '-') + 1); if (il >= NL) return true;
    if (O) { std::vector<char> r(ggml_nbytes(t)); ggml_backend_tensor_get(t, r.data(), 0, r.size()); GGML_ASSERT(t->type == GGML_TYPE_I32 && t->ne[0] == 8 && t->ne[1] == S);
        for (int i = 0; i < S; ++i) for (int k = 0; k < 8; ++k) T[(il * S + i) * 8 + k] = *(int32_t *) (r.data() + i * t->nb[1] + k * t->nb[0]); return true; }
    ggml_tensor * x = t->src[1]; GGML_ASSERT(x && x->type == GGML_TYPE_F32 && x->ne[0] == D && x->ne[1] == S && ggml_is_contiguous(x));
    H[il].resize(size_t(D) * S); ggml_backend_tensor_get(x, H[il].data(), 0, ggml_nbytes(x)); return true;
}
int main(int argc, char ** argv) {
    ggml_backend_load_all(); llama_backend_init(); auto mp = llama_model_default_params(); mp.n_gpu_layers = 99; llama_model * m = llama_model_load_from_file(argv[1], mp); if (!m) return 1;
    for (auto & kv : llama_internal_get_tensor_map(m)) { int l; if (kv.first.find("ffn_gate_inp.weight") == std::string::npos || sscanf(kv.first.c_str(), "blk.%d.", &l) != 1 || l >= NL) continue;
        ggml_tensor * t = kv.second; GGML_ASSERT(t->ne[0] == D && t->ne[1] == NE); std::vector<char> raw(ggml_nbytes(t)); ggml_backend_tensor_get(t, raw.data(), 0, raw.size()); R[l].resize(size_t(D) * NE);
        if (t->type == GGML_TYPE_F32) memcpy(R[l].data(), raw.data(), raw.size()); else for (int e = 0; e < NE; ++e) ggml_get_type_traits(t->type)->to_float(raw.data() + e * t->nb[1], &R[l][size_t(e) * D], D); }
    for (auto & r : R) GGML_ASSERT(!r.empty());
    const int lim = getenv("LIMIT") ? atoi(getenv("LIMIT")) : 1000, NT = std::max(1u, std::thread::hardware_concurrency() / 2);
    auto p = llama_context_default_params(); p.n_ctx = p.n_batch = p.n_ubatch = S; p.n_seq_max = 1; p.cb_eval = cb; p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED; p.n_threads = p.n_threads_batch = NT; llama_context * c = llama_init_from_model(m, p); if (!c) return 2;
    for (const char * L : {"en", "py", "th"}) {
        std::ifstream f(std::string(argv[3]) + "/" + L + ".bin", std::ios::binary | std::ios::ate); GGML_ASSERT(f); std::vector<int32_t> v(f.tellg() / 4); f.seekg(0); f.read((char *) v.data(), v.size() * 4);
        const int n = std::min<int>(v.size() / S, lim); FILE * a = fopen((std::string(argv[2]) + "/top_" + L + ".bin").c_str(), "wb"), * b = fopen((std::string(argv[2]) + "/pred_" + L + ".bin").c_str(), "wb"); size_t ok = 0, all = 0;
        for (int q = 0; q < n; ++q) {
            llama_memory_clear(llama_get_memory(c), true); llama_batch B = llama_batch_init(S, 0, 1); for (int i = 0; i < S; ++i) { B.token[i] = v[q * S + i]; B.pos[i] = i; B.n_seq_id[i] = 1; B.seq_id[i][0] = 0; B.logits[i] = 1; } B.n_tokens = S; if (llama_decode(c, B)) return 3; llama_batch_free(B);
            std::vector<uint8_t> G(size_t(NL) * S * K * P, 0); std::vector<std::thread> th; std::vector<size_t> hit(NT, 0);
            for (int w = 0; w < NT; ++w) th.emplace_back([&, w] { std::vector<float> s(NE); std::vector<int> o(NE);
                for (int j = w; j < NL * S; j += NT) { const int l = j / S, i = j % S; const float * h = &H[l][size_t(i) * D];
                    for (int k = 0; k < K && l + k < NL; ++k) { for (int e = 0; e < NE; ++e) { const float * r = &R[l + k][size_t(e) * D]; float x = 0; for (int d = 0; d < D; ++d) x += r[d] * h[d]; s[e] = x; }
                        std::iota(o.begin(), o.end(), 0); std::partial_sort(o.begin(), o.begin() + P, o.end(), [&](int x, int y) { return s[x] > s[y]; }); for (int z = 0; z < P; ++z) G[(size_t(j) * K + k) * P + z] = o[z];
                        if (!k) for (int z = 0; z < 8; ++z) hit[w] += std::find(&T[j * 8], &T[j * 8] + 8, (uint8_t) o[z]) != &T[j * 8] + 8; } } });
            for (auto & x : th) x.join(); for (size_t x : hit) ok += x; all += size_t(NL) * S * 8; fwrite(T.data(), 1, T.size(), a); fwrite(G.data(), 1, G.size(), b); }
        fclose(a); fclose(b); printf("%s chunks %d self check %.3f%%\n", L, n, 100.0 * ok / all); fflush(stdout); }
    puts("ALLDONE"); fflush(stdout); _exit(0); // the driver crashes when the model is torn down at exit; everything is written by now
}
