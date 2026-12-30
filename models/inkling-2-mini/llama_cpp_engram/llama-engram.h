#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "llama.h"
#include "llama-graph.h"

#include <cmath>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

struct llama_model;

struct llama_engram_site {
    int32_t  layer_idx      = -1;
    float    scale          = 1.0f;
    float    gate_threshold = 0.0f;
    uint64_t mults[8]  = {0};

    bool active() const { return std::fabs(scale) >= 1e-7f; }

    // Host copies of small dense CPU-side projections (~2.6 MB/site, L3-friendly & aligned)
    std::vector<float> e_norm;    // [emb_dim]
    std::vector<float> k_proj;    // [q_dim * emb_dim]
    std::vector<float> k_norm;    // [q_dim]
    std::vector<float> out_proj;  // [hidden_size * emb_dim]

    // Zero-copy mmap pointers into S1ENGR01 sidecar (0 MB GPU VRAM!)
    const uint8_t  * occ_mask = nullptr;        // [n_orders * num_buckets]
    const uint16_t * tables_fp16[8] = {nullptr}; // each [num_buckets * head_dim]

    // Tiny GPU-resident Q-gate weights (~2.37 MB/site)
    ggml_context_ptr        ctx_w;
    ggml_backend_buffer_ptr buf_w;
    ggml_tensor * w_h_norm = nullptr; // [hidden_size]
    ggml_tensor * w_q_proj = nullptr; // [hidden_size, q_dim]
    ggml_tensor * w_q_norm = nullptr; // [q_dim]
};

struct llama_engram {
    static constexpr int MAX_SITES  = 8;
    static constexpr int MAX_ORDERS = 8;

    std::string path;
#ifdef _WIN32
    void * win_file_handle = nullptr;
    void * win_map_handle  = nullptr;
#else
    int    fd        = -1;
#endif
    void * mmap_addr = nullptr;
    size_t mmap_size = 0;

    uint32_t n_sites         = 0;
    uint32_t n_active_sites  = 0;
    uint32_t n_orders        = 0;
    uint32_t num_buckets     = 0;
    uint32_t head_dim        = 0;
    uint32_t emb_dim         = 0;
    uint32_t q_dim           = 0;
    uint32_t hidden_size     = 0;
    uint32_t n_mults         = 0;
    float    max_delta_ratio = 0.15f;
    int32_t  orders[MAX_ORDERS] = {0};

    std::vector<llama_engram_site> sites;

    ~llama_engram();

    static std::unique_ptr<llama_engram> load(const char * fpath, const llama_model & model, const char * layer_scales_spec = nullptr, float gate_threshold = 0.0f);

    int find_site(int layer_idx) const;

    ggml_tensor * build_site(
            ggml_context * ctx0,
            ggml_cgraph  * gf,
            int            site_idx,
            ggml_tensor  * cur,
            ggml_tensor  * k_in,
            ggml_tensor  * v_in) const;
};

struct llama_engram_history {
    std::mutex mtx;
    std::unordered_map<llama_seq_id, std::vector<llama_token>> seq_tokens;

    // Reusable host staging buffers (avoid per-step malloc)
    std::vector<float> buf_k;
    std::vector<float> buf_v;

    void clear() {
        std::lock_guard<std::mutex> lk(mtx);
        seq_tokens.clear();
    }
};

class llm_graph_input_engram : public llm_graph_input_i {
public:
    llm_graph_input_engram(
            const llama_engram   * engram,
            llama_engram_history * hist,
            int64_t                n_tokens)
        : engram(engram), hist(hist), n_tokens(n_tokens) {}

    ~llm_graph_input_engram() override = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override {
        return params.ubatch.n_tokens == n_tokens && params.engram_hist == hist;
    }

    const llama_engram   * engram   = nullptr;
    llama_engram_history * hist     = nullptr;
    int64_t                n_tokens = 0;

    ggml_tensor * inp_k[llama_engram::MAX_SITES] = {nullptr};
    ggml_tensor * inp_v[llama_engram::MAX_SITES] = {nullptr};
};
