#include "llama-engram.h"
#include "llama-impl.h"
#include "llama-model.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <thread>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if defined(_MSC_VER)
#define LLAMA_ENGRAM_RESTRICT __restrict
#else
#define LLAMA_ENGRAM_RESTRICT __restrict__
#endif

llama_engram::~llama_engram() {
    sites.clear();
#ifdef _WIN32
    if (mmap_addr) {
        UnmapViewOfFile(mmap_addr);
        mmap_addr = nullptr;
    }
    if (win_map_handle) {
        CloseHandle(static_cast<HANDLE>(win_map_handle));
        win_map_handle = nullptr;
    }
    if (win_file_handle && win_file_handle != INVALID_HANDLE_VALUE) {
        CloseHandle(static_cast<HANDLE>(win_file_handle));
        win_file_handle = nullptr;
    }
#else
    if (mmap_addr && mmap_addr != MAP_FAILED) {
        munmap(mmap_addr, mmap_size);
        mmap_addr = nullptr;
    }
    if (fd >= 0) {
        close(fd);
        fd = -1;
    }
#endif
}

int llama_engram::find_site(int layer_idx) const {
    for (uint32_t si = 0; si < n_sites; ++si) {
        if (sites[si].layer_idx == layer_idx && sites[si].active()) {
            return (int) si;
        }
    }
    return -1;
}

static void apply_layer_scales_spec(std::vector<llama_engram_site> & sites, const char * spec) {
    if (!spec || !spec[0]) {
        return;
    }
    std::string s(spec);
    size_t pos = 0;
    while (pos < s.size()) {
        size_t comma = s.find(',', pos);
        std::string tok = (comma == std::string::npos) ? s.substr(pos) : s.substr(pos, comma - pos);
        pos = (comma == std::string::npos) ? s.size() : comma + 1;
        size_t colon = tok.find(':');
        if (colon == std::string::npos) {
            throw std::runtime_error(format("llama_engram: invalid --engram-layer-scales token '%s' (expected 'layer:scale')", tok.c_str()));
        }
        std::string lhs = tok.substr(0, colon);
        float val = std::stof(tok.substr(colon + 1));
        if (lhs == "*") {
            for (auto & site : sites) {
                site.scale = val;
            }
        } else {
            int32_t li = std::stoi(lhs);
            bool matched = false;
            for (auto & site : sites) {
                if (site.layer_idx == li) {
                    site.scale = val;
                    matched = true;
                }
            }
            if (!matched) {
                LLAMA_LOG_WARN("llama_engram: --engram-layer-scales layer %d not present in sidecar\n", li);
            }
        }
    }
}

std::unique_ptr<llama_engram> llama_engram::load(const char * fpath, const llama_model & model, const char * layer_scales_spec, float gate_threshold) {
    if (gate_threshold < 0.0f || gate_threshold >= 1.0f) {
        throw std::runtime_error(format("llama_engram: --engram-gate-threshold=%.4f must be in [0.0, 1.0)", gate_threshold));
    }
    auto eng = std::make_unique<llama_engram>();
    eng->path = fpath;

#ifdef _WIN32
    HANDLE hFile = INVALID_HANDLE_VALUE;
    int wlen = MultiByteToWideChar(CP_UTF8, 0, fpath, -1, nullptr, 0);
    if (wlen > 0) {
        std::wstring wpath(static_cast<size_t>(wlen), L'\0');
        MultiByteToWideChar(CP_UTF8, 0, fpath, -1, wpath.data(), wlen);
        hFile = CreateFileW(
            wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    } else {
        hFile = CreateFileA(
            fpath, GENERIC_READ, FILE_SHARE_READ, nullptr,
            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    }
    if (hFile == INVALID_HANDLE_VALUE) {
        throw std::runtime_error(format("llama_engram: failed to open '%s'", fpath));
    }
    eng->win_file_handle = hFile;
    LARGE_INTEGER fsz;
    if (!GetFileSizeEx(hFile, &fsz) || fsz.QuadPart < 108) {
        throw std::runtime_error(format("llama_engram: invalid file size for '%s'", fpath));
    }
    eng->mmap_size = static_cast<size_t>(fsz.QuadPart);
    HANDLE hMap = CreateFileMappingA(hFile, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!hMap) {
        throw std::runtime_error(format("llama_engram: CreateFileMapping failed for '%s'", fpath));
    }
    eng->win_map_handle = hMap;
    eng->mmap_addr = MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
    if (!eng->mmap_addr) {
        throw std::runtime_error(format("llama_engram: MapViewOfFile failed for '%s'", fpath));
    }
#else
    eng->fd = open(fpath, O_RDONLY);
    if (eng->fd < 0) {
        throw std::runtime_error(format("llama_engram: failed to open '%s'", fpath));
    }
    struct stat st;
    if (fstat(eng->fd, &st) != 0 || st.st_size < 108) {
        throw std::runtime_error(format("llama_engram: invalid file size for '%s'", fpath));
    }
    eng->mmap_size = (size_t) st.st_size;
    eng->mmap_addr = mmap(nullptr, eng->mmap_size, PROT_READ, MAP_PRIVATE, eng->fd, 0);
    if (eng->mmap_addr == MAP_FAILED) {
        eng->mmap_addr = nullptr;
        throw std::runtime_error(format("llama_engram: mmap failed for '%s'", fpath));
    }
#endif

    const uint8_t * base = static_cast<const uint8_t *>(eng->mmap_addr);
    const uint8_t * ptr  = base;
    const uint8_t * end  = base + eng->mmap_size;

    auto read_bytes = [&](void * dst, size_t n) {
        if ((size_t)(end - ptr) < n) {
            throw std::runtime_error("llama_engram: unexpected EOF while parsing header/site");
        }
        std::memcpy(dst, ptr, n);
        ptr += n;
    };

    char magic[8];
    read_bytes(magic, 8);
    if (std::memcmp(magic, "S1ENGR01", 8) != 0) {
        throw std::runtime_error(format("llama_engram: bad magic in '%s' (expected S1ENGR01)", fpath));
    }

    int32_t site_ids[MAX_SITES] = {-1};
    read_bytes(&eng->n_sites,         sizeof(uint32_t));
    read_bytes(&eng->n_orders,        sizeof(uint32_t));
    read_bytes(&eng->num_buckets,     sizeof(uint32_t));
    read_bytes(&eng->head_dim,        sizeof(uint32_t));
    read_bytes(&eng->emb_dim,         sizeof(uint32_t));
    read_bytes(&eng->q_dim,           sizeof(uint32_t));
    read_bytes(&eng->hidden_size,     sizeof(uint32_t));
    read_bytes(&eng->max_delta_ratio, sizeof(float));
    read_bytes(site_ids,              sizeof(site_ids));
    read_bytes(eng->orders,           sizeof(eng->orders));
    read_bytes(&eng->n_mults,         sizeof(uint32_t));

    if (eng->n_sites == 0 || eng->n_sites > MAX_SITES || eng->n_orders == 0 || eng->n_orders > MAX_ORDERS) {
        throw std::runtime_error(format("llama_engram: invalid n_sites=%u or n_orders=%u", eng->n_sites, eng->n_orders));
    }
    if ((int64_t) eng->hidden_size != model.hparams.n_embd) {
        throw std::runtime_error(format("llama_engram: hidden_size=%u != model n_embd=%d", eng->hidden_size, (int) model.hparams.n_embd));
    }

    eng->sites.resize(eng->n_sites);
    for (uint32_t si = 0; si < eng->n_sites; ++si) {
        eng->sites[si].layer_idx = site_ids[si];
        eng->sites[si].scale = 1.0f;
        eng->sites[si].gate_threshold = gate_threshold;
    }
    apply_layer_scales_spec(eng->sites, layer_scales_spec);

    size_t total_vram_bytes = 0;
    size_t active_mmap_bytes = 0;
    eng->n_active_sites = 0;

    for (uint32_t si = 0; si < eng->n_sites; ++si) {
        auto & s = eng->sites[si];
        const size_t dense_floats =
            (size_t) eng->emb_dim +
            (size_t) eng->hidden_size +
            (size_t) eng->q_dim * eng->emb_dim +
            (size_t) eng->q_dim * eng->hidden_size +
            (size_t) eng->q_dim +
            (size_t) eng->q_dim +
            (size_t) eng->hidden_size * eng->emb_dim;
        const size_t occ_bytes = (size_t) eng->n_orders * eng->num_buckets;
        const size_t tbl_bytes = (size_t) eng->num_buckets * eng->head_dim * sizeof(uint16_t);
        const size_t site_total_bytes = sizeof(s.mults) + dense_floats * sizeof(float) + occ_bytes + (size_t) eng->n_orders * tbl_bytes;

        if (!s.active()) {
            // Disabled site (scale == 0): advance pointer WITHOUT touching mmap pages or allocating VRAM!
            if ((size_t)(end - ptr) < site_total_bytes) {
                throw std::runtime_error("llama_engram: unexpected EOF while skipping disabled site");
            }
            ptr += site_total_bytes;
            continue;
        }

        eng->n_active_sites++;
        active_mmap_bytes += site_total_bytes;

        read_bytes(s.mults, sizeof(s.mults));

        // Copy CPU-side dense weights (e_norm, k_proj, k_norm, out_proj) and stage GPU weights (h_norm, q_proj, q_norm)
        s.e_norm.resize(eng->emb_dim);
        read_bytes(s.e_norm.data(), s.e_norm.size() * sizeof(float));

        std::vector<float> h_norm_host(eng->hidden_size);
        read_bytes(h_norm_host.data(), h_norm_host.size() * sizeof(float));

        s.k_proj.resize((size_t) eng->q_dim * eng->emb_dim);
        read_bytes(s.k_proj.data(), s.k_proj.size() * sizeof(float));

        std::vector<float> q_proj_host((size_t) eng->q_dim * eng->hidden_size);
        read_bytes(q_proj_host.data(), q_proj_host.size() * sizeof(float));

        std::vector<float> q_norm_host(eng->q_dim);
        read_bytes(q_norm_host.data(), q_norm_host.size() * sizeof(float));

        s.k_norm.resize(eng->q_dim);
        read_bytes(s.k_norm.data(), s.k_norm.size() * sizeof(float));

        s.out_proj.resize((size_t) eng->hidden_size * eng->emb_dim);
        read_bytes(s.out_proj.data(), s.out_proj.size() * sizeof(float));

        // Zero-copy mmap pointers for occ_mask and FP16 tables (0 MB GPU VRAM!)
        if ((size_t)(end - ptr) < occ_bytes) {
            throw std::runtime_error("llama_engram: unexpected EOF at occ_mask");
        }
        s.occ_mask = ptr;
        ptr += occ_bytes;

        for (uint32_t oi = 0; oi < eng->n_orders; ++oi) {
            if ((size_t)(end - ptr) < tbl_bytes) {
                throw std::runtime_error("llama_engram: unexpected EOF at tables_fp16");
            }
            s.tables_fp16[oi] = reinterpret_cast<const uint16_t *>(ptr);
            ptr += tbl_bytes;
        }

        // Allocate tiny Q-gate tensors on the same backend buffer type as layer_idx
        ggml_backend_buffer_type_t buft = model.select_buft(s.layer_idx);
        struct ggml_init_params gparams = {
            /*.mem_size   =*/ ggml_tensor_overhead() * 8,
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        s.ctx_w.reset(ggml_init(gparams));
        if (!s.ctx_w) {
            throw std::runtime_error("llama_engram: ggml_init failed");
        }
        s.w_h_norm = ggml_new_tensor_1d(s.ctx_w.get(), GGML_TYPE_F32, eng->hidden_size);
        s.w_q_proj = ggml_new_tensor_2d(s.ctx_w.get(), GGML_TYPE_F32, eng->hidden_size, eng->q_dim);
        s.w_q_norm = ggml_new_tensor_1d(s.ctx_w.get(), GGML_TYPE_F32, eng->q_dim);
        ggml_format_name(s.w_h_norm, "engram.L%d.h_norm", s.layer_idx);
        ggml_format_name(s.w_q_proj, "engram.L%d.q_proj", s.layer_idx);
        ggml_format_name(s.w_q_norm, "engram.L%d.q_norm", s.layer_idx);

        s.buf_w.reset(ggml_backend_alloc_ctx_tensors_from_buft(s.ctx_w.get(), buft));
        if (!s.buf_w) {
            throw std::runtime_error("llama_engram: failed to allocate GPU buffer for Q-gate weights");
        }
        ggml_backend_buffer_set_usage(s.buf_w.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(s.w_h_norm, h_norm_host.data(), 0, h_norm_host.size() * sizeof(float));
        ggml_backend_tensor_set(s.w_q_proj, q_proj_host.data(), 0, q_proj_host.size() * sizeof(float));
        ggml_backend_tensor_set(s.w_q_norm, q_norm_host.data(), 0, q_norm_host.size() * sizeof(float));

        total_vram_bytes += ggml_backend_buffer_get_size(s.buf_w.get());
    }

    if (ptr != end) {
        LLAMA_LOG_WARN("%s: trailing %zu bytes in '%s'\n", __func__, (size_t)(end - ptr), fpath);
    }

    std::string sites_str;
    for (uint32_t si = 0; si < eng->n_sites; ++si) {
        if (si) sites_str += ",";
        sites_str += format("%d:%.2f", eng->sites[si].layer_idx, eng->sites[si].scale);
    }
    std::string ord_str;
    for (uint32_t oi = 0; oi < eng->n_orders; ++oi) {
        if (oi) ord_str += ",";
        ord_str += std::to_string(eng->orders[oi]);
    }
    LLAMA_LOG_INFO("llama_engram: loaded '%s' (active=%u/%u, scales=[%s], gate_tau=%.3f, active_mmap=%.3f GB / %.3f GB file, device Q-gate=%.2f MiB, 0.00 MiB table VRAM, orders=[%s], buckets=%u, max_ratio=%.3f)\n",
            fpath,
            eng->n_active_sites,
            eng->n_sites,
            sites_str.c_str(),
            gate_threshold,
            (double) active_mmap_bytes / 1e9,
            (double) eng->mmap_size / 1e9,
            (double) total_vram_bytes / (1024.0 * 1024.0),
            ord_str.c_str(),
            eng->num_buckets,
            eng->max_delta_ratio);

    return eng;
}

ggml_tensor * llama_engram::build_site(
        ggml_context * ctx0,
        ggml_cgraph  * gf,
        int            site_idx,
        ggml_tensor  * cur,
        ggml_tensor  * k_in,
        ggml_tensor  * v_in) const {
    const auto & s = sites[site_idx];

    ggml_tensor * hn    = ggml_mul(ctx0, ggml_rms_norm(ctx0, cur, 1e-6f), s.w_h_norm);
    ggml_tensor * q     = ggml_mul_mat(ctx0, s.w_q_proj, hn);
    q                   = ggml_mul(ctx0, ggml_rms_norm(ctx0, q, 1e-6f), s.w_q_norm);
    ggml_tensor * dot   = ggml_sum_rows(ctx0, ggml_mul(ctx0, q, k_in));
    ggml_tensor * gate  = ggml_sigmoid(ctx0, dot);
    if (s.gate_threshold > 0.0f && s.gate_threshold < 1.0f) {
        const float inv = 1.0f / (1.0f - s.gate_threshold);
        gate = ggml_relu(ctx0, ggml_scale_bias(ctx0, gate, inv, -s.gate_threshold * inv));
    }
    ggml_tensor * delta = ggml_mul(ctx0, v_in, gate);

    // Smooth norm clamp matching PyTorch:
    //   h_n = cur.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    //   d_n = delta.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    //   ratio = d_n / h_n
    //   delta = delta * ((R * tanh(ratio / R)) / ratio)
    ggml_tensor * h_n   = ggml_clamp(ctx0, ggml_sqrt(ctx0, ggml_sum_rows(ctx0, ggml_sqr(ctx0, cur))),   1e-6f, 1e30f);
    ggml_tensor * d_n   = ggml_clamp(ctx0, ggml_sqrt(ctx0, ggml_sum_rows(ctx0, ggml_sqr(ctx0, delta))), 1e-6f, 1e30f);
    ggml_tensor * ratio = ggml_div(ctx0, d_n, h_n);
    ggml_tensor * r_div = ggml_scale(ctx0, ratio, 1.0f / max_delta_ratio);
    ggml_tensor * sc    = ggml_div(ctx0, ggml_scale(ctx0, ggml_tanh(ctx0, r_div), max_delta_ratio), ratio);

    delta = ggml_mul(ctx0, delta, sc);
    if (s.scale != 1.0f) {
        delta = ggml_scale(ctx0, delta, s.scale);
    }
    cur   = ggml_add(ctx0, cur, delta);
    ggml_build_forward_expand(gf, cur);
    return cur;
}

static inline float dot_f32(const float * LLAMA_ENGRAM_RESTRICT a, const float * LLAMA_ENGRAM_RESTRICT b, int n) {
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    int i = 0;
    for (; i + 3 < n; i += 4) {
        sum0 += a[i + 0] * b[i + 0];
        sum1 += a[i + 1] * b[i + 1];
        sum2 += a[i + 2] * b[i + 2];
        sum3 += a[i + 3] * b[i + 3];
    }
    float sum = (sum0 + sum1) + (sum2 + sum3);
    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

void llm_graph_input_engram::set_input(const llama_ubatch * ubatch) {
    if (!engram || !ubatch || ubatch->n_tokens <= 0) {
        return;
    }

    const int64_t nt       = ubatch->n_tokens;
    const uint32_t n_sites = engram->n_sites;
    const uint32_t n_ord   = engram->n_orders;
    const uint32_t buckets = engram->num_buckets;
    const uint32_t hdim    = engram->head_dim;
    const uint32_t edim    = engram->emb_dim;
    const uint32_t qdim    = engram->q_dim;
    const uint32_t hidden  = engram->hidden_size;
    const float inv_sqrt_q = 1.0f / std::sqrt((float) qdim);

    int max_ord = 1;
    for (uint32_t oi = 0; oi < n_ord; ++oi) {
        max_ord = std::max(max_ord, (int) engram->orders[oi]);
    }

    std::lock_guard<std::mutex> lk(hist->mtx);

    const size_t total_k = (size_t) nt * qdim;
    const size_t total_v = (size_t) nt * hidden;
    hist->buf_k.resize((size_t) n_sites * total_k);
    hist->buf_v.resize((size_t) n_sites * total_v);

    // If no token IDs in this ubatch (e.g. embedding-only), zero-fill cleanly
    if (!ubatch->token || !ubatch->pos || !ubatch->seq_id || !ubatch->n_seq_id) {
        std::fill(hist->buf_k.begin(), hist->buf_k.end(), 0.0f);
        std::fill(hist->buf_v.begin(), hist->buf_v.end(), 0.0f);
        for (uint32_t si = 0; si < n_sites; ++si) {
            if (inp_k[si]) ggml_backend_tensor_set(inp_k[si], hist->buf_k.data() + si * total_k, 0, total_k * sizeof(float));
            if (inp_v[si]) ggml_backend_tensor_set(inp_v[si], hist->buf_v.data() + si * total_v, 0, total_v * sizeof(float));
        }
        return;
    }

    // Pass 1: Update per-(seq_id, pos) token history for ALL tokens in ubatch FIRST
    for (int64_t i = 0; i < nt; ++i) {
        const llama_pos   pos = ubatch->pos[i];
        const llama_token tok = ubatch->token[i];
        if (pos < 0) continue;
        const int32_t n_seq = ubatch->n_seq_id[i];
        for (int32_t s = 0; s < n_seq; ++s) {
            const llama_seq_id sid = ubatch->seq_id[i][s];
            auto & vec = hist->seq_tokens[sid];
            if ((size_t) pos >= vec.size()) {
                vec.resize((size_t) pos + 1, 0);
            }
            vec[(size_t) pos] = tok;
        }
    }

    // Gather n-gram token windows [nt, max_ord] once so worker threads read flat contiguous memory
    std::vector<int64_t> windows((size_t) nt * (size_t) max_ord, 0);
    for (int64_t i = 0; i < nt; ++i) {
        const llama_pos pos = ubatch->pos[i];
        int64_t * w = windows.data() + (size_t) i * (size_t) max_ord;
        w[0] = (int64_t) ubatch->token[i];
        if (pos > 0 && ubatch->n_seq_id[i] > 0) {
            const llama_seq_id sid = ubatch->seq_id[i][0];
            auto it = hist->seq_tokens.find(sid);
            if (it != hist->seq_tokens.end()) {
                const auto & vec = it->second;
                for (int j = 1; j < max_ord; ++j) {
                    if (pos >= j && (size_t)(pos - j) < vec.size()) {
                        w[j] = (int64_t) vec[(size_t)(pos - j)];
                    }
                }
            }
        }
    }

    auto compute_site_range = [&](uint32_t si, int64_t i0, int64_t i1) {
        const auto & site = engram->sites[si];
        float * out_k_base = hist->buf_k.data() + (size_t) si * total_k;
        float * out_v_base = hist->buf_v.data() + (size_t) si * total_v;

        std::vector<float> eng_vec(edim);
        std::vector<float> en_vec(edim);
        std::vector<float> k_raw(qdim);

        for (int64_t i = i0; i < i1; ++i) {
            const int64_t * w = windows.data() + (size_t) i * (size_t) max_ord;
            uint8_t occ_any = 0;

            for (uint32_t oi = 0; oi < n_ord; ++oi) {
                const int n = engram->orders[oi];
                uint64_t mixed = (uint64_t) w[0] * site.mults[0];
                for (int j = 1; j < n; ++j) {
                    mixed ^= ((uint64_t) w[j] * site.mults[j]);
                }
                const uint64_t idx = (mixed & 0x7FFFFFFFFFFFFFFFULL) % (uint64_t) buckets;
                const uint8_t  occ = site.occ_mask[(size_t) oi * buckets + idx];
                occ_any |= occ;

                float * dst = eng_vec.data() + (size_t) oi * hdim;
                if (occ) {
                    const uint16_t * src = site.tables_fp16[oi] + idx * (uint64_t) hdim;
                    for (uint32_t d = 0; d < hdim; ++d) {
                        dst[d] = ggml_fp16_to_fp32(src[d]);
                    }
                } else {
                    std::memset(dst, 0, hdim * sizeof(float));
                }
            }

            float * dst_k = out_k_base + (size_t) i * qdim;
            float * dst_v = out_v_base + (size_t) i * hidden;

            if (!occ_any) {
                std::memset(dst_k, 0, qdim * sizeof(float));
                std::memset(dst_v, 0, hidden * sizeof(float));
                continue;
            }

            // en = RMSNorm(eng, e_norm, 1e-6)
            float sum_sq = 0.0f;
            for (uint32_t d = 0; d < edim; ++d) {
                sum_sq += eng_vec[d] * eng_vec[d];
            }
            const float inv_rms_e = 1.0f / std::sqrt(sum_sq / (float) edim + 1e-6f);
            for (uint32_t d = 0; d < edim; ++d) {
                en_vec[d] = eng_vec[d] * inv_rms_e * site.e_norm[d];
            }

            // k = RMSNorm(k_proj @ en, k_norm, 1e-6) / sqrt(q_dim)
            float k_sq = 0.0f;
            for (uint32_t r = 0; r < qdim; ++r) {
                const float val = dot_f32(site.k_proj.data() + (size_t) r * edim, en_vec.data(), (int) edim);
                k_raw[r] = val;
                k_sq += val * val;
            }
            const float inv_rms_k = (1.0f / std::sqrt(k_sq / (float) qdim + 1e-6f)) * inv_sqrt_q;
            for (uint32_t r = 0; r < qdim; ++r) {
                dst_k[r] = k_raw[r] * inv_rms_k * site.k_norm[r];
            }

            // v = out_proj @ en (already masked by occ_any == 1)
            for (uint32_t r = 0; r < hidden; ++r) {
                dst_v[r] = dot_f32(site.out_proj.data() + (size_t) r * edim, en_vec.data(), (int) edim);
            }
        }
    };

    // Collect only active sites (skip disabled scale==0 sites completely!)
    std::vector<uint32_t> active_sites;
    active_sites.reserve(n_sites);
    for (uint32_t si = 0; si < n_sites; ++si) {
        if (engram->sites[si].active() && (inp_k[si] || inp_v[si])) {
            active_sites.push_back(si);
        }
    }
    if (active_sites.empty()) {
        return;
    }

    // Parallelize across active sites (and chunks on long prefill) using C++17 std::thread (no OpenMP dep!)
    const size_t n_act = active_sites.size();
    if (nt >= 32) {
        const unsigned n_threads = std::min<unsigned>(8, std::max<unsigned>((unsigned) n_act, 4u));
        const int64_t total_work = (int64_t) n_act * nt;
        std::vector<std::thread> threads;
        threads.reserve(n_threads);
        for (unsigned tid = 0; tid < n_threads; ++tid) {
            threads.emplace_back([&, tid]() {
                const int64_t w0 = (total_work * tid) / n_threads;
                const int64_t w1 = (total_work * (tid + 1)) / n_threads;
                int64_t cur = w0;
                while (cur < w1) {
                    const uint32_t si = active_sites[(size_t)(cur / nt)];
                    const int64_t i0  = cur % nt;
                    const int64_t rem = std::min(w1 - cur, nt - i0);
                    compute_site_range(si, i0, i0 + rem);
                    cur += rem;
                }
            });
        }
        for (auto & th : threads) th.join();
    } else if (nt >= 4 && n_act > 1) {
        std::vector<std::thread> threads;
        threads.reserve(n_act);
        for (uint32_t si : active_sites) {
            threads.emplace_back([&, si]() { compute_site_range(si, 0, nt); });
        }
        for (auto & th : threads) th.join();
    } else {
        for (uint32_t si : active_sites) {
            compute_site_range(si, 0, nt);
        }
    }

    for (uint32_t si : active_sites) {
        if (inp_k[si]) {
            ggml_backend_tensor_set(inp_k[si], hist->buf_k.data() + (size_t) si * total_k, 0, total_k * sizeof(float));
        }
        if (inp_v[si]) {
            ggml_backend_tensor_set(inp_v[si], hist->buf_v.data() + (size_t) si * total_v, 0, total_v * sizeof(float));
        }
    }
}
