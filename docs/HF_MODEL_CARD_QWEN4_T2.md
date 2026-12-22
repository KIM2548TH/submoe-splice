---
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: quantized
license: apache-2.0
tags:
  - gguf
  - moe
  - llama-cpp
  - submoe-splice
  - qwen4
  - 4gb-vram
  - 16gb-vram
language:
  - en
  - th
  - multilingual
pipeline_tag: text-generation
---

# Qwen4-35B-A3B-SubMoE-T2 (GGUF — Drop-In ~3-bit Mixed-Precision Splice)

> **⚡ Two Ways to Run SubMoE-Splice (Important!):**
> | Mode | Where to Get It | Key Highlights |
> | :--- | :--- | :--- |
> | **Option 1 — Drop-In Today (`v2.6 SubMoE-T2.gguf`)** | **This Hugging Face repo** *(zero custom code, stock `llama.cpp` / Ollama / LM Studio)* | `15.12 GB` (`-27.7%` vs `Q4_K_S`) · Fits **100% on 16 GB T4 (`53.2 tok/s`, `+29.7%`)** · **4 GB @ 128K in `2,411 MiB`** · Closes `64%` Thai PPL gap |
> | **Option 2 — Full Breakthrough Engine (`v3.2 NF3-ALS` Dual-Skip + `llama.cpp` Skip Patch)** | **[GitHub: `KIM2548TH/submoe-splice`](https://github.com/KIM2548TH/submoe-splice)** *(CUDA kernel + 60-line `libggml-cpu.so` patch)* | **Beats `Q4_K_S` & `IQ2_S` from `B=1` (`1.26×`) to `B=32` (`1.63×`)** · **`2.42 eff bpw` (< `IQ2_S`!)** · **Rescues 124K Bilingual NIAH (`50% → 94.4%–100%`)** · **Matches `Q4_K_S` on 1,885Q `lm-eval` (`p=0.117`)** |

**Zero-training, zero-requantize bit-exact GGUF whole-tensor splice** built with [**SubMoE-Splice**](https://github.com/KIM2548TH/submoe-splice) ([Paper PDF](https://github.com/KIM2548TH/submoe-splice/releases/tag/v3.3-arxiv-ready)) from two official [ISTA-DASLab GSQ-RCO GGUFs](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF):
- **Base (55/80 MoE Gate/Up + all `W_down`):** `Qwen4-35B-A3B-GSQ-RCO-IQ2_S` (`2.50 bpw`)
- **Upgraded (25/80 sensitivity-selected MoE Gate/Up tensors via [`configs/qwen4_t2_25tensors.json`](https://github.com/KIM2548TH/submoe-splice/blob/main/configs/qwen4_t2_25tensors.json)):** `Qwen4-35B-A3B-GSQ-RCO-Q4_K_S` (`4.33 bpw`)
- **Resulting Shard-1 Size:** **`15.12 GB`** (`2.97 bpw` MoE — **`-5.80 GB` / `-27.7%` smaller than `Q4_K_S` `20.92 GB`**)
- **100% Standard GGUF v3:** Runs **unmodified** in stock `llama.cpp`, Ollama, LM Studio, and KoboldCpp!

---

## Verified End-to-End Benchmarks (Official Unmodified `llama.cpp b13526`)

| Hardware Tier | `GSQ-RCO-IQ2_S` (`13.39 GB`) | **`SubMoE-T2.gguf` (`15.12 GB`, THIS REPO)** | `GSQ-RCO-Q4_K_S` (`20.92 GB`) |
| :--- | :---: | :---: | :---: |
| **16 GB Tesla T4 (`tg128` / `pp512`)** | Fits (`11.8 GiB`) | **100% VRAM (`13,504 / 15,360 MiB`) · `53.18` / `904.0 tok/s` (`+29.7%` / `2.31×`)** | ❌ OOM (`18,510 MiB`) → `41.00` / `390.8` (`-ncmoe 14`) |
| **24 GB NVIDIA L4 (`tg128` / `pp512`)** | `73.05` / `1,966.7 tok/s` | **`71.52` (`+18.6%` vs Q4) / `2,222.6 tok/s` (`+13.0%` vs IQ2)** | `60.28` / `2,265.1 tok/s` |
| **4 GB VRAM @ 128K (`-ncmoe 40 -ctk q4_0 -ctv q4_0`)** | `2,411 MiB` | **`2,411 MiB` (`-641 MiB` vs Q4) · `315.8 tok/s` prefill (`+54.9%`) · `24.5–25.5 tok/s`** | `3,053 MiB` · `203.9 tok/s` prefill |
| **Official `llama-perplexity` (WikiText-2, 48 chunks) ↓** | `7.3904` | **`7.3203`** | `7.0955` |
| **57K Held-Out PPL (EN / Py / Thai) ↓** | `8.793 / 2.167 / 18.108` | **`8.708 / 2.164 / 17.567`** *(closes `+64%` Thai gap!)* | `8.538 / 2.157 / 17.267` |

*(Optional: enable uniform 22% live SwiGLU Gate-Skip with our 60-line drop-in [`llama.cpp` `libggml-cpu.so` patch](https://github.com/KIM2548TH/submoe-splice/blob/main/patches/llama_cpp_b13385_submoe_skip.patch) (`SUBMOE_SKIP_TAU=0.10`) or single-path CUDA `v3.2 NF3-ALS` engine for `1.26×–1.63×` speedup across `B=1..32` and `94.4%–100.0%` 124K bilingual NIAH!)*

---

## Quickstart Commands (`llama.cpp`)

> **Recommended Runtime Settings Cheat-Sheet:**
> - **Built-in MTP Speculative Decoding (4 GB VRAM CPU-offload `-cmoe`):** **ALWAYS lock `--spec-draft-n-max 1` with `-ctkd q4_0 -ctvd q4_0`!** Default `n_max=3` OOMs FP16 draft KV on 4 GB GPUs and slows decode by **`-24.5%` to `-36.5%`** due to unique CPU-expert blowup; `n_max=1` delivers up to **`+35%–66%` lossless Code speedup (`24.35 tok/s`)**. *(On 16 GB+ 100% GPU-resident setups, default MTP `n_max=3` is fine.)*
> - **Optional Live SwiGLU Gate-Skip (`SUBMOE_SKIP_TAU`):** Use **`SUBMOE_SKIP_TAU=0.10`** (**`~22%` row-skip**, statistically lossless `llama-perplexity` `7.0322` vs `7.0444`, `+10%–21%` prefill speedup). **Do not exceed `0.14`** on 2-bit layers to avoid Thai/multilingual drift. Requires applying our 60-line drop-in `libggml-cpu.so` patch (see below).
> - **Want `v3.2 NF3-ALS` Column-Major Dual-Skip (`1.26×–1.63×` GPU `B=1..32`, `94.4%–100%` 124K NIAH)?** Stock `llama.cpp` does not read Column-Major `NF3` yet; run our single-path CUDA engine in [`KIM2548TH/submoe-splice`](https://github.com/KIM2548TH/submoe-splice) (`src/submoe/cuda_gguf_kernel.py`).

### 1. 16 GB GPU (Tesla T4 / RTX 4060 Ti 16 GB / RTX 4080) — 100% VRAM, 0 CPU Spill
```bash
llama-server \
  -hf kim2548TH/Qwen4-35B-A3B-SubMoE-T2-GGUF \
  -ngl 99 -fa on -ctk q4_0 -ctv q4_0 -c 32768 --port 8080
```

### 2. 4 GB VRAM Laptop @ 128K Context (**Recommended: MTP `n_max=1`!**)
```bash
llama-server \
  -hf kim2548TH/Qwen4-35B-A3B-SubMoE-T2-GGUF \
  -ngl 99 -cmoe -lzm auto -fa on \
  -ctk q4_0 -ctv q4_0 -ctkd q4_0 -ctvd q4_0 \
  --spec-draft-n-max 1 -c 131072 --port 8080
```
*(Requires >=24–32 GB host RAM to avoid SSD swap; uses `2,411–3,467 MiB` VRAM total.)*

### 3. 24 GB GPU (RTX 3090 / 4090 / L4) — Full 128K in VRAM
```bash
llama-server \
  -hf kim2548TH/Qwen4-35B-A3B-SubMoE-T2-GGUF \
  -ngl 99 -fa on -ctk q4_0 -ctv q4_0 -c 131072 --port 8080
```

### 4. Optional: Enable Live 22% Dynamic SwiGLU Gate-Skip in `llama.cpp` (`SUBMOE_SKIP_TAU=0.10`)
```bash
# Apply the 60-line drop-in CPU backend patch to llama.cpp and rebuild libggml-cpu:
git apply /path/to/submoe-splice/patches/llama_cpp_b13385_submoe_skip.patch
cmake --build build --target ggml-cpu -j$(nproc)

# Run with lossless 22% dynamic row-skip (recommended tau = 0.10; safe range 0.06–0.10):
SUBMOE_SKIP_TAU=0.10 llama-server \
  -hf kim2548TH/Qwen4-35B-A3B-SubMoE-T2-GGUF \
  -ngl 99 -cmoe -lzm auto -fa on \
  -ctk q4_0 -ctv q4_0 -ctkd q4_0 -ctvd q4_0 \
  --spec-draft-n-max 1 -c 131072 --port 8080
```

---

## Credits & License
- **Base Model:** [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0)
- **Donor Quantized GGUFs:** [`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)
- **Splicing Tool & Paper:** [`KIM2548TH/submoe-splice`](https://github.com/KIM2548TH/submoe-splice)
