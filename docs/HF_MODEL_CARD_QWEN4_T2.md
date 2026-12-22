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

### 1. 16 GB GPU (Tesla T4 / RTX 4060 Ti 16 GB / RTX 4080) — 100% VRAM, 0 CPU Spill
```bash
llama-server \
  -m Qwen4-35B-A3B-SubMoE-T2-00001-of-00002.gguf \
  -ngl 99 -fa on -ctk q4_0 -ctv q4_0 -c 32768 --port 8080
```

### 2. 4 GB VRAM Laptop @ 128K Context (with Lossless MTP `n_max=1`!)
```bash
llama-server \
  -m Qwen4-35B-A3B-SubMoE-T2-00001-of-00002.gguf \
  -ngl 99 -cmoe -lzm auto -fa on \
  -ctk q4_0 -ctv q4_0 -ctkd q4_0 -ctvd q4_0 \
  --spec-draft-n-max 1 -c 131072 --port 8080
```
*(Requires >=24–32 GB host RAM to avoid SSD swap; `-ctkd/-ctvd q4_0 --spec-draft-n-max 1` prevents 256 MiB FP16 draft KV OOM and boosts Code decode up to +35–66%!)*

### 3. 24 GB GPU (RTX 3090 / 4090 / L4) — Full 128K in VRAM
```bash
llama-server \
  -m Qwen4-35B-A3B-SubMoE-T2-00001-of-00002.gguf \
  -ngl 99 -fa on -ctk q4_0 -ctv q4_0 -c 131072 --port 8080
```

---

## Credits & License
- **Base Model:** [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0)
- **Donor Quantized GGUFs:** [`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)
- **Splicing Tool & Paper:** [`KIM2548TH/submoe-splice`](https://github.com/KIM2548TH/submoe-splice)
