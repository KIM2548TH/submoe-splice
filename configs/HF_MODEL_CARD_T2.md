---
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: quantized
pipeline_tag: text-generation
library_name: gguf
license: apache-2.0
tags:
  - gguf
  - moe
  - qwen4
  - mixed-precision
  - zero-requantize
  - submoe-splice
  - llama-cpp
---

# Qwen4-35B-A3B — SubMoE-T2 (15.12 GB Drop-In Spliced GGUF)

A **100% standard, drop-in `~3-bit` (`2.97 bpw` MoE / `15.12 GB` shard-1)** GGUF build of **[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)** created via **Zero-Requantize Whole-Tensor GGUF Splicing** from **[ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)** (`GSQ-RCO-IQ2_S` base + 25/80 sensitivity-selected MoE tensors upgraded bit-for-bit from `GSQ-RCO-Q4_K_S`, zero re-quantization, zero training).

- **Code, Benchmarks & Paper:** [github.com/KIM2548TH/submoe-splice](https://github.com/KIM2548TH/submoe-splice)
- **Exact 25-Tensor Recipe:** [`configs/qwen4_t2_25tensors.json`](https://github.com/KIM2548TH/submoe-splice/blob/main/configs/qwen4_t2_25tensors.json)
- **Attribution:** Built strictly from [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache 2.0) and [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) (Apache 2.0).

---

## Why Use `SubMoE-T2`? (Real End-to-End Official `llama.cpp b13526` Benchmarks)

- **Fits 100% in 16 GB VRAM (Tesla T4 / RTX 4060 Ti 16GB / RTX 5060 Ti 16GB):** `13,504 / 15,360 MiB` (`0` CPU MoE layers) — **`53.18 tok/s` decode (`+29.7%`)** and **`904.04 tok/s` prefill (`2.31×`)** vs `GSQ-RCO-Q4_K_S` (which OOMs at `18,510 MiB` and drops to `41.00 / 390.82 tok/s` under `-ncmoe 14`).
- **24 GB VRAM (`NVIDIA L4`):** **`71.52 tok/s` decode (`+18.6%` vs `Q4_K_S` `60.28`)**, **`2,222.6 tok/s` prefill (`+13.0%` vs `IQ2_S`)**, and lower official `llama-perplexity` on WikiText-2 (`7.3203` vs `7.3904` `IQ2_S`; `Q4_K_S = 7.0955`).
- **Strict `<= 4 GB` VRAM @ 128K Context (`-ncmoe 40 -ctk q4_0 -ctv q4_0 -c 131072`):** Uses **exactly `2,411 MiB` total VRAM** (same as `IQ2_S`, `-641 MiB` vs `Q4_K_S` `3,053 MiB`) with **`315.84 tok/s` prefill (`+54.9%` vs `Q4_K_S`)** and **`24.5–25.5 tok/s` end-to-end decode**.
- **Quality (57,344 real held-out PPL tokens + 1,885Q `lm-eval`):** Closes **33%–64%** of the `IQ2_S → Q4_K_S` gap with zero custom kernels (`EN 8.708` vs `IQ2_S 8.793`, `Thai 17.567` vs `18.108`), and up to **67% EN / 70% Thai** (`EN 8.623`, `Thai 17.520`, `74.31%` Macro) when paired with zero-permutation uniform 22% gate-skip (`SubMoE-T_SKIP` in `submoe_gguf_cuda`).

| Model (Official `llama.cpp b13526`) | Shard-1 Size | T4 16 GB `tg128` ↑ | L4 24 GB `tg128` ↑ | 4 GB @ 128K VRAM | Official `llama-perplexity` ↓ |
|---|---:|---:|---:|---:|---:|
| `GSQ-RCO-IQ2_S` | `13.39 GB` | fits (`11.8 GiB`) | `73.05 tok/s` | `2,411 MiB` | `7.3904 ± 0.181` |
| **`SubMoE-T2` (This Model)** | **`15.12 GB`** | **`53.18 tok/s` (0 spill)** | **`71.52 tok/s`** | **`2,411 MiB`** | **`7.3203 ± 0.179`** |
| `GSQ-RCO-Q4_K_S` | `20.92 GB` | `41.00 tok/s` (`-ncmoe 14`) | `60.28 tok/s` | `3,053 MiB` | `7.0955 ± 0.173` |

---

## How to Run in Stock `llama.cpp` (Unmodified)

`Qwen4-35B-A3B` GGUFs use a 2-shard layout where Shard 2 is the shared `ngram` table (kept on CPU/mmap, **0 MB VRAM**):

1. Download **`Qwen4-35B-A3B-SubMoE-T2-00001-of-00002.gguf`** (`15.12 GB`) from this repository.
2. Download **`ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf`** (`21.76 GB`, or `BF16`) from [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/tree/main/ngram) and place/symlink it next to Shard 1 as **`Qwen4-35B-A3B-SubMoE-T2-00002-of-00002.gguf`**.
3. Run directly with `llama.cpp` (`b13385+`):

```bash
# 16 GB or 24 GB GPU (100% VRAM resident, 0 CPU MoE layers!)
llama-server -m Qwen4-35B-A3B-SubMoE-T2-00001-of-00002.gguf \
  -ngl 99 -fa on -ctk q4_0 -ctv q4_0 -c 16384

# 4 GB Laptop GPU @ 128K Context (uses ~2,411 MiB VRAM; needs >=24 GB system RAM/mmap)
llama-server -m Qwen4-35B-A3B-SubMoE-T2-00001-of-00002.gguf \
  -ngl 99 -ncmoe 40 -fa on -ctk q4_0 -ctv q4_0 -c 131072
```

> **Note on Transparent Comparison:** `SubMoE-T2` (`15.12 GB`) sits in the `~3-bit` size bracket between `GSQ-RCO-IQ2_S` (`13.39 GB`) and `GSQ-RCO-Q4_K_S` (`20.92 GB`). Direct size-matched comparison against ISTA-DASLab's pre-optimized `Q2_K_XL` / `Q3_K_XXS` (`14.46 GB`) and `IQ3_XXS` (`15.54 GB`) builds is tracked as an open benchmark item in the repository.
