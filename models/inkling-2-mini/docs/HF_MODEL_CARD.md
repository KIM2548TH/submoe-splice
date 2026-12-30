---
license: apache-2.0
base_model: thinkingmachines/Inkling-2-Mini
tags:
  - gguf
  - moe
  - looped-transformer
  - submoe
  - engram
  - conditional-memory
  - router-kd
  - expert-pruning
  - agent
  - tool-calling
  - coding
  - thai
  - llama.cpp
language:
  - en
  - th
  - multilingual
pipeline_tag: text-generation
---

# SubMoE-Inkling v2 — 26.4B Looped-Transformer MoE in `7.16–7.98 GB` + Sparse-Gated RAM Engram (`4–8 GB` GPUs)

**Compact (`7.65 GB` Lite with `-18.75%` pruned experts + Looped Sigmoid-Router KD · `7.16 GB` UltraLite · `7.98 GB` Flagship) · Smart (v1 ties `20.92 GB Qwen4 Q4_K_S` at `91.87%`; v2 Sparse-Gated RAM Engram lifts ThaiExam `+6.0 pp` & hits `98.0%` Thai Agent) · Plug-and-Play (100% stock `llama.cpp`, Ollama, LM Studio for all `.gguf` files!).**

[![Interactive explorer: see what is inside the model and what runs on your card](https://raw.githubusercontent.com/KIM2548TH/submoe-explorer/main/assets/preview.webp)](https://kim2548th.github.io/submoe-explorer/?f=ink)

**[Open the interactive explorer](https://kim2548th.github.io/submoe-explorer/?f=ink)** · **[Paper v2 PDF](https://github.com/KIM2548TH/submoe-splice/blob/main/models/inkling-2-mini/paper/submoe_loop_engram.pdf)** · **[Audited Results & Negative Results](https://github.com/KIM2548TH/submoe-splice/blob/main/models/inkling-2-mini/results/README.md)**

---

## Run It in 1 Command

```bash
pip install -U git+https://github.com/KIM2548TH/submoe-splice

# 1) Default all-round 8 GB Flagship (7.98 GB, stock llama.cpp, auto-tunes 4–16 GB GPUs!)
submoe-serve --hf kim2548TH/SubMoE-Inkling-GGUF --ctx 16384 --auto-tune

# 2) New v2 Lite (7.65 GB, -18.75% pruned experts + Router KD, 7,413 MiB VRAM, stock llama.cpp!)
submoe-serve -m SubMoE-Inkling-v2-Lite-K104.gguf --ctx 16384 --auto-tune

# 3) Flagship + v2 Thai Knowledge RAM Engram (2.17 GB RAM, +10 MiB GPU VRAM, auto tau=0.25!)
submoe-serve -m SubMoE-Inkling-v1.gguf --engram-file SubMoE-Inkling-v2-memory.engram --ctx 16384 --reasoning-budget 768
```

You need [llama.cpp](https://github.com/ggml-org/llama.cpp/releases) `b13385` or newer for all `.gguf` models (on NVIDIA take the CUDA build). For optional `--engram-file` support, grab our prebuilt Linux Vulkan binary from [GitHub Releases](https://github.com/KIM2548TH/submoe-splice/releases) or apply our [minimal `b13385` patch](https://github.com/KIM2548TH/submoe-splice/tree/main/models/inkling-2-mini/llama_cpp_engram).

<details><summary>Direct llama-server commands (without submoe-serve)</summary>

```bash
# 8 GB GPU, 16K context, 100% GPU — SubMoE-Inkling-v2-Lite-K104.gguf leaves 779 MiB free!
llama-server -m SubMoE-Inkling-v2-Lite-K104.gguf \
  -ngl 99 -fit off -fa on -ctk q4_0 -ctv q4_0 -c 16384 -b 2048 -ub 256 -np 1 \
  --jinja --reasoning-format deepseek --reasoning-budget 768

# NVIDIA 8 GB, 64K (looped core stays on GPU, outer layers cached; for 124K use -c 126976 --moe-cache-mib 800)
llama-server -m SubMoE-Inkling-v1.gguf \
  -ngl 99 -fit off -fa on -ctk q4_0 -ctv q4_0 -c 65536 -b 2048 -ub 1024 -np 1 -t 8 \
  -ot "blk\.(0|1|2|3|4|5|18|19|20|21|22|23)\.ffn_.*_exps=CPU" -lm none --moe-cache-mib 1500 --moe-cache-cpu-share 0 \
  --jinja --reasoning-format deepseek --reasoning-budget 768

# Real 4 GB NVIDIA Laptop (RTX 3050 Ti, 16K: 31.4 t/s OFF · 30.5 t/s with v2 Engram!)
./llama-server -m SubMoE-Inkling-v1.gguf \
  --engram-file SubMoE-Inkling-v2-memory.engram --engram-gate-threshold 0.25 \
  -ngl 99 -fit off -fa on -ctk q4_0 -ctv q4_0 -c 16384 -b 1024 -ub 1024 -np 1 -t 6 \
  -cmoe --moe-cache-mib 1750 --moe-cache-cpu-share 0.90 \
  --jinja --reasoning-format deepseek --reasoning-budget 768
```

On laptops or desktops with an iGPU, always pass `-dev Vulkan0` (or the discrete device ID from `llama-server --list-devices`) to Vulkan builds so inference does not split onto the slow iGPU.
</details>

---

## Files in This Repository

| File | Size | VRAM (4K) | Stock `llama.cpp`? | What It Is |
|---|---:|---:|:---:|---|
| **`SubMoE-Inkling-v1.gguf`** | `7.98 GB` | `7,724 MiB` | ✅ Yes | **Default Standalone Flagship** (fine-tuned attention LoRA baked in; `91.87%` Full 1,255 Macro5) |
| **`SubMoE-Inkling-v2-memory.engram`** | `2.17 GB` *(RAM)* | `+10–13 MiB` | Patched `b13385` | **v2 Cross-Tokenizer Qwen4-FP8 RAM Engram** (`+6.0 pp` ThaiExam & `98.0%` Thai Agent with `--engram-gate-threshold 0.25`) |
| **`SubMoE-Inkling-v2-Lite-K104.gguf`** | `7.65 GB` | `7,413 MiB` | ✅ Yes | **v2 Compact Standalone** (`-18.75%` experts + 16-step Router KD; **`89.49%` Full 1,255**, `IFEval 80.59%`, `GSM8K 97.0%`, fits `32K` 100% on 8 GB & `+35%` faster `64K`!) |
| **`SubMoE-Inkling-v2-K108.gguf`** | `7.90 GB` | `7,649 MiB` | ✅ Yes | Full 1,505-verified 6-Pillar `ECRP` (`GSM8K 97.50%`, `th_16k 3.573` w/ Engram, `ThaiExam 73.6%`) |
| **`SubMoE-Inkling-v2-UltraLite-K96.gguf`** | `7.16 GB` | `6,941 MiB` | ✅ Yes | **v2 Ultra-Lite** (`-25%` experts + Router KD — fits **`64K` 100% in 8 GB VRAM**, `+54%` faster decode `74.6 t/s`!) |
| `SubMoE-Inkling-v1-memory.engram` | `2.17 GB` *(RAM)* | `+13 MiB` | Patched `b13385` | Legacy v1 scratch-trained memory (superseded by `v2-memory.engram`) |

---

## Scores (`1,505` Official Deterministic Items: `Exp 72 = 1,255` + `SCB 10X ThaiExam = 250`)

| Model | Size | `Thai250` | `BFCL` (300) | `IFEval` (541) | `HE / +` (164) | `GSM8K` (200) | `ThAg` (50) | **Macro3** | **Macro5** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen4-35B-A3B Q4_K_S` | `20.92 GB` | **`80.00`** | `89.33` | `79.48` | **`97.56 / 91.46`** | `97.00` | `96.00` | **`94.30`** | **`91.87`** |
| `Inkling-2-Mini UD-Q2_K_XL` | `9.14 GB` | — | `81.67` | **`85.21`** | `92.68 / 88.41` | **`97.50`** | **`98.00`** | `90.78` | `91.01` |
| **`SubMoE-Inkling-v1.gguf` (OFF)** | **`7.98 GB`** | `73.20` | `89.00` | **`81.52`** | **`96.34`** / `87.80` | `96.50` | `96.00` | **`93.78`** | **`91.87`** |
| `v1 + v1-memory` *(legacy)* | `7.98+2.17G` | `68.00` | **`89.67`** | `79.48` | `93.29 / 87.20` | `95.50` | `92.00` | `91.65` | `89.99` |
| **`v1 + v2-memory (τ*=0.25)`** | **`7.98+2.17G`** | **`74.00`** | **`89.00`** | `74.12` | `92.07` / **`88.41`** | `96.00` | **`98.00`** | **`93.02`** | `89.84` |
| **`v2-Lite-K104` (OFF, Router KD)** | **`7.65 GB`** | `70.40` | `85.00` | **`80.59`** | `90.85` / **`87.80`** | **`97.00`** | `94.00` | `89.95` | **`89.49`** |
| **`v2-K108 + v2-memory (τ*=0.25)`** | **`7.90+2.17G`** | `73.60` | `85.67` | `73.75` | `92.07 / 87.20` | **`97.50`** | `92.00` | `89.91` | `88.20` |

- **Honest trade-off (`v2-memory.engram`):** beats legacy `v1-memory` by **`+6.00 pp` on ThaiExam 250** and **`+6.00 pp` on Thai Agent 50**, ties Standalone on **`BFCL 300` (`p=1.0`)** and **`GSM8K 200` (`p=1.0`)**, and adds **zero multilingual drift** (`ZH/JA/EU` within `±0.15%`), while trading `-7.39 pp` on strict English `IFEval` (`p=0.00029`) — leave `--engram-file` off for strict English formatting and toggle it on for Thai knowledge & agents.
- **Full `1,505`-item verified `v2-Lite-K104.gguf` (`7.65 GB`, OFF, stock `llama.cpp`):** `89.49%` Macro5 (`86.14%` pooled 1,255 micro — statistically tied with both 20.92 GB Qwen4 `p=0.171` and 9.14 GB Base `p=0.092`!), matches Standalone on `IFEval 541` (`80.59%`, `p=0.665`, `+1.11 pp` ahead of Qwen4) and `GSM8K 200` (`97.00%`, `p=1.0`), fits `32K` 100% on 8 GB VRAM (`7,776 MiB`), and runs **`+35.3%` faster at `64K`** (`65.4` vs `48.4 t/s`)! `UltraLite-K96` (`7.16 GB`) fits `64K` 100% on 8 GB VRAM (`7,934 MiB`) for **`+54.2%` faster decode (`74.6 t/s`)** and **`+77.0%` faster prefill (`1,138 t/s`)**!

## Real `4 GB` Laptop & `≤ 8 GB` Speed

- **Real `4 GB` Laptop (`RTX 3050 Ti`, `Ryzen 5 6600H`, `16 GB` RAM, CUDA P0):**
  - `16K`: **`31.41 tok/s`** OFF (`3,666 MiB`) → **`30.52 tok/s`** with `+2.17 GB v2-memory` (`3,676 MiB` — only **`+10 MiB` GPU VRAM** & **`-2.8%`** latency!)
  - `64K`: **`28.76 tok/s`** OFF (`3,834 MiB`) → **`27.87 tok/s`** with `+2.17 GB v2-memory` (`3,844 MiB` — **`+10 MiB`** & **`-3.1%`** latency!)
- **Under `≤ 8 GB` VRAM caps (16 GB `RX 9070 XT` VK / 11 GB `RTX 2080 Ti` CU):** `84 / 62 / 47 tok/s` (Vulkan) and `62 / 42 / 32 tok/s` (CUDA) at `16K / 64K / 124K`.

License: Apache-2.0, the same as [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini).
