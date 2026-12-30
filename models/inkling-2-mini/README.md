# SubMoE-Inkling v2 — 26.4B Looped MoE in `7.16–7.98 GB` + Sparse-Gated RAM Engram (`4–8 GB` GPUs)

**Smaller (`7.65 GB` Lite with `-18.75%` experts pruned via ECRP + Looped Sigmoid-Router KD; `7.16 GB` UltraLite; `7.98 GB` v1 Flagship) · Smarter (`+6.00 pp` Thai Exam & `98.0%` Thai Agent via Cross-Tokenizer Qwen4-FP8 RAM Engram + 2-op Donoho Soft-Thresholding `τ*=0.25`) · Plug-and-Play (100% stock `llama.cpp`, Ollama, LM Studio for `.gguf`; 1-command `submoe-serve` with auto `τ=0.25` for `.engram`).**

[![See inside the model](https://img.shields.io/badge/Explorer-see%20inside%20the%20model-teal.svg)](https://kim2548th.github.io/submoe-explorer/?f=ink)
[![Paper: SubMoE-Inkling v2 PDF](https://img.shields.io/badge/Paper-SubMoE--Inkling%20v2%20PDF-red.svg)](paper/submoe_loop_engram.pdf)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Download-SubMoE--Inkling--GGUF-yellow.svg)](https://huggingface.co/kim2548TH/SubMoE-Inkling-GGUF)
[![Results & Negative Results](https://img.shields.io/badge/Audit-Results%20%26%20Negative%20Results-purple.svg)](results/README.md)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

---

## What's New in `SubMoE-Inkling v2` (30 December 2026)

1. **`SubMoE-Inkling-v2-memory.engram` (`2.17 GB` RAM, `+10 MiB` GPU VRAM, `--engram-gate-threshold 0.25`):**
   - Cross-tokenizer grafted from `Qwen4-35B-A3B-FP8` (`L15→L2, Final→L5`) + KL-Budget Sparsity + our **2-op GGML inference-time Donoho soft threshold** $\tilde{\alpha}_t = \operatorname{ReLU}((\alpha_t - \tau)/(1-\tau))$ (`0.00 MiB` extra VRAM, native Vulkan/CUDA/Metal/CPU).
   - **Full `1,505`-item verified:** flips **`ThaiExam 250`** by **`+6.00 pp`** over v1 (`68.0% → 74.0%`, surpassing Standalone `73.2%`), hits **`#1 Thai Agent 50 = 98.0%`** (ahead of 20.92 GB `Qwen4 96.0%` and Standalone `96.0%`), restores **`BFCL 300 = 89.00%` (`p=1.0`)** and **`GSM8K 200 = 96.00%` (`p=1.0`)** exact Standalone parity, achieves **`HumanEval+ = 88.41%`**, and preserves non-Thai languages (`ZH/JA/EU` PPL within `±0.15%`).
   - **Honest trade-off:** strict English `IFEval 541` still trails Standalone (`74.12%` vs `81.52%`, `p=0.00029`) — which is why `.gguf` and `.engram` remain modular so you can toggle `--engram-file` cleanly per task.
   - **Real 4 GB Laptop verified (`RTX 3050 Ti`, CUDA P0):** adding the `2.17 GB` RAM sidecar takes only **`+10 MiB` GPU VRAM** (`3,666 → 3,676 MiB` @ 16K; `3,834 → 3,844 MiB` @ 64K) and **`-2.8% / -3.1%`** decode overhead (`30.52 t/s` @ 16K, `27.87 t/s` @ 64K).
2. **`SubMoE-Inkling-v2-Lite-K104.gguf` (`7.65 GB`, `-18.75%` Experts, 100% Stock `llama.cpp`!) & `UltraLite-K96` (`7.16 GB`):**
   - Built via **Pass-Aware 6-Pillar `ECRP`** (curing *Arithmetic Clique Collapse* where math-blind pruning crashes `GSM32` to `37.5%`!) + **16-step Looped Sigmoid-Router Knowledge Distillation (`ffn_gate_inp.weight`, bit-exact zero-requant FP32 overwrite)**.
   - **Full `1,505`-item verified (`v2-Lite-K104.gguf`, `OFF`, zero Engram, zero patch):** achieves **`89.49%` Macro5** (`86.14%` pooled 1,255 micro — **statistically tied with both 20.92 GB `Qwen4 Q4_K_S` [`p=0.171`] and 9.14 GB Base [`p=0.092`]!**), matches Standalone on **`IFEval 541` (`80.59%`, `p=0.665`, `+1.11 pp` ahead of Qwen4!)**, **`GSM8K 200` (`97.00%`, `p=1.0`)**, **`Thai Agent` (`94.0%`, `p=1.0`)**, and **`HumanEval+` (`87.80%`)**, beats Standalone Thai PPL (`3.708` vs `3.744`), **fits `32K` 100% in 8 GB VRAM (`7,776 MiB`)**, and runs **`+35.3%` faster at `64K`** (`65.4` vs `48.4 t/s`)!
   - **`UltraLite-K96` (`7.16 GB`, `-25%` experts, `6,941 MiB` VRAM):** reaches `90.17%` Quick-220 and **fits `64K` 100% in 8 GB VRAM (`7,934 MiB`, ZERO offload!)** for **`+54.2%` faster decode (`74.6` vs `48.4 t/s`)** and **`+77.0%` faster prefill (`1,138 t/s`)**!
3. **1-Command Easy Tooling (`submoe-serve` + Prebuilt Linux Vulkan Binary):**
   - `submoe-serve` now supports `--engram-gate-threshold` and **auto-applies `0.25`** whenever a `v2` `.engram` file is passed (`93/93` pytest passing!).
   - Updated [`llama_cpp_engram/engram_b13385.patch`](llama_cpp_engram/engram_b13385.patch) + prebuilt Linux x86\_64 Vulkan binaries attached to the GitHub Release so users can run in 30 seconds without compiling C++.

---

## Which File Should I Download?

| Released File | Size | VRAM (4K) | Stock `llama.cpp`? | Best Use Case |
|---|---:|---:|:---:|---|
| **`SubMoE-Inkling-v1.gguf`** *(unchanged!)* | `7.98 GB` | `7,724 MiB` | ✅ Yes | **Default all-round 8 GB flagship** (`91.87%` Full 1,255 Macro5, ties 20.92 GB Qwen4, `IFEval 81.52%`) |
| **`SubMoE-Inkling-v2-memory.engram`** | `2.17 GB` *(RAM)* | `+10–13 MiB` | Patched `llama-server` | **Optional Thai Knowledge & Thai Agent sidecar** (`ThaiExam 74.0%`, `ThaiAgent 98.0%`, `BFCL 89.0%`, auto `τ=0.25`) |
| **`SubMoE-Inkling-v2-Lite-K104.gguf`** | `7.65 GB` | `7,413 MiB` | ✅ Yes | **Best compact Standalone (`-18.8%` experts + Router KD)** — **`89.49%` Full 1,255 (`IFEval 80.59%`, `GSM8K 97.0%`)**, fits **`32K` 100% in 8 GB** & **`+35%` faster `64K`!** |
| **`SubMoE-Inkling-v2-K108.gguf`** | `7.90 GB` | `7,649 MiB` | ✅ Yes | Full 1,505-verified `ECRP` (`GSM8K 97.50%` 🏆, best Thai PPL `3.573` with Engram, `ThaiExam 73.6%`) |
| **`SubMoE-Inkling-v2-UltraLite-K96.gguf`** | `7.16 GB` | `6,941 MiB` | ✅ Yes | **Ultra-Lite (`-25%` experts + Router KD)** — fits **`64K` 100% in 8 GB (`7,934 MiB`, `+54%` faster decode `74.6 t/s`!)**, `90.17%` Quick-220 |

*(Existing v1 users already have `SubMoE-Inkling-v1.gguf` — you only need to download the `2.17 GB` `SubMoE-Inkling-v2-memory.engram` to upgrade to v2 Engram!)*

---

## Quick Start (1-Command Serving)

### Option 1: Auto-Tuned `submoe-serve` (Easiest & Recommended!)
```bash
pip install -U git+https://github.com/KIM2548TH/submoe-splice

# 1) Default Standalone Flagship (7.98 GB, stock llama.cpp, auto-tunes your 4–16 GB GPU!)
submoe-serve --hf kim2548TH/SubMoE-Inkling-GGUF --ctx 16384 --auto-tune

# 2) New Compact Lite Model (7.65 GB, -18.8% experts + Router KD, 100% stock llama.cpp!)
submoe-serve -m SubMoE-Inkling-v2-Lite-K104.gguf --ctx 16384 --auto-tune

# 3) Flagship + v2 Thai RAM Engram (auto-applies --engram-gate-threshold 0.25!)
submoe-serve \
  -m SubMoE-Inkling-v1.gguf \
  --engram-file SubMoE-Inkling-v2-memory.engram \
  --ctx 16384 --reasoning-budget 768
```
*(Need a patched `llama-server` for `--engram-file`? Grab the prebuilt Linux x86\_64 Vulkan binary from our [GitHub Releases](https://github.com/KIM2548TH/submoe-splice/releases) or build CUDA/Vulkan in 2 minutes using [`llama_cpp_engram/README.md`](llama_cpp_engram/README.md).)*

### Option 2: Direct Stock `llama-server`, Ollama & LM Studio (Zero Plugins for `.gguf`!)
```bash
# 8 GB GPU, 16K context, 100% GPU (Lite K104 leaves 779 MiB free!)
llama-server -m SubMoE-Inkling-v2-Lite-K104.gguf \
  -ngl 99 -fit off -fa on -ctk q4_0 -ctv q4_0 -c 16384 -b 2048 -ub 256 -np 1 \
  --jinja --reasoning-format deepseek --reasoning-budget 768 --host 127.0.0.1 --port 8080

# NVIDIA 4 GB Laptop (RTX 3050 Ti, 16K: 31.4 t/s OFF / 30.5 t/s with v2 Engram!)
./llama-server -m SubMoE-Inkling-v1.gguf \
  --engram-file SubMoE-Inkling-v2-memory.engram --engram-gate-threshold 0.25 \
  -ngl 99 -fit off -fa on -ctk q4_0 -ctv q4_0 -c 16384 -b 1024 -ub 1024 -np 1 -t 6 \
  -cmoe --moe-cache-mib 1750 --moe-cache-cpu-share 0.90 \
  --jinja --reasoning-format deepseek --reasoning-budget 768 --host 127.0.0.1 --port 8080
```
- **AMD / Laptop Vulkan Tip:** Always pass `-fit off` and `-dev Vulkan0` (or your discrete GPU index from `llama-server --list-devices`) so Vulkan never splits onto a slow iGPU (`6.5×` trap).
- **NVIDIA Tip:** Always prefer a **CUDA** build (`+62 MiB` compute buffer at 124K vs `+790–953 MiB` on Vulkan).
- **Ollama / LM Studio:** Import `SubMoE-Inkling-v1.gguf`, `v2-Lite-K104.gguf`, or `v2-UltraLite-K96.gguf` directly, set GPU Offload = Max, Flash Attention = ON, KV Cache = `Q4_0`, and DeepSeek thinking parser.

---

## Official `1,505`-Item Benchmark Summary (`Exp 72 = 1,255` + `SCB 10X ThaiExam = 250`)

![SubMoE-Inkling v2 Sparse-Gate Engram & Real 4 GB Laptop Speed](paper/figures/fig6_v2_sparse_gate_and_thai.png)

| Model / Mode | Size | VRAM | `th_16k` | `ThaiExam 250` | `BFCL` (300) | `IFEval` (541) | `HE / +` (164) | `GSM8K` (200) | `ThAg` (50) | **Macro3** | **Macro5** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen4-35B-A3B Q4_K_S` (`2.62×`) | `20.92 GB` | `>16 GiB` | — | **`80.00%`** | `89.33%` | `79.48%` | **`97.56 / 91.46%`** | `97.00%` | `96.0%` | **`94.30%`** | **`91.87%`** |
| Base `Inkling-2-Mini` (`UD-Q2_K_XL`) | `9.14 GB` | `8,832 MiB` | — | — | `81.67%` | **`85.21%`** | `92.68 / 88.41%` | **`97.50%`** | **`98.0%`** | `90.78%` | `91.01%` |
| **`SubMoE-Inkling-v1.gguf` (OFF)** | **`7.98 GB`** | **`7,724 MiB`** | `3.744` | `73.20%` | `89.00%` | **`81.52%`** | **`96.34`** / `87.80%` | `96.50%` | `96.0%` | **`93.78%`** | **`91.87%`** |
| `v1 + v1-memory` *(old scratch)* | `7.98+2.17G` | `7,737 MiB` | `-2.54%` | `68.00%` | **`89.67%`** | `79.48%` | `93.29 / 87.20%` | `95.50%` | `92.0%` | `91.65%` | `89.99%` |
| **`v1 + v2-memory (τ*=0.25)` 🏆** | **`7.98+2.17G`** | **`7,734 MiB`** | `-2.33%` | **`74.00%`** | **`89.00%`** | `74.12%` | `92.07` / **`88.41%`** | `96.00%` | **`98.0%`** | **`93.02%`** | `89.84%` |
| **`v2-Lite-K104` (OFF, Router KD) 🏆** | **`7.65 GB`** | **`7,413 MiB`** | `3.708` | `70.40%` | `85.00%` | **`80.59%`** | `90.85` / **`87.80%`** | **`97.00%`** | `94.0%` | `89.95%` | **`89.49%`** |
| **`v2-K108` + `v2-memory (τ*=0.25)`** | **`7.90+2.17G`** | **`7,662 MiB`** | **`3.573`** 🏆 | `73.60%` | `85.67%` | `73.75%` | `92.07 / 87.20%` | **`97.50%`** 🏆 | `92.0%` | `89.91%` | `88.20%` |

- **Multilingual Safety (`ZH / JA / EU` PPL):** `v2-memory (τ*=0.25)` changes non-Thai perplexity by only **`+0.08% / -0.07% / -0.15%`**.

### `ECRP` + `Looped Sigmoid-Router KD` Frontier (Stratified Quick-220 Shootout)

![Arithmetic Clique Collapse & Looped Sigmoid-Router KD](paper/figures/fig7_ecrp_math_clique_and_router_kd.png)

- **Arithmetic Clique Collapse Discovery:** Pruning `-15.6%` experts without math calibration deletes `45–50%` of single-layer math routing mass (`GSM32 100% → 37.5%`, pure PyTorch arithmetic `8/8 → 0/8`); our 6-pillar fix restores `100% / 8/8` and reaches **`97.50%` on full `GSM8K 200`**.
- **Looped Sigmoid-Router KD (`ffn_gate_inp.weight`):** While bias-only `MoRA` (`exp_probs_b.bias`) is mathematically inert under DeepSeek-V3 sigmoid routing (`-0.01%` MSE), 16 steps of Forward-KL distillation on FP32 `ffn_gate_inp.weight` (`0.02%` params, bit-exact zero-requant GGUF overwrite) lifts standalone **`v2-Lite-K104` (`7.65 GB`, `OFF`)** by **`+4.41 pp` on Quick-220 (`91.87%`)** and achieves **`89.49%` on Full `1,255` items** (`IFEval 80.59%`, `GSM8K 97.00%`, pooled 1,255 statistically tied with 20.92 GB Qwen4 `p=0.171`), while **`UltraLite-K96` (`7.16 GB`, `-25%` experts, `OFF`)** reaches **`90.17%` Quick-220** and fits `64K` 100% on 8 GB VRAM!

---

## Real Hardware Speed (`4 GB` Laptop & `≤ 8 GB` `32K–124K` Pruned Speedups — `54` Runs!)

| Hardware / Budget | Context | Model / Mode | Peak VRAM | Prefill (`pp`) | Decode (`tg`) | Notes |
|---|---|---|---:|---:|---:|---|
| **Real `4 GB` Laptop** (`RTX 3050 Ti`, CUDA P0) | `16K` | `Standalone OFF` (`7.98 GB`) | `3,666 MiB` | `55.7 t/s` | **`31.41 t/s`** | baseline |
| **Real `4 GB` Laptop** (`RTX 3050 Ti`, CUDA P0) | `16K` | **`+ v2-memory (2.17 GB RAM, τ*=0.25)`** | **`3,676 MiB`** | `54.2 t/s` | **`30.52 t/s`** | **`+10 MiB` VRAM, `-2.8%`** |
| **Real `4 GB` Laptop** (`RTX 3050 Ti`, CUDA P0) | `64K` | `Standalone OFF` (`7.98 GB`) | `3,834 MiB` | `48.6 t/s` | **`28.76 t/s`** | baseline |
| **Real `4 GB` Laptop** (`RTX 3050 Ti`, CUDA P0) | `64K` | **`+ v2-memory (2.17 GB RAM, τ*=0.25)`** | **`3,844 MiB`** | `44.7 t/s` | **`27.87 t/s`** | **`+10 MiB` VRAM, `-3.1%`** |
| **`RX 9070 XT` VK** (`≤8 GB`, `-ub 256`) | `32K` | `v2 Flagship (7.98+G)` → **`v2-Lite-K104`** | `7,914 → 7,776M` | `968 → 1,180 t/s` | `75.6 → 79.4 t/s` | **`0` offload (`+22%` pp!)** |
| **`RX 9070 XT` VK** (`≤8 GB`, `-ub 256`) | `64K` | `v2 Flagship (7.98+G)` → **`v2-Lite-K104`** | `7,882 → 7,994M` | `643 → 885 t/s` | **`48.4 → 65.4 t/s`** | **`+35.3%` faster decode!** |
| **`RX 9070 XT` VK** (`≤8 GB`, `-ub 256`) | `64K` | `v2 Flagship` → **`v2-UltraLite-K96 (7.16 GB)`** | `7,882 → 7,934M` | **`643 → 1,138 t/s`** | **`48.4 → 74.6 t/s`** | **`0` offload (`+54.2%` tg, `+77%` pp!!)** |
| **`RX 9070 XT` VK** (`≤8 GB`, `-ub 256`) | `124K` | `v2 Flagship` → **`v2-UltraLite-K96 (7.16 GB)`** | `7,849 → 8,270M` | `385 → 672 t/s` | **`32.9 → 44.8 t/s`** | **`+35.9%` faster decode!** |

---

## Folder Structure

- [`paper/submoe_loop_engram.pdf`](paper/submoe_loop_engram.pdf), [`paper/submoe_loop_engram.tex`](paper/submoe_loop_engram.tex), [`paper/generate_v2_figures.py`](paper/generate_v2_figures.py) & [`paper/ARXIV_SUBMISSION_METADATA.md`](paper/ARXIV_SUBMISSION_METADATA.md) — Compiled v2 arXiv-ready PDF paper, LaTeX source, figures (`fig1`–`fig7`), and submission package
- [`llama_cpp_engram/`](llama_cpp_engram/) — Minimal `llama.cpp b13385` patch (`--engram-file`, `--engram-layer-scales`, and v2 2-op `--engram-gate-threshold`) for CUDA & Vulkan
- [`scripts/`](scripts/) & [`scripts/v2/`](scripts/v2/) — Zero-requantize `SubMoE-Loop` splicer, Pass-Aware 6-Pillar `ECRP`, Arithmetic Clique diagnostic, real-bias `inkling2_pt_loader.py`, GGUF bit-exact patcher, and evaluation harnesses
- [`results/README.md`](results/README.md) & [`results/v2/`](results/v2/) — Complete audited JSON logs, Published Negative Results, real 4 GB laptop benchmarks, and RFC 3161 cryptographic prior-art proof (`FreeTSA 0x0B3EDE03`)
- [`docs/HF_MODEL_CARD.md`](docs/HF_MODEL_CARD.md) — HuggingFace Model Card

## Related Links & License
- **Monorepo Root:** [`KIM2548TH/submoe-splice`](../../README.md) · **Interactive Explorer (EN/TH):** [`kim2548th.github.io/submoe-explorer/?f=ink`](https://kim2548th.github.io/submoe-explorer/?f=ink)
- **Base Model:** [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (Apache-2.0) · **License:** Apache-2.0
