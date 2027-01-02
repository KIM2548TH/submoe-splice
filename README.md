# SubMoE: Engram-Conditioned MoE Pruning (`Auto-MLF`) & Zero-Requantize Splicing for 4–16 GB GPUs

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![Technique: Auto-MLF Engram Pruning](https://img.shields.io/badge/Technique-Auto--MLF%20Engram%20Pruning-purple.svg)](#engram-conditioned-moe-pruning-auto-mlf--harc)
[![Models: SubMoE-Qwen4 & SubMoE-Inkling](https://img.shields.io/badge/Models-SubMoE--Qwen4%20%26%20SubMoE--Inkling-orange.svg)](#the-models)
[![Tests: 97/97 Passing](https://img.shields.io/badge/tests-97%2F97%20passing-brightgreen.svg)](tests)
[![Paper: Qwen4 Auto-MLF PDF](https://img.shields.io/badge/Paper-Qwen4%20Auto--MLF%20PDF-red.svg)](paper/submoe_splice.pdf)
[![Paper: SubMoE-Inkling v2 PDF](https://img.shields.io/badge/Paper-SubMoE--Inkling%20v2%20PDF-red.svg)](models/inkling-2-mini/paper/submoe_loop_engram.pdf)
[![HF: Qwen4-Auto-MLF-GGUF](https://img.shields.io/badge/%F0%9F%A4%97%20HF-Qwen4--35B--A3B--SubMoE--MLF-yellow.svg)](https://huggingface.co/kim2548TH/Qwen4-35B-A3B-SubMoE-T2-GGUF)
[![HF: SubMoE-Inkling](https://img.shields.io/badge/%F0%9F%A4%97%20HF-SubMoE--Inkling--GGUF-yellow.svg)](https://huggingface.co/kim2548TH/SubMoE-Inkling-GGUF)
[![HF: Qwen3-T2-GGUF](https://img.shields.io/badge/%F0%9F%A4%97%20HF-Qwen3--30B--A3B--SubMoE--T2-yellow.svg)](https://huggingface.co/kim2548TH/Qwen3-30B-A3B-SubMoE-T2-GGUF)

[![Interactive explorer: see what is inside the models and what runs on your card](https://raw.githubusercontent.com/KIM2548TH/submoe-explorer/main/assets/preview.webp)](https://kim2548th.github.io/submoe-explorer/)

**[Open the interactive explorer](https://kim2548th.github.io/submoe-explorer/)** to see what is inside each model, which experts wake up for each language, what fits on your PC, and measured speeds. English and Thai.

---

## Engram-Conditioned MoE Pruning (`Auto-MLF` + `HARC`)

Building directly on top of **`SubMoE-Splice`**'s zero-requantize GGUF splicing, **`Auto-MLF`** (*Automatic Memory–Logic Factorization*) is a **training-free, domain-weight-free MoE expert pruning approach** that accounts for a model's native **Engram / Per-Layer-Embedding (PLE) n-gram memory table** so `Qwen4-35B-A3B` can run full-GPU under **12 GB VRAM** in **stock `llama.cpp`**.

### Motivation & Method
- **The Structural Observation:** Hybrid-memory MoEs like `Qwen4-35B-A3B` already store static lexical and encyclopedic facts in a `21.76 GB` native **PLE Engram table** (`blk.1.ple_*`, streamed lazily from host RAM/NVMe at **`0 MiB` GPU VRAM** via `-lzm auto -lm none`). Standard MoE pruners (frequency/magnitude REAP or fixed domain mixtures) ignore this Engram channel and can delete reasoning experts instead of memory-redundant ones.
- **3-Stage Pipeline Built on `SubMoE-Splice` (`$0` Retraining, Zero Re-Quantization, Zero Custom Runtime):**
  1. **Foundation (`SubMoE-Splice` Knapsack Base `B13.5`, `13.50 GB`):** Whole-tensor bit-exact GGUF splicing combines `GSQ-RCO` 2/3/4-bit donor tensors without re-quantizing, so reaching sub-12 GB requires only a gentle **`-15.6%` expert cut (`256 → 216`)** instead of destructive `-28%` to `-50%` pruning.
  2. **Engram-Conditioned Pruning (`Auto-MLF`):** Three forward passes over a flat unlabeled text pool (zero hardcoded domain weights) measure: (a) Full `PLE-ON` Gram correlations across all 40 layers, (b) `Local-16` **Context Sensitivity (`CtxSens`)** to distinguish long-range compositional logic from local lexical lookups, and (c) **Causal `PLE-OFF`** intervention (zeroing `ple_gated_value` & `ple_conv_out`) to measure exact Engram substitution (`ΔPLE`, empirically **`58.6%` global causal shift**). Treating the PLE Engram as the **protected 257th memory atom** inside an exact **`257 × 257` Gram matrix**, Rank-1 **Schur-Complement OMP** (`e_orth = 1 / P_ii`) slices redundant *memory-like* experts straight out of raw quantized GGUF tensors while protecting orthogonal *logic* experts (**`0.742%` mean residual error** across all 40 layers).
  3. **`0.8s` Closed-Form `HARC` Router Calibration (`0` Extra Bytes):** A single-pass non-negative ridge projection of pruned experts onto surviving neighbors patches `ffn_gate_inp.weight` in-place in `0.8` seconds (`$0` SGD), rescuing **`+2.96 pp` on `IFEval 541`** (`77.45% → 80.41%`, beating `20.92 GB Q4_K_S`!).

```mermaid
flowchart LR
    subgraph Stage1["Stage 1: SubMoE-Splice Foundation (Zero Re-Quant)"]
        D["Official GSQ-RCO GGUFs\n(Q4_K_S 20.92 GB + IQ2_S 13.39 GB)"] --> SP["SubMoE-Splice Knapsack\nBit-Exact Whole-Tensor Base\nT2-Fast-v2 (15.28 GB) -> B13.5 (13.50 GB)"]
    end

    subgraph Stage2["Stage 2: Auto-MLF + HARC Pruning (Zero Training)"]
        SP --> P3["3-Pass Domain-Agnostic Profiler\nPLE-ON + Local-16 CtxSens + Causal PLE-OFF"]
        EN["Native 21.76 GB PLE Engram\n(blk.1.ple_*, 0 MiB GPU VRAM)"] -->|"257th Protected Memory Atom"| OMP
        P3 --> OMP["257x257 Schur-Complement OMP\nPrune Memory-Redundant Experts (256 -> 216)\nProtect Orthogonal Logic Experts (0.74% err)"]
        OMP --> HARC["0.8s Closed-Form HARC Router Patch\n0 Extra Bytes · +2.96 pp IFEval Rescue"]
    end

    subgraph Deploy["Stock llama.cpp Deployment (Zero Custom Code)"]
        HARC --> OUT["SubMoE-Qwen4-MLF-v2.1-12GB (11.71 GB)\n4K-128K Full-GPU < 12.0 GiB (10.54-11.87 GiB)\n113-127 tok/s (No MTP) · 30/30 100% Bilingual NIAH\nParity vs 20.92 GB Q4_K_S across 1,505 items"]
    end
```

---

## The models

| Name | Size | Technique | Made for | Based on | Download |
|---|---:|---|---|---|---|
| **SubMoE-Qwen4-MLF-v2.1-12GB** *(flagship)* | **`11.71 GB`** *(+lazy PLE Shard-2)* | **`SubMoE-Splice` + `Auto-MLF` + `HARC`** | **12 GB full-GPU up to 128K** | Qwen4-35B-A3B | [Hugging Face](https://huggingface.co/kim2548TH/Qwen4-35B-A3B-SubMoE-T2-GGUF) · [Paper PDF](paper/submoe_splice.pdf) · [details](models/qwen4-35b-a3b/README.md) |
| **SubMoE-Inkling v3** *(new)* | `7.16–7.98 GB` *(+3.28 GB Low-Collision RAM Engram)* | `SubMoE-Splice` + **Low-Collision Static-Only Engram Grafting (`v3`)** | 4–8 GB cards | Inkling-2-Mini | [Hugging Face](https://huggingface.co/kim2548TH/SubMoE-Inkling-GGUF) · [details](models/inkling-2-mini/README.md) · [audit](models/inkling-2-mini/results/README.md) |
| **SubMoE-Qwen4 v2** | 15.28 GB | `SubMoE-Splice` (whole-tensor) | 4 to 16 GB cards, experts in RAM | Qwen4-35B-A3B | [Hugging Face](https://huggingface.co/kim2548TH/Qwen4-35B-A3B-SubMoE-T2-GGUF) · [details](models/qwen4-35b-a3b/README.md) |
| SubMoE-Qwen4 v1 | 15.12 GB | `SubMoE-Splice` (whole-tensor) | the same | Qwen4-35B-A3B | same page |
| SubMoE-Qwen3 v1 | 12.11 GB | `SubMoE-Splice` (whole-tensor) | the same | Qwen3-30B-A3B | [Hugging Face](https://huggingface.co/kim2548TH/Qwen3-30B-A3B-SubMoE-T2-GGUF) |

Names are `SubMoE-<base model> v<number>`; a higher number replaces the one before it. **Files you already have keep working:** on the Qwen4 page v2 is there under both its new name, `SubMoE-Qwen4-v2`, and its first name, `SubMoE-T2-Fast-v2`. They are the same file. v1 is `SubMoE-T2`. The older notes and commands further down this page use the first names.

All experiments are listed in [`results/README.md`](results/README.md).

---

## What's new (2 January 2027) — `SubMoE-Inkling v3` (Low-Collision Static-Only Engram) & `SubMoE-Qwen4-MLF-v2.1-12GB` (`Auto-MLF` + `HARC`)

- **`SubMoE-Inkling-v3-memory.engram` (`3.28 GB` RAM/mmap, `0 MiB` extra GPU VRAM [`7,734 MiB` total], `--engram-gate-threshold 0.15`):** Replaces v2's `2.1M`-bucket mixed table with **Low-Collision Static-Only Engram Grafting** (`21.50M` decontaminated static prose tokens, `0%` code/tool/math/IFEval, `8.39M` prime buckets, `head_dim=32`, Phase 1 + Phase 2 Joint Table & Negative-Domain Q-Gate Lock, `0` code changes to `llama-engram.cpp`).
  - **Eliminates v2's `IFEval` trade-off & wins `+51` net items over v2 across `1,505` paired items (`p = 0.0036**`):** **`IFEval 541` jumps `+9.61 pp`** (`74.12% → 83.73% @768`, `82.99% @unlim`, `p = 0.00013***`), reaching **`Macro5 = 92.25%`** and **`Pooled 1,255 = 88.92%`** (`1,116/1,255`, ahead of both Standalone-OFF `88.21%` and `20.92 GB Qwen4 Q4_K_S 87.65%`!), **`BFCL 300 = 89.00%`**, **`HumanEval 164 = 94.51% (HE+ 87.80%)`**, **`GSM8K 200 = 96.00%`**, **`ThaiAgent 50 = 98.00%`**, **`Unseen 300 = 72.33%`** (`MATH-500 75.0%`, `MMLU-Pro 71.0%`), and faster single-GPU decode than v2 (`85.2` vs `84.2 tok/s`). *Honest note:* `ThaiExam 250` scores `72.00%` vs `v2 74.00%` (`-2.00 pp, p = 0.458 ns`, statistically indistinguishable), and host RAM/mmap size is `3.28 GB` vs `v2`'s `2.17 GB`. `submoe-serve` now auto-applies `τ=0.15` for `v3` Engram files.
- **`SubMoE-Qwen4-MLF-v2.1-12GB` (`11.71 GB` active Shard-1, `$0` retraining, `0` extra bytes, 100% stock `llama.cpp`):** Combines our finer multi-bit knapsack base (`B13.5`, `13.50 GB`), **Engram-Conditioned Memory–Logic Factorization (`Auto-MLF`, `256 → 216` experts, `0.742%` orth. error)**, and a **0.8-second single-pass closed-form `HARC` router calibration patch (`η=0.25`)**. Slashes 6-domain held-out PPL **`GM6` by `-8.65%`** vs. `MLF-v1` (`3.7619 → 3.4366`, beating unpruned `15.28 GB T2-Fast-v2` `3.6375`!).
- **Statistical Parity with `1.78×` Larger `20.92 GB Q4_K_S` Across ALL `1,505` Shared Items (`temp=0.0, seed=42`):**
  - **`Core 1,255 @768 = 87.09%`** (`1,093/1,255`, **`p = 0.579 ns` vs. `Q4_K_S 87.65%`**), **`@unlim = 86.93%`** (**`p = 0.195 ns` vs. `Q4_K_S 88.13%`**), **`Pooled 1,505 = 85.71%`** (`p = 0.453 ns` vs. `Q4_K_S 86.38%`), zero statistically significant loss on any task!
  - **`IFEval 541` (`HARC` rescue `+2.96 pp` vs. `MLF-v2`):** **`80.41% @768`** (beats `Q4_K_S 79.48%` & ties unpruned `T2-Fast-v2 80.41%`, `p = 1.000`) / **`80.04% @unlim`** (`80.22%` official rerun, `p = 0.830` tie vs. `Q4_K_S`).
  - **`ThaiAgent 50 = 98.0%`** (beats `Q4_K_S/v1/v2`), **`ThaiExam 250 = 78.80%`** (`IC 78.2%`, `p = 0.701 ns` vs. `Q4_K_S`), **`BFCL 300 = 88.0%`**, **`HumanEval 164 = 93.90% (HE+ 87.20%)`**, **`Macro5 = 91.16% / 91.12%`**. *(Honest caveat: `GSM8K 200 = 95.5%` shows a minor `-3` item non-significant variance vs. `MLF-v2 97.0%`, `p = 0.250 ns`.)*
  - **`Unseen 300` (`MMLU-Pro 200` + `MATH-500 100`) = `79.33%`** (`p = 1.000` tie vs. unpruned `15.28 GB` Base; **`MATH-500 = 79.0%`** new record beating Base `78.0%`; `MMLU-Pro = 79.5%`, `law 14.3% → 50.0%`).
  - **`Pooled 1,805 = 84.65%` (`1,528/1,805`)** — **statistically significant win over `MLF-v1` (`82.94%`, `+31` net items, `p = 0.0306*` @768; `p = 0.0400*` @unlim)!**
- **Single-GPU `< 12.0 GiB` Proof + `30/30 = 100%` Bilingual Long-Context NIAH (RX 9070 XT DRM VRAM, pure non-MTP, `-lzm auto -lm none`, works on 16 GB RAM + NVMe):** `4K Q4_0` = **`10.54 GiB`** (`104.8 t/s`), `64K Q4_0` = **`11.18 GiB`** (`126.9 t/s` short, `3,217 pp / 114.6 tg` @ 60K), `64K Q8_0` = **`11.43 GiB`** (`3,335 pp / 123.2 tg` @ 32K), **`128K Q4_0` = `11.87 GiB`** (`126.9 t/s` short, `2,976 pp / 113.6 tg` @ 117K). Verified **`30/30 = 100.0%` Multi-Key Bilingual NIAH** (EN 15/15, TH 15/15, 10–90% depths) across **`32K` (`10.83 GiB`, `115.0 t/s`)**, **`64K` (`11.12 GiB`, `118.8 t/s`)**, and **`128K` (`11.73 GiB`, `114.6 t/s`)** on a single GPU under `12.0 GiB`. (`MTP blk.40` inactive; `HARC025` adds 0 bytes so VRAM & speed are bit-identical to `MLF-v2`.)
- **Updated Paper & ArXiv Package:** Complete `Auto-MLF` + `HARC025` derivation, equations, ablations, `1,805`-item Paired Exact McNemar table, and 1-GPU VRAM table in [`paper/submoe_splice.pdf`](paper/submoe_splice.pdf) (16 pages, 0 errors / 0 overfull hboxes) and [`paper/submoe_splice_arxiv.tar.gz`](paper/submoe_splice_arxiv.tar.gz).

### Previous update (30 December 2026) — SubMoE-Inkling v2

- **`SubMoE-Inkling-v2-memory.engram` (`2.17 GB` RAM, `+10 MiB` GPU VRAM, `--engram-gate-threshold 0.25`):** Cross-tokenizer grafted from `Qwen4-35B-A3B-FP8` with KL-budget sparsity and a 2-op GGML inference-time Donoho soft threshold (`ReLU((g - τ)/(1 - τ))`, `0.00 MiB` extra VRAM). Across **1,505 official items** (`Exp 72 = 1,255` + `SCB 10X ThaiExam = 250`), it lifts **`ThaiExam 250` by `+6.00 pp`** over v1 (`68.0% → 74.0%`, ahead of Standalone `73.2%`), reaches **`#1 Thai Agent 50 = 98.0%`** (ahead of 20.92 GB `Qwen4 96.0%`), restores **`BFCL 300` (`89.0%`, `p=1.0`)** and **`GSM8K 200` (`96.0%`, `p=1.0`)** parity, adds **zero multilingual drift** (`ZH/JA/EU` within `±0.15%`), and costs only **`+10 MiB` VRAM & `-2.8% / -3.1%` decode latency on a real 4 GB RTX 3050 Ti laptop** (`30.5 t/s` @ 16K, `27.9 t/s` @ 64K). Honestly, strict English `IFEval` still trails Standalone (`74.1%` vs `81.5%`, `p=0.0003`), so the RAM sidecar stays optional & toggleable.
- **`SubMoE-Inkling-v2-Lite-K104.gguf` (`7.65 GB`, `-18.75%` experts, `7,413 MiB` VRAM, 100% stock `llama.cpp`) & `UltraLite-K96` (`7.16 GB`):** Built via Pass-Aware 6-Pillar `ECRP` (curing *Arithmetic Clique Collapse*, restoring full `GSM8K 200` to **`97.50%`** on `v2-K108`!) plus **16-step Looped Sigmoid-Router KD** (`ffn_gate_inp.weight`, bit-exact zero-requant FP32 overwrite). On the **official full `1,505`-item exam**, standalone `v2-Lite-K104` (`OFF`) achieves **`89.49%` Macro5** (`IFEval 80.59% [p=0.665 tie OFF, +1.11 pp vs Qwen4]`, `GSM8K 97.00% [p=1.0]`, pooled 1,255 statistically tied with 20.92 GB Qwen4 `p=0.171`), fits **`32K` 100% on 8 GB VRAM**, and runs **`+35.3%` faster at `64K`** (`65.4` vs `48.4 t/s`); `UltraLite-K96` (`7.16 GB`) fits **`64K` 100% on 8 GB VRAM (`7,934 MiB`)** for **`+54.2%` faster decode (`74.6 t/s`)** and **`+77.0%` faster prefill (`1,138 t/s`)**!
- **Zero-Friction Tooling (`93/93` tests):** `submoe-serve` now auto-applies `--engram-gate-threshold 0.25` for v2 Engram sidecars, and prebuilt Linux x86\_64 Vulkan `llama-server` binaries are attached to the GitHub Release alongside our updated [Paper v2 PDF](models/inkling-2-mini/paper/submoe_loop_engram.pdf) and complete [Published Negative Results](models/inkling-2-mini/results/README.md#4-published-negative-results-what-did-not-work).

### Previous update (28 December 2026)

**SubMoE-Inkling v1: a 7.98 GB model for 8 GB cards.** It uses 7,724 MiB with a 4K context, and runs on stock `llama.cpp` without a plugin.

| Model | Size | Tools (BFCL, 300) | Instructions (IFEval, 541) | Code (HumanEval / +, 164) | Math (GSM8K, 200) | Thai (50) | Mean of 5 | All 1,255 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **SubMoE-Inkling v1** | **7.98 GB** | 89.00 | 81.52 | 96.34 / 87.80 | 96.50 | 96.00 | **91.87** | **88.21** |
| SubMoE-Inkling v1 + memory file (experimental) | 7.98 GB + 2.17 GB RAM | 89.67 | 79.48 | 93.29 / 87.20 | 95.50 | 92.00 | 89.99 | 86.77 |
| Inkling-2-Mini, UD-Q2_K_XL | 9.14 GB | 81.67 | 85.21 | 92.68 / 88.41 | 97.50 | 98.00 | 91.01 | 87.81 |
| SubMoE-Qwen4 v2 | 15.28 GB | 88.67 | 80.41 | 93.29 / 86.59 | 97.00 | 100.0 | 91.87 | 87.49 |
| Qwen4-35B-A3B Q4_K_S | 20.92 GB | 89.33 | 79.48 | 97.56 / 91.46 | 97.00 | 96.00 | 91.87 | 87.65 |

Thinking was limited to 768 tokens. Without a limit v1 scores 92.06 and Q4_K_S 92.13 on the mean of five.

- **Better than its base at tools, worse at following instructions.** Against Inkling-2-Mini: BFCL +7.33 points (p = 0.0007), IFEval -3.70 points (p = 0.022).
- **Level with the 20.92 GB Qwen4 Q4_K_S** on each of the five exams (p ≥ 0.359).
- **Speed** with memory use held under 8 GB: 84 tok/s at 16K, 62 at 64K and 47 at 124K on an RX 9070 XT; 62, 42 and 32 on an RTX 2080 Ti. A real 4 GB laptop writes 30 at 16K, 22 at 64K and 16 at 124K. The first two cards are bigger than 8 GB, and we have not measured a real 8 GB card yet. We expect about 45 to 55 tok/s on an RTX 4060 at short context.
- **The memory file is experimental.** It predicts Thai and English text slightly better (perplexity 2.0 to 2.5 % lower) but lowers the exam total, so leave it off unless you want to try it. It needs a [67-line patch](models/inkling-2-mini/llama_cpp_engram/).
- **`submoe-serve` knows both families** and picks the settings for your card. With `--hf` and `--auto-tune` it now waits for the first download instead of giving up after two minutes, and `--hf repo:file.gguf` works (`llama-server` itself refuses a file name there). 82 tests pass.
- **More experiments published:** [Exp 54](results/exp54_wait_profile/README.md) (where the time of one step goes), [Exp 59](results/exp59_follow_up/README.md) (0.6 to 1.3 s to the first word of a follow-up question at 124K on a 4 GB laptop) and [Exp 71](results/exp71_qwen4_v3_cholesky/README.md) (removing neurons from Qwen4 without training failed; nothing was released from it).

### Previous update (27 December 2026)

- **1,255-question Agent, Tool-Calling, Instruction-Following & Coding evaluation (`Exp 72`, `Qwen4-35B-A3B`).** Deterministic generative evaluation (`temperature=0`, `seed=42`, `--reasoning-budget 768`, stock `llama-server b13385`, same `ngram-Q8_0` shard-2) on **BFCL v3** (300), **Google IFEval** (541), **HumanEval / HumanEval+** (164), **GSM8K** (200), and **Thai Agent** (50):

  | Model | Shard-1 | GPUs | BFCL AST (300) | IFEval Strict (541) | HumanEval / + (164) | GSM8K (200) | Thai Agent (50) | **Macro** | **Micro (1,255)** | Agg tok/s |
  |---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | **`T2-Fast-v2`** | **15.28 GB** | **1× 16 GB** | 88.67 | **80.41** | 93.29 / 86.59 | **97.00** | **100.00** | **91.87** | 87.49 (1,098) | **284.5** |
  | `GSQ-RCO-IQ2_S` | 13.39 GB | 1× 16 GB | 89.00 | 79.85 | 95.73 / 90.24 | **97.00** | 96.00 | 91.52 | 87.49 (1,098) | 275.3 |
  | `GSQ-RCO-Q4_K_S` | 20.92 GB | 2× 16 GB | **89.33** | 79.48 | **97.56 / 91.46** | **97.00** | 96.00 | **91.87** | **87.65** (1,100) | 170.6 |

  Paired exact McNemar tests show **`T2-Fast-v2` ties `Q4_K_S` overall** (`-0.16` points micro, 52 wins / 54 losses, `p = 0.9227`, `99.33 %` native BFCL schema validity, `0` fallbacks) while fitting on one 16 GB GPU (`1.67×` aggregate throughput), and ties `IQ2_S` exactly on Pooled Micro (`1,098 / 1,255`, `p = 1.000`). **Caveat:** `Q4_K_S` still solves 7 more HumanEval base / 8 more HumanEval+ problems (`p = 0.092` ns on base), and multi-turn repo-level SWE-bench is not yet tested. Full breakdown, paired McNemar tables & JSON summaries: [exp72](results/exp72_agent_eval/README.md).

### Previous updates (25 December 2026)

- **SubMoE-T2-Fast-v2.** A new splice of the same official files, 15.28 GB, [on Hugging Face](https://huggingface.co/kim2548TH/Qwen4-35B-A3B-SubMoE-T2-GGUF). Mean of five zero-shot tasks:

  | exam | v2 (15.28 GB) | T2 (15.12 GB) | Q3_K_XXS (14.46 GB) | Q4_K_S (20.92 GB) |
  |---|---|---|---|---|
  | all 29,793 questions, mean of the five tasks | 76.62 | 76.63 | 75.91 | 76.52 |
  | all 29,793 questions, share answered correctly | 80.58 | 80.77 | 80.32 | **81.37** |
  | 1,885-question subset, mean of the five tasks | 76.36 | 74.28 | 74.73 | 75.09 |

  On a GTX 1660 SUPER (6 GB, 64K context, experts in RAM) v2 reads 187 and writes 48.7 (code) / 41.5 (Thai) tok/s; T2 does 175 and 44.0 / 38.6 on the same prompts (medians of two runs each, two prompts). [exp48](results/exp48_gtx1660s_batch/README.md)

  What the full exam says: v2 scores higher than `Q3_K_XXS` (+0.70 points, p = 0.005) and ties with T2 (-0.01, p = 0.98). Against `Q4_K_S` the mean of the tasks is a tie (+0.10, p = 0.74) with a 27 % smaller file, but `Q4_K_S` answers 0.79 points more of the questions correctly (p < 0.0001), mostly in HellaSwag and MMLU.

  **Correction:** we first wrote here that v2 is better than T2 (+2.08 points). That came from the 1,885-question subset, and the full exam does not confirm it. What v2 has over T2 is writing speed in the 6 GB test above. It has **not** been compared with `GSQ-RCO-IQ3_XXS`, which is about the same size. Data: [exp44](results/exp44_t2_fast), [full exam](results/exp46_speed/README.md).
- **Measured on a real 4 GB laptop, and the old recipe is fixed.** On an RTX 3050 Ti with 16 GB of RAM, v2 reads a real 120,000-token prompt in about 4 minutes (483 and 477 tok/s) and then writes 37 to 38 tok/s. With a 60,000-token prompt at 64K it writes 40 to 45. The old 124K recipe (300 MiB cache) runs out of VRAM with v2; no cache and `-ub 1024` works and reads twice as fast. `submoe-serve` now does this by itself, and it starts the server for one user, which it did not do before. [exp56](results/exp56_laptop_v2/README.md)
- **On that laptop the script writes 2.1 times as fast as the llama.cpp defaults:** 47.2 against 22.3 tok/s at 64K context (four prompts, two starts each). The 22 % skip patch adds nothing we can measure on top of it, with v2 at 64K or 124K. [exp58](results/exp58_skip_v2_laptop/README.md) That is for one user. Skipping may still help when serving many users: on an L4 with batches of 8 to 32, skipping about 31 % made the expert step 1.13 to 1.44 times as fast as the same kernel without it. An [independent A100 run](results/independent_colab_a100/README.md) saw only 0.99 to 1.06 times, and it has not been tested in a full server.

  ![Writing speed on a 4 GB laptop: defaults 22, script 47 tokens per second](assets/laptop_script_speed.png)
- **6 GB cards read prompts 48 % faster.** The old recipe used `-ub 256`. On a GTX 1660 SUPER at 124K context, `-ub 1024` with a slightly smaller expert cache reads 175 instead of 118 tok/s, and writing speed stays about the same (8,192-token prompts, T2). A real 120K-token prompt with v2 takes 12 to 13 minutes on this 2019 card, then it writes 33 to 38 tok/s ([exp57](results/exp57_gtx1660s_124k/README.md)); T2 with the old recipe took 19.6 minutes. It is the slowest card we tested: an RX 9070 XT limited to 6 GB reads 122,880 tokens in 3 min 43 s and writes 52 tok/s ([exp44](results/exp44_t2_fast)). `submoe-serve` now does this by itself on 6 GB cards. [exp48](results/exp48_gtx1660s_batch/README.md)
- **`submoe-serve --auto-tune` finds better settings on more cards.** On NVIDIA it now also tries `-lm none` with the card looking up its own expert cache, which was 10 % faster on a GTX 1660 SUPER ([exp50](results/exp50_gtx1660s_in_graph/README.md)). On an RTX 2080 Ti limited to 6 GB it picked that by itself: 58.9 tok/s against 46.3 for the best older setting, one run each. It stops once the winner is clear, so that run now takes 1 min 56 s instead of 3 min 39 s ([exp55](results/exp55_auto_tuner/README.md)). It also reads AMD and Intel cards without `nvidia-smi`, but no real AMD or Intel card has been tuned yet. The default for 8 GB cards now guesses 1 word ahead, not 2, because of [crash reports](https://github.com/ggml-org/llama.cpp/issues/33673).
- **Also published:** guessing the next experts, where grouping them did not help ([exp49](results/exp49_expert_prediction/README.md)); letting MTP stop when it is unsure, which is not faster today ([exp51](results/exp51_dynamic_mtp/README.md)); and where the time of one writing step goes, 47 % of it waiting and copying ([exp52](results/exp52_step_profile/README.md)).
- **Tried, not worth it: Triple-Skip.** It was slower than no skipping in all 24 CPU timings (0.75 to 0.92x) and made Thai perplexity 2.3 % worse at 22 % skip and 5.3 % worse at 35 %. Dual-Skip at 35 % gives an estimated 3 to 6 % faster decoding with the experts on the CPU, for about 1 % worse English and Python perplexity. [exp46](results/exp46_speed/README.md)

> **Executive Summary (`v4.0` + `16 GB 2.10×` E2E + `4 GB CUDA 42.4 / 52.4 tok/s` + Real Filled 120K `30.74 tok/s` + `125B` Cross-Model, Exp 26–40):**
> 1. **Path A — Drop-In Today (`v2.6 SubMoE-T2.gguf` + Lossless MoE VRAM Cache + `submoe-serve --auto-tune`):** Zero-requantize whole-tensor splicing builds a **100% standard `15.12 GB` `.gguf`** (`-27.7%` vs `Q4_K_S`) that runs **unmodified** in stock `llama.cpp` / Ollama / LM Studio — fitting **100% on 16 GB RX 9070 XT @ 123K (`138.0 tok/s` = `2.10×` vs spilled `Q4_K_S`, `3,038 tok/s` 123K prefill = `3.59×`, `+10.5%` faster than `Q3_K_XXS` while beating it on EN & Thai PPL!)**, **`53.18 tok/s` (`+29.7%`) on 16 GB T4**, and **`30.2 tok/s` (`+24%` vs `Q4_K_S`) independently reproduced on RTX 5060 8 GB ([PR #2](results/independent_rtx5060_t2/README.md))**. On a real **4 GB RTX 3050 Ti laptop**, combining **CUDA + built-in `--moe-cache-mib` + `--moe-cache-cpu-share 0.80–0.98` + `SUBMOE_SKIP_TAU=0.10` + MTP** reaches **`42.44 Code / 38.75–39.34 Thai tok/s` @ 128K** (`+27%` vs CUDA `-cmoe`, **`+91%` vs Vulkan stock**), **`51.47–55.42 Code / 42.35–47.21 Thai tok/s` @ 32K** (cache unlocks `MTP n_max=2..3`), and **`30.74 tok/s` at real filled `120,036`-token context** (100% needle pass, `3,678 MiB` peak VRAM, zero OOM, lossless). Pairing shard-1 with the `11.52 GB` `IQ4_NL` n-gram shard-2 (`Exp 38`) shrinks total size **`36.88 → 26.64 GB` (`-10.24 GB` RAM)** for 32 GB laptops with statistically identical `1,885Q lm-eval` (`74.39%` vs `74.28%`, `p=0.822`). On **`Qwen3.8-Flash-Next 125B`** (`2× RX 9070 XT` 32 GB, `Exp 37/37c`), dynamic 20 GB MoE cache (`cpu-share=0.90`) boosts `SubMoE-T2-42GB` **`+12.2%`** vs `-ncmoe 22` (`27.54 tok/s`) and `IQ3_S` **`+62.0%`** vs `-ncmoe 30` (`26.69 tok/s`).
> 2. **Path B — Next-Gen Dual-Skip (`v3.2 NF3-ALS` & `v4.0 imatrix Hot-25% Col-Q4_0 / Cold-75% Col-NF2`, Exp 21–29):** `v4.0` fits **100% VRAM on 16 GB T4 (`14,415 / 15,360 MiB`)**, achieves **`100.0%` (18/18) 124K bilingual NIAH at `2.305 eff bpw`**, hits **`1.44×` (Ryzen 5 6600H) / `1.55×–1.71×` (Ryzen 9 9950X) CPU Integer AXPY AVX2 speedup vs `Q4_0`**, and generalizes to `Qwen3-30B-A3B` without outlier collapse (`EN 11.63` unprotected; `10.999` with Top-8 `Col-Q4_0` guard). Meanwhile `v3.2 NF3-ALS` remains fastest at `B=1` on L4 (`36.73 µs` vs `v4.0` `49.29 µs`) and strongest on EN PPL.
> 3. **Cross-Architecture Proof (`Exp 24 + 24b + 28b`, `Qwen/Qwen3-30B-A3B` 48L × 128E, pure full attention):** `v2.6 T_SKIP` closes **`91.1%`** of the `UD-IQ2_XXS → Q4_K_S` EN PPL gap (`10.648` vs `10.571`), and automatic **Top-8 Outlier `Col-Q4_0` + 40L `RN-NF3-ALS` / `v4.0`** rescues naive 3-bit `NF3` (`333.5 → 10.771` / `10.999`), beating both `Q2_K` and `UD-IQ2_XXS`.

> **Scientific Honesty & Independent Reproduction (`PR #1` Colab A100 + Exp 15–16):**
> 1. **Why We Pivoted from `A3` (Row-Splice) to `T2` + `T_SKIP`:** Independent Colab A100 reproduction ([PR #1](results/independent_colab_a100/README.md)) provided the first like-for-like `chunk_len=512` `Dense GSQ-RCO-Q4_K_S` baseline (`EN 8.538 / Py 2.157 / Thai 17.267`), confirming our CUDA kernel (`cos = 0.99994–0.99996`) and PPL (`±0.04`) while showing that `A3` (row-splicing + 32% cold-skip) underperforms plain `IQ2_S` on EN/Python (`8.880 / 2.187` vs `8.793 / 2.167`) and is slower than `Q4_K_S` on A100 (`0.85–0.94×`). Our Exp 15 & Exp 16 ablations confirm that on Hessian-compensated `GSQ-RCO`, whole-tensor `T2` + zero-permutation uniform 22% `T_SKIP` strictly dominates `A3` on both perplexity (`8.623` vs `8.879` EN) and `B=1` speed (`2.193` vs `2.705 ms`). We keep `A3` documented honestly as our controlled negative/nuanced ablation.
> 2. **No "Matches Q4" Overclaims & Measured vs. Analytical Offload Transparency:** `SubMoE-T2` / `T_SKIP` closes **33%–70%** of the quality gap from `IQ2_S` toward `Q4_K_S` (it does **not** match `Q4_K_S` in perplexity, though `lm-eval` Macro accuracy is within sampling SE). Earlier Exp 14 Step 4 offload numbers (`85–91 tok/s`) were **analytical upper-bound estimates** combining measured PCIe H2D + measured MoE kernel time with simulated hit rates; **all Section 9 `llama.cpp` numbers are 100% measured end-to-end**.
> 3. **How Users Run `T2` vs `T_SKIP`:** `T2` runs **unmodified** in stock `llama.cpp` / Ollama / LM Studio today. `T_SKIP` (22% uniform gate-skip) currently runs via our single-path CUDA kernel `submoe_gguf_cuda.tensor_splice_moe_forward` ([cuda_gguf_kernel.py](src/submoe/cuda_gguf_kernel.py)); stock `llama.cpp` does not yet fuse `ffn_gate_exps` + `ffn_up_exps` with a gate-skip threshold.

---

## Key Empirical Discoveries (`Qwen/Qwen4-35B-A3B`, 40 Layers × 256 Experts, `d_ff = 512`)

1. **Counter-Intuitive Intra-Expert Structure:** In ultra-fine-grained MoEs (`256 experts, d_ff = 512`), intra-expert activation structure is governed by a **static Hot-Cold power-law hierarchy** (top 30% neurons hold **64.8–81.6%** static energy; top 50% hold **80.1%**) rather than dynamic multi-clusters. Consequently, simple **Zero-Loss Frequency/Energy Sorting** outperforms spectral and greedy co-activation clustering on every metric.
2. **Zero-Requantize GGUF Row-Splicing:** Because GGUF stores `ffn_gate_exps` and `ffn_up_exps` as `(d_model, d_ff, num_experts)` with `ne[0] = d_model = 2048` as the contiguous quantization axis, every neuron row is an independent byte slice. Splicing raw `Q4_K` Hot rows (`31.25%`) + `IQ2` Cold rows (`68.75%`) bit-for-bit while leaving `ffn_down_exps` **100% untouched** (using a 1 KB `z_unperm` scatter to respect `W_down`'s `blck_size=256` quantization along `ne[0]=512`):
   - **Size-Matched Win (Unsloth):** `OURS Unsloth Splice` (`11.36 GB` / `2.82 bpw`) outperforms size-matched official `Unsloth UD-IQ2_S` (`11.46 GB` / `2.85 bpw`) across EN/Code/Thai PPL while being smaller.
   - **GSQ-RCO Operating Point (`G11` / `A3`, `2.88` stored / `2.63 eff bpw` `W_up`-skip):** Matches `UD-Q4_K_M` (`5.00 bpw`) within statistical error on `lm-eval` (`74.33%` vs `73.74%`, `99.3%` BF16 retention) while saving `38.0%` VRAM (`13.93 GB` vs `22.48 GB`).
3. **Why Hot-Protection Is Mandatory for Gate-Skip:** Applying unprotected 40% Gate-Skip directly to `UD-IQ2_XXS` (`A6`) triggers **false safety refusals** and **Chinese token leakage** in Thai output even when Perplexity appears acceptable (`10.25 vs 10.13`). **Hot-Protected Cold-Only Gate-Skip** (`A3`, `A4`) eliminates 100% of refusal/language glitches while cutting `W_up` reads (`2.88 → 2.63 eff bpw`).
4. **1-Launch Fused Triton Kernel (Hardware Proxy, Group-32 INT4/INT2):** Unfused 4-launch Hot/Cold kernels incur ~43 µs launch penalty (`0.53×` vs INT4). Fusing Hot-INT4 + Cold-INT2 + inline Cold-Only Gate-Skip into **one single Triton kernel launch** achieves **`2.20×–2.44×` speedup over Dense FP16 cuBLAS** and **`1.06×–1.10×` over 1-Launch Dense INT4 Triton** on NVIDIA L4 (`60.1–64.3 µs` vs `137.1–157.0 µs` FP16 / `66.0 µs` INT4), and **`117.1 µs` (`1.86×` FP16)** end-to-end with straight-line packed INT2 `W_down`.
5. **4 GB VRAM + 124K Context Offloading:** Because `Qwen4-35B-A3B` uses 30 O(1) Gated DeltaNet layers (`60 MB` constant state) and only 10 full-attention layers (`697.5 MiB` at 124K context with `Q4_0` KV cache), a 4 GB GPU retains **`1.25 GB` for MoE VRAM caching** — reaching **`71.8%–74.5%` VRAM hit rate** and cutting PCIe traffic by **`-67.2%` to `-77.0%` vs Q4_K_M** (`2.37×` decode speedup on strict 4 GB VRAM budget), where both plain `vLLM` (OOM) and `Magnitude` (`model_does_not_fit` on 4 GB VRAM + 14 GB RAM) fail to boot.

---

## Architecture Overview

```mermaid
flowchart LR
    subgraph Offline["Offline (Zero Training / Zero Re-Quantization)"]
        H["Official High-Precision GGUF\n(GSQ-RCO-Q4_K_S, 20.92 GB)"] --> SP["submoe-splice-gguf (T2)\nBit-Exact Whole-Tensor Splice (25/80 MoE)\n-> Standard 15.12 GB (~3-bit) .gguf"]
        C["Official Compact GGUF\n(GSQ-RCO-IQ2_S, 13.39 GB)"] --> SP
        CAL["On-GGUF Calibrator (15s, Zero BF16)\nSensitivity List + Uniform 22% Gate tau_l"] --> SP
    end

    subgraph Runtime["Runtime Paths"]
        SP --> STOCK["Path A: Stock llama.cpp / Ollama / LM Studio\nZero Custom Code! Fits 16 GB T4 100% (53.2 tok/s)\n4 GB @ 128K = 2,411 MiB VRAM (24.5-25.5 tok/s)"]
        SP --> TSKIP["Path B: submoe_gguf_cuda (T_SKIP)\nZero-Permutation Uniform 22% Gate-Skip (2.76 eff bpw)\nSkip W_up if |SiLU(gate)| < tau_l (1.19x vs Q4 @ B=1)"]
    end
```

---

## Verified Benchmark Results (100% Real Official GGUF Bytes — Zero Fake Quantizers)

### 1. Pareto Frontier: Effective Read Bandwidth vs Perplexity (`libggml-base.so` bit-exact)

<p align="center">
  <img src="assets/pareto_frontier.svg" alt="Real Official GGUF Pareto Frontier" width="100%"/>
</p>

| ID | Method (100% Real Official GGUF Bytes) | MoE Size | Stored bpw | Eff Read (`up` / `up+dn`) | Sparsity | EN PPL (Δ vs BF16) | Code PPL | Thai PPL |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **G0** | BF16 Ground Truth | 64.42 GB | 16.00 | 16.00 / 16.00 | 0.0% | `8.669` (`+0.00%`) | `1.870` | `16.586` |
| **G1** | OFFICIAL `Unsloth UD-Q4_K_M` | 20.15 GB | 5.00 | 5.00 / 5.00 | 0.0% | `8.733` (`+0.73%`) | `1.888` | `16.721` |
| **G1s** | OFFICIAL `UD-Q4_K_M` + Gate-Skip 40% | 20.15 GB | 5.00 | 4.39 / **3.63** | 39.8% | `8.948` (`+3.21%`) | `1.901` | `17.390` |
| **G2** | OFFICIAL `Unsloth UD-IQ2_XXS` | 9.31 GB | 2.31 | 2.31 / 2.31 | 0.0% | `10.131` (`+16.87%`) | `1.946` | `18.801` |
| **G3** | OFFICIAL `Unsloth UD-IQ2_S` *(Size-Matched)* | 11.46 GB | 2.85 | 2.85 / 2.85 | 0.0% | `9.598` (`+10.71%`) | `1.948` | `17.791` |
| **G4** | OFFICIAL `ISTA-DASLab GSQ-RCO-IQ2_S` *(SOTA)* | 10.08 GB | 2.50 | 2.50 / 2.50 | 0.0% | `9.475` (`+9.30%`) | `1.893` | `17.922` |
| **G5** | *Ablation:* Unsorted Splice `31%Q4+69%IQ2_XXS` | 11.36 GB | 2.82 | 2.82 / 2.82 | 0.0% | `9.856` (`+13.69%`) | `1.931` | `18.047` |
| **G6** | **OURS Splice (`Unsloth 31%Q4+69%IQ2_XXS`)** | **11.36 GB** | **2.82** | 2.82 / 2.82 | 0.0% | **`9.564` (`+10.32%`)** | **`1.915`** | **`17.656`** |
| **G10** | **OURS Splice (`GSQ-RCO 31%Q4+69%IQ2_S`)** | 11.60 GB | 2.88 | 2.88 / 2.88 | 0.0% | **`9.133` (`+5.35%`)** | **`1.857`** | **`17.640`** |
| **G11** | **★ OURS `A3` (Sweet Spot: `GSQ-RCO` Splice + Hot-Prot Cold-Skip)** | 11.60 GB | 2.88 | **2.63** *(2.33 theor.)* | 31.9% | **`9.332` (`+7.65%`)** | **`1.884`** | **`17.407`** |

---

### 2. Sparsity Cliff & Operating Boundaries

<p align="center">
  <img src="assets/sparsity_cliff.svg" alt="Intra-Expert Gate-Skip Sparsity Cliff" width="100%"/>
</p>

* **Sweet-Spot Knee:** `40%` sparsity (`+0.0091 PPL` per `+1%` sparsity; total PPL Δ = `+2.19%`).
* **Non-Linear Cliff (`>45%`):** Marginal PPL slope jumps **3.9×** (`+0.0355 PPL` per `+1%` sparsity) and causes Thai/code degradation (`A5` @ 44.2% skip + 20% Hot leaks Chinese tokens).
* **Ultra-Light Floor (`A4`):** `25% GSQ-Q4 + 75% UD-IQ1_S + Cold-Skip` (`9.04 GB` MoE — *smaller than `UD-IQ2_XXS`* — `1.81 eff bpw` read) preserves clean Thai & English generation and beats `UD-IQ1_S` across all 3 domains.

---

### 3. 1-Launch Fused Triton Kernel & 4 GB VRAM / 124K Context Benchmark

<p align="center">
  <img src="assets/4gb_124k_benchmark.svg" alt="1-Launch Fused Triton Kernel and 4GB/124K Offload Speedup" width="100%"/>
</p>

| Engine / Method (4 GB–16 GB VRAM @ 124K–128K Context) | Boots @ Target VRAM? | VRAM Hit | PCIe MB/tok | Measured Speed | Quality (EN / Thai) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Plain `vLLM` *(4 GB)* | ❌ OOM | — | — | Cannot load | — |
| `Magnitude` *(4 GB VRAM + 14 GB RAM)* | ❌ Rejected (`model_does_not_fit`) | — | — | Cannot load (even @ 8K) | — |
| `llama.cpp` Vulkan `-cmoe` *(real RTX 3050 Ti 4 GB @ `d131072`)* | ✅ Yes (`3,236 MiB` peak) | `0%` (CPU MoE) | CPU RAM bound | **`17.81 tok/s`** *(0K: `22.20`, 8K: `21.67`)* | `10.13` / `6.57` |
| `llama.cpp` Vulkan `-cmoe` + **MTP `n_max=1`** *(RTX 3050 Ti 4 GB @ 128K)* | ✅ Yes (`3,467 MiB` peak) | `0%` (CPU MoE) | 2-tok locality | **`24.35` Code (`+65.9%`) / `20.14` Thai** *(64K `-ncmoe 38`: `23.42` Thai)* | Exact same *(lossless)* |
| **★ OURS `A3` on Free Colab `Tesla T4 (16 GB)` @ 128K** | ✅ **100% VRAM (`13,391 / 14,926 MiB`)** | **`100%` (0% offload)** | **`0 MB` PCIe** | **`11.55 ms` 40-layer MoE** *(est. `58.3–71.2 tok/s`; `UD-Q4_K_M` OOMs)* | **`9.33` / `6.25`** |
| `Q4_K_M` + Sync LRU *(L4 strict 4 GB cap)* | ✅ Yes | `59.9%` | `252.1 MB` | `30.4 tok/s` | `8.73` / `6.30` |
| **★ OURS `A3` (`GSQ-RCO Splice` + 1-Launch Fused + LFRU Async)** | ✅ **Yes** | **`71.8%`** | **`82.7 MB` (`-67.2%` vs Q4)** | **`72.0 tok/s`** *(L4 4GB-cap)* | **`9.18` / `6.25`** |
| **OURS `A4` (`Ultra-Light 9.04 GB` + Fused + LFRU Async)** | ✅ **Yes** | **`74.5%`** | **`58.1 MB` (`-77.0%` vs Q4)** | **`69.4 tok/s`** *(L4 4GB-cap)* | `11.31` / `6.59` |

---

### 4. Official Industry Benchmarks (`EleutherAI lm-evaluation-harness v0.4.13`, 6 Models × 1,885Q = 11,310 Evaluations + Paired Bootstrap & 57K-Token Real PPL)

<p align="center">
  <img src="assets/lmeval_industry_benchmark.svg" alt="Official EleutherAI lm-evaluation-harness 6-Model Results and Paired Bootstrap" width="100%"/>
</p>

Evaluated on NVIDIA H200 using **100% real dequantized official GGUF bytes** (`libggml-base.so`, 0-shot `lm-eval-harness v0.4.13` with `log_samples=True` for exact per-question alignment across `1,885` questions/model, including **all 57 MMLU subjects**, plus **57,344 real held-out PPL tokens**: WikiText-2 EN `24,576` tokens, real Python `16,384` tokens, real Thai Wikipedia `16,384` tokens):

| ID | Model / Method (Real GGUF Bytes) | Stored bpw | Eff Read (`W_up`-skip) | EN 24K PPL ↓ | Python 16K PPL ↓ | Thai Wiki 16K PPL ↓ | ARC-C *(500Q)* | WinoGrande *(500Q)* | HellaSwag *(300Q)* | MMLU-57 *(285Q)* | BoolQ *(300Q)* | **Macro AVG** | **Micro (1,885Q)** |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **R0** | `BF16` Ground Truth | 16.00 | 16.00 | `8.484` | `2.156` | `17.032` | `59.00` | `72.60` | `73.33` | `84.91` | `84.33` | **`74.83%`** | `72.84%` |
| **R1** | OFFICIAL `Unsloth UD-Q4_K_M` *(4-bit)* | 5.00 | 5.00 | `8.509` | `2.159` | `17.071` | `58.80` | `70.40` | `73.67` | `82.81` | `83.00` | **`73.74%`** | `71.72%` |
| **R2** | OFFICIAL `Unsloth UD-IQ2_S` *(Size-Matched)* | **2.85** | **2.85** | `8.992` | `2.205` | `18.180` | `58.40` | `74.00` | `70.00` | `81.40` | `80.33` | **`72.83%`** | `71.35%` |
| **R3** | OFFICIAL `ISTA-DASLab GSQ-RCO-IQ2_S` | 2.50 | 2.50 | **`8.800`** | **`2.168`** | `18.103` | `59.80` | `73.00` | `71.33` | `81.40` | `82.67` | **`73.64%`** | `72.04%` |
| **R4** | OFFICIAL `Unsloth UD-IQ2_XXS` | 2.31 | 2.31 | `9.481` | `2.224` | `19.415` | `56.20` | `72.60` | `69.00` | `83.86` | `82.67` | **`72.87%`** | `70.98%` |
| **R5** | **★ OURS `A3` (`GSQ-RCO` Splice + Cold-Skip)** | **2.88** | **2.63** *(2.33 theor.)* | `8.872` | `2.170` | **`17.603`** | **`59.40`** | **`73.40`** | **`71.33`** | **`84.21`** | **`83.33`** | **`74.33%`** | **`72.57%`** |

#### Exact 10,000-Resample Paired Bootstrap & McNemar Significance (`OURS A3` vs Baselines, `N = 1,885` aligned questions)

| Comparison (`OURS A3` minus Baseline) | Discordant (`+A3 / -Base`) | Stratified Macro Δ (`95% CI`) | Macro Bootstrap `p` | Micro Δ (`95% CI`) | Exact McNemar `p` | Honest Statistical Conclusion |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `A3` vs `BF16 Ground Truth` (`16.00b`) | `+113 / -118` | `-0.50 pp` `[-1.99, +1.00]` | `0.537` | `-0.27 pp` `[-1.80, +1.33]` | `0.793` | Statistically indistinguishable from BF16 (`99.3%` retention) |
| `A3` vs `Official UD-Q4_K_M` (`5.00b`) | `+125 / -109` | `+0.60 pp` `[-0.94, +2.11]` | `0.442` | `+0.85 pp` `[-0.74, +2.44]` | `0.327` | Matches 4-bit `UD-Q4_K_M` within SE while saving `38.0%` VRAM |
| `A3` vs **Size-Matched `UD-IQ2_S` (`2.85b`)** | `+137 / -114` | **`+1.51 pp` `[-0.02, +3.12]`** | **`0.053`** | `+1.22 pp` `[-0.42, +2.92]` | `0.165` | Clear `+1.51 pp` Macro edge (borderline `p=0.053`) + wins all 3 57K PPL corpora |
| `A3` vs `Official GSQ-RCO-IQ2_S` (`2.50b`) | `+94 / -84` | `+0.69 pp` `[-0.61, +2.02]` | `0.303` | `+0.53 pp` `[-0.90, +1.91]` | `0.500` | Modest positive trend within SE; large real Thai Wiki PPL gain (`17.60` vs `18.10`) |
| `A3` vs `Official UD-IQ2_XXS` (`2.31b`) | `+147 / -117` | `+1.47 pp` `[-0.19, +3.12]` | `0.084` | `+1.59 pp` `[-0.11, +3.29]` | `0.074` | Consistent `+1.5 pp` edge + much stronger 57K PPL across all 3 domains |

#### Supplementary Instruct/Reasoning Suite (`ARC-Challenge 200Q`, `MMLU-STEM/CS 200Q`, `GSM8K 24Q`)

Evaluated on NVIDIA H200 using **100% real dequantized official GGUF weights** (`libggml-base.so`, greedy decoding, `max_new_tokens=320` on GSM8K):

| ID | Model / Method | Stored bpw | Eff Read bpw | ARC-Challenge *(200Q)* | MMLU-STEM/CS *(200Q)* | GSM8K *(24Q)* | **3-Bench AVG** | Δ vs BF16 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B0** | `BF16` Ground Truth | 16.00 | 16.00 | `93.0%` | `63.0%` | `100.0%` | **`85.3%`** | `0.0 pp` |
| **B1** | OFFICIAL `Unsloth UD-Q4_K_M` *(4-bit Ref)* | 5.00 | 5.00 | `91.0%` | `62.5%` | `95.8%` | **`83.1%`** | `-2.2 pp` |
| **B2** | OFFICIAL `Unsloth UD-IQ2_XXS` | 2.31 | 2.31 | `87.5%` | `62.5%` | `100.0%` | **`83.3%`** | `-2.0 pp` |
| **B3** | OFFICIAL `ISTA-DASLab GSQ-RCO-IQ2_S` *(SOTA)* | 2.50 | 2.50 | `91.0%` | `60.5%` | `100.0%` | **`83.8%`** | `-1.5 pp` |
| **B4** | **★ OURS `A3` (`GSQ-RCO` Splice + Hot-Prot Cold-Skip)** | **2.88** | **2.63** *(2.33 theor.)* | **`94.0%`** | **`63.5%`** | **`95.8%`** | **`84.4%`** | **`-0.9 pp`** |
| **B5** | **OURS `A4` (`Ultra-Light 9.04 GB` + Cold-Skip)** | **2.25** | **2.03** *(1.81 theor.)* | `90.5%` | `57.5%` | `87.5%` | **`78.5%`** | `-6.8 pp` |

> **Key Takeaway:** At **`2.63 eff bpw`** implemented `W_up`-skip (`2.33` theoretical `W_up+W_down` bound; nearly half the read bandwidth of `UD-Q4_K_M`), **`OURS A3`** retains **`98.9%` of BF16 average accuracy (`84.4%` vs `85.3%`)**, outperforming **`UD-Q4_K_M` (`83.1%`)**, **`GSQ-RCO-IQ2_S` (`83.8%`)**, and **`UD-IQ2_XXS` (`83.3%`, `+6.5 pp` on ARC-Challenge)** — while `OURS A4` (`2.03 eff bpw`, `9.04 GB`) shows the honest sub-2.1-bit floor (`90.5%` ARC-C, `78.5%` AVG). *(Note: standard binomial SE on 200Q MC is ±1.7–3.4%, and 1 question on 24Q GSM8K = 4.17%.)*

#### Bonus Hardware Finding: Built-in MTP Speculative Decoding on 4 GB VRAM CPU-Offloaded MoE (`RTX 3050 Ti @ 128K`)

| `llama.cpp` Vulkan1 `-cmoe` (`UD-IQ2_XXS`, `-c 131072`) | Peak VRAM | Code `tok/s` (Accept) | Thai `tok/s` (Accept) |
| :--- | :---: | :---: | :---: |
| Baseline (MTP OFF) | `3,312 / 4,096 MiB` | `17.52` | `19.70` |
| **★ MTP `n_max=1` (`-ctkd q4_0 -ctvd q4_0`, optimal)** | **`3,480 / 4,096 MiB`** | **`23.61` (`+34.8%` \| `98.4%`)** | **`21.00` (`+6.6%` \| `67.1%`)** |
| MTP `n_max=2` (`-ctkd q4_0 -ctvd q4_0`) | `3,480 / 4,096 MiB` | `14.17` (`-19.1%` \| `90.0%`) | `16.26` (`-17.5%` \| `41.0%`) |
| MTP `n_max=3` (default, `-ctkd q4_0 -ctvd q4_0`) | `3,480 / 4,096 MiB` | `13.23` (`-24.5%` \| `84.3%`) | `12.50` (`-36.5%` \| `32.1%`) |

*Why `n_max=1` wins while default `n_max=3` slows down by `-24.5%` to `-36.5%` even at `84.3%` acceptance:* on CPU-offloaded 256-expert MoE, verifying 4 draft tokens simultaneously activates 2.5–3× more unique experts across DDR5, whereas `n_max=1` (2-token verify) leverages consecutive-token expert locality and Qwen4's native depth-1 MTP head, and `-ctkd/-ctvd q4_0` shrinks the MTP draft KV cache from `256 MiB` (OOM) to `~72 MiB`.

#### Multi-Tier Hardware Comparison (`4 GB` vs `6 GB` vs `100% GPU-Resident @ 128K`, NVIDIA L4)

| Model | 128K Total VRAM *(vs Q4)* | Min GPU (0% offload) | `6 GB` VRAM Hit / Async `tok/s` | `4 GB` VRAM Hit / Async `tok/s` | `lm-eval` 5-Bench AVG |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Official `UD-Q4_K_M` | `22.48 GB` (`0%`) | `24 GB` | `77.0%` / `56.4 t/s` | `60.9%` / `38.3 t/s` | `73.74%` |
| Official `GSQ-RCO-IQ2_S` | `12.41 GB` (`-44.8%`) | `16 GB` | `86.8%` / `95.6 t/s` | `74.1%` / `78.6 t/s` | `73.64%` |
| Official `UD-IQ2_XXS` | `11.64 GB` (`-48.2%`) | `16 GB` | `87.8%` / `98.6 t/s` | `75.1%` / `83.9 t/s` | `72.87%` |
| **★ OURS `A3` (Sweet Spot)** | **`13.93 GB` (`-38.0%`)** | **`16 GB`** *(fits T4)* | **`85.1%` / `94.6 t/s`** | **`72.6%` / `70.6 t/s`** | **`74.33%`** |
| **OURS `A4` (Ultra-Light)** | **`11.37 GB` (`-49.4%`)** | **`12 GB`** *(fits 3060)* | **`88.2%` / `101.1 t/s`** | **`75.4%` / `85.9 t/s`** | *(`78.5%` on 3-bench)* |

---

### 5. Phase-2 Bottleneck Ablations & Lossless Systems Extensions (`v2.0`, Stacked on Locked `v1.0` Core)

See [CORE_THESIS.md](CORE_THESIS.md) for the locked `v1.0-core-milestone` specification. To answer *"Can we go even faster without losing accuracy?"*, we empirically benchmarked every bottleneck breaker on NVIDIA L4 (`experiments/07_v2_l4_bottleneck_bench.py`) and H200 (`experiments/08_v2_h200_adaptive_topk.py`):

| Phase-2 Extension Tested | Verdict | Verified Hardware / Accuracy Measurement | Scientific Takeaway |
| :--- | :---: | :--- | :--- |
| **Straight-Line Packed INT2 `W_down`** *(vs branchy skip / atomic)* | ✅ **KEEP** | End-to-end `Gate+Up+Down` = **`117.8 µs`** (**`1.89×`** vs FP16 `223.1 µs`), beating branchy zero-skip `W_down` (`160.4 µs`) and 1-launch atomic (`189.5 µs`) | Straight-line pipelined INT2 reads crush branchy `if z != 0` loops & fp32 atomic contention on GPU |
| **Hybrid GPU-Hit + CPU-Miss + 1-Layer Lookahead** *(lossless)* | ✅ **KEEP** | L4 4GB-cap @ 124K (real PCIe `11.93 GB/s` + real Triton kernel): `66.9` → **`89.2 tok/s`** (`+33.3%`, lossless) *(Note: RTX 3050 Ti native C++ runtime not built yet; measured local `llama.cpp` speed is `17.5–23.6 tok/s`)* | Eliminating synchronous PCIe stall on the `28.2%` misses is the #1 lossless speedup lever |
| **Coarse Adaptive Top-k Expert-Skip** *(stacked on `A3`)* | ❌ **REJECT** | Dropping just `-18.8%` experts (`6.50/8`) crashes `EN PPL +13.3%` and `MMLU-STEM -7.5 pp` (`63.5% → 56.0%`); `-29.6%` drops `MMLU` to `50.5%` | Proves all 8 active experts carry unique knowledge — **fine-grained Sub-Expert Cold-Skip (`-31.9%`, `0` loss) strictly dominates coarse Expert-Skipping** |
| **Static Layer Offload (`-ncmoe 39`)** *(RTX 3050 Ti @ 128K+MTP)* | ❌ **OOM** | Fails to boot even with 1 single MoE layer on GPU at 128K+MTP (`>4,096 MiB`) | Proves **Dynamic Per-Expert LFRU Caching** is strictly required over static whole-layer offloading |

---

### 6. Novelty Ablations: Row-Level vs. Tensor-Level Splicing & Gate-Skip vs. Up-Skip (`v2.4`, `results/qwen4_exp13_novelty.json`)

To rigorously isolate our contribution against prior work (Sept. 2026 tensor-level GGUF byte-splicing and `SGA-Sparse`'s critique of gate-only skipping), we ran controlled head-to-head ablations on NVIDIA H200 using **100% real dequantized `GSQ-RCO-Q4_K_S` + `GSQ-RCO-IQ2_S` bytes** across **57,344 held-out PPL tokens** and **1,885 aligned `lm-eval` questions/model** (`experiments/13_novelty_row_vs_tensor_and_gate_vs_up.py`, `experiments/13b_gate_vs_up_finish.py`):

#### A. Row-Level vs. Tensor-Level GGUF Splicing at EXACT Equal Size (`2.88 bpw`)

| ID | Variant (`GSQ-RCO-Q4_K_S` + `GSQ-RCO-IQ2_S`) | Stored bpw | Eff Read bpw | Sparsity | EN 24K ↓ | Py 16K ↓ | Thai 16K ↓ | ARC-C *(500)* | Wino *(500)* | Hella *(300)* | MMLU-57 *(285)* | BoolQ *(300)* | **Macro AVG** | **Micro (1,885Q)** |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **T1** | Tensor-Splice Boundary (`25/80` tensors: L0–6/34–39) | `2.88` | `2.88` | `0.0%` | `8.693` | `2.155` | **`17.445`** | `57.20` | `73.60` | `71.00` | `82.11` | `84.00` | `73.58%` | `71.78%` |
| **T2** | Tensor-Splice Sensitivity-MSE (`25/80` tensors) | `2.88` | `2.88` | `0.0%` | **`8.667`** | **`2.153`** | `17.576` | `58.20` | **`74.00`** | **`71.33`** | `80.35` | `84.00` | `73.58%` | `71.94%` |
| **R_ROW** | OURS Pure Row-Splice Only (`0%` skip) | `2.88` | `2.88` | `0.0%` | `8.729` | `2.161` | `17.585` | `57.80` | `71.80` | `69.33` | `80.35` | **`84.33`** | `72.72%` | `70.98%` |
| **S_GATE** | **★ OURS `A3`: Row-Splice + Hot-Prot Gate-Skip** | **`2.88`** | **`2.63`** | **`31.8%`** | `8.872` | `2.170` | `17.603` | **`59.40`** | `73.40` | **`71.33`** | **`84.21`** | `83.33` | **`74.33%`** | **`72.57%`** |

> **Honest Scientific Takeaway (Row vs. Tensor):**
> 1. **Static-Only (`0%` skip, exact equal `2.88 bpw`):** Whole-tensor splicing (`T1`/`T2`, `73.58%` Macro, EN `8.667`) **outperforms** unskipped pure row-splicing (`R_ROW`, `72.72%`, EN `8.729`) on both accuracy and perplexity — likely because `GSQ-RCO` error compensation is calibrated at the full tensor/expert level.
> 2. **Row-Splice + Cold-Only Gate-Skip (`OURS A3`, `2.63 eff bpw`) vs. `T1`/`T2` (`2.88 eff bpw`):** Enabling Cold-Only Gate-Skip on `R_ROW` cuts implemented weight read bandwidth by **`-8.7%`** (`2.88 → 2.63 eff bpw`) at the cost of **`+0.15%` to `+2.37%` higher perplexity** across the three corpora (EN `8.872` vs `8.667–8.693`, Python `2.170` vs `2.153–2.155`, Thai `17.603` vs `17.445–17.576`), while `lm-eval` scores (`74.33%` vs `73.58%` Macro, `+0.75 pp`; `72.57%` vs `71.78–71.94%` Micro) remain **within measurement noise**.
> 3. **Important Caveats (Unverified in Exp 13):** Exp 13 did not store per-question boolean vectors for paired bootstrap testing; given `SE ≈ ±1.0 pp` on 1,885Q (and `SE ≈ ±2.2 pp` on 285Q MMLU-57, where `80.35% → 84.21%` is 11 questions), we do **not** claim statistically significant accuracy superiority over `T1`/`T2` or `R_ROW`, nor a "denoising" effect (since perplexity worsens on all 3 corpora when skip is enabled). Additionally, `A3` (`2.63 eff bpw`) has not yet been compared head-to-head against a bandwidth-matched `Tensor-Splice + Gate-Skip` (`2.63 eff bpw`) baseline — isolating that control with paired bootstrap is our immediate next experiment.

#### B. Gate-Skip vs. Up-Skip (`SGA-Sparse` Criterion) vs. Oracle at Equal `2.63 eff bpw` (~32% Sparsity)

| ID | Cold-Only Selection Criterion *(Hot 31.25% Protected)* | Stored / Eff bpw | Actual Sparsity | EN 24K ↓ | Py 16K ↓ | Thai 16K ↓ | ARC-C *(500)* | Wino *(500)* | Hella *(300)* | MMLU-57 *(285)* | BoolQ *(300)* | **Macro AVG** | **Micro (1,885Q)** |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **S_GATE** | **★ Gate-Only (`\|SiLU(gate)\| < τ_l`, skips `W_up_cold`)** | `2.88 / 2.63` | `31.8%` | `8.872` | `2.170` | **`17.603`** | `59.40` | `73.40` | `71.33` | `84.21` | `83.33` | `74.33%` | `72.57%` |
| **S_UP** | Up-Only (`\|up\| < τ_l`, SGA-Sparse crit., skips `W_gate_cold`) | `2.88 / 2.63` | `32.9%` | `8.872` | `2.171` | `17.928` | `57.80` | `72.20` | `69.00` | `83.16` | `83.33` | `73.10%` | `71.30%` |
| **S_BOTH** | Oracle `\|SiLU(gate)*up\| < τ_l` *(reads both; 0 BW saved; PPL only)* | `2.88 / 2.88` | `33.2%` | `8.786` | `2.159` | `17.632` | — | — | — | — | — | — | — |

> **Honest Takeaway (Gate vs. Up at ~32% Hot-Protected Sparsity):** `SGA-Sparse` (arXiv:2611.11223) warned that `|up|` outperformed `|gate|` at *extreme 85% sparsity* on dense `LLaMA-3.2-3B`. In our moderate ~32% Cold-Only Hot-Protected setup at equal `2.63 eff bpw`, **gate-only does not degrade relative to up-only**: EN PPL is an exact tie (`8.872` vs `8.872`), Python PPL is virtually identical (`2.170` vs `2.171`), Thai Wiki PPL is lower for `S_GATE` (`17.603` vs `17.928`), and `lm-eval` favors `S_GATE` by `+1.23 pp` Macro / `+1.27 pp` Micro (within noise without a paired test yet; `S_BOTH` was evaluated on PPL only).

---

### 7. True Single-Path Real GGUF-Byte CUDA Engine & Batch-Size Sweep `B = 1..32` (`v2.5`, `results/qwen4_exp14_single_path_l4.json`)

To eliminate decoupled validation (where quality used dequantized BF16 and speed used a uniform INT4/INT2 proxy), we built **`src/submoe/cuda_gguf_kernel.py`** (`submoe_gguf_cuda`) directly against official `llama.cpp` `ggml-cuda/vecdotq.cuh` DP4A device functions supporting all 11 K/IQ quant types present in `GSQ-RCO-Q4_K_S` + `GSQ-RCO-IQ2_S` (`Q2_K`, `Q3_K`, `Q4_K`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`). All tested layers verified **`cos = 0.999939–0.999958`** against `libggml-base.so`. Furthermore, `hot_indices` and `tau_l` were calibrated **directly on 2-bit `GSQ-RCO-IQ2_S` in 20s on a single 24 GB L4** (zero 70 GB BF16 weights required for calibration).

#### A. Single-Path Real GGUF-Byte Accuracy & 40-Layer MoE CUDA Latency (NVIDIA L4, `B = 1`, Real Per-Layer Hidden States)

| Model / Method *(Exact Same `submoe_gguf_cuda` Kernel & Raw GGUF Bytes)* | MoE Size | L4 VRAM | 40L Real MoE (`B=1`) | Actual Skip % | EN 24K PPL ↓ | Py 16K PPL ↓ | Thai 16K PPL ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Dense GSQ-RCO-IQ2_S` *(Real CUDA)* | `10.08 GB` | `15.99 GB` | **`2.571 ms/tok`** | `0.0%` | `8.793` | `2.168` | `18.069` |
| `OURS Row-Splice (0% Skip)` *(Real CUDA)* | `11.60 GB` | `17.27 GB` | `2.723 ms/tok` | `0.0%` | **`8.738`** | **`2.161`** | **`17.614`** |
| **★ `OURS A3` (Row-Splice + Cold-Skip)** *(Real CUDA)* | **`11.60 GB`** | **`17.27 GB`** | `2.705 ms/tok` | `32.34%` | `8.879` | `2.180` | `17.700` |
| `Dense GSQ-RCO-Q4_K_S` *(Real CUDA)* | `17.45 GB` | `21.94 GB` | `2.649 ms/tok` | `0.0%` | *(`chunk=256`, not comparable)* | — | — |

> **Honest Single-Path Speed Takeaway (`B = 1` Resident vs. 4 GB PCIe Offload):**
> - **100% VRAM-Resident at `B = 1` on L4:** `OURS A3` (`2.705 ms/tok`) is **virtually tied** with `OURS 0%-Skip` (`2.723 ms/tok`, `1.007×`) and `Dense Q4_K_S` (`2.649 ms/tok`, `0.979×`). At `B = 1` (~1.1 MB active/layer across 58 SMs), the kernel is latency/L2/IQ-LUT-decode bound rather than DRAM bandwidth bound, and the slowest non-skipped warp inside each 4-warp CTA sets block latency. *(Full HF `model.generate()` measured `5.02–5.11 tok/s` across all models because HF's 30 DeltaNet layers fell back to pure-PyTorch without `flash-linear-attention`, generating fluent EN and Thai directly from spliced bytes.)*
> - **Real-Byte 4 GB VRAM / 124K PCIe Offload (`12.29 GB/s` Pinned H2D + Real `submoe_gguf_cuda` Compute):** Transferring **actual spliced `Q4_K_S`/`IQ2_S` byte blocks** cuts PCIe traffic by **`-50.0%`** vs `Dense GSQ-RCO-Q4_K_S` (`102.2` vs `204.5 MB/tok`), boosting real-byte async throughput from **`51.98 → 91.59 tok/s` (`1.76×`)** (sync `45.76 → 73.44 tok/s`, `1.60×`) — and fits 100% on a 16 GB T4 where `Q4_K_S` (`17.45 GB` MoE) OOMs.

#### B. Batch Size Scaling `B = 1, 2, 4, 8, 16, 32` on Real Layer 10 Spliced GGUF Bytes

| Batch `B` | Actual Skip % | `OURS A3` (µs/L) | `OURS 0%-Skip` (µs/L) | `Dense Q4_K_S` (µs/L) | `Dense IQ2_S` (µs/L) | `A3` vs `0%-Skip` | `A3` vs `Q4_K_S` | Grouped-Expert Union Cold Active % *(avg tok/exp)* |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1`** | `36.1%` | `53.7` | `53.7` | `51.2` | `51.3` | `1.00×` | `0.95×` | `53.5%` *(1.00)* |
| **`2`** | `33.0%` | `60.7` | `64.8` | `52.8` | `64.1` | `1.07×` | `0.87×` | `58.7%` *(1.37)* |
| **`4`** | `31.4%` | `114.9` | `122.7` | `98.7` | `122.2` | `1.07×` | `0.86×` | `62.7%` *(1.79)* |
| **`8`** | `31.1%` | `223.4` | `251.9` | `215.1` | `278.4` | **`1.13×`** | `0.96×` | `67.6%` *(2.68)* |
| **`16`** | `31.2%` | **`455.7`** | `595.7` | `505.4` | `697.7` | **`1.31×`** | **`1.11×`** | `69.5%` *(3.56)* |
| **`32`** | `32.3%` | **`908.4`** | `1,308.8` | `1,122.1` | `1,320.6` | **`1.44×`** | **`1.24×`** | `72.6%` *(5.07)* |

> **Honest Batch Scaling Takeaway:** In our per-token warp kernel (`submoe_gguf_cuda`), once GPU compute/IQ-LUT saturates at `B = 8..32`, skipping `~31–32%` of cold `W_up` warps yields real speedups of **`1.13× → 1.44×`** over `0%-Skip` and **`1.11× → 1.24×`** over `Dense Q4_K_S`. However, in a *grouped-GEMM* engine that loads each expert once for all routed tokens in a batch, the per-expert union of active cold neurons rises from **`53.5%` (`B=1`) → `72.6%` (`B=32`)**, eroding ~41% of cold-skip bandwidth savings at `B=32` (though 256-expert routing still averages only `5.07` tokens/hit expert at `B=32`).

---

### 8. Bandwidth-Matched `T_SKIP` Control, Calibration Sensitivity & Hot-Metric Sweeps (`v2.6`, `results/qwen4_exp15_paired_and_sweeps.json`)

To close the remaining reviewer controls on `GSQ-RCO-Q4_K_S + GSQ-RCO-IQ2_S`, Experiment 15 evaluated (A) a **bandwidth-matched Tensor-Splice + Gate-Skip control (`T_SKIP` @ exact `2.62 eff bpw`)**, (B) **cross-domain calibration sensitivity**, and (C) **`Energy` vs `Energy × ||W_down||₂` + `hot_frac` sweeps**:

#### A. Decisive Bandwidth-Matched Comparison (`2.88` Stored / `2.62 eff bpw`)

| Variant (`GSQ-RCO-Q4_K_S` + `IQ2_S`) | Eff Read bpw | Sparsity | EN 24K ↓ | Py 16K ↓ | Thai 16K ↓ | ARC-C *(500)* | Wino *(500)* | Hella *(300)* | MMLU-57 *(285)* | BoolQ *(300)* | **Macro AVG** | **Micro (1,885Q)** | Drop-In `llama.cpp`? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `T2` *(Tensor-Splice MSE 25/80, 0% skip)* | `2.88` | `0.0%` | `8.667` | **`2.153`** | **`17.576`** | `58.60` | **`74.60`** | `71.00` | `80.35` | **`84.00`** | `73.71%` | `72.15%` | ✅ **Yes (`.gguf`)** |
| **★ `T_SKIP` *(T2 + Uniform 22% Gate-Skip)*** | **`2.62`** | `21.9%` | **`8.645`** | `2.157` | `17.613` | **`59.80`** | `74.00` | **`72.33`** | `81.40` | **`84.00`** | `74.31%` | **`72.68%`** | *(22% uniform skip)* |
| `OURS A3` *(Row-Splice + 31.8% Cold-Skip, Exp 12/13)* | `2.62` | `31.8%` | `8.872` | `2.170` | `17.603` | `59.40` | `73.40` | `71.33` | **`84.21`** | `83.33` | **`74.33%`** | `72.57%` | ❌ *(custom kernel)* |
| `T_SKIP_COLD75` *(skip only 17 `IQ2_S` `W_up` layers @ 74.8%)* | `2.63` | `31.5%` | `9.141` | `2.199` | `18.803` | — | — | — | — | — | — | — | *(past 40% cliff)* |

> **Honest Verdict (Why We Recommend `T2`/`T_SKIP` Over Row-Splicing in Production):**
> On Hessian-compensated `GSQ-RCO` checkpoints at exact equal **`2.62 eff bpw`**, whole-tensor splicing + uniform 22% Gate-Skip (`T_SKIP`) **matches `OURS A3` on `lm-eval` (`74.31% / 72.68%` vs `74.33% / 72.57%`) while beating `A3` on EN PPL (`8.645` vs `8.872`) and Python PPL (`2.157` vs `2.170`)** — with clean EN/Thai/code generation (zero false refusals, zero Chinese leakage) and **zero row permutation or `z_unperm` overhead**. Why? `T2` preserves `GSQ-RCO` error compensation inside every tensor and puts `Q4_K_S` on 23/40 `W_up` layers (`3.55 bpw` avg `W_up`), so mild uniform 22% skipping (well below the 40% cliff) reaches `2.62 eff bpw` cleanly. *(Note: skipping only the 17 `IQ2_S` layers at 74.8% collapses PPL to `9.141 / 18.803`.)*

#### B. Calibration Domain Sensitivity (57,344 Real Held-Out PPL Tokens)

| Calibration Corpus (4,096 tokens, Disjoint from Eval) | Hot-160 Jaccard vs EN | Actual Sparsity | EN 24K ↓ | Python 16K ↓ | Thai Wiki 16K ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `WikiText-2 EN` *(Default)* | `1.000` | `31.62%` | `8.872` | **`2.170`** | **`17.603`** |
| `Python Code Only` | `0.229` | `32.21%` | `8.896` | `2.172` | `17.702` |
| `Thai Wikipedia Only` | `0.294` | `31.47%` | **`8.868`** | `2.174` | `17.686` |

> Despite changing >70% of the Hot-160 mask across completely disjoint domains (`Jaccard = 0.22–0.29`), held-out PPL varies by **`< 0.6%`** across all three languages.

#### C. Hot Neuron Metric (`Energy` vs `Energy × ||W_down||₂`) & `hot_frac` Sweep

| Configuration | Stored / Eff bpw | Sparsity | 0%-Skip PPL (EN / Py / Th) ↓ | Gate-Skip PPL (EN / Py / Th) ↓ |
| :--- | :---: | :---: | :---: | :---: |
| `hot_12.5%` (`64/512`) Energy | `2.65 / 2.32` | `39.88%` | `8.754 / 2.157 / 17.860` | `8.908 / 2.179 / 17.835` |
| `hot_25.0%` (`128/512`) Energy | `2.80 / 2.52` | `34.37%` | `8.746 / 2.159 / 17.683` | `8.852 / 2.173 / 17.764` |
| `hot_31.25%` (`160/512`) Energy (`A3`) | `2.88 / 2.62` | `31.62%` | `8.729 / 2.161 / 17.585` | `8.872 / 2.170 / 17.603` |
| `hot_31.25%` (`160/512`) `Energy × \|\|W_down\|\|₂` *(Jaccard `0.961`)* | `2.88 / 2.62` | `31.70%` | `8.741 / 2.160 / 17.654` | `8.866 / 2.174 / 17.651` |
| `hot_50.0%` (`256/512`) Energy | `3.11 / 2.92` | `23.32%` | **`8.676`** / `2.160` / **`17.577`** | **`8.822`** / `2.171` / `17.720` |

---

### 9. TRUE End-to-End Official `llama.cpp b13526` (`SubMoE-T2.gguf`) + Zero-Permutation `T_SKIP` CUDA & Independent A100 Reproduction ([Exp 16](experiments/16_end_to_end_t2_and_tskip.py), [PR #1](results/independent_colab_a100/README.md))

All numbers in this section are **100% real measured end-to-end executions** (zero formula estimates, zero simulated quantizers) on our physically spliced **`Qwen4-35B-A3B-SubMoE-T2-00001-of-00002.gguf`** (`15.12 GB`, built via `submoe-splice-gguf --tensor-list configs/qwen4_t2_25tensors.json` with zero-BF16 on-GGUF sensitivity calibration, paired with unmodified `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf`):

#### A. Real 16 GB GPU (`Tesla T4`, 15,360 MiB) — Official Unmodified `llama.cpp b13526` (`-fa 1 -ctk q4_0 -ctv q4_0`)

| Model (Official `llama.cpp b13526`, Tesla T4 16 GB) | Shard-1 Size | Fits 100% in 16 GB VRAM? | Measured CUDA0 VRAM (Model + KV + Compute) | Real `llama-bench` `pp512` ↑ | Real `llama-bench` `tg128` ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`SubMoE-T2.gguf` (OURS, Drop-In)** | **`15.12 GB`** | ✅ **Yes (`-ngl 99`, 0 CPU MoE)** | **`13,504 MiB`** (`12,978 + 6 + 521`) | **`904.04 tok/s`** (**`2.31×`** vs Q4) | **`53.18 tok/s`** (**`+29.7%`** vs Q4) |
| `GSQ-RCO-Q4_K_S` *(Official)* | `20.92 GB` | ❌ **OOM (`18,510 MiB`) → Forced `-ncmoe 14`** | `13,592 MiB` (`13,062 + 6 + 524`) | `390.82 tok/s` | `41.00 tok/s` |
| `GSQ-RCO-IQ2_S` *(Official)* | `13.39 GB` | ✅ Yes (`-ngl 99`, 0 CPU MoE) | `11,848 MiB` (`11,322 + 6 + 521`) | *(cold-vol timeout; see L4 below)* | *(see L4 warm `73.05 tok/s`)* |

#### B. Real 24 GB GPU (`NVIDIA L4`, 23,034 MiB) — All 3 Models 100% VRAM-Resident, Official `llama.cpp b13526`

| Model (Official `llama.cpp b13526`, L4 24 GB) | Shard-1 Size | `pp512 (d=0)` ↑ | `tg128 (d=0)` ↑ | `tg128 (d=8192)` ↑ | Official `llama-perplexity` (WikiText-2, 48 chunks) ↓ | Live `llama-completion` (EN/TH/Py) ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `GSQ-RCO-IQ2_S` | `13.39 GB` | `1,966.7 tok/s` | **`73.05 tok/s`** | **`70.19 tok/s`** | `7.3904 ± 0.181` | `63.95 tok/s` |
| **`SubMoE-T2.gguf` (OURS, Drop-In)** | **`15.12 GB`** | **`2,222.6 tok/s`** (`+13.0%` vs IQ2) | **`71.52 tok/s`** (`+18.6%` vs Q4) | **`68.65 tok/s`** (`+18.6%` vs Q4) | **`7.3203 ± 0.179`** *(closes 24% IQ2→Q4 gap)* | **`69.1–69.8 tok/s`** |
| `GSQ-RCO-Q4_K_S` | `20.92 GB` | **`2,428.0 tok/s`** | `60.28 tok/s` | `57.88 tok/s` | **`7.0955 ± 0.173`** | `55.21 tok/s` |

#### C. Real Strict `<= 4 GB` VRAM + 128K Context (`-ngl 99 -ncmoe 40 -ctk q4_0 -ctv q4_0 -fa 1 -c 131072`)

| Model (Strict `<= 4 GB` VRAM @ 128K, Official `llama.cpp b13526`) | Measured CUDA0 VRAM @ 128K (Model + KV + Compute) | Real `llama-bench` `pp512` ↑ | Real `llama-bench` `tg128` ↑ | Live `llama-completion` @ 128K ↑ |
| :--- | :---: | :---: | :---: | :---: |
| `GSQ-RCO-IQ2_S` | **`2,411 MiB`** (`1,710 + 180 + 521`) | `294.03 tok/s` | `28.03 tok/s` | **`27.14 tok/s`** |
| **`SubMoE-T2.gguf` (OURS, Drop-In)** | **`2,411 MiB`** (`-641 MiB` vs Q4; `1,685 MiB` headroom in 4 GB!) | **`315.84 tok/s`** (`+54.9%` vs Q4) | `25.48 tok/s` | `24.50 tok/s` |
| `GSQ-RCO-Q4_K_S` | `3,053 MiB` (`2,350 + 180 + 523`) | `203.89 tok/s` | **`28.53 tok/s`** *(scalar AVX Q4_K > IQ2 LUT on CPU)* | `23.43 tok/s` |

#### D. Single-Path Real-GGUF CUDA (`submoe_gguf_cuda.tensor_splice_moe_forward` — Zero Permutation, Zero `z_unperm`, L4) + PR #1 Colab A100 Reference

| Model (Real GGUF-Byte CUDA, 512-tok chunks) | File Size | Stored / Eff bpw | L4 40L MoE `B=1` ↓ | EN 24K ↓ | Python 16K ↓ | Thai 16K ↓ | Gap Closed IQ2→Q4 (EN / TH) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Dense GSQ-RCO-IQ2_S` *(Exp 14 / PR #1)* | `13.39 GB` | `2.50 / 2.50` | **`2.034 ms`** | `8.793` | `2.167` | `18.108` | `0% / 0%` |
| `OURS A3` *(Row-Splice + `z_unperm`, Exp 14 / PR #1)* | `~15.1 GB` | `2.88 / 2.63` | `2.705 ms` *(slower than Q4)* | `8.879` | `2.180` | `17.700` | *worse / +49%* |
| **`SubMoE-T2` *(0% skip, real spliced `.gguf`, Exp 16)*** | **`15.12 GB`** | **`2.97 / 2.97`** | **`2.302 ms`** (`1.14×` vs Q4) | **`8.708`** | **`2.164`** | **`17.567`** | **`+33% / +64%`** |
| **★ `SubMoE-T_SKIP` *(21.76% uniform skip, 0 perm, Exp 16)*** | **`15.12 GB`** | **`2.97 / 2.76`** | **`2.193 ms`** (**`1.19×` vs Q4**, `1.05×` vs T2) | **`8.623`** | **`2.165`** | **`17.520`** | **`+67% / +70%`** |
| `Dense GSQ-RCO-Q4_K_S` *(PPL: PR #1 Colab A100 `chunk=512`)* | `20.92 GB` | `4.33 / 4.33` | `2.614 ms` | **`8.538`** | **`2.157`** | **`17.267`** | `100% / 100%` |

> **Why `T_SKIP` Beats `A3` on Both Speed and Quality:** Removing `A3`'s hot/cold split and `z_unperm` scatter saves **`-0.51 ms/tok` (`-19%`)** across 40 layers on L4, making zero-permutation **`T_SKIP`** faster than both `T2` (`2.193` vs `2.302 ms`) and `Q4_K_S` (`2.614 ms`, **`1.19×`**) even at `B=1`, while simultaneously improving EN (`8.708 → 8.623`) and Thai (`17.567 → 17.520`) perplexity on real spliced GGUF bytes (`cos = 0.99993–0.99996` vs `libggml-base.so`). Independent Colab A100 verification ([PR #1](results/independent_colab_a100/README.md)) also shows that on high-HBM-bandwidth GPUs (A100 1.55 TB/s), IQ2 LUT decode compute dominates over bandwidth savings (`A3` `0.85–0.94×` vs `Q4_K_S`), confirming that `SubMoE-T2` / `T_SKIP` specifically targets bandwidth- and VRAM-constrained 4–24 GB consumer/mid-tier GPUs (RTX 3050 Ti, T4, L4).

---

### 10. `v3.0` Column-Major `W_down` Dual-Skip & 0-Training 3-bit `NF3-ALS` Engine ([Exp 17](experiments/17_v3_dualskip_cpu_gate.cpp), [Exp 18](experiments/18_v3_cocompensated_dualskip_quality_gate.py), [Exp 19 H200](experiments/19_v3_3bit_col_wdown_dualskip.py), [Exp 20A CPU](experiments/20_v3_nf3_dualskip_cpu_bench.cpp), [Exp 20B GPU](experiments/20_v3_nf3_dualskip_gpu_bench.py))

Because GGUF stores `ffn_down_exps` row-major along `ne[0] = d_ff = 512` (two 256-element super-blocks), `T_SKIP` can skip `W_up` but must still read `W_down` dense. We ran a **four-stage evaluation (`Exp 17–21`)** covering ideal 2-bit speed (`Exp 17`), 2-bit vs. 3-bit post-hoc quality (`Exp 18–19`), real bit-packed 3-bit Group-32 `NF3-ALS` (`3.50 bpw`, 14 B/32 weights) Dual-Skip kernels on both CPU AVX2 and NVIDIA L4 CUDA (`Exp 20`), and **TRUE single-path real-GGUF end-to-end execution across all 40 layers (`Exp 21`)**:

<p align="center">
  <img src="assets/dualskip_nf3_e2e.svg" width="95%" alt="SubMoE-Splice v3.1 Training-Free 3-bit NF3-ALS Column-Major Dual-Skip Quality and Single-Path Real-GGUF Speedup" />
</p>

#### A. Quality Gate: 2-bit Post-Hoc (`Exp 18`, NO-GO) vs. 3-bit Group-32 `NF3-ALS` (`Exp 19`, **0-Training Conditional GO!**)

Replacing Column-Major `W_down` with **2-bit** post-hoc quantization (`Exp 18`, 4 levels) caused severe Thai perplexity degradation (`17.52 → 20.89–25.36`). Stepping Column-Major `W_down` up by just 1 bit to **3-bit Group-32 Lloyd-Max `NF3-ALS`** (`8` levels, `3.50 bpw`, quantized across all 40 layers in **`4.3 seconds`** on H200 with **zero gradient training**, [`results/qwen4_exp19_3bit_col_wdown.json`](results/qwen4_exp19_3bit_col_wdown.json)) cuts quantization MSE by `~4×`, completely eliminates cross-lingual glitches, and breaks below `IQ2_S`'s `2.50 bpw` RAM-read floor via True Dual-Skip:

| Variant (`57,344` Real Held-Out PPL Tokens, H200) | Stored (`Eff`) bpw | Dual-Skip? | EN 24K ↓ | Python 16K ↓ | Thai Wiki 16K ↓ | Qualitative Note |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **★ `v2.6 SubMoE-T_SKIP` (Zero-Requantize Quality Winner)** | **`2.97 (2.74)`** | `W_up` only | **`8.623`** | **`2.165`** | **`17.520`** | Best quality; cannot skip `W_down` |
| `Dense GSQ-RCO-IQ2_S` *(Official 2-bit, 192 H200-hr GSQ)* | `2.50 (2.50)` | No | `8.793` | `2.167` | `18.108` | Clean EN / Thai / Code |
| *Exp 18 `V3-A0`* (2-bit Post-Hoc Col `W_down`, 0 train) | `3.00 (2.40)` | Yes (`36.3%`) | `9.565` | `2.281` | `24.100` *(NO-GO)* | Severe 2-bit post-hoc collapse |
| *Exp 18 `V3-B0`* (`T2` + 2-bit `NF2` + Hot128 Q4 Col `W_down`) | `3.12 (2.65)` | Yes (`22.3%`) | `8.764` | `2.194` | `20.887` *(NO-GO)* | EN ok, Thai `+3.37` degradation |
| *Exp 18 `V3-B1`* (`V3-B0` + EN Ridge Co-Comp) | `3.12 (2.45)` | Yes (`34.4%`) | `8.912` | `2.211` | `21.791` *(NO-GO)* | Overfits EN; Vietnamese leak (`mỗi`) |
| **🆕 Exp 19 `V3-3B-IQ2`** (`IQ2_S` Gate/Up + 3-bit `NF3` Col `W_down`) | **`2.83 (2.12)`** | **Yes (`35.4%`)** | `8.909` | `2.186` | `18.713` | **`-15.2%` less RAM read than `IQ2_S`!** Clean EN/TH/Code; 0%→35.4% skip costs only `+0.032` Thai |
| **🆕 Exp 19 `V3-3B-T2` (22.2%)** (`T2` Gate/Up + 3-bit `NF3` Col `W_down`) | `3.31 (2.81)` | **Yes (`22.2%`)** | **`8.677`** | `2.180` | `18.173` | **22% Dual-Skip improves EN (`8.697→8.677`) & Thai (`18.209→18.173`)!** Fluent Thai |
| **🆕 Exp 19 `V3-3B-T2` (35.2%)** (`T2` Gate/Up + 3-bit `NF3` Col `W_down`) | `3.31 (2.52)` | **Yes (`35.2%`)** | **`8.773`** | `2.193` | `18.262` | **Matches `IQ2_S` RAM read (`2.52` vs `2.50`), beats `IQ2_S` EN**, Thai `+0.15` |
| **🆕 Exp 19 `V3-3B-Hot128` (34.2%)** (`T2` + Hot128-Q4 / Cold384-`NF3`) | `3.39 (2.63)` | **Yes (`34.2%`)** | `8.841` | `2.193` | **`17.915`** | **Beats `IQ2_S` on Thai (`17.915` vs `18.108`) with 0 training!** Fluent Thai |

#### B. Real Bit-Packed 3-bit `NF3-ALS` (`3.50 bpw`) Dual-Skip Hardware Benchmarks (`Exp 20A CPU + Exp 20B GPU`, [`qwen4_exp20_nf3_dualskip_bench.json`](results/qwen4_exp20_nf3_dualskip_bench.json))

We packed `NF3-ALS` into exact **14 bytes / 32 weights (`3.500 bpw` = 2B FP16 scale + 8B `lo2` + 4B `hi1`)** and benchmarked both **NVIDIA L4 CUDA** (using single-cycle warp-register `__shfl_sync(0xffffffff, lut_reg, code, 8)` LUT decode to eliminate `__constant__` warp serialization, `cos = 0.9999999` vs FP32) and **Ryzen 5 6600H AVX2 DDR5** (`vpshufb` 32-wide LUT vs strengthened zero-inner-`hadd` vectorized `Q4_0`/`Q2_0` `maddubs`):

| Hardware & Regime | `Dense Q4` (`4.50b`) | `Dense Q2` (`2.50b`) | `v2.6 W_up-Only` | **🆕 `NF3` Dual-Skip 35% (`2.13b`)** | **🆕 `NF3` Dual-Skip 45% (`1.93b`)** | Speedup (`35%` → `45%` vs Q4 / Q2 / Wup) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **GPU CUDA L4 (`B=1`, 1L, `__shfl_sync`)** | `46.13 µs` | `44.04 µs` | **`41.62 µs`** | `70.98 µs` | `61.10 µs` | `0.65× / 0.62× / 0.59×` *(B=1 atomic+zero overhead)* |
| **GPU CUDA L4 (`B=4`, MTP / Prefill)** | `202.07 µs` | `228.17 µs` | `199.70 µs` | **`161.73 µs`** | **`144.71 µs`** | **`1.25× / 1.41× / 1.24×`** → **`1.40× / 1.58× / 1.38×`** |
| **GPU CUDA L4 (`B=8`)** | `605.06 µs` | `572.88 µs` | `434.79 µs` | **`390.92 µs`** | **`342.10 µs`** | **`1.55× / 1.47× / 1.11×`** → **`1.77× / 1.67× / 1.27×`** |
| **GPU CUDA L4 (`B=16`)** | `1,544.88 µs` | `1,262.50 µs` | `1,109.51 µs` | **`935.23 µs`** | **`786.19 µs`** | **`1.65× / 1.35× / 1.19×`** → **`1.97× / 1.61× / 1.41×`** |
| **GPU CUDA L4 (`B=32`)** | `3,526.98 µs` | `2,190.54 µs` | `1,930.95 µs` | **`1,839.13 µs`** | **`1,604.34 µs`** | **`1.92× / 1.19× / 1.05×`** → **`2.20× / 1.37× / 1.20×`** |
| **CPU DDR5-4800 (`B=1`, 40L, AVX2-only)** | `14.54 ms` (`566 MB`, `38.9 GB/s`) | `15.98 ms` (`315 MB`, `19.7 GB/s`) | **`14.50 ms`** (`340 MB`) | `16.41 ms` (**`268 MB`, `-52.7%` vs Q4**) | `16.00 ms` (**`243 MB`, `-22.7%` vs Q2**) | `0.89× / 0.97× / 0.88×` *(AVX2 LUT compute-bound)* |

> **Honest Hardware Verdict (`Exp 17–20`):**
> 1. **GPU CUDA (`B >= 4`, MTP / Prefill / Multi-User Serving) — CLEAR WIN (`v3.0`):** With warp-register `__shfl_sync` LUT decoding (`cos = 0.9999999`), even training-free 3-bit `NF3-ALS` Column-Major Dual-Skip cleanly beats **`Dense Q4` (`1.25×–2.20×`)**, **`Dense Q2` (`1.19×–1.67×`)**, and **`v2.6 W_up-Only` (`1.05×–1.41×`)** across every `B >= 4`, with zero gradient training!
> 2. **Single-Stream `B = 1` Latency — `v2.6 SubMoE-T_SKIP` Still Wins:** On L4 `B = 1` (`41.62` vs `61–71 µs`) and on fast DDR5-4800 AVX2 CPUs (`14.50` vs `16.00–16.41 ms`, where `Q4_0` `vpmaddubsw` hits `38.9 GB/s` while 3-bit `NF3` LUT unpack caps at `~16.3 GB/s` without AVX-512), **`v2.6 SubMoE-T_SKIP` (`EN 8.623 / Thai 17.520`) remains the #1 single-user `B=1` champion**, while `V3-3B-IQ2`'s `-52.7%` / `-14.8%` memory-read reduction (`268 MB/tok`) pays off immediately on **GPU `B >= 4`** and **lower-bandwidth RAM/PCIe buses (`<= 20 GB/s`)**.
> 3. **Future Direction (`Exp 17` 2-bit ceiling):** Training `GSQ-RCO`/`DartMoQP` natively with 2-bit Column-Major `W_down` combines `Exp 17`'s peak speed (`1.60×–1.92×` GPU, `14.18–14.92 ms` CPU) with `GSQ-RCO` quality.

#### C. TRUE Single-Path End-to-End Verification (`Exp 21`, Real 40-Layer `Qwen4-35B-A3B` on L4 — [`21_v3_single_path_e2e_nf3_l4.py`](experiments/21_v3_single_path_e2e_nf3_l4.py), [`qwen4_exp21_single_path_e2e_nf3_l4.json`](results/qwen4_exp21_single_path_e2e_nf3_l4.json))

To eliminate *any* gap between quality evaluation and kernel speed benchmarking, we integrated `dualskip_nf3_gguf_forward` directly into [`submoe_gguf_cuda`](src/submoe/cuda_gguf_kernel.py) (real `ggml-cuda/vecdotq.cuh` DP4A for `GSQ-RCO-IQ2_S` `W_gate/W_up` + bit-packed 3-bit Group-32 `NF3-ALS` `__shfl_sync` Column-Major `W_down`, zero `quantize_q8_1(z)`) and ran **all 40 layers of real `Qwen4-35B-A3B` live on NVIDIA L4** (`10,460 MiB` MoE VRAM / `15,849 MiB` total incl. BF16 backbone; quantized & packed in `40.2s`; **`cos = 0.999785`** vs `libggml-base.so` + FP32 reference):

| Metric (Same Single-Path Live Engine on L4) | `Real Q4_K_S` (`vecdotq`) | `Real IQ2_S` (`vecdotq`) | `Real W_up-Only IQ2` (35%) | **🆕 `v3.0 NF3` 21.7% (`2.40b`)** | **🆕 `v3.0 NF3` 34.5% (`2.14b`)** | `34.5%` vs `Q4_K_S / IQ2_S / W_up` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **57K Held-Out PPL (EN / Py / Thai) ↓** | `8.538 / 2.157 / 17.267` | `8.793 / 2.167 / 18.108` | — | **`8.785`** `/ 2.183 / 18.501` | `8.841 / 2.196 / 18.563` | **21.7% beats `IQ2_S` EN @ `-4%` RAM!** |
| **L10 Real-GGUF `B = 1` Latency** | `47.3 µs` | `47.3 µs` | `48.4 µs` | `71.0 µs` *(40L: `4.76 ms`)* | `64.5 µs` *(40L: `4.19 ms`)* | `0.73× / 0.73× / 0.75×` |
| **L10 Real-GGUF `B = 4` Latency** | **`96.2 µs`** | `120.1 µs` | `115.5 µs` | `139.6 µs` | `126.4 µs` | `0.76× / 0.95× / 0.91×` |
| **L10 Real-GGUF `B = 8` Latency** | `215.7 µs` | `313.2 µs` | `294.1 µs` | `264.6 µs` | **`234.7 µs`** | `0.92×` / **`1.33×` / `1.25×`** |
| **L10 Real-GGUF `B = 16` Latency** | `500.8 µs` | `673.0 µs` | `574.4 µs` | `506.9 µs` | **`447.2 µs`** | **`1.12× / 1.50× / 1.28×`** |
| **L10 Real-GGUF `B = 32` Latency** | `1,073.0 µs` | `1,270.0 µs` | `1,136.3 µs` | `1,088.5 µs` | **`969.8 µs`** | **`1.11× / 1.31× / 1.17×`** |

> **Single-Path E2E Conclusion (`Exp 21`):** Executing **quality and speed through the exact same bit-packed real-GGUF CUDA engine** confirms that `V3-3B-IQ2` (`10.21 GiB` MoE VRAM) beats real `GSQ-RCO-IQ2_S` on EN PPL at `21.7%` Dual-Skip (`8.785` vs `8.793` @ `2.40 eff bpw`), cuts 40L latency by `-27.1%` (`5.75 → 4.19 ms`) at `34.5%` Dual-Skip (`2.14 eff bpw`), and **strictly beats real `Q4_K_S` (`1.11×–1.12×`), real `IQ2_S` (`1.31×–1.50×`), and real `W_up`-Only (`1.17×–1.28×`) at `B = 16–32`**.

#### C2. `v3.2` Zero-Memset Dynamic-SplitN (`B = 1..32` Win!) + Single-Path `V3-3B-T2` (`Exp 25 + Exp 25b`, [`25_v32_b1_direct_nf3_and_t2_e2e_l4.py`](experiments/25_v32_b1_direct_nf3_and_t2_e2e_l4.py), [`25b_v32_b1_dynamic_splitn_bench_l4.py`](experiments/25b_v32_b1_dynamic_splitn_bench_l4.py))

To eliminate `v3.1`'s `B = 1` overhead and prove EN+Thai superiority over `IQ2_S` through the exact same single-path engine:
1. **Zero-Memset Dynamic-SplitN + Fair Pre-Allocated Workspaces (`_ws`):** Fusing `out` zeroing into `quantize_q8_1_and_zero` (eliminating all `cudaMemset` calls → **3 kernel launches total**) and scaling `split_n` dynamically (`split_n = 8–16` for `B = 1..4` to saturate all 58 L4 SMs with `512` coalesced blocks instead of `64`; `split_n = 2` for `B = 8..32`; explicit auto-dispatch `B > 32 → Dense GEMM` via `select_nf3_dispatch_mode(B)` in [`cuda_gguf_kernel.py`](src/submoe/cuda_gguf_kernel.py)) cuts 40-layer Cold-L2 `B = 1` decode by **`1.86×`** (`3.866 → 2.075 ms`).
2. **Single-Path `V3-3B-T2` (`SubMoE-T2` Gate/Up + 3-bit `NF3-ALS` Col-Major `W_down`, exact `3.155 bpw` stored, `12,116 MiB` MoE / `17,505 MiB` total live on L4, `cos = 0.999979`):** At `21.6%` Dual-Skip (`2.695 eff bpw`), **beats `IQ2_S` on BOTH English (`8.662` vs `8.793`) and Thai (`17.984` vs `18.108`)** through the single-path CUDA engine! At `34.5%` Dual-Skip (`2.421 eff bpw`, below `IQ2_S`'s `2.50 bpw`), still beats `IQ2_S` on EN (`8.751`) while matching Thai (`18.129` vs `18.108`) with fluent EN/Thai/Code output.

| Benchmark (All Methods Fair `_ws` Pre-Allocated Workspaces, L4) | `Real Q4_K_S` (`_ws`) | `Real IQ2_S` (`_ws`) | `Real W_up-Only 35%` (`_ws`) | **🆕 `v3.2 V3-3B-IQ2` 35%** | **🆕 `v3.2 V3-3B-T2` 35%** | **`v3.2` Speedup vs `Q4_K_S / IQ2_S`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **57K Single-Path PPL (`22%` / `35%`, EN / TH) ↓** | `8.538 / 17.267` | `8.793 / 18.108` | — | `8.785 / 18.501` (`22%`) | **`8.662 / 17.984` (`22%`)** · `8.751 / 18.129` (`35%`) | **`V3-3B-T2` beats `IQ2_S` EN+TH!** |
| **40L Cold-L2 `B = 1` Decode (All 40 Layers)** | `2.612 ms` | `2.126 ms` | `2.198 ms` | **`2.075 ms`** (`sp16`) / **`2.101 ms`** (`sp8`) | — | **`1.26× / 1.025×`** (`1.06×` vs `W_up`) |
| **L10 Hot-L2 `B = 1` (`sp8` / `sp16`)** | `32.32 µs` | `39.44 µs` | `37.57 µs` | **`30.78 µs`** (`sp8`) / `35.19 µs` (`sp16`) | `36.72 µs` (`sp16`) | **`1.05× / 1.28×`** (`sp8`) |
| **L10 Real-GGUF `B = 4` (`sp8`)** | `186.16 µs` | `160.42 µs` | `152.93 µs` | `115.73 µs` | **`114.26 µs`** | **`1.63× / 1.40×`** (`1.34×` vs `W_up`) |
| **L10 Real-GGUF `B = 8` (`sp2`)** | `448.54 µs` | `379.04 µs` | `356.74 µs` | `290.94 µs` | **`290.03 µs`** | **`1.55× / 1.31×`** (`1.23×` vs `W_up`) |
| **L10 Real-GGUF `B = 16` (`sp2`)** | `866.65 µs` | `848.55 µs` | `785.66 µs` | `745.55 µs` | **`712.50 µs`** | **`1.22× / 1.19×`** (`1.10×` vs `W_up`) |
| **L10 Real-GGUF `B = 32` (`sp2`)** | `1,931.63 µs` | `1,615.07 µs` | `1,493.91 µs` | `1,385.21 µs` | **`1,360.77 µs`** | **`1.42× / 1.19×`** (`1.10×` vs `W_up`) |
| **Auto-Dispatch Rule (`B > 32`)** | Dense GEMM | Dense GEMM | Dense GEMM | **Auto → Dense GEMM** | **Auto → Dense GEMM** | Avoids batch neuron-union saturation |

#### D. Live Drop-In `llama.cpp` CPU Plugin (`Exp 22`, Physical 4 GB RTX 3050 Ti Laptop — [`llama_cpp_b13385_submoe_skip.patch`](patches/llama_cpp_b13385_submoe_skip.patch), [`qwen4_exp22_local_llamacpp_skip.json`](results/qwen4_exp22_local_llamacpp_skip.json))

To verify live dynamic SwiGLU row-skipping directly inside **official `llama.cpp b13385` (`-dev Vulkan1 -ngl 99 -cmoe -lzm auto -fa on -ctk q4_0 -ctv q4_0`)** on a physical consumer **4 GB RTX 3050 Ti + Ryzen 5 6600H laptop**, we patched `ggml_compute_forward_mul_mat_id` in `libggml-cpu.so` (~60 lines, `SUBMOE_SKIP_TAU` env var) as a zero-ABI-change drop-in backend plugin:

| `SUBMOE_SKIP_TAU` (Physical 4 GB RTX 3050 Ti, `UD-IQ2_XXS`) | Real MoE Rows Skipped | Official `llama-ppl` (`--no-op-offload`, 663M rows) ↓ | No-MTP `pp32 / tg95` | MTP `n_max=1` `Code pp27 / tg96` | MTP `n_max=1` `Thai pp25 / tg` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`0.00` (Stock `llama.cpp b13385`)** | `0.00%` | `7.0444 ± 0.386` | `17.80 / 21.19 tok/s` | `25.80 / 24.93 tok/s` *(acc 46/49)* | `47.58 / 17.60 tok/s` |
| **`0.06`** | `12.74%` | `7.0707 ± 0.388` (`+0.37%`) | — | — | — |
| **★ `0.10` (Sweet Spot, ~22%)** | **`21.77%`** (`144.3M`) | **`7.0322 ± 0.383` (`-0.17%`)** | **`21.39 (+20.2%) / 21.68 (+2.3%)`** | `26.82 / 24.98 tok/s` *(acc 45/50)* | **`52.33 (+10.0%) / 23.82`** *(Fluent Thai)* |
| **`0.14` (~31.5%)** | **`31.52%`** (`209.0M`) | `7.0973 ± 0.388` (`+0.75%`) | **`21.55 (+21.1%) / 21.70 (+2.4%)`** | **`43.14 (+67.2%) / 25.56 (+2.5%)`** | `52.90 (+11.2%) / 20.45` *(Thai drifts on XXS)* |

> **Honest Laptop Takeaway (`Exp 22`):** At `tau = 0.10` (`21.8%` real skipped rows across 663M rows), official `llama-perplexity` is **statistically lossless (`7.0322` vs `7.0444`)**, interactive prompt prefill accelerates **`+10%–21%`** (`+25%–30%` at `pp128`), and `B=1`/MTP decode improves **`+0.2%–2.5%`** (Amdahl-bounded because stock row-major GGUF can skip only 1 of 3 MoE matrices on CPU while Vulkan attention + `W_up` + `W_down` + `ngram` dominate total step time). Past `31%` on unprotected 2-bit `UD-IQ2_XXS`, EN PPL rises only `+0.75%` yet Thai prose starts drifting—directly corroborating `Exp 8` on real consumer hardware.

---

### 11. 124K Bilingual NIAH, All-Pairs Paired Bootstrap (`Exp 23`) & Second MoE Generalization on `Qwen3-30B-A3B` (`Exp 24–24b`)

<p align="center">
  <img src="assets/generalization_and_124k_niah.svg" width="95%" alt="Cross-Architecture Generalization on Qwen3-30B-A3B and 124K Bilingual NIAH on Qwen4-35B-A3B" />
</p>

#### A. 124K Bilingual EN+Thai NIAH & All-Pairs 10,000-Resample Paired Bootstrap `lm-eval` (`Exp 23`, [`23_124k_niah_and_paired_lmeval.py`](experiments/23_124k_niah_and_paired_lmeval.py), [`qwen4_exp23_124k_niah_and_paired_lmeval.json`](results/qwen4_exp23_124k_niah_and_paired_lmeval.json))

| Model (`Qwen4-35B-A3B`, H200) | Stored (`Eff`) bpw | 32K NIAH | 64K NIAH | 124K NIAH | **Overall NIAH (9p)** | `lm-eval` Macro | `lm-eval` Micro | Paired Δ vs `Q4_K_S` (`95% CI`) | Boot `p` (McNemar) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M0` Official `GSQ-RCO-Q4_K_S` | `4.33 (4.33)` | `100.0%` | `100.0%` | `66.7%` | `88.9%` (`8/9, 8/9`) | **`75.28%`** | **`73.42%`** | — | — |
| `M1` Official `GSQ-RCO-IQ2_S` | `2.50 (2.50)` | `66.7%` | `66.7%` | **`16.7%`** | `50.0%` (`4/9, 5/9`) | `73.58%` | `71.88%` | `-1.70 pp [-3.17, -0.20]` | `0.0266` (`0.058`) |
| `M2` `v2.6 SubMoE-T_SKIP` (`22%`) | `2.97 (2.76)` | **`100.0%`** | **`100.0%`** | `33.3%` | `77.8%` (`7/9, 7/9`) | `73.63%` | `71.99%` | `-1.65 pp [-3.07, -0.21]` | `0.0232` (`0.071`) |
| **★ `M3` `v3.2 V3-3B-T2 NF3` (`22%`)** | `3.16 (2.70)` | **`100.0%`** | `83.3%` | **`100.0%`** | **`94.4%`** (`8/9, 9/9`) | **`74.19%`** | **`72.57%`** | **`-1.08 pp [-2.44, +0.25]`** | **`0.1174` (`0.274`, ns)** |
| **★ `M4` `v3.2 V3-3B-T2 NF3` (`35%`)** | `3.16` (**`2.42`**) | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** (`9/9, 9/9`) | `73.88%` | `72.25%` | **`-1.40 pp [-2.89, +0.06]`** | **`0.0608` (`0.147`, ns)** |

> **Key Takeaway (`Exp 23`):** Dense 2-bit `IQ2_S` collapses on 124K bilingual NIAH (`16.7%` at 124K, `50.0%` overall) and falls statistically below `Q4_K_S` on 1,885Q `lm-eval` (`p = 0.0266`). Upgrading `W_down` to training-free 3-bit `NF3-ALS` (`v3.2 V3-3B-T2`) rescues long-context recall to **`94.4%–100.0%` (`100%` at 124K)** even at `2.42 eff bpw` (below `IQ2_S`!) and is the **only sub-4-bit method statistically indistinguishable from `Q4_K_S` at `α = 0.05` (`p = 0.117 / 0.061`)**.

#### B. Cross-Architecture Generalization on `Qwen/Qwen3-30B-A3B` (`48L × 128E, d_ff=768`, Pure Full Attention — [`24_second_moe_qwen3_30b_a3b.py`](experiments/24_second_moe_qwen3_30b_a3b.py), [`24b_qwen3_col_outlier_fix_rn_nf3.py`](experiments/24b_qwen3_col_outlier_fix_rn_nf3.py))

| Method (`Qwen3-30B-A3B`, 57K Held-Out PPL) | Stored (`Eff`) bpw | EN 24K ↓ | Python 16K ↓ | Thai 16K ↓ | Key Finding |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `BF16` Ground Truth | `16.00 (16.00)` | `10.396` | `2.498` | `3.791` | Power law holds: Top-30% = `58.15%` (`L0 = 80.4%`) |
| `Official Unsloth Q4_K_S` | `4.54 (4.54)` | `10.571` | `2.509` | `3.787` | 4-bit reference |
| `Official Unsloth Q2_K` *(Size-Matched)* | `2.90 (2.90)` | `11.446` | `2.655` | `4.055` | 2-bit baseline |
| `Official Unsloth UD-IQ2_XXS` | `2.58 (2.58)` | `11.441` | `2.646` | `4.035` | Unsloth protects `L1–L3` `W_down` @ `4.25b` |
| `SubMoE A3` (Row-Splice + 31.2% Cold-Skip) | `3.07 (2.80)` | `11.048` | `2.630` | `4.018` | Beats `Q2_K`/`UD-IQ2_XXS`, trails `T_SKIP` |
| **★ `v2.6 SubMoE-T_SKIP` (30/96 Q4 + 22.2% Skip)** | **`3.03 (2.82)`** | **`10.648`** | **`2.549`** | **`3.943`** | **Closes `91.1%` of `UD-IQ2_XXS → Q4_K_S` EN gap!** |
| *Ablation:* `2-bit NF2` / `Naive 3-bit NF3` (all 48L) | `2.56 / 2.89` | `1417.6 / 333.5` | `118.6 / 22.8` | `274.8 / 99.9` | Collapses from `83×–126×` spikes in `L1–L3, L47` |
| **★ Hybrid Top-8 `Col-Q4_0` + 40L `RN-NF3` (`22.1%`)** | **`3.12 (2.65)`** | **`10.771`** | **`2.563`** | **`3.989`** | **Rescues `382 → 10.77`! Beats `Q2_K` & `UD-IQ2_XXS` all 3 corpora!** |
| **★ Hybrid Top-8 `Col-Q4_0` + 40L `RN-NF3` (`35.0%`)** | **`3.12 (2.36)`** | **`10.823`** | **`2.588`** | `4.063` | **`-8.6%` less RAM than `UD-IQ2_XXS`, beats EN `-0.62`!** |

---

## Related Work & Narrowed Novelty Positioning

Several prior works explore individual components of efficient MoE inference; **SubMoE-Splice** is explicitly positioned around the combined mechanism of **training-free, zero-requantize intra-expert GGUF row-splicing coupled with hot-protected cold-only dynamic gate-skip**:

| Prior Work | Core Mechanism | Key Difference from `SubMoE-Splice` |
| :--- | :--- | :--- |
| **DartMoQP** *(Zhang et al., arXiv:2612.18252)* | Micro-expert mixed-precision quantization + 0-bit pruning via DP | Requires running a custom quantizer from full-precision weights; `SubMoE-Splice` splices raw rows verbatim from off-the-shelf GGUFs with **zero re-quantization** |
| **DualSparse-MoE** *(Cai et al., arXiv:2508.18376)* | Calibration-based major/minor sub-expert neuron partition + dynamic dual-threshold dropping (`2T-Drop`) in FP16/BF16 | Targets full-precision datacenter EP serving; does not address 2-bit/4-bit GGUF byte-splicing, 2-bit refusal/cross-lingual failure, or training-free 3-bit `NF3-ALS` Column-Major Dual-Skip |
| **Tensor-Level GGUF Splice** *(llama.cpp community, Sept. 2026)* | Zero-requantize byte-copy at whole-tensor granularity | Whole-tensor splicing cannot protect Hot neurons inside 2-bit experts or pair with uniform per-layer Cold-Only Gate-Skip (see Section 6A) |
| **HOBBIT** *(Tang et al., arXiv:2411.01433)* | Mixed-precision expert offloading, prefetch & cache in `llama.cpp` | Operates at whole-expert granularity; orthogonal to intra-expert row-splicing + Cold-Only Gate-Skip |
| **Intra-Expert vLLM** *(Park et al., arXiv:2605.08575)* / **MLSys 2025** *(Federici et al.)* / **TEAL** *(ICLR 2025)* / **CATS** *(COLM 2024)* | Dynamic threshold-based activation / neuron skipping | Do not couple uniform-precision skipping with zero-requantize Hot-Q4/Cold-IQ2 GGUF row-splicing (which we show prevents 2-bit refusal & cross-lingual failure) |
| **SGA-Sparse** *(Yin & Li, arXiv:2611.11223)* | Trained SwiGLU gates; notes `up` > `gate` at 85% sparsity on dense 3B | Trained over 30B tokens; Section 6B shows `gate` does not underperform `up` in our training-free ~32% Hot-Protected MoE regime (ties EN/Py PPL, lower Thai PPL, `+1.23 pp` Macro within noise) |

---

## Quickstart

### Install & Run Unit Tests (CPU, Zero GPU Needed)
```bash
git clone https://github.com/KIM2548TH/submoe-splice.git
cd submoe-splice
pip install -e ".[dev]"
pytest -v
# or without pytest:
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

### 1-Command Self-Benchmark on YOUR GPU (No 30 GB Model Download Needed!)
```bash
pip install -e ".[gpu]"   # or `pip install -e .` for CPU VRAM budget planner
submoe-bench              # auto-detects your GPU, measures live Triton kernels & PCIe H2D, projects 128K tok/s
submoe-bench --vram-gb 4 --ctx 131072
```

### How to Reproduce Our Exact Speeds (`llama.cpp` + `submoe-serve`)

> **Rules to Match Our Measured Speeds (Read First!):**
> 1. **NVIDIA GPUs: ALWAYS use a CUDA build (`-dev CUDA0`), NEVER Vulkan.** Switching Vulkan → CUDA alone boosts 4 GB 128K decode by **`+42%–51%`** (`19.1–22.2 → 31.1–31.6 tok/s`).
> 2. **Physical CPU cores only (`-t`).** On a 6C/12T Ryzen 5 6600H, `-t 6` is fastest; `-t 12` (hyperthreads) **drops speed `-30%`** (`33.4 → 23.5 tok/s`).
> 3. **`--moe-cache-cpu-share` depends on how the experts are loaded.** With default loading use **`0.80–0.98`**: `0.0` was slower than no cache at all on a 4 GB card (`31.35 tok/s`). With `-lm none` on a CUDA build use **`0`**: the card then looks up its own cache, which was 10 % faster on a GTX 1660 SUPER ([exp50](results/exp50_gtx1660s_in_graph/README.md)). That needs free RAM for all experts (about 12 GB) plus 4 GB, and has not been tested on 4 GB cards. `--auto-tune` tries both. At 124K on a 4 GB card use no cache at all ([exp56](results/exp56_laptop_v2/README.md)).
> 4. **32 GB RAM laptops:** Pair `SubMoE-T2` shard-1 (`15.12 GB`) with Unsloth's `11.52 GB` `IQ4_NL` shard-2 = **`26.64 GB` total** (`Exp 38`, 10.24 GB lower RAM footprint, `lm-eval 74.39%` vs `74.28%`, `p=0.822`).

#### 1. Easiest: 1-Command Auto-Tuned Server (`4 GB` / `6 GB` / `8 GB` / `12 GB` / `16+ GB` + RAM Detection)
```bash
# Instant profile (0s) — auto-enables dynamic MoE cache on 4 / 6 / 8 GB + detects RAM for shard-2 tip:
submoe-serve --hf kim2548TH/Qwen4-35B-A3B-SubMoE-T2-GGUF --ctx 131072 --dry-run

# Empirical steady-state auto-tune (a few minutes once, cached in ~/.cache/submoe/autotune.json):
# Measures free VRAM after a long prompt, then compares the expert cache (cpu-share 0.90/0.95/0.80, and 0 with -lm none
# on CUDA if RAM allows), a static layer split (8-12 GB cards) and MTP n_max (1/2/3). Stops early once the winner is clear.
submoe-serve \
  --model /path/to/Qwen4-35B-A3B-SubMoE-T2-00001-of-00002.gguf \
  --llama-server /path/to/cuda/llama-server \
  --dev CUDA0 --ctx 131072 --threads 6 --skip-tau 0.10 --auto-tune
```
*(Use `--workload code`, `prose`, or `balanced` [default]; add `--retune` to refresh cached measurements.)*

**AMD and Intel cards:** use a Vulkan build of `llama-server`. The size of the card and its free memory are read from `llama-server --list-devices`, so no extra tool is needed. If the wrong card is picked, name it with `--dev Vulkan1`; `--vram-gb 6` makes the tuner leave the rest of a larger card free.

#### 2. Exact Recipe: 4 GB NVIDIA laptop at **124K** and **64K** ([exp56](results/exp56_laptop_v2/README.md))
```bash
# 124K: a real 120,000-token prompt is read in about 4 minutes (480 tok/s), then 37-38 tok/s. 3,635 MiB of VRAM.
llama-server \
  -m /path/to/Qwen4-35B-A3B-SubMoE-T2-Fast-v2-00001-of-00002.gguf \
  -dev CUDA0 -ngl 99 -cmoe -lzm auto -fa on \
  -ctk q4_0 -ctv q4_0 -c 126976 -b 1024 -ub 1024 -t 6 -np 1 -cram 0 \
  --spec-type draft-mtp -ctkd q4_0 -ctvd q4_0 --spec-draft-n-max 1 --spec-draft-p-min 0.0 \
  --port 8080
```
For 64K use `-c 65536 -b 512 -ub 512 --moe-cache-mib 700 --moe-cache-cpu-share 0.90`: a 60,000-token prompt is read at 340 tok/s, then 40 to 45 tok/s.
Do not add the old `--moe-cache-mib 300` at 124K. It ran out of VRAM every time with v2.

#### 3. Exact Recipe — 4 GB NVIDIA Laptop @ **32K Context** (`51.5–55.4 tok/s` Code / `42.4–47.2 tok/s` Thai)
```bash
llama-server \
  -m /path/to/Qwen4-35B-A3B-SubMoE-T2-00001-of-00002.gguf \
  -dev CUDA0 -ngl 99 -cmoe -lzm auto -fa on \
  -ctk q4_0 -ctv q4_0 -c 32768 -b 512 -ub 256 -t 6 -np 1 \
  --moe-cache-mib 900 --moe-cache-cpu-share 0.90 \
  --spec-type draft-mtp -ctkd q4_0 -ctvd q4_0 --spec-draft-n-max 2 --spec-draft-p-min 0.0 \
  --port 8080
```
*(Use `--spec-draft-n-max 3` for pure coding workloads — up to `52.40–55.42 tok/s` Code.)*

#### 4. Exact Recipe — **6 GB / 8 GB GPU + 32 GB RAM** (Dynamic MoE Cache + `IQ4_NL` Shard-2 = `26.64 GB` Total)
```bash
# 6 GB VRAM @ 124K: --moe-cache-mib 1400 --spec-draft-n-max 1 (44.6 Code / 38.0 Thai @ 0K; prefill 175 tok/s, was 118 with -ub 256 and a 1800 MiB cache)
# 6 GB VRAM @ 64K : --moe-cache-mib 2100 --spec-draft-n-max 1 (46.2 Code / 41.7 Thai; prefill 176 tok/s)
# 6 GB NVIDIA @ 64K, 10 % faster than the line above (Exp 50, one GTX 1660 SUPER PC with 32 GB RAM): --moe-cache-mib 2500 --moe-cache-cpu-share 0 -lm none
# 6 GB VRAM @ 32K : --moe-cache-mib 2200 --spec-draft-n-max 2 (42.39 Code / 37.09 Thai)
# 8 GB VRAM @ 124K: --moe-cache-mib 3800 --spec-draft-n-max 1 -ub 512 (not measured on an 8 GB card)
# --spec-draft-n-max 2 or 3 is faster for code, but some NVIDIA PCs crash with it (llama.cpp issue 33673).
# Symlink Unsloth's 11.52 GB IQ4_NL shard-2 as `...-00002-of-00002.gguf` so total RAM stays 26.64 GB.
llama-server \
  -m /path/to/Qwen4-35B-A3B-SubMoE-T2-00001-of-00002.gguf \
  -dev CUDA0 -ngl 99 -cmoe -lzm auto -fa on \
  -ctk q4_0 -ctv q4_0 -c 126976 -b 1024 -ub 1024 -t 8 -np 1 \
  --moe-cache-mib 1400 --moe-cache-cpu-share 0.90 \
  --spec-type draft-mtp -ctkd q4_0 -ctvd q4_0 --spec-draft-n-max 1 --spec-draft-p-min 0.0 \
  --port 8080
```

#### 5. Exact Recipe — **16 GB GPU @ 128K** (`138.0 tok/s` / `3,038 tok/s` 123K prefill — 100% VRAM!)
```bash
llama-server -hf kim2548TH/Qwen4-35B-A3B-SubMoE-T2-GGUF -ngl 99 -fa on -ctk q4_0 -ctv q4_0 -c 131072 --port 8080
```

#### 6. Optional: Live 22% Dynamic SwiGLU Gate-Skip Patch (`SUBMOE_SKIP_TAU=0.10`)
```bash
git apply /path/to/submoe-splice/patches/llama_cpp_b13385_submoe_skip.patch
cmake --build build --target ggml-cpu -j$(nproc)
SUBMOE_SKIP_TAU=0.10 llama-server ...   # safe range 0.06–0.10; do NOT exceed 0.14 on 2-bit layers
```

### 1-Command Run Directly from Hugging Face (`llama.cpp` — Zero Custom Code!)
```bash
# Qwen4-35B-A3B SubMoE-T2 (15.12 GB shard-1 + ngram shard-2, 100% VRAM on 16 GB T4 or 4 GB @ 128K w/ -cmoe):
llama-server -hf kim2548TH/Qwen4-35B-A3B-SubMoE-T2-GGUF -ngl 99 -fa on -ctk q4_0 -ctv q4_0 -c 32768 --port 8080

# Qwen3-30B-A3B SubMoE-T2 (12.1 GB single-file GGUF, closes 91.1% of UD-IQ2_XXS -> Q4_K_S gap):
llama-server -hf kim2548TH/Qwen3-30B-A3B-SubMoE-T2-GGUF -ngl 99 -fa on -ctk q4_0 -ctv q4_0 -c 32768 --port 8080
```

### Build the Exact Verified Drop-In `SubMoE-T2.gguf` (Recommended for `llama.cpp` / Ollama / LM Studio — Zero Custom CUDA!)
```bash
# Dry-run exact output size & bpw using our saved 25/80 on-GGUF sensitivity list (zero GPU needed):
submoe-splice-gguf \
  --hot-gguf  /path/to/Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf \
  --cold-gguf /path/to/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf \
  --tensor-list configs/qwen4_t2_25tensors.json --dry-run

# Write the exact 15.12 GB standard .gguf (streams in 8 MiB chunks, <32 MB RAM, ready for llama.cpp / Ollama / HF):
# Includes an automatic shared-weight compatibility guard (F32 & Q8_0) that blocks co-adapted UD-* pairs by default.
submoe-splice-gguf \
  --hot-gguf  /path/to/Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf \
  --cold-gguf /path/to/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf \
  --tensor-list configs/qwen4_t2_25tensors.json \
  --out-gguf  ./Qwen4-35B-A3B-SubMoE-T2-00001-of-00002.gguf
# Shard-2 options (both symlinked as `-00002-of-00002.gguf`):
#   - 32 GB RAM laptops (recommended, Exp 38): Unsloth `11.52 GB` IQ4_NL shard-2 -> 26.64 GB total (74.39% vs 74.28%, p=0.822)
#   - >=48 GB RAM: ISTA-DASLab `21.76 GB` Q8_0 shard-2 -> 36.88 GB total
# Or use `--preset boundary --target-count 25` for zero-calibration T1 on any compatible MoE model.
```

### Dry-Run Exact Byte Size of a Zero-Requantize GGUF Row-Splice (Research / `A3`)
```bash
submoe-splice \
  --hot-gguf  /path/to/Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf \
  --cold-gguf /path/to/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf \
  --hot-frac 0.3125 \
  --dry-run
```

### Reproduce All Modal Cloud Benchmarks
```bash
modal run experiments/01_profile_qwen4.py          # Phase 1-2: 40-layer profiling & co-activation vs null
modal run experiments/03_real_gguf_head2head.py    # Real Unsloth & ISTA-DASLab GGUF head-to-head
modal run experiments/04_assembled_prototype.py    # Real text generation across 7 models
modal run experiments/05_4gb_124k_engine_bench.py  # 1-Launch Fused Triton Kernel + 4GB/124K offload bench
modal run experiments/06_standard_benchmarks.py    # ARC-Challenge, MMLU-STEM, GSM8K
```

---

## Repository Structure

```text
submoe-splice/
├── CORE_THESIS.md            # Locked v1.0-core-milestone scientific thesis & headline numbers
├── paper/submoe_splice.tex   # arXiv / MLSys-ready 2-column LaTeX technical report
├── docs/LLAMA_CPP_INTEGRATION.md # C++/CUDA integration blueprint for upstream llama.cpp / ik_llama.cpp
├── assets/                   # Crisp SVG publication figures generated from raw JSON
├── src/submoe/
│   ├── gguf_tensor_splicer.py# Drop-in standard GGUF v3 whole-tensor splicer CLI (`submoe-splice-gguf`, T1/T2)
│   ├── gguf_splicer.py       # Zero-requantize GGUF header parser & bit-exact row splicer CLI (`submoe-splice`)
│   ├── cuda_gguf_kernel.py   # Real GGML-byte single-path CUDA kernel (`vecdotq.cuh`, all 11 K/IQ types)
│   ├── spliced_loader.py     # End-to-end `.bin`+`indices.npz` executor w/ 1 KB `z_unperm` scatter into untouched `W_down`
│   ├── triton_fused_kernel.py# 1-Launch Fused Hot-INT4/Cold-INT2 + Straight-Line INT2 W_down Triton hardware proxy
│   ├── offload_engine.py     # 4 GB / 124K OffloadBudget, LFRU+CoAct Cache & Hybrid CPU/GPU Scheduler
│   ├── calibrator.py         # Offline Hot/Cold energy classifier, zero-loss verifier & partner map
│   ├── bench_cli.py          # 1-command GPU self-benchmark CLI (`submoe-bench`)
│   └── serve_cli.py          # 1-command auto-tuned 128K llama-server launcher (`submoe-serve`)
├── experiments/              # Reproducible Modal H200 / L4 experiment scripts (01..15)
├── results/                  # Complete raw JSON logs, full text generations & operating-point guide
├── scripts/generate_charts.py# Rebuilds all SVG charts directly from results/*.json
├── tests/test_serve_tuning.py # `submoe-serve` on AMD, Intel and Windows, and the choice of load mode
└── tests/test_submoe.py      # 0-skip unit tests (synthetic GGUF v3 tensor/row splice, compatibility guard, cache, budget, dispatch, serve CLI, RAM check & auto-tuner)
```

---

## Latest Benchmarks (`v4.0` + `16 GB 2.10×` E2E + `4 GB CUDA 35.5 tok/s`, Exp 26–33)

### A. Multi-Tier 4 / 6 / 8 / 16 GB VRAM @ 123K Context (`RX 9070 XT 16 GB + Ryzen 9950X`, unmodified `llama.cpp b13385`)

Measured with `122,880`-token real prompts (`results/exp32_nillapat_e2e_tiers/`, `results/exp33_e2e_4_6_8gb/`), median of 3 × 256 greedy tokens per language, `-ctk q4_0 -ctv q4_0 -fa on -c 131072`:

| VRAM Cap | `GSQ-RCO-Q4_K_S` (`20.92 GB`) | `GSQ-RCO-Q3_K_XXS` (`14.46 GB`) | **`SubMoE-T2.gguf` (`15.12 GB`)** |
| :--- | :---: | :---: | :---: |
| **4 GB** *(123K decode)* | `38.7` (`35.4`) tok/s · `0/40` GPU | `45.8` (`41.1`) tok/s · `0/40` GPU | **`46.8` (`41.9`) tok/s · `2/40` GPU (`3,925 MiB`, `+21%` vs Q4)** |
| **6 GB** *(123K decode)* | `41.9` (`38.3`) tok/s · `5/40` GPU | `51.0` (`45.5`) tok/s · `8/40` GPU | **`51.4` (`45.4`) tok/s · `8/40` GPU (`5,996 MiB`, `+23%` vs Q4)** |
| **8 GB** *(123K decode)* | `44.4` (`40.2`) tok/s · `10/40` GPU | `54.8` (`48.3`) tok/s · `16/40` GPU (`7,965 MiB`) | **`55.2` (`48.9`) tok/s · `15/40` GPU (`8,223 MiB`, `+24%` vs Q4)** |
| **★ 16 GB** *(decode / 123K prefill / 123K decode)* | `65.6` / `846.7` (`145s`) / `55.7` tok/s · `30/40` GPU (`16,027 MiB`) | `124.9` / `3,094.1` (`39.7s`) / `105.2` tok/s · `40/40` GPU (`13,866 MiB`) | **`138.0` (`2.10×` Q4!) / `3,038.2` (`3.59×`, `40.4s`) / `116.2` tok/s · `40/40` GPU (`14,497 MiB`, `+10.5%` vs `Q3_K_XXS`)** |

In the same `Exp 32` 57K PPL harness, **`SubMoE-T2`** (`EN 8.596 / Py 2.166 / Thai 17.716`) beats both `Q3_K_XXS` (`8.691 / 2.165 / 18.452`) and `IQ2_S` (`8.704 / 2.172 / 18.269`).

### B. Real 4 GB Laptop: `CUDA` vs `Vulkan` + MTP `p-min` Sweep (`RTX 3050 Ti 4 GB + Ryzen 5 6600H`, `UD-IQ2_XXS`, `-c 131072`)

`Exp 30` step-time profiling revealed that under Vulkan (`47.1 ms/tok`), CPU MoE took only **`16.2–16.6 ms` (~35%)** while non-MoE Vulkan dispatch/overhead took **`~30.7 ms` (~65%)** — and enabling `--moe-cache-mib 600` *slowed* decode (`47.1 → 65.5 ms/tok`) due to PCIe thrashing (`22.9 GB` uploaded per 200 tokens). Switching to a native **SM 8.6 CUDA** `libggml-cuda.so` build cuts non-MoE overhead nearly in half (`~15.5 ms`, `results/qwen4_exp33_laptop_cuda_vs_vulkan.json` & `results/qwen4_exp33b_laptop_cuda_mtp_sweep.json`):

| Runtime Configuration (`-c 131072`) | VRAM | Code (`tok/s`, accept) | Thai (`tok/s`, accept) | vs Vulkan Stock |
| :--- | :---: | :---: | :---: | :---: |
| Vulkan1 Stock (`MTP=0`) | `2,947 MiB` | `19.1 – 22.2` | `19.2 – 22.0` | `1.00×` |
| CUDA0 Stock (`MTP=0`, CUDA Graphs) | `3,230 MiB` | `31.1` | `30.3 – 31.6` | `+42% – +51%` |
| CUDA0 + `SUBMOE_SKIP_TAU=0.10` (`MTP=0`) | `3,230 MiB` | `32.8` | `31.0 – 32.1` | `+48% – +58%` |
| CUDA0 + `SKIP=0.10` + `MTP n_max=2, p_min=0.0` | `3,446 MiB` | `33.2 – 33.5` (`74.5%`) | `26.1 – 27.6` (`52.4%`) | — |
| CUDA0 + `SKIP=0.10` + `MTP n_max=3, p_min=0.0` | `3,446 MiB` | `32.2 – 34.3` (`71.7%`) | `23.3 – 24.3` (`42.2%`) | — |
| CUDA0 + `SKIP=0.10` + `MTP n_max=3, p_min=0.90` | `3,446 MiB` | `33.3 – 34.3` (`95.7%`) | `29.0 – 29.1` (`78.0%`) | — |
| **★ CUDA0 + `SKIP=0.10` + `MTP n_max=1, p_min=0.0`** | **`3,444 MiB`** | **`35.0 – 35.5` (`85.3%`)** | **`31.9 – 34.3` (`75–77%`)** | **`+60% – +70%`** |

### C. `v4.0` (`imatrix` Hot-25% `Col-Q4_0` + Cold-75% `Col-NF2`, Exp 26b–29 & 32)

Moving Hot/Cold mixed precision onto Column-Major `W_down` (where columns are independent) shrinks the model to **`~15.13 GB` (`2.99 bpw`)** and eliminates the 3rd `hi1` bitplane:
- **100% VRAM on 16 GB Tesla T4 (`Exp 27b`):** `14,415 / 15,360 MiB` peak (`0` MoE CPU offload, `40L Cold-L2 B=1 MoE = 3.858 ms`); on L4 (`cos = 0.999971`), `v4.0` beats `Q4_K_S`/`IQ2_S`/`v3.2` at `B=8` (`1.48× / 1.19× / 1.04×`) and `B=32` (`1.46× / 1.32× / 1.06×`), though `v3.2 NF3` remains faster at `B=1` (`36.73` vs `49.29 µs`).
- **CPU Integer AXPY AVX2 (`Exp 29`, `cos = 0.999948`):** **`1.44×` vs `Q4_0`** on Ryzen 5 6600H (`9.53` vs `13.71 ms`, matching `Q2_0` `9.48 ms`) and **`1.55×–1.71×` vs `Q4_0`** on Ryzen 9 9950X (`6.71` / `6.06 ms`).
- **Quality & Cross-Architecture (`Exp 26b, 28, 32`):** **`100.0%` (18/18) 124K bilingual NIAH** at `2.305 eff bpw`; `1,885Q` Paired Bootstrap `73.78%` Macro at 22% skip (`2.56 eff bpw`, indistinguishable from `IQ2_S`, `p=0.79`); **no outlier collapse on `Qwen3-30B-A3B`** (`EN 11.63` unprotected; `10.999 / 2.593 / 4.063` at `2.54 eff bpw` with Top-8 `Col-Q4_0` guard). *Honest tradeoff:* at 35% skip `v4.0` drops `-2.51 pp` vs `Q4_K_S` (`p=0.001`), and on EN PPL `v4.0` (`8.884`) trails drop-in `T2` (`8.596`) and `Q3_K_XXS` (`8.646` @ 22% skip, `75.46%` Macro) — making `T2` the best all-around Hugging Face release today.

### D. `Exp 38` (`26.64 GB` Total for 32 GB RAM Laptops) & `Exp 36` (Weight-Compatibility Audit + Guard)

Following [PR #2](results/independent_rtx5060_t2/README.md) (RTX 5060 8 GB / 32 GB RAM independent reproduction: `SubMoE-T2` **`30.2 tok/s`**, `+24%` vs `Q4_K_S` `24.4 tok/s`), we tested both (1) splicing Unsloth Dynamic v3.1 `UD-IQ2_XXS` + `UD-Q4_K_M` (`Exp 36`, `results/qwen4_exp36_unsloth_t2/summary.json`) and (2) pairing `GSQ-RCO SubMoE-T2` (`15.12 GB`) with Unsloth's `11.52 GB` `IQ4_NL` n-gram shard-2 (`Exp 38`, `results/qwen4_exp38_t2_iq4nl/summary.json`, verified `cosine = 0.997110`, `norm_ratio = 1.0008` vs `Q8_0` shard-2):

| Model (Shard 1 + Shard 2) | Total Size | EN / Py / Thai 57K PPL ↓ | 1,885Q `lm-eval` Macro (Micro) | 16 GB Code / Thai (tok/s) | 123K Prefill / Decode |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`GSQ-RCO SubMoE-T2` + `IQ4_NL` (`Exp 38`)** | **`26.64 GB`** | `8.615 / 2.164 / 17.763` | **`74.39%` (`72.79%`)** *(vs `Q8_0`: `+0.11pp, p=0.822`)* | `137.59 / 137.77` | **`3,051.2` (`40.3s`) / `116.31`** |
| `GSQ-RCO SubMoE-T2` + `Q8_0` (`Exp 32`) | `36.88 GB` | `8.596 / 2.166 / 17.716` | `74.28%` (`72.73%`) | **`137.91 / 137.96`** | `3,038.2` (`40.4s`) / `116.18` |
| `GSQ-RCO Q4_K_S` + `Q8_0` (`Exp 32`) | `42.68 GB` | `8.421 / 2.159 / 17.427` | `75.09%` (`73.21%`) *(vs `T2+IQ4_NL`: `-0.69pp, p=0.306`)* | `65.59 / 65.57` | `846.7` (`145.1s`) / `55.69` |
| `Unsloth UD-IQ2_XXS` (`Exp 36`) | `23.40 GB` | `7.889 / 2.123 / 16.716` | `73.73%` (`71.88%`) *(`-1.47pp` vs `UD-Q4_K_M`, `p=0.033`)* | `141.05 / 142.07` | `3,037.7` (`40.5s`) / `118.55` |
| *Negative:* `Unsloth SubMoE-T2` (`Exp 36`, 216 tensors) | `26.31 GB` | `8.817 / 2.185 / 18.553` | `73.20%` (`71.35%`) *(`-2.00pp` vs `UD-Q4_K_M`, `p=0.007`)* | `121.01 / 121.18` | `3,006.6` (`40.9s`) / `103.85` |
| `Unsloth UD-Q4_K_M` (`Exp 36`) | `35.18 GB` | `8.402 / 2.161 / 17.229` | **`75.19%` (`73.21%`)** | `53.57 / 53.35` | `651.7` (`188.6s`) / `45.28` |

*Two key findings:*
1. **32 GB RAM Fix (`Exp 38`):** Pairing `GSQ-RCO SubMoE-T2` with `IQ4_NL` shard-2 saves **`10.24 GB` RAM** with zero quality or speed regression (`+0.11pp`, `p=0.822`).
2. **Why `UD-*` splicing regressed (`Exp 36`) & New Compatibility Guard:** `GSQ-RCO` pairs share **`280/280`** byte-identical `Q8_0` tensors, whereas Unsloth Dynamic v3.1 (`UD-IQ2_XXS` vs `UD-Q4_K_M`) shares **`0/232`** (`rel_L2 = 0.0036–0.0045`, `cos ≈ 0.99999`), indicating per-quant co-adaptation (which also explains why `UD-IQ2_XXS` posts unusually low PPL `7.889` while losing `-1.47pp` to `UD-Q4_K_M` on `1,885Q lm-eval`, `p=0.033`). `submoe-splice-gguf` now runs `check_weight_compatibility()` automatically and refuses incompatible pairs unless `--allow-incompatible` is passed.

### E. `Exp 34–35b`: Honest End-to-End `llama.cpp` Dual-Skip Prototypes (`patches/`)

Research patches are saved under `patches/` for transparency (not yet recommended over stock `SubMoE-T2` / `SUBMOE_SKIP_TAU`):
- **CPU Online-Repack `Col-Q4_0` (`Exp 34b`, `results/qwen4_exp34b_online_repack_colq4_nillapat.jsonl`, Ryzen 9 9950X):** Exact dual-skip worked and sped up over dense `Col-Q4_0` (`SubMoE_T2`: `40.38 → 41.11 → 42.17 tok/s`, **`+4.4%`**; `Q4_K_S`: `36.29 → 36.78 → 37.41 tok/s`, **`+3.1%`**), **but lost E2E to stock `CPU_REPACK`** (`SubMoE_T2` `44.87–45.26`, `Q4_K_S` `40.86–40.93`, `-6.9% to -8.6%`) due to `4.5 bpw` expansion + AXPY overhead at `22–33%` sparsity.
- **CUDA In-VRAM `Col-Q4_0` / `Col-NF3` (`Exp 35b`, `results/qwen4_exp35_cuda_dualskip_rtx2080ti.jsonl`, `4× RTX 2080 Ti` 44 GB SM 7.5):** Fixed `Col-NF3` warp-shuffle divergence (PPL `8.44 → 6.3552`, `29.1 → 71.56 tok/s`). Dual-skip (`17.3–22.2%` actual skip) speeds up column-major `W_down` by **`+4.4%–6.1%`** (`SubMoE_T2`: `Col-Q4_0` `70.60 → 74.26`, `Col-NF3` `68.57 → 71.56`; `Q4_K_S`: `Col-Q4_0` `65.30 → 68.67`, `Col-NF3` `62.50 → 66.31`; PPL `6.2315` stock vs `6.2519` `colq4_ds10` / `6.4074` `colnf3_ds10`), but still trails stock row-major `SubMoE_T2` (`75.78 tok/s`) at `B=1` and the prototype currently retains the original `W_down` buffer (`+4.48–5.76 GB` VRAM).

### F. `Exp 39–40`: 4 GB Laptop Lossless MoE VRAM Cache, Steady-State Auto-Tuner (`submoe-serve --auto-tune`) & Real Filled 120K E2E

Built-in `--moe-cache-mib` + `--moe-cache-cpu-share` tuning on a real RTX 3050 Ti 4 GB laptop (`CUDA0`, `UD-IQ2_XXS`, `SUBMOE_SKIP_TAU=0.10`, `results/qwen4_exp39_laptop_cuda_cache_tuning.json`, `results/qwen4_exp39b_laptop_share_mtp_skip.json`):
- **128K ctx (`-c 131072`, `350 MiB` cache, `MTP n_max=1`):** `-cmoe` baseline (`33.43` Code / `31.55` Thai) jumps into a lossless plateau across `cpu-share=0.80–0.98`, peaking at **`42.44` Code / `37.10` Thai** (`share=0.98`, `+27%` vs `-cmoe`; `share=0.90`: `39.57 / 38.75`).
- **32K ctx (`-c 32768`, `900 MiB` cache, `share=0.90`):** Higher VRAM headroom unlocks deeper MTP drafting — `MTP n_max=2` hits **`51.47` Code / `42.35` Thai** and `n_max=3` hits **`52.40` Code** / `39.72` Thai (vs `-cmoe` `31.54 / 29.30`).
- **Steady-State Auto-Tuner (`submoe-serve --auto-tune` v2):** Probes full-batch (`>512` tok) prefill scratch VRAM headroom (`250 MiB` safety reserve) before sizing `--moe-cache-mib`, and uses cache/share-adaptive warmup (`recommended_warmup_tokens`) to prevent cold-cache bias at high `cpu-share`. On RTX 3050 Ti @ 124K (`-c 126976`), it automatically selects `cache=300 MiB, cpu-share=0.80, mtp_n_max=1` (`code=41.18, prose=37.94, score=39.53` vs `-cmoe` `32.15 / 28.99`, `+29.5%`).

Validated end-to-end on a **real filled `120,036`-token bilingual haystack** (`Exp 40`, `results/qwen4_exp40_laptop_real_124k_filled_e2e.json`, `-c 126976`, `tau=0.10`, `MTP n_max=1`, needle buried at ~60K depth):

| Metric (`RTX 3050 Ti 4 GB`, `CUDA0`) | `-cmoe` Baseline | `autotuned_124k` (`300 MiB, share=0.80`) | Delta |
| :--- | :---: | :---: | :---: |
| 0K Long Code (`384 tok`) | `28.24 tok/s` | **`32.36 tok/s`** | **`+14.6%`** |
| 0K Long Thai (`384 tok`) | `25.62 tok/s` | **`31.55 tok/s`** | **`+23.1%`** |
| 120K Turn 1 Prefill (`120,036 tok`) | `253.39 tok/s` (`473.7s`) | **`254.55 tok/s`** (`471.6s`) | `+0.5%` (no penalty) |
| 120K Turn 1 Decode (`61/86 tok`) | `25.51 tok/s` | **`26.46 tok/s`** | `+3.7%` |
| **120K Turn 2 Decode (`cache_n=120,045`, `256 tok`)** | `26.46 tok/s` | **`30.74 tok/s`** | **`+16.2%`** |
| Peak VRAM / Needle Retrieval (@ 60K) | `3,336 MiB` / **PASS** | **`3,678 MiB`** / **PASS** | Zero OOM |

*(Note: Sustained 384-tok laptop runs are lower than 160-tok auto-tune probes for both configs due to thermal/power throttling and broader expert working set, but the relative cache gain holds cleanly at both 0K and filled 120K KV.)*

### G. `Exp 37 & 37c`: Cross-Model Frontier Validation (`Qwen3.8-Flash-Next 125B`, `2× RX 9070 XT` 32 GB)

Weight-compatibility verified between `GSQ-RCO-Q2_0` (`37.62 GB`) and `GSQ-RCO-IQ3_S` (`54.82 GB`): **`F32 292/292`, `Q8_0 1/1`**. Spliced **`SubMoE-T2-42GB`** (`41.89 GB`, `254/1,223` tensors: `239` non-MoE + `15` MoE) using a fixed heuristic splice (`results/qwen38_exp37_t2_42gb/summary.json`):
- **WikiText-2 PPL (32 chunks):** `Q2_0` `2.9838 ± 0.0678` → **`SubMoE-T2-42GB` `2.8543 ± 0.0635`** (**`21.4%`** gap closed toward `IQ3_S` `2.3795 ± 0.0496`; sensitivity-ranked knapsack splicing is planned to close more of this gap).
- **`llama-bench` 32 GB hybrid (`pp512 / tg128`):** `SubMoE-T2-42GB` (`-ncmoe 22`) **`254.32 / 24.75 tok/s`** (**`+27.1% / +40.4%`** vs `IQ3_S` `-ncmoe 30` `200.06 / 17.63`; `Q2_0` `-ncmoe 14` `494.84 / 29.52`).
- **Real E2E `llama-server` `cache20g_s90` (`Exp 37c`, `exp37c_e2e_cache.jsonl`, run 1 cold → run 2 warmed):** `SubMoE-T2-42GB` `23.64→27.54` Code / `25.43→27.49` Thai (**`+12.2%`** vs `-ncmoe 22` `24.54`), and `IQ3_S` `23.20→26.69` Code / `24.67→25.62` Thai (**`+62.0%`** vs `-ncmoe 30` `16.48`), confirming both large cache gains on VRAM-spilled 125B models and cold-cache warmup behavior (`Q2_0`: `25.20→29.07` vs `-ncmoe 14` `29.26`; `tau=0.10` roughly neutral in cached mode).

### H. `Exp 41–42b` & `Exp 29b`: Real 6 GB VRAM + 32 GB RAM (`GTX 1660 SUPER` + `i7-11700` `AVX-512`)

Verified on **both** a 6 GB-capped `RTX 2080 Ti` (`--mem=32G` cgroup, `Exp 41`, `results/qwen4_exp41_nillapat_6gb_32gram.json`) and a **physical `GTX 1660 SUPER 6 GB` + `i7-11700` + `32 GB Windows RAM` (`b13683 CUDA 12.4`, `Exp 42/42b`, `results/qwen4_exp42_gtx1660super_i7_11700_32gb.json`, `results/qwen4_exp42b_gtx1660super_real_120k.json`)**, running **`SubMoE-T2 + IQ4_NL` (`26.64 GB`)** at **124K (`-c 126976`)**:

| Platform (`6 GB VRAM + 32 GB RAM`) | Config | 0K Code / Thai (`tok/s`) | Filled `120K` Prefill / Turn 2 Decode | Peak VRAM / Needle |
| :--- | :--- | :---: | :---: | :---: |
| Nillapat 6 GB Cap (Xeon DDR4) | `-ncmoe 34, MTP=1` *(note: `-ncmoe 32` = 6,698 MiB!)* | `25.46 / 24.07` | `252.2` / `23.51 tok/s` | `6,072 MiB` / PASS |
| **Nillapat 6 GB Cap (Xeon DDR4)** | **`cache=2,000, s=0.90, MTP=1`** | **`40.90 / 39.39`** (`+62.1%`) | `225.9` / **`30.22 tok/s`** (**`+28.5%`**) | **`5,522 MiB`** / PASS |
| `GTX 1660 SUPER` 6 GB (i7-11700) | `-cmoe -t 6, MTP=1` | `21.09 / 20.57` | `92.6` / `19.47 tok/s` | `3,879 MiB` / PASS |
| **`GTX 1660 SUPER` 6 GB (i7-11700)** | **`cache=1,800, s=0.90, MTP=1` (124K)** | **`37.70 / 35.77`** (**`+91.7%`** vs t=8) | **`101.8`** / **`34.64 tok/s`** (**`1.78×`**!) | **`5,675 MiB`** / PASS |
| **`GTX 1660 SUPER` 6 GB, T2-Fast-v2 (`Exp 48`)** | **`-ub 1024, cache=1,400, s=0.90, MTP=1` (124K)** | — | **`165.2`** / **`35.39 tok/s`** | `5,873 MiB` / PASS |
| `GTX 1660 SUPER` 6 GB, T2-Fast-v2 (`Exp 57`) | `-ub 1024, cache=1,400, s=0.90, MTP=1` (124K) | `45.0 / 41.4` | `155.1` / `37.7` code, `33.3` Thai | `5,853 MiB` / PASS |
| `GTX 1660 SUPER` 6 GB, T2-Fast-v2 (`Exp 57`) | `-ub 1024, cache=1,300, s=0, -lm none, MTP=1` (124K) | `44.0 / 45.5` | `152.7` / `36.4` code, `35.5` Thai | `5,759 MiB` / PASS |
| `GTX 1660 SUPER` 6 GB, T2-Fast-v2 (`Exp 57`) | `-ub 1024, cache=2,500, s=0, -lm none, MTP=1` (64K, `60,049`-token prompt) | — | `153.5` / `43.9` code, `41.1` Thai | `5,799 MiB` / PASS |
| **`GTX 1660 SUPER` 6 GB (i7-11700)** | **`cache=2,200, s=0.90, MTP=2` (32K)** | **`42.39 / 37.09`** | — | `5,291 MiB` |

- **Intel `i7-11700` `AVX-512` `v4.0` Integer AXPY (`Exp 29b`, `results/qwen4_exp29b_i7_11700_avx512.txt`, `cos = 0.999948`):** Cold DDR4 (`24.8 GB/s` cap) hits **`1.44×–1.64×` vs `Q4_0`** (`v4.0 2-bit GU 13.92 ms` vs `Q4 22.80 ms`), and L2-cached compute-only speeds up **`+12.2%–14.3%` over AVX2** (`5.89–5.94` vs `6.61–6.79 ms`).

---

## Honest Limitations & Roadmap

### Current Limitations & Explicit Open Checklist
1. **Hardware Regime Dependence (Consumer 4–24 GB vs. High-HBM Datacenter GPUs):** On bandwidth- and VRAM-constrained GPUs (4 GB–24 GB: RTX 3050 Ti, T4, L4), `SubMoE-T2`, `T_SKIP`, and `v3.2 NF3-ALS` deliver clear end-to-end wins (`+29.7%` decode / `2.31×` prefill on 16 GB T4; `1.26×` @ Cold-L2 40L `B=1` and `1.22×–1.63×` vs `Q4_K_S` / `1.19×–1.40×` vs `IQ2_S` across `B=4..32` on L4). Conversely, independent Colab A100 reproduction ([PR #1](results/independent_colab_a100/README.md)) confirms that on 1.55–4.8 TB/s datacenter HBM GPUs (A100/H200), IQ2 LUT decode compute dominates over bandwidth savings; writing Marlin-style Tensor Core kernels for high-HBM datacenter GPUs is explicitly left to future work while our runtime focuses on 4 GB–24 GB consumer and mid-tier GPUs (with explicit auto-dispatch `B <= 32 → Dual-Skip`, `B > 32 → Dense GEMM`).
2. **`T_SKIP` Requires a Fused Gate+Up Kernel:** While `SubMoE-T2.gguf` runs **100% unmodified** in stock `llama.cpp` / Ollama / LM Studio, activating uniform 22% Gate-Skip (`T_SKIP`) currently runs via our single-path CUDA kernel `submoe_gguf_cuda.tensor_splice_moe_forward` ([cuda_gguf_kernel.py](src/submoe/cuda_gguf_kernel.py)). Adding a `--submoe-gate-skip` flag to upstream `llama.cpp` (fusing `ffn_gate_exps` + `ffn_up_exps` in `mmvq.cu`) is the next engineering step.
3. **Validated & Remaining Open Checklist:**
   - ✅ **Cross-architecture generalization (`Exp 24 + 24b`):** Replicated on `Qwen/Qwen3-30B-A3B` (`48L × 128E`, pure full attention), validating `v2.6 T_SKIP` (`91.1%` EN gap closed) and discovering automatic Top-16.7% Outlier `Col-Q4_0` + `RN-NF3-ALS` protection (`333.5 → 10.771`).
   - ✅ **124K Long-Context NIAH & All-Pairs Paired Bootstrap (`Exp 23`):** Evaluated `32K/64K/124K` bilingual EN+Thai NIAH and 10,000-resample Paired Bootstrap (`N = 1,885`, `log_samples=True`) across all 5 headline models (`Q4_K_S`, `IQ2_S`, `v2.6 T_SKIP`, `v3.2 NF3 22%`, `v3.2 NF3 35%`).
   - ⏳ **Remaining Open Future Work:** Size-matched `~3-bit` `GSQ-RCO` (`Q2_K_XL` / `IQ3_XXS`) end-to-end `llama.cpp` comparison, full un-subsampled GSM8K/MMLU, Marlin Tensor Core kernels for H200/A100, and native `llama.cpp` dynamic per-expert VRAM cache integration.
4. **Host RAM Floor on Consumer Laptops:** Full 128K offloading with zero SSD swap requires ≥24–32 GB host RAM (to hold both the ~15 GB spliced MoE experts and Qwen4's PLE/ngram table cleanly in RAM/mmap).

### Planned Roadmap
- [ ] **Native `llama.cpp` / `ik_llama.cpp` C++/CUDA PR:** Dynamic Per-Expert LFRU VRAM Cache + Spliced GGUF loader (see [docs/LLAMA_CPP_INTEGRATION.md](docs/LLAMA_CPP_INTEGRATION.md)).
- [ ] **`vLLM` / `SGLang` Triton MoE Plug-In:** Drop-in `FusedMoE` dispatch using our 1-launch Triton kernels for 16 GB T4 / 24 GB L4 serving.
- [ ] **Cross-Architecture Validation:** Replicate Zero-Requantize Row-Splicing + Hot-Protected Cold-Skip on a second fine-grained MoE family (e.g., `Qwen3-30B-A3B`).
- [ ] **Full-Split `lm-eval` Suite:** Expand from 1,885Q/model to full un-subsampled test splits for journal publication.

---

## Citation

```bibtex
@misc{submoe_splice_2026,
  title   = {SubMoE-Splice: Zero-Requantize Intra-Expert Row-Splicing and Hot-Protected Dynamic Gate-Skip for 4GB VRAM MoE Inference},
  year    = {2026},
  note    = {Empirical study and prototype on Qwen4-35B-A3B}
}
```
