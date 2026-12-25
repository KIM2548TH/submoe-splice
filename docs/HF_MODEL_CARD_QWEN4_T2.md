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

## New: SubMoE-T2-Fast-v2 (preview, 25 December 2026)

A second build in this repo, for the same cards as T2. T2 is unchanged and still here.

| | **T2-Fast-v2** | T2 | GSQ-RCO-Q3_K_XXS | GSQ-RCO-Q4_K_S |
|---|---|---|---|---|
| Shard 1 | **15.28 GB** | 15.12 GB | 14.46 GB | 20.92 GB |
| All 29,793 questions, mean of 5 zero-shot tasks | 76.62 | 76.63 | 75.91 | 76.52 |
| All 29,793 questions, share answered correctly | 80.58 | 80.77 | 80.32 | **81.37** |
| 1,885-question subset, mean of 5 tasks | 76.36 | 74.28 | 74.73 | 75.09 |
| 123K prompt on a 16 GB RX 9070 XT, reading / writing tok/s | **3,119 / 117** | 3,045 / 116 | 3,094 / 105 (earlier run) | 847 / 56 (does not fit, 30 of 40 layers on GPU) |
| 6 GB GTX 1660 SUPER, 64K context, reading / writing code / writing Thai tok/s | **187 / 48.7 / 41.5** | 175 / 44.0 / 38.6 | not measured | not measured |

- On the full exam v2 scores higher than Q3_K_XXS (+0.70 points, p = 0.005) and ties with T2 (-0.01, p = 0.98). Against Q4_K_S the mean of the tasks is a tie (+0.10, p = 0.74), but Q4_K_S answers 0.79 points more of the questions correctly (p < 0.0001). [Details](https://github.com/KIM2548TH/submoe-splice/blob/main/results/exp46_speed/README.md)
- **Correction:** this card first said v2 is better than T2 (+2.08 points). That came from the 1,885-question subset and the full exam does not confirm it. What v2 has over T2 is writing speed on the 6 GB card.
- The 6 GB numbers are medians of two runs with one code and one Thai prompt, so read them as "not slower, probably a little faster". A real 120K-token prompt on that card takes 12.1 minutes (165 tok/s), and the next answer comes at 35 tok/s. [Raw data](https://github.com/KIM2548TH/submoe-splice/tree/main/results/exp48_gtx1660s_batch)
- **Not tested yet:** `GSQ-RCO-IQ3_XXS`, which is about the same size; hard reasoning and coding exams; 4 GB and 8 GB cards.
- It is a splice of ISTA-DASLab's official [GSQ-RCO](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) files, with no retraining and no new quantization, so the credit for the quantized weights is theirs.

```bash
# 16 GB card
llama-server -hf kim2548TH/Qwen4-35B-A3B-SubMoE-T2-GGUF \
  --hf-file Qwen4-35B-A3B-SubMoE-T2-Fast-v2-00001-of-00002.gguf \
  -ngl 99 -fa on -ctk q4_0 -ctv q4_0 -c 131072 --port 8080
```
For 4 to 8 GB cards use the recipes below with this file name. The plain `-hf` command without `--hf-file` still gives you T2.

**Save a 21.76 GB download.** Shard 2 is the n-gram table and is the same file for T2 and v2. If you already have T2, download only shard 1 of v2 and link the old shard 2 to the new name:
```bash
ln Qwen4-35B-A3B-SubMoE-T2-00002-of-00002.gguf Qwen4-35B-A3B-SubMoE-T2-Fast-v2-00002-of-00002.gguf   # Windows: mklink /H NEW OLD
```
With 32 GB of RAM, use Unsloth's 11.52 GB `IQ4_NL` table as shard 2 instead (see the 4 GB section).


> **⚡ Two Ways to Run SubMoE-Splice (Important!):**
> | Mode | Where to Get It | Key Highlights |
> | :--- | :--- | :--- |
> | **Option 1 — Drop-In Today (`v2.6 SubMoE-T2.gguf`)** | **This Hugging Face repo** *(zero custom code, stock `llama.cpp` / Ollama / LM Studio)* | `15.12 GB` shard-1 (`-27.7%` vs `Q4_K_S`) · **`26.64 GB` total w/ `IQ4_NL` shard-2 for 32 GB RAM laptops (`Exp 38`, `-10.24 GB` RAM!)** · **16 GB RX 9070 XT @ 123K: `138.0 tok/s` (`2.10×` vs Q4) / `3,038 tok/s` prefill (`3.59×`) / `+10.5%` vs `Q3_K_XXS`** · **16 GB T4: `53.2 tok/s` (`+29.7%`)** · **4 GB RTX 3050 Ti CUDA: `42.4 tok/s` @ 128K (`+91%` vs Vulkan!), `51.5–55.4 tok/s` @ 32K, `30.74 tok/s` @ real filled `120K` (`100%` needle, lossless!)** |
> | **Option 2 — Full Dual-Skip Engine (`v3.2 NF3-ALS` & `v4.0 Hot-ColQ4/Cold-NF2`)** | **[GitHub: `KIM2548TH/submoe-splice`](https://github.com/KIM2548TH/submoe-splice)** *(CUDA kernel + `libggml-cpu.so` skip patch + weight-compatibility guard)* | **`v4.0` fits 16 GB T4 100% VRAM (`14.4 / 15.36 GiB`)**, **`1.44×–1.71×` CPU Integer AXPY AVX2 vs Q4**, **`100%` (18/18) 124K bilingual NIAH** · **`v3.2` beats `Q4_K_S` & `IQ2_S` from `B=1` (`1.26×`) to `B=32` (`1.63×`)** |

**Zero-training, zero-requantize bit-exact GGUF whole-tensor splice** built with [**SubMoE-Splice**](https://github.com/KIM2548TH/submoe-splice) ([Paper PDF](https://github.com/KIM2548TH/submoe-splice/releases/tag/v3.3-arxiv-ready)) from two official [ISTA-DASLab GSQ-RCO GGUFs](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF):
- **Base (55/80 MoE Gate/Up + all `W_down`):** `Qwen4-35B-A3B-GSQ-RCO-IQ2_S` (`2.50 bpw`)
- **Upgraded (25/80 sensitivity-selected MoE Gate/Up tensors via [`configs/qwen4_t2_25tensors.json`](https://github.com/KIM2548TH/submoe-splice/blob/main/configs/qwen4_t2_25tensors.json)):** `Qwen4-35B-A3B-GSQ-RCO-Q4_K_S` (`4.33 bpw`)
- **Resulting Shard-1 Size:** **`15.12 GB`** (`2.97 bpw` MoE — **`-5.80 GB` / `-27.7%` smaller than `Q4_K_S` `20.92 GB`**)
- **100% Standard GGUF v3:** Runs **unmodified** in stock `llama.cpp`, Ollama, LM Studio, and KoboldCpp!

---

## Verified End-to-End Benchmarks (Unmodified `llama.cpp`)

### 1. Multi-Tier 4 / 6 / 8 / 16 GB VRAM @ 123K Context (`RX 9070 XT 16 GB + Ryzen 9950X`, `llama.cpp b13385` Vulkan, 122,880-token prompt)

| VRAM Cap | `GSQ-RCO-Q4_K_S` (`20.92 GB`) | `GSQ-RCO-Q3_K_XXS` (`14.46 GB`) | **`SubMoE-T2.gguf` (`15.12 GB`, THIS REPO)** |
| :--- | :---: | :---: | :---: |
| **4 GB** *(123K decode)* | `38.7` (`35.4`) tok/s · `0/40` GPU | `45.8` (`41.1`) tok/s · `0/40` GPU | **`46.8` (`41.9`) tok/s · `2/40` GPU (`3,925 MiB`, `+21%` vs Q4)** |
| **6 GB** *(123K decode)* | `41.9` (`38.3`) tok/s · `5/40` GPU | `51.0` (`45.5`) tok/s · `8/40` GPU | **`51.4` (`45.4`) tok/s · `8/40` GPU (`5,996 MiB`, `+23%` vs Q4)** |
| **8 GB** *(123K decode)* | `44.4` (`40.2`) tok/s · `10/40` GPU | `54.8` (`48.3`) tok/s · `16/40` GPU (`7,965 MiB`) | **`55.2` (`48.9`) tok/s · `15/40` GPU (`8,223 MiB`, `+24%` vs Q4)** |
| **★ 16 GB** *(decode / 123K prefill / 123K decode)* | `65.6` / `846.7` (`145s`) / `55.7` tok/s · `30/40` GPU (`16,027 MiB`) | `124.9` / `3,094.1` (`39.7s`) / `105.2` tok/s · `40/40` GPU (`13,866 MiB`) | **`138.0` (`2.10×` Q4!) / `3,038.2` (`3.59×`, `40.4s`) / `116.2` tok/s · `40/40` GPU (`14,497 MiB`, `+10.5%` vs `Q3_K_XXS`)** |

*(Also measured in the same `Exp 32` 57K PPL harness: `SubMoE-T2` achieves **EN `8.596` / Py `2.166` / Thai `17.716`**, outperforming both `Q3_K_XXS` (`8.691 / 2.165 / 18.452`) and `IQ2_S` (`8.704 / 2.172 / 18.269`) while being `+10.5%` faster than `Q3_K_XXS` on 16 GB!)*

### 2. Cloud GPU & Real 4 GB Laptop (`RTX 3050 Ti 4 GB` CUDA vs Vulkan @ 128K Context)

| Hardware Tier | `GSQ-RCO-IQ2_S` (`13.39 GB`) | **`SubMoE-T2.gguf` (`15.12 GB`, THIS REPO)** | `GSQ-RCO-Q4_K_S` (`20.92 GB`) |
| :--- | :---: | :---: | :---: |
| **16 GB Tesla T4 (`tg128` / `pp512`, `b13526`)** | Fits (`11.8 GiB`) | **100% VRAM (`13,504 / 15,360 MiB`) · `53.18` / `904.0 tok/s` (`+29.7%` / `2.31×`)** | ❌ OOM (`18,510 MiB`) → `41.00` / `390.8` (`-ncmoe 14`) |
| **24 GB NVIDIA L4 (`tg128` / `pp512`, `b13526`)** | `73.05` / `1,966.7 tok/s` | **`71.52` (`+18.6%` vs Q4) / `2,222.6 tok/s` (`+13.0%` vs IQ2)** | `60.28` / `2,265.1 tok/s` |
| **4 GB VRAM @ 128K (`-ncmoe 40 -ctk q4_0 -ctv q4_0`)** | `2,411 MiB` | **`2,411 MiB` (`-641 MiB` vs Q4) · `315.8 tok/s` prefill (`+54.9%`) · `24.5–25.5 tok/s`** | `3,053 MiB` · `203.9 tok/s` prefill |
| **Official `llama-perplexity` (WikiText-2, 48 chunks) ↓** | `7.3904` | **`7.3203`** | `7.0955` |
| **57K Held-Out PPL (EN / Py / Thai, `Exp 16/23`) ↓** | `8.793 / 2.167 / 18.108` | **`8.708 / 2.164 / 17.567`** *(closes `+64%` Thai gap!)* | `8.538 / 2.157 / 17.267` |

**Real 4 GB NVIDIA Laptop Speedup (`RTX 3050 Ti 4 GB + Ryzen 5 6600H`, `UD-IQ2_XXS`, `Exp 33 / 39 / 39b / 40`):**

| Runtime Stack & Context | VRAM | Code (`tok/s`) | Thai (`tok/s`) | vs Vulkan Stock |
| :--- | :---: | :---: | :---: | :---: |
| Vulkan1 Stock (`-c 131072`, `MTP=0`) | `2,947 MiB` | `19.1 – 22.2` | `19.2 – 22.0` | `1.00×` |
| CUDA0 Stock (`-c 131072`, `MTP=0`, CUDA Graphs) | `3,230 MiB` | `31.1` | `30.3 – 31.6` | `+42% – +51%` |
| CUDA0 `-cmoe` + `SKIP=0.10` + `MTP n_max=1` (`-c 131072`) | `3,444 MiB` | `32.15 – 35.5` | `28.99 – 34.3` | `+60% – +70%` |
| CUDA0 + Cache `350 MiB`, **`cpu-share=0.0`** *(thrashing!)* | `3,794 MiB` | `31.35` | `32.00` | *(do NOT use `0.0`!)* |
| **★ CUDA0 + Cache `350 MiB`, `cpu-share=0.90–0.98` (`-c 131072`, `MTP=1`)** | **`3,782 MiB`** | **`39.6 – 42.44`** | **`37.1 – 39.34`** | **`+75% – +91%` (lossless!)** |
| **★ CUDA0 + Cache `900 MiB`, `cpu-share=0.90` (`-c 32768`, `MTP n_max=2`)** | **`3,780 MiB`** | **`51.47`** *(n=3: `52.40–55.42`)* | **`42.35`** *(n=1: `42.4–47.2`)* | **cache unlocks MTP `n=2/3`!** |
| **Real Filled `120,036`-tok Haystack (`-c 126976`, `Exp 40` Turn 2)** | **`3,678 MiB`** | **`30.74 tok/s`** *(vs `-cmoe` `26.46`, **`+16.2%`**)* | **Prefill `254.55 tok/s` (`471.6s`)** | **Needle 100% PASS, 0 OOM** |

**Real 6 GB Desktop (`GTX 1660 SUPER 6 GB + i7-11700 + 32 GB Windows RAM`, `SubMoE-T2 + IQ4_NL = 26.64 GB`, `b13683 CUDA 12.4`, `Exp 42 / 42b`):**

| Mode | Context | Code / Thai (`tok/s`) | Filled `119,989`-tok Turn 2 Decode | Peak VRAM / Needle |
| :--- | :---: | :---: | :---: | :---: |
| `-cmoe -t 6` (`MTP n_max=1`) | `124K` | `21.09 / 20.57` | `19.47 tok/s` (`pp=92.63 tok/s`) | `3,879 MiB` / PASS |
| **★ `--moe-cache-mib 1800 --moe-cache-cpu-share 0.90` (`MTP=1`)** | **`124K`** | **`37.70 / 35.77`** (**`+91.7%`** vs t=8!) | **`34.64 tok/s` (`1.78×`!, `pp=101.78 tok/s`)** | **`5,675 MiB`** / **PASS** |
| **★ T2-Fast-v2, `-ub 1024 --moe-cache-mib 1400 --moe-cache-cpu-share 0.90` (`MTP=1`, `Exp 48`)** | **`124K`** | — | **`35.39 tok/s` (`pp=165.2 tok/s`)** | `5,873 MiB` / PASS |
| **★ `--moe-cache-mib 2200 --moe-cache-cpu-share 0.90` (`MTP=2`)** | **`32K`** | **`42.39 / 37.09`** | — | `5,291 MiB` |

*(At 128K on 4 GB VRAM, `--moe-cache-cpu-share 0.80–0.98` forms a fast lossless plateau and beats `share=0.0` [PCIe thrashing] and `share=1.0` [frozen cache]. On 32K where `900–1,200 MiB` fits in VRAM, caching unlocks `MTP n_max=2/3` cleanly!)*

### 3. 32 GB RAM Laptop Option (`26.64 GB` Total via `IQ4_NL` n-gram Shard 2, `Exp 38`) & Independent RTX 5060 Reproduction (`PR #2`)

Independent reproduction on an **RTX 5060 Laptop 8 GB / 32 GB RAM** ([GitHub PR #2](https://github.com/KIM2548TH/submoe-splice/pull/2)) confirmed `SubMoE-T2` achieves **`30.2 tok/s`** (`+24%` vs `Q4_K_S` `24.4 tok/s`) on stock `llama.cpp`, while highlighting that pairing shard-1 (`15.12 GB`) with the `Q8_0` n-gram shard-2 (`21.76 GB`) totals **`36.88 GB`** — exceeding 32 GB host RAM and triggering paging.

Because Unsloth's `11.52 GB` `IQ4_NL` shard-2 contains the **exact same `per_layer_token_embd.weight` table** (`(128, 160003584)`, verified `cosine = 0.997110`, `norm_ratio = 1.0008`), pairing it with **GSQ-RCO `SubMoE-T2`** shrinks total footprint by **`-10.24 GB`** (`36.88 GB → 26.64 GB`) with **virtually zero quality or speed loss** (`Exp 38`, `2× RX 9070 XT`, exact Exp 32 harness):

| Configuration (Shard 1 + Shard 2) | Total Size | EN / Py / Thai 57K PPL ↓ | 1,885Q `lm-eval` Macro (Micro) | 16 GB Code / Thai (tok/s) | 123K Prefill / Decode |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`SubMoE-T2` + `IQ4_NL` shard-2 (`Exp 38`)** | **`26.64 GB`** | `8.615 / 2.164 / 17.763` | **`74.39%` (`72.79%`)** *(vs `Q8_0`: `+0.11pp, p=0.822`)* | `137.59 / 137.77` | **`3,051.2` (`40.3 s`) / `116.31`** |
| `SubMoE-T2` + `Q8_0` shard-2 *(this repo default)* | `36.88 GB` | `8.596 / 2.166 / 17.716` | `74.28%` (`72.73%`) | `137.91 / 137.96` | `3,038.2` (`40.4 s`) / `116.18` |
| `GSQ-RCO Q4_K_S` + `Q8_0` shard-2 | `42.68 GB` | `8.421 / 2.159 / 17.427` | `75.09%` (`73.21%`) *(vs `T2+IQ4_NL`: `-0.69pp, p=0.306`)* | `65.59 / 65.57` | `846.7` (`145.1 s`) / `55.69` |

*(Note on `UD-*` splicing: Do **not** zero-requant splice Unsloth Dynamic v3.1 `UD-*` pairs like `UD-IQ2_XXS` + `UD-Q4_K_M` — their shared `Q8_0` weights are co-adapted per quant [`0/232` byte-identical vs `280/280` on GSQ-RCO], and `submoe-splice-gguf` now includes an automatic weight-compatibility guard.)*

---

## Quickstart Commands — Reproduce Our Exact Speeds (`llama.cpp`)

> **⚠️ Rules to Match Our Measured Speeds (Read First!):**
> - **NVIDIA GPUs — ALWAYS use an official `llama.cpp` CUDA build (`-dev CUDA0`), NEVER Vulkan!** Switching Vulkan → CUDA alone boosts 4 GB 128K decode by **`+42%–51%`** (`19.1–22.2 → 31.1–31.6 tok/s`).
> - **Physical CPU cores only (`-t`):** Use `-t 6` on a 6C/12T Ryzen 5 6600H — passing hyperthreads (`-t 12`) **drops decode speed by `-30%`** (`33.4 → 23.5 tok/s`).
> - **`--moe-cache-cpu-share` depends on how the experts are loaded.** With default loading use **`0.80–0.98`**: `0.0` was slower than no cache at all on a 4 GB card (`31.35 tok/s`). With `-lm none` on a CUDA build use **`0`**: 10 % faster on a GTX 1660 SUPER with 32 GB RAM ([data](https://github.com/KIM2548TH/submoe-splice/tree/main/results/exp50_gtx1660s_in_graph)). It needs free RAM for all experts (about 12 GB) plus 4 GB, and has not been tested on 4 GB cards.
> - **MTP:** start with `--spec-draft-n-max 1`. `2` or `3` is faster for code, but some NVIDIA PCs crash with it ([llama.cpp issue 33673](https://github.com/ggml-org/llama.cpp/issues/33673)).
> - **1-Command Auto-Tuner (Recommended):** [`submoe-serve`](https://github.com/KIM2548TH/submoe-splice/blob/main/src/submoe/serve_cli.py) auto-detects VRAM + System RAM (recommending `IQ4_NL` `26.64 GB` on `<= 40 GB` RAM) and `--auto-tune` measures which settings are fastest on your PC. It takes a few minutes once ([data](https://github.com/KIM2548TH/submoe-splice/tree/main/results/exp55_auto_tuner)), and has not been run on a real AMD or Intel card yet:
>   ```bash
>   pip install git+https://github.com/KIM2548TH/submoe-splice
>   submoe-serve --hf kim2548TH/Qwen4-35B-A3B-SubMoE-T2-GGUF --ctx 131072 --auto-tune
>   ```
>   It needs `llama-server` on your PATH (or `--llama-server /path/to/llama-server`): a CUDA build for NVIDIA, a Vulkan build for AMD and Intel.
> - **Optional Live SwiGLU Gate-Skip (`SUBMOE_SKIP_TAU=0.10`):** ~22% lossless row-skip (`llama-perplexity` `7.0322` vs `7.0444`, `+10%–21%` prefill and `+5.5%` CUDA decode on 4 GB) via our 60-line [`libggml-cpu.so` patch](https://github.com/KIM2548TH/submoe-splice/blob/main/patches/llama_cpp_b13385_submoe_skip.patch). **Do not exceed `0.14`** on 2-bit layers.

### 1. 16 GB GPU (RX 9070 XT / RTX 4060 Ti 16 GB / T4) — 100% VRAM @ Full 128K (`138 tok/s`!)
```bash
llama-server \
  -hf kim2548TH/Qwen4-35B-A3B-SubMoE-T2-GGUF \
  -ngl 99 -fa on -ctk q4_0 -ctv q4_0 -c 131072 --port 8080
```
*(Fits 100% inside `14,497 MiB` VRAM with zero CPU offload — `2.10×` faster than spilled `Q4_K_S` and `3.59×` faster 123K prefill!)*

### 2. 6 GB / 8 GB GPU + 32 GB RAM — Dynamic MoE Cache (`34.64 tok/s` @ Filled 120K on GTX 1660 SUPER!)
```bash
# 6 GB VRAM @ 124K: --moe-cache-mib 1400 --spec-draft-n-max 1 (44.6 Code / 38.0 Thai @ 0K; prefill 175 tok/s, was 118 with -ub 256 and a 1800 MiB cache)
# 6 GB VRAM @ 64K : --moe-cache-mib 2100 --spec-draft-n-max 1 (46.2 Code / 41.7 Thai; prefill 176 tok/s)
# 6 GB NVIDIA @ 64K, 10 % faster than the line above (Exp 50, one GTX 1660 SUPER PC with 32 GB RAM): --moe-cache-mib 2500 --moe-cache-cpu-share 0 -lm none
# 6 GB VRAM @ 32K : --moe-cache-mib 2200 --spec-draft-n-max 2 (42.39 Code / 37.09 Thai)
# 8 GB VRAM @ 124K: --moe-cache-mib 3800 --spec-draft-n-max 1 -ub 512, not measured on an 8 GB card (or run `submoe-serve --auto-tune`!)
# For 32 GB RAM, pair shard-1 (15.12 GB) with Unsloth's 11.52 GB IQ4_NL shard-2 -> 26.64 GB total (zero swap!).
llama-server \
  -m /path/to/Qwen4-35B-A3B-SubMoE-T2-00001-of-00002.gguf \
  -dev CUDA0 -ngl 99 -cmoe -lzm auto -fa on \
  -ctk q4_0 -ctv q4_0 -c 126976 -b 1024 -ub 1024 -t 8 -np 1 \
  --moe-cache-mib 1400 --moe-cache-cpu-share 0.90 \
  --spec-type draft-mtp -ctkd q4_0 -ctvd q4_0 --spec-draft-n-max 1 --spec-draft-p-min 0.0 \
  --port 8080
```

### 3. 4 GB NVIDIA Laptop — Exact Recipes for **128K** & **32K**
```bash
# (A) Full 124K-128K Context (39.6-42.4 tok/s burst / 30.74 tok/s @ real filled 120K, 3,678 MiB peak, 0 OOM):
llama-server \
  -m /path/to/Qwen4-35B-A3B-SubMoE-T2-00001-of-00002.gguf \
  -dev CUDA0 -ngl 99 -cmoe -lzm auto -fa on \
  -ctk q4_0 -ctv q4_0 -c 126976 -b 512 -ub 256 -t 6 -np 1 \
  --moe-cache-mib 300 --moe-cache-cpu-share 0.80 \
  --spec-type draft-mtp -ctkd q4_0 -ctvd q4_0 --spec-draft-n-max 1 --spec-draft-p-min 0.0 \
  --port 8080

# (B) Fast Daily 32K Context (51.47 tok/s Code / 42.35 tok/s Thai; use n-max 3 for pure code up to 55.4 tok/s):
llama-server \
  -m /path/to/Qwen4-35B-A3B-SubMoE-T2-00001-of-00002.gguf \
  -dev CUDA0 -ngl 99 -cmoe -lzm auto -fa on \
  -ctk q4_0 -ctv q4_0 -c 32768 -b 512 -ub 256 -t 6 -np 1 \
  --moe-cache-mib 900 --moe-cache-cpu-share 0.90 \
  --spec-type draft-mtp -ctkd q4_0 -ctvd q4_0 --spec-draft-n-max 2 --spec-draft-p-min 0.0 \
  --port 8080
```
*(For **32 GB RAM** machines to avoid paging, download `Qwen4-35B-A3B-SubMoE-T2-00001-of-00002.gguf` (`15.12 GB`) and pair it with Unsloth's `11.52 GB` `IQ4_NL` shard-2 `per_layer_token_embd` renamed/symlinked as `Qwen4-35B-A3B-SubMoE-T2-00002-of-00002.gguf` → **`26.64 GB` total**, verified lossless in Exp 38: `74.39%` vs `74.28%`, `p=0.822`!)*

### 4. 24 GB GPU (RTX 3090 / 4090 / L4) — Full 128K in VRAM
```bash
llama-server \
  -hf kim2548TH/Qwen4-35B-A3B-SubMoE-T2-GGUF \
  -ngl 99 -fa on -ctk q4_0 -ctv q4_0 -c 131072 --port 8080
```

### 5. Optional: Enable Live 22% Dynamic SwiGLU Gate-Skip (`SUBMOE_SKIP_TAU=0.10`)
```bash
# Apply the 60-line drop-in CPU backend patch to llama.cpp and rebuild libggml-cpu:
git apply /path/to/submoe-splice/patches/llama_cpp_b13385_submoe_skip.patch
cmake --build build --target ggml-cpu -j$(nproc)

# Run with lossless 22% dynamic row-skip (recommended tau = 0.10; safe range 0.06–0.10):
SUBMOE_SKIP_TAU=0.10 llama-server \
  -hf kim2548TH/Qwen4-35B-A3B-SubMoE-T2-GGUF \
  -ngl 99 -cmoe -lzm auto -fa on \
  -ctk q4_0 -ctv q4_0 -ctkd q4_0 -ctvd q4_0 \
  --spec-type draft-mtp --spec-draft-n-max 1 -c 131072 --port 8080
```

---

## Credits & License
- **Base Model:** [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0)
- **Donor Quantized GGUFs:** [`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)
- **Splicing Tool & Paper:** [`KIM2548TH/submoe-splice`](https://github.com/KIM2548TH/submoe-splice)
