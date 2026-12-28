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
  - 6gb-vram
  - 8gb-vram
  - 16gb-vram
language:
  - en
  - th
  - multilingual
pipeline_tag: text-generation
---

# SubMoE-Qwen4 v2

[![Interactive explorer: see what is inside the models and what runs on your card](https://raw.githubusercontent.com/KIM2548TH/submoe-explorer/main/assets/preview.webp)](https://kim2548th.github.io/submoe-explorer/)

**[Open the interactive explorer](https://kim2548th.github.io/submoe-explorer/)** to see which parts of each model we changed, which experts wake up for each language, what fits on your PC, and measured speeds. English and Thai.

**Qwen4-35B-A3B for 4 to 16 GB cards. It fits on a 16 GB card with the full 128K context, and reads a 120,000-token prompt in 4 minutes on a 4 GB laptop.**
Works in stock `llama.cpp`. No custom code is needed.

- **16 GB card:** writes 139 tok/s, or 164 (code) to 194 (Thai) with the setting below. `Q4_K_S` does not fit and writes 65.
- **Long prompts on 16 GB:** reads 123,000 tokens in 39 seconds. `Q4_K_S` needs 145.
- **6 GB of video memory:** an RX 9070 XT limited to 6 GB writes 52 tok/s and reads a 123,000-token prompt in under 4 minutes. An RTX 2080 Ti limited to 6 GB went from 32 to 59 tok/s with better settings, and one command finds them for your PC.
- **4 GB laptop:** an RTX 3050 Ti with 16 GB of RAM reads a real 120,000-token prompt in 4 minutes and then writes 37 to 38 tok/s. At 64K it writes 40 to 45.
- **Quality:** 76.6 on a 29,793-question zero-shot exam (same task mean as `Q4_K_S` 76.5; `Q4_K_S` leads by 0.8 points micro), and **91.87 % macro / 87.49 % micro** on a **1,255-question generative Agent, Tool-Calling, IFEval, Coding & Thai suite** — a statistical tie with `Q4_K_S` (91.87 % / 87.65 %, `p = 0.92`) in a file 27 % smaller.

## Run it

```bash
pip install git+https://github.com/KIM2548TH/submoe-splice

submoe-serve --hf kim2548TH/Qwen4-35B-A3B-SubMoE-T2-GGUF:v2 --ctx 65536 --auto-tune
```

You need [llama.cpp](https://github.com/ggml-org/llama.cpp/releases) b13385 or newer; on NVIDIA take the CUDA build. The first start downloads 37 GB (26.8 GB with the smaller table below), then `--auto-tune` tries a few settings on your PC, keeps the fastest and remembers it. After that, open http://127.0.0.1:8080. To set everything yourself, see [Copy and run](#copy-and-run).

## Which file do I need?

| File | Size | Use it when |
|---|---|---|
| **`SubMoE-Qwen4-v2-00001-of-00002.gguf`** | 15.28 GB | **SubMoE-Qwen4 v2. Start here** (25 December 2026) |
| `SubMoE-Qwen4-v2-00002-of-00002.gguf` | 21.76 GB | Needed with the file above (the n-gram table) |
| `Qwen4-35B-A3B-SubMoE-T2-Fast-v2-0000x-of-00002.gguf` | 15.28 + 21.76 GB | The same v2 files under their first name, kept so old links and scripts still work |
| `Qwen4-35B-A3B-SubMoE-T2-0000x-of-00002.gguf` | 15.12 + 21.76 GB | SubMoE-Qwen4 v1, the older build. Same quality, a little slower on a 6 GB card |

**Download only one of the three.** In the tables below, `T2-Fast-v2` is v2 and `T2` is v1.

**You can skip the 21.76 GB file:**
- **You already have v1 (T2) or v2 under its first name:** its second file is the same one. Link it to the new name: `ln OLD NEW`, or on Windows `mklink /H NEW OLD`.
- **Your PC has 32 GB of RAM or less:** use Unsloth's 11.52 GB version of the table. The total drops from 37.0 to 26.8 GB. All our GTX 1660 SUPER and laptop numbers use it.

```bash
hf download kim2548TH/Qwen4-35B-A3B-SubMoE-T2-GGUF SubMoE-Qwen4-v2-00001-of-00002.gguf --local-dir .
hf download unsloth/Qwen4-35B-A3B-GGUF UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf --local-dir .
mv UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf SubMoE-Qwen4-v2-00002-of-00002.gguf
```

## How fast is it?

### 16 GB card (RX 9070 XT, 128K context)

| | **T2-Fast-v2** | GSQ-RCO-Q3_K_XXS | GSQ-RCO-Q4_K_S |
|---|---|---|---|
| Shard 1 | 15.28 GB | 14.46 GB | 20.92 GB |
| Fits on the card | **yes** | yes | no, 30 of 40 layers |
| Writing, code / Thai | **139 / 139 tok/s** | 125 / 125 | 65 / 65 |
| Writing with MTP 2, code / Thai | **164 / 194 tok/s** | 161 / 168 | 56 / 52 |
| Reading a 123K prompt | **39 s** (3,119 tok/s) | 40 s (3,094) | 145 s (847) |
| Writing after that prompt | **117 tok/s** | 105 | 56 |

MTP lets the model guess the next words and check them, so the speed depends on the text. Each number is the median of three runs of one prompt. The long-prompt rows are single runs.

### 6 GB of video memory

| Card | Context | Reading a real long prompt | Writing, code / Thai | Writing after that prompt |
|---|---|---|---|---|
| RX 9070 XT limited to 6 GB (2025 card, Ryzen 9 9950X) | 128K | **552 tok/s**, 122,880 tokens in 3 min 43 s | 52.5 / 52.8 tok/s | **45.5 tok/s** |
| RTX 2080 Ti limited to 6 GB (tensor cores, Xeon Silver 4210) | 64K | not measured | **58.7 / 59.2 tok/s** (code / prose) | not measured |
| GTX 1660 SUPER, a real 6 GB card (2019, no tensor cores) | 64K | 154 tok/s, 60,049 tokens in 6 min 31 s | 51.2 / 48.8 tok/s | 43.9 / 41.1 tok/s |
| GTX 1660 SUPER | 124K | 155 tok/s, 120,040 tokens in 12 min 54 s | 45.0 / 41.4 tok/s | 37.7 / 33.3 tok/s |

- **"Limited to 6 GB"** means a bigger card that was only allowed to use 6 GB. A real 6 GB card of the same age has a smaller chip and will be slower.
- **The GTX 1660 SUPER is the slowest card we tested.** For long prompts even the 4 GB RTX 3050 Ti laptop below reads three times as fast.
- The RX 9070 XT row uses plain `llama.cpp` without MTP or a cache (8 of 40 expert layers on the card). The other rows use the settings below. The long prompts and the RTX 2080 Ti row are one run each.

**What good settings change at 64K:**

| Card | All experts in RAM (`-cmoe`) | Expert cache | Cache checked on the card |
|---|---|---|---|
| RTX 2080 Ti limited to 6 GB, code / prose | 31.9 / 31.6 | 46.8 / 45.9 | **58.7 / 59.2 tok/s** |
| GTX 1660 SUPER, code / Thai | 32.9 / 28.5 | 48.2 / 40.8 | **51.2 / 48.8 tok/s** |

- **Expert cache:** the experts used most are kept on the card (`--moe-cache-mib`).
- **Cache checked on the card:** the same cache without stopping to ask the CPU in every layer (`-lm none` and `--moe-cache-cpu-share 0`). It needs an NVIDIA card and about 16 GB of free RAM.

### 4 GB laptop (RTX 3050 Ti, Ryzen 5 6600H, 16 GB RAM)

Real long prompts, not empty ones. The model also had to find a code hidden in the middle, and did so every time.

| Context | Prompt | Time to read | Reading | Writing after it, code / Thai |
|---|---|---|---|---|
| 124K | 120,040 tokens | **4 min 8 s** | **483 tok/s** | **37 / 38 tok/s** |
| 64K, fast writing | 60,049 tokens | 2 min 57 s | 340 tok/s | **45 / 40 tok/s** |
| 64K, fast reading | 60,049 tokens | **2 min 5 s** | **480 tok/s** | 43 / 34 tok/s |

The first two rows were run twice and differ by less than 2 %. The third is one run. With 16 GB of RAM part of the model is read from the SSD, so a slow disk will be slower.

**With the script it writes 2.1 times as fast as with the `llama.cpp` defaults** (22 to 47 tok/s at 64K, average of four short prompts, two starts each):

![Writing speed on a 4 GB laptop: defaults 22, script 47 tokens per second](https://raw.githubusercontent.com/KIM2548TH/submoe-splice/main/assets/laptop_script_speed.png)

Raw data: [16 GB](https://github.com/KIM2548TH/submoe-splice/tree/main/results/exp46_speed), [RX 9070 XT limited to 6 GB](https://github.com/KIM2548TH/submoe-splice/tree/main/results/exp44_t2_fast), GTX 1660 SUPER ([settings](https://github.com/KIM2548TH/submoe-splice/tree/main/results/exp50_gtx1660s_in_graph), [long prompts](https://github.com/KIM2548TH/submoe-splice/tree/main/results/exp57_gtx1660s_124k)), 4 GB laptop ([long prompts](https://github.com/KIM2548TH/submoe-splice/tree/main/results/exp56_laptop_v2), [script](https://github.com/KIM2548TH/submoe-splice/tree/main/results/exp58_skip_v2_laptop)), [RTX 2080 Ti](https://github.com/KIM2548TH/submoe-splice/tree/main/results/exp55_auto_tuner).

## Copy and run

Use a CUDA build of `llama.cpp` for NVIDIA and a Vulkan build for AMD and Intel. The numbers here come from builds b13385 and b13683.

### 16 GB card or larger

```bash
llama-server -hf kim2548TH/Qwen4-35B-A3B-SubMoE-T2-GGUF \
  --hf-file SubMoE-Qwen4-v2-00001-of-00002.gguf \
  -ngl 99 -fa on -lzm auto -ctk q4_0 -ctv q4_0 -c 131072 -np 1 --port 8080
```

**Write faster:** add this line. Writing goes from 139 to 164-194 tok/s, reading gets 11 % slower, and the card is nearly full (15.5 GB), so close other programs that use it.
```bash
  --spec-type draft-mtp -ctkd q4_0 -ctvd q4_0 --spec-draft-n-max 2 --spec-draft-p-min 0.0
```
Some NVIDIA PCs crash with 2 ([llama.cpp issue 33673](https://github.com/ggml-org/llama.cpp/issues/33673)). If yours does, use 1.

**Read faster instead:** add `-ub 2048` without the MTP line. Reading goes from 3,162 to 3,536 tok/s.

### 6 GB NVIDIA card, 64K context

```bash
llama-server -m SubMoE-Qwen4-v2-00001-of-00002.gguf \
  -ngl 99 -cmoe -lm none --moe-cache-mib 2500 --moe-cache-cpu-share 0 \
  -fa on -lzm auto -ctk q4_0 -ctv q4_0 -c 65536 -b 1024 -ub 1024 -np 1 \
  --spec-type draft-mtp -ctkd q4_0 -ctvd q4_0 --spec-draft-n-max 1 --spec-draft-p-min 0.0 --port 8080
```

- **Less than 16 GB of free RAM:** replace the second line with `-ngl 99 -cmoe --moe-cache-mib 2100 --moe-cache-cpu-share 0.90 \`.
- **124K context:** use `-c 126976` and `-ngl 99 -cmoe --moe-cache-mib 1400 --moe-cache-cpu-share 0.90 \`.
- **Do not mix the two:** a share of 0 without `-lm none` is slower, and so is 0.90 with it.
- **Threads:** set `-t` to the number of physical cores, not threads. On a 6-core laptop `-t 12` was 30 % slower than `-t 6`.

### Any other card: let it find the settings

```bash
pip install git+https://github.com/KIM2548TH/submoe-splice
submoe-serve --model SubMoE-Qwen4-v2-00001-of-00002.gguf --ctx 65536 --auto-tune
```

It tries a few settings, keeps the fastest and starts the server. This took 2 minutes on an RTX 2080 Ti and is remembered for next time. `llama-server` must be on your PATH, or add `--llama-server /path/to/llama-server`. It has not been run on a real AMD or Intel card yet.

### 4 GB NVIDIA card

**124K context:**
```bash
llama-server -m SubMoE-Qwen4-v2-00001-of-00002.gguf \
  -ngl 99 -cmoe -fa on -lzm auto -ctk q4_0 -ctv q4_0 -c 126976 -b 1024 -ub 1024 -t 6 -np 1 -cram 0 \
  --spec-type draft-mtp -ctkd q4_0 -ctvd q4_0 --spec-draft-n-max 1 --spec-draft-p-min 0.0 --port 8080
```

- **64K, fast writing:** use `-c 65536 -b 512 -ub 512 --moe-cache-mib 700 --moe-cache-cpu-share 0.90`.
- **64K, fast reading:** only change `-c` to `65536`.
- **`-cram 0`** stops the server from keeping old chats in RAM. Leave it out if you have 32 GB.
- **Keep `-np 1`:** without it the server reserves room for several users and does not start at 124K.
- **It stops with "out of memory":** use `-ub 512`. A screen connected to the card takes some of its memory.
- **Correction:** this page used to suggest a 300 MiB expert cache at 124K. With v2 that runs out of memory every time, so please use the command above.

## Is it still smart?

All 29,793 questions of five zero-shot tasks, same harness for every file:

| | **T2-Fast-v2** | T2 | GSQ-RCO-Q3_K_XXS | GSQ-RCO-Q4_K_S |
|---|---|---|---|---|
| Mean of the 5 tasks | **76.62** | 76.63 | 75.91 | 76.52 |
| Share of all questions answered correctly | 80.58 | 80.77 | 80.32 | **81.37** |

- **Against Q3_K_XXS:** v2 is better (+0.70 points, p = 0.005).
- **Against Q4_K_S:** the mean is a tie (p = 0.74), but Q4_K_S answers 0.79 points more of the questions correctly (p < 0.0001). If you have 24 GB, Q4_K_S is the safer choice for quality.
- **Against T2:** a tie. This page first said v2 is better than T2. That came from a 1,885-question subset and the full exam did not confirm it.

### Agent, tool calling, instruction following & coding (1,255 generative questions)

Deterministic (`temperature=0`, `seed=42`, `--reasoning-budget 768`, stock `llama-server b13385`, same `ngram-Q8_0` shard-2) across **BFCL v3** (300), **Google IFEval** (541), **HumanEval / HumanEval+** (164), **GSM8K** (200), and **Thai Agent** (50):

| Metric | **T2-Fast-v2** (`15.28 GB`, 1× 16 GB) | `GSQ-RCO-IQ2_S` (`13.39 GB`, 1× 16 GB) | `GSQ-RCO-Q4_K_S` (`20.92 GB`, 2× 16 GB) |
|---|---:|---:|---:|
| **BFCL v3 AST** (300) / Schema % | 88.67 / 99.33 | 89.00 / 100.00 | **89.33** / 100.00 |
| **Google IFEval** Prompt Strict (541) | **80.41** | 79.85 | 79.48 |
| **HumanEval** / **HumanEval+** (164) | 93.29 / 86.59 | 95.73 / 90.24 | **97.56 / 91.46** |
| **GSM8K** (200) | **97.00** | **97.00** | **97.00** |
| **Thai Agent** (50) | **100.00** | 96.00 | 96.00 |
| **Macro Avg** (5 tasks equal) | **91.87** | 91.52 | **91.87** |
| **Pooled Micro** (all 1,255 questions) | 87.49 (1,098) | 87.49 (1,098) | **87.65** (1,100) |
| Aggregate speed (batched slots) | **284.5 tok/s** | 275.3 tok/s | 170.6 tok/s |

- **Against `Q4_K_S` (paired exact McNemar):** statistical tie overall (`-0.16` points micro, 52 wins / 54 losses, `p = 0.923`), with `99.33 %` valid native BFCL tool-call schema (`0` fallbacks). `Q4_K_S` is still ahead on Python coding (`+4.27` points on HumanEval base, `p = 0.092`; `+4.88` on HumanEval+).
- **Against `IQ2_S`:** exact tie on Pooled Micro (`1,098 / 1,255`, `p = 1.000`). `T2-Fast-v2` is faster and leads Thai Agent (`100 %` vs `96 %`) and IFEval (`80.41 %` vs `79.85 %`), while `IQ2_S` is 1.89 GB smaller and edges out HumanEval+ (`90.24 %` vs `86.59 %`, `p = 0.388` ns on base).
- **Not tested:** `GSQ-RCO-IQ3_XXS`, which is about the same size, and multi-turn repo-level coding benchmarks (e.g., SWE-bench).

[Full 29,793Q lm-eval results](https://github.com/KIM2548TH/submoe-splice/blob/main/results/exp46_speed/README.md) · [Full 1,255Q Agent & Coding results + McNemar tables (Exp 72)](https://github.com/KIM2548TH/submoe-splice/blob/main/results/exp72_agent_eval/README.md)

## How it was made

It joins whole tensors from ISTA-DASLab's official [GSQ-RCO](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) files: 2-bit weights for most expert layers, and 3-bit or 4-bit weights for the rest. Nothing was retrained or quantized again, so the credit for the quantized weights is theirs. The tool, the paper and every experiment are on [GitHub](https://github.com/KIM2548TH/submoe-splice).

If it runs on your card, please post your speed in the Community tab. Real 8 GB, AMD and Intel numbers are what we are missing.

## Older T2 benchmarks

<details>
<summary>Open the T2 tables: 4 to 16 GB limits, T4, L4, laptop, GTX 1660 SUPER</summary>

These were measured with the older T2 file unless the table says otherwise. The plain `-hf` command without `--hf-file` still gives you T2.

**One RX 9070 XT limited to 4, 6, 8 and 16 GB, 122,880-token prompt**

| VRAM Cap | `GSQ-RCO-Q4_K_S` (`20.92 GB`) | `GSQ-RCO-Q3_K_XXS` (`14.46 GB`) | **`SubMoE-T2.gguf` (`15.12 GB`)** |
| :--- | :---: | :---: | :---: |
| **4 GB** *(123K decode)* | `38.7` (`35.4`) tok/s · `0/40` GPU | `45.8` (`41.1`) tok/s · `0/40` GPU | **`46.8` (`41.9`) tok/s · `2/40` GPU (`3,925 MiB`, `+21%` vs Q4)** |
| **6 GB** *(123K decode)* | `41.9` (`38.3`) tok/s · `5/40` GPU | `51.0` (`45.5`) tok/s · `8/40` GPU | **`51.4` (`45.4`) tok/s · `8/40` GPU (`5,996 MiB`, `+23%` vs Q4)** |
| **8 GB** *(123K decode)* | `44.4` (`40.2`) tok/s · `10/40` GPU | `54.8` (`48.3`) tok/s · `16/40` GPU (`7,965 MiB`) | **`55.2` (`48.9`) tok/s · `15/40` GPU (`8,223 MiB`, `+24%` vs Q4)** |
| **★ 16 GB** *(decode / 123K prefill / 123K decode)* | `65.6` / `846.7` (`145s`) / `55.7` tok/s · `30/40` GPU (`16,027 MiB`) | `124.9` / `3,094.1` (`39.7s`) / `105.2` tok/s · `40/40` GPU (`13,866 MiB`) | **`138.0` (`2.10×` Q4!) / `3,038.2` (`3.59×`, `40.4s`) / `116.2` tok/s · `40/40` GPU (`14,497 MiB`, `+10.5%` vs `Q3_K_XXS`)** |

**Cloud cards and a 4 GB limit**

| Hardware Tier | `GSQ-RCO-IQ2_S` (`13.39 GB`) | **`SubMoE-T2.gguf` (`15.12 GB`)** | `GSQ-RCO-Q4_K_S` (`20.92 GB`) |
| :--- | :---: | :---: | :---: |
| **16 GB Tesla T4 (`tg128` / `pp512`, `b13526`)** | Fits (`11.8 GiB`) | **100% VRAM (`13,504 / 15,360 MiB`) · `53.18` / `904.0 tok/s` (`+29.7%` / `2.31×`)** | ❌ OOM (`18,510 MiB`) → `41.00` / `390.8` (`-ncmoe 14`) |
| **24 GB NVIDIA L4 (`tg128` / `pp512`, `b13526`)** | `73.05` / `1,966.7 tok/s` | **`71.52` (`+18.6%` vs Q4) / `2,222.6 tok/s` (`+13.0%` vs IQ2)** | `60.28` / `2,265.1 tok/s` |
| **4 GB VRAM @ 128K (`-ncmoe 40 -ctk q4_0 -ctv q4_0`)** | `2,411 MiB` | **`2,411 MiB` (`-641 MiB` vs Q4) · `315.8 tok/s` prefill (`+54.9%`) · `24.5–25.5 tok/s`** | `3,053 MiB` · `203.9 tok/s` prefill |
| **Official `llama-perplexity` (WikiText-2, 48 chunks) ↓** | `7.3904` | **`7.3203`** | `7.0955` |
| **57K Held-Out PPL (EN / Py / Thai, `Exp 16/23`) ↓** | `8.793 / 2.167 / 18.108` | **`8.708 / 2.164 / 17.567`** *(closes `+64%` Thai gap!)* | `8.538 / 2.157 / 17.267` |

**4 GB RTX 3050 Ti laptop, measured with Unsloth's `UD-IQ2_XXS`, not with T2**

| Runtime Stack & Context | VRAM | Code (`tok/s`) | Thai (`tok/s`) | vs Vulkan Stock |
| :--- | :---: | :---: | :---: | :---: |
| Vulkan1 Stock (`-c 131072`, `MTP=0`) | `2,947 MiB` | `19.1 – 22.2` | `19.2 – 22.0` | `1.00×` |
| CUDA0 Stock (`-c 131072`, `MTP=0`, CUDA Graphs) | `3,230 MiB` | `31.1` | `30.3 – 31.6` | `+42% – +51%` |
| CUDA0 `-cmoe` + `SKIP=0.10` + `MTP n_max=1` (`-c 131072`) | `3,444 MiB` | `32.15 – 35.5` | `28.99 – 34.3` | `+60% – +70%` |
| CUDA0 + Cache `350 MiB`, **`cpu-share=0.0`** *(thrashing!)* | `3,794 MiB` | `31.35` | `32.00` | *(do NOT use `0.0`!)* |
| **★ CUDA0 + Cache `350 MiB`, `cpu-share=0.90–0.98` (`-c 131072`, `MTP=1`)** | **`3,782 MiB`** | **`39.6 – 42.44`** | **`37.1 – 39.34`** | **`+75% – +91%` (lossless!)** |
| **★ CUDA0 + Cache `900 MiB`, `cpu-share=0.90` (`-c 32768`, `MTP n_max=2`)** | **`3,780 MiB`** | **`51.47`** *(n=3: `52.40–55.42`)* | **`42.35`** *(n=1: `42.4–47.2`)* | **cache unlocks MTP `n=2/3`!** |
| **Real Filled `120,036`-tok Haystack (`-c 126976`, `Exp 40` Turn 2)** | **`3,678 MiB`** | **`30.74 tok/s`** *(vs `-cmoe` `26.46`, **`+16.2%`**)* | **Prefill `254.55 tok/s` (`471.6s`)** | **Needle 100% PASS, 0 OOM** |

**6 GB GTX 1660 SUPER**

| Mode | Context | Code / Thai (`tok/s`) | Filled `119,989`-tok Turn 2 Decode | Peak VRAM / Needle |
| :--- | :---: | :---: | :---: | :---: |
| `-cmoe -t 6` (`MTP n_max=1`) | `124K` | `21.09 / 20.57` | `19.47 tok/s` (`pp=92.63 tok/s`) | `3,879 MiB` / PASS |
| **★ `--moe-cache-mib 1800 --moe-cache-cpu-share 0.90` (`MTP=1`)** | **`124K`** | **`37.70 / 35.77`** (**`+91.7%`** vs t=8!) | **`34.64 tok/s` (`1.78×`!, `pp=101.78 tok/s`)** | **`5,675 MiB`** / **PASS** |
| **★ T2-Fast-v2, `-ub 1024 --moe-cache-mib 1400 --moe-cache-cpu-share 0.90` (`MTP=1`, `Exp 48`)** | **`124K`** | — | **`35.39 tok/s` (`pp=165.2 tok/s`)** | `5,873 MiB` / PASS |
| **★ `--moe-cache-mib 2200 --moe-cache-cpu-share 0.90` (`MTP=2`)** | **`32K`** | **`42.39 / 37.09`** | — | `5,291 MiB` |

**T2 with Unsloth's smaller shard 2**

| Configuration (Shard 1 + Shard 2) | Total Size | EN / Py / Thai 57K PPL ↓ | 1,885Q `lm-eval` Macro (Micro) | 16 GB Code / Thai (tok/s) | 123K Prefill / Decode |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`SubMoE-T2` + `IQ4_NL` shard-2 (`Exp 38`)** | **`26.64 GB`** | `8.615 / 2.164 / 17.763` | **`74.39%` (`72.79%`)** *(vs `Q8_0`: `+0.11pp, p=0.822`)* | `137.59 / 137.77` | **`3,051.2` (`40.3 s`) / `116.31`** |
| `SubMoE-T2` + `Q8_0` shard-2 *(T2 as uploaded)* | `36.88 GB` | `8.596 / 2.166 / 17.716` | `74.28%` (`72.73%`) | `137.91 / 137.96` | `3,038.2` (`40.4 s`) / `116.18` |
| `GSQ-RCO Q4_K_S` + `Q8_0` shard-2 | `42.68 GB` | `8.421 / 2.159 / 17.427` | `75.09%` (`73.21%`) *(vs `T2+IQ4_NL`: `-0.69pp, p=0.306`)* | `65.59 / 65.57` | `846.7` (`145.1 s`) / `55.69` |

Someone else ran T2 on an RTX 5060 Laptop (8 GB, 32 GB RAM) and got 30.2 tok/s against 24.4 for `Q4_K_S` ([pull request 2](https://github.com/KIM2548TH/submoe-splice/pull/2)).

There is also an optional CPU patch that skips work the model does not need ([patch](https://github.com/KIM2548TH/submoe-splice/blob/main/patches/llama_cpp_b13385_submoe_skip.patch)). It changes `llama.cpp`, so it is not part of the numbers at the top. With T2-Fast-v2 on the 4 GB laptop it gave no gain we could measure ([Exp 58](https://github.com/KIM2548TH/submoe-splice/tree/main/results/exp58_skip_v2_laptop)).

</details>

## Credits and license

- **Base model:** [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), Apache-2.0
- **Quantized weights:** [ISTA-DASLab GSQ-RCO](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)
- **Splicing tool and paper:** [KIM2548TH/submoe-splice](https://github.com/KIM2548TH/submoe-splice)
