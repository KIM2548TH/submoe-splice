# SubMoE-Inkling v1 — 26.4B Looped-Transformer MoE in 7.98 GB (Up to 124K on 8 GB VRAM)

**Small (7.98 GB — 2.62× smaller than 20.92 GB Qwen4-35B-A3B Q4_K_S) · Smart (ties Q4_K_S at 91.87% across 1,255 tool-calling, coding, math & Thai exams; #1 Micro 88.21%) · Long Context (4K–124K under an 8 GB VRAM cap).**

Runs Thinking Machines Lab's 26.4B Looped-MoE (`Inkling-2-Mini`: 24 physical layers looped 3× into 48 effective layers) as **one single self-contained GGUF** (fine-tuned attention LoRA already merged inside) on stock `llama.cpp`, Ollama, and LM Studio — no plugin needed.

[![See inside the model](https://img.shields.io/badge/Explorer-see%20inside%20the%20model-teal.svg)](https://kim2548th.github.io/submoe-explorer/?f=ink)
[![Paper: SubMoE-Inkling PDF](https://img.shields.io/badge/Paper-SubMoE--Inkling%20PDF-red.svg)](paper/submoe_loop_engram.pdf)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Download-SubMoE--Inkling--GGUF-yellow.svg)](https://huggingface.co/kim2548TH/SubMoE-Inkling-GGUF)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

---

## In short

- **Fits an 8 GB card:** 7,724 MiB in use at a 4K context, all layers on the card.
- **Scores 91.87** on the mean of five exams (1,255 questions), the same as the 20.92 GB Qwen4-35B-A3B Q4_K_S.
- **Against its base model:** tool calling (BFCL) +7.33 points, p = 0.0007. Following strict instructions (IFEval) -3.70 points, p = 0.022.
- **Speed:** 90 tok/s at 4K on an RX 9070 XT. With memory use held under 8 GB: 84 tok/s at 16K, 62 at 64K and 47 at 124K on that card; 62, 42 and 32 on an RTX 2080 Ti. On a real 4 GB laptop (RTX 3050 Ti): 30 at 16K, 22 at 64K and 16 at 124K.
- **Not measured on a real 8 GB card yet.** Both test cards are bigger (16 and 11 GB). By memory speed we expect 45 to 55 tok/s on an RTX 4060 and 65 to 75 on an RTX 3070 or 5060 at short context.
- **Optional memory file (experimental):** 2.17 GB in RAM and 13 MiB on the card. It predicts Thai and English text a little better (perplexity 2.0 to 2.5 % lower) but the exam mean drops to 89.99, so it is off by default.

### Names in this folder

On 28 December 2026 the page and its files got these shorter names.

| Released name | Name in the paper, scripts and raw results | Notes |
|---|---|---|
| `SubMoE-Inkling-v1.gguf` | `Inkling-2-Mini-SubMoE-Loop-S2v3-final.gguf`, "Standalone", "Flagship" | **All-in-one single file** (S2v3 attention LoRA permanently merged inside — no separate LoRA file needed) |
| `SubMoE-Inkling-v1-memory.engram` | `stage4_wdeq_l2l5.engram`, "Stage 4 W_deq" | Optional experimental RAM memory sidecar (`2.17 GB`) |
| `SubMoE-Inkling-v1-memory-full.engram` | `stage1_clean_55m_final.engram`, "Stage 1, 3 sites" | Earlier 3-site table (`3.26 GB`), research only |

---

## Official `1,255`-Item Benchmark Summary (`Exp 72`, `temp=0, seed=42`, `RX 9070 XT` Vulkan)

| Model / Mode | File Size | Active VRAM (`1 GPU`) | 8 GB Fit? | `1-GPU` Decode | `BFCL` (300) | `IFEval @768 / @unlim` (541) | `HumanEval / +` (164) | `GSM8K` (200) | `Thai` (50) | **Macro5 `@768 / @unlim`** | **Micro1255 `@768 / @unlim`** |
|---|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base `Inkling-2-Mini` (`UD-Q2_K_XL`) | `9.14 GB` | `8,832 MiB` | No | `87.0 t/s` | `81.67%` | `85.21 / 85.77%` | `92.68 / 88.41%` | `97.50%` | `98.00%` | `91.01 / 91.12%` | `87.81 / 88.05%` |
| v1 recipe on the 9.14 GB file | `9.14 GB` | `8,832 MiB` | No | `87.0 t/s` | `85.33%` | `82.81 / 83.36%` | `95.12 / 89.02%` | `95.50%` | `98.00%` | `91.35 / 91.46%` | `87.65 / 87.89%` |
| **SubMoE-Inkling v1** | **`7.98 GB`** | **`7,724 MiB`** | **Yes ✅** | **`90.6 t/s`** | `89.00%` | **`81.52 / 82.44%`** | **`96.34` / `87.80%`** | **`96.50%`** | `96.00%` | **`91.87 / 92.06%`** | **`88.21 / 88.61%` (#1!)** |
| v1 + memory file (experimental) | `7.98+2.17G` | `7,737 MiB` | Yes ✅ | `88.1 t/s` | **`89.67%`** *(+0.67 pp vs OFF)* | `79.48 / 79.48%` | `93.29 / 87.20%` | `95.50%` | `92.00%` *(98% @0.7)* | `89.99 / 89.99%` | `86.77%` (#1 Engram @768) |
| v1 + earlier memory file (Stage 3, 0.7) | `7.98+2.17G` | `7,737 MiB` | Yes ✅ | `88.2 t/s` | `88.00%` | `78.74 / 80.59%` | `95.12 / 87.80%` | `96.00%` | `94.00%` | `90.37 / 90.74%` | `86.45 / 87.25%` |
| v1 + first memory file (Stage 1, 0.5) | `7.98+2.17G` | `7,737 MiB` | Yes ✅ | `88.1 t/s` | `86.67%` | `79.30 / 80.41%` | `93.29` / **`89.02%`** | `94.00%` | **`98.00%`** | `90.25 / 90.47%` | `85.98 / 86.45%` |
| SubMoE-Qwen4 v2 | `15.28 GB` | `~15.8 GiB` | No | `~75 t/s` | `88.67%` | `80.41% / —` | `93.29 / 86.59%` | `97.00%` | `100.0%` | `91.87% / —` | `87.49% / —` |
| `Qwen4-35B-A3B Q4_K_S` (`2.62×`) | `20.92 GB` | `>16 GiB` | No | `65.6 t/s` | `89.33%` | `79.48 / 80.78%` | `97.56 / 91.46%` | `97.00%` | `96.00%` | `91.87 / 92.13%` | `87.65 / 88.21%` |

![Pareto Size vs 1,255-Item Official Macro](paper/figures/fig1_pareto_size_vs_agent.png)

![Stage 4 W_deq QAT Smoking-Gun Calibration](paper/figures/fig4_wdeq_qat_calibration.png)

---

## Filled-Context E2E Speed (`4K–124K`) & Hardware Transparency

![End-to-End Filled 4K-124K Speed and Strict 8 GB Loop-Aware Offload](paper/figures/fig5_e2e_64k_124k_8gb_speed.png)

All numbers below are **real filled-context end-to-end runs** (`14,960` / `29,906` / `60,054` / `118,509` prompt tokens, `Q4_0` KV cache, `256`-token generation + cached Turn-2 `TTFT`, audited in [`results/e2e_speed_64k_124k_8gb.json`](results/e2e_speed_64k_124k_8gb.json), [`results/ub_serve_vk.json`](results/ub_serve_vk.json), and [`results/ub_serve_cu.json`](results/ub_serve_cu.json)). **Note on `≤ 8 GB` testing:** All `≤ 8 GB` rows below were **VRAM-limited to `≤ 8,192 MiB` (Linux) / `≤ 7,950 MiB` (WDDM) on larger 16 GB / 11 GB testbed cards** (not yet measured on a native 8 GB consumer card):

- **Testbed A (AMD Vulkan + DDR5):** `1× RX 9070 XT` (`16 GB` GDDR6, `640 GB/s`, Vulkan `b13385`) + `Ryzen 9 9950X` (`DDR5`)
- **Testbed B (2018 NVIDIA CUDA + DDR4):** `1× RTX 2080 Ti` (`11 GB` GDDR6, 2018 Turing, `616 GB/s`, CUDA `b13385`) + `Xeon Silver 4210 @ 2.20 GHz` (`DDR4`)

| Setup / VRAM Cap | Real Context | Offload (`L6–L17` = 100% GPU!) | `-ub` | Prefill (`pp`) | Decode (`tg`) | Turn-2 `TTFT` | Peak VRAM | Fits `8 GB`? |
|---|---|---|---:|---:|---:|---:|---:|:---:|
| **12–16 GB Full-GPU** (`RX 9070 XT` VK) | `64K` (`60K` tok) | `0` layers (`-ngl 99`) | `1024` | **`1,489 t/s`** | **`76.3 t/s`** | `0.29 s` | `9,133 MiB` | 12/16 GB |
| **12–16 GB Full-GPU** (`RX 9070 XT` VK) | `124K` (`118.5K` tok) | `0` layers (`-ngl 99`) | `1024` | **`1,346 t/s`** | **`67.8 t/s`** *(66.7 Eng.)* | `0.31 s` | `10,761 MiB` | 12/16 GB |
| **Strict `≤ 8 GB` Vulkan** (WDDM `≤ 7,950`) | `16K` (`15K` tok) | `0` layers (`-ngl 99`) | `256` | `1,168 t/s` | **`84.2 t/s`** | `0.20 s` | **`7,857 MiB`** | **WDDM ✅** |
| **Strict `≤ 8 GB` Vulkan** (WDDM Sweet Spot) | `64K` (`60K` tok) | `4` outer (`L0–L3`) | **`512`** | **`1,090 t/s`** (`+47%`!) | **`53.5 t/s`** *(48.5 Eng.)* | `0.35 s` | **`7,875 MiB`** | **WDDM ✅** |
| **Strict `≤ 8 GB` Vulkan** (Linux `≤ 8,192`) | `64K` (`60K` tok) | `3` outer (`L0–L2`) | `256` | `862 t/s` | **`62.5 t/s`** | `0.29 s` | **`7,969 MiB`** | **Linux ✅** |
| **Strict `≤ 8 GB` Vulkan** (Linux / WDDM) | `124K` (`118.5K` tok) | `9` outer (`L0–L5,18–20`, `-t 10`) | `512` / `256` | **`621`** / `405 t/s` | **`34.4`** / `34.1 t/s` | `0.48 s` | `8,048` / **`7,729 MiB`** | **8 GB ✅** |
| **Strict `≤ 8 GB` CUDA** (`2018 2080 Ti`) | `16K` (`15K` tok) | `0` layers (`-ngl 99`) | `512` / `256` | **`984`** / `804 t/s` | `61.1` / **`61.8 t/s`** | `0.33 s` | `8,040` / **`7,914 MiB`** | **8 GB ✅** |
| **Strict `≤ 8 GB` CUDA** (`2018 2080 Ti`) | `64K` (`60K` tok) | `3` outer (`L0–L2`) | `512` / `256` | **`577`** / `430 t/s` | **`37.3`** / `36.7 t/s` | `0.72 s` | `7,982` / **`7,836 MiB`** | **8 GB ✅** |
| **Strict `≤ 8 GB` CUDA** (`2018 2080 Ti`) | `124K` (`118.5K` tok) | `6` outer (`L0–L5`) | `512` / `256` | **`384`** / `292 t/s` | **`28.5`** / `27.6 t/s` | `1.04 s` | `8,132` / **`7,902 MiB`** | **8 GB ✅** |

### Faster settings for 8 GB at 64K and 124K (29 December 2026)

The chart and the rows above keep the looped layers on the card and move a few outer layers to RAM. It is faster to move **all 12 outer layers** and give the freed space to a cache for their busiest experts (`--moe-cache-mib`), with the experts loaded into RAM (`-lm none`). Each row is one run: a prompt that fills the context, then six questions about it.

| Card, held under 8 GB | Context | Before: read / write | New: read / write | Writing | Card memory, before / new |
|---|---|---:|---:|---:|---:|
| RTX 2080 Ti, CUDA | 64K | 569 / 36.8 | **601 / 42.4** | +15 % | 8,054 / 7,636 MiB |
| RTX 2080 Ti, CUDA | 124K | 384 / 27.4 | **447 / 32.3** | +18 % | 8,198 / 7,838 MiB |
| RX 9070 XT, Vulkan | 64K | 1,100 / 54.5 | **1,133 / 62.4** | +14 % | 7,874 / 7,813 MiB |
| RX 9070 XT, Vulkan | 124K | 618 / 33.5 | **1,008 / 46.7** | +39 % | 7,978 / 7,883 MiB |

- It needs about 7.5 GB of free RAM. With less, `submoe-serve` keeps the old split.
- **Real 4 GB laptop** (RTX 3050 Ti, Ryzen 5 6600H, 16 GB of RAM): 349 read / 29.5 write at 16K and 258 / 21.7 at 64K, with the expert cache and `-ub 1024`. At 124K, after a real 120,000-token prompt: 163 / 16.4 with an 800 MiB cache and `-ub 512` (3,708 MiB, what `submoe-serve` starts from), or 190 / 15.0 with 400 MiB and `-ub 1024` (3,790 MiB). Reading that whole prompt takes 10 to 12 minutes the first time.
- **`--ngram`** (llama.cpp's `--spec-type ngram-mod`) guesses ahead from text already in the chat. Copying a Python file with small changes went from 63 to 160 tok/s on the RTX 2080 Ti at 16K; new text gets no faster, and some short answers were up to 30 % slower on 4 GB. Off by default.
- All runs: [`results/loop_on_card_cache_speed.json`](results/loop_on_card_cache_speed.json).

> **What Speed Should You Expect on Your Own GPU?**
> - At **`4K–16K`** (100% GPU, `0` offload), speed scales with **GPU VRAM bandwidth**: RTX 4060 (`272 GB/s`) ≈ `45–55 tok/s`; RTX 3070 / 4060 Ti / 5060 (`384–448 GB/s`) ≈ `65–75 tok/s`; RTX 3070 Ti / 4070 Ti / 5070 / RX 9070 XT (`600+ GB/s`) ≈ `85–100+ tok/s`; RTX 4080/4090/5090 ≈ `115–160+ tok/s`.
> - At **`64K–124K` on `8 GB` cards**, outer layers stream from System RAM—so **modern DDR5 desktops (Ryzen 7000/9000, Intel 13th–15th Gen) + NVIDIA CUDA** will beat our 2018 `Xeon Silver 4210` DDR4 testbed (`32–42 tok/s`) significantly!
> - **CUDA vs. Vulkan:** On NVIDIA GPUs, **always use a CUDA build of `llama.cpp`** — CUDA uses only `+62 MiB` transient scratch at `124K` (fitting `6` outer layers in `7,902 MiB` WDDM), whereas AMD RADV Vulkan needs `+790–953 MiB` scratch (`9` outer layers).

---

## Complete End-User Setup & Usage Guide

### Option 1: 1-Command Auto-Tuned Launcher (`submoe-serve` — Easiest & Recommended!)

`submoe-serve` automatically detects `Inkling-2-Mini`, pins your discrete GPU (preventing the `6.5×` multi-GPU/iGPU Vulkan split trap), sets `-fit off` + Loop-Aware outer offload + optimal `-ub`, and supports empirical `--auto-tune`:

```bash
pip install git+https://github.com/KIM2548TH/submoe-splice

# See all flags & examples (including --engram-file, --vram-gb, --ub, --auto-tune)
submoe-serve --help

# 1-command launch from HuggingFace (auto-detects your GPU & VRAM!)
submoe-serve \
  --hf kim2548TH/SubMoE-Inkling-GGUF \
  --ctx 65536 --auto-tune

# Local file with the experimental memory file
submoe-serve \
  -m SubMoE-Inkling-v1.gguf \
  --engram-file SubMoE-Inkling-v1-memory.engram \
  --ctx 16384 --reasoning-budget 768
```
*(First `--auto-tune` takes one to three minutes and caches the winning placement in `~/.cache/submoe/autotune.json`; subsequent launches start in `0.25 s`!)*

> **Testing on your own 8 GB card?** Keep `--auto-tune`: the default `16K` profile peaks at about `7,995 MiB` on Linux, so a browser or a second monitor on the same card can push it over. `--auto-tune` measures the free memory and moves outer layers to RAM until it fits. With `--hf`, the first start downloads 7.98 GB before tuning begins.

### Option 2: Direct Stock `llama.cpp` Commands (Zero Custom Plugins Needed!)

> **Two Important Tips for Raw `llama-server`:**
> 1. **Always pass `-fit off`** (and **`-dev Vulkan0`** on AMD/laptops with an integrated GPU) — without `-dev Vulkan0`, Vulkan `llama-server` can silently split across your dGPU + slow iGPU (`6.5×` slower!).
> 2. **Thinking Budget Tip:** Always pass `--jinja --reasoning-format deepseek`. On **Stock CUDA** with strict greedy `temp=0`, add `--reasoning-budget 768` (or use normal chat sampling `--temp 0.6 --top-p 0.95`) so Thai prompts never over-think.

#### A. Quick 1-Liner via HuggingFace (`8 GB` GPU, `16K` 100% GPU — `84 tok/s` VK / `62 tok/s` CUDA)
```bash
llama-server \
  -hf kim2548TH/SubMoE-Inkling-GGUF \
  -ngl 99 -fit off -fa on -ctk q4_0 -ctv q4_0 -c 16384 -b 2048 -ub 256 \
  -np 1 --jinja --reasoning-format deepseek --reasoning-budget 768 \
  --host 127.0.0.1 --port 8080
```
*(On Linux `8 GB`, raise `-ub 512` for `+22–24%` faster prefill at `7,989–8,040 MiB`!)*

#### B. `8 GB` GPU at **`64K` & `124K`** (looped layers `L6–L17` on the card, expert cache for the rest)
```bash
# NVIDIA 8 GB (CUDA), 64K: 7,636 MiB
llama-server -m SubMoE-Inkling-v1.gguf \
  -ngl 99 -fit off -fa on -ctk q4_0 -ctv q4_0 -c 65536 -b 2048 -ub 1024 \
  -ot "blk\.(0|1|2|3|4|5|18|19|20|21|22|23)\.ffn_.*_exps=CPU" -lm none --moe-cache-mib 1500 --moe-cache-cpu-share 0 -np 1 -t 8 \
  --jinja --reasoning-format deepseek --reasoning-budget 768 --host 127.0.0.1 --port 8080

# NVIDIA 8 GB (CUDA), 124K: 7,838 MiB
llama-server -m SubMoE-Inkling-v1.gguf \
  -ngl 99 -fit off -fa on -ctk q4_0 -ctv q4_0 -c 126976 -b 2048 -ub 1024 \
  -ot "blk\.(0|1|2|3|4|5|18|19|20|21|22|23)\.ffn_.*_exps=CPU" -lm none --moe-cache-mib 800 --moe-cache-cpu-share 0 -np 1 -t 8 \
  --jinja --reasoning-format deepseek --reasoning-budget 768 --host 127.0.0.1 --port 8080

# AMD 8 GB (Vulkan), 64K: 7,813 MiB
llama-server -m SubMoE-Inkling-v1.gguf \
  -dev Vulkan0 -ngl 99 -fit off -fa on -ctk q4_0 -ctv q4_0 -c 65536 -b 2048 -ub 512 \
  -ot "blk\.(0|1|2|3|4|5|18|19|20|21|22|23)\.ffn_.*_exps=CPU" -lm none --moe-cache-mib 1900 --moe-cache-cpu-share 0 -np 1 -t 8 \
  --jinja --reasoning-format deepseek --reasoning-budget 768 --host 127.0.0.1 --port 8080

# AMD 8 GB (Vulkan), 124K: 7,883 MiB
llama-server -m SubMoE-Inkling-v1.gguf \
  -dev Vulkan0 -ngl 99 -fit off -fa on -ctk q4_0 -ctv q4_0 -c 126976 -b 2048 -ub 512 \
  -ot "blk\.(0|1|2|3|4|5|18|19|20|21|22|23)\.ffn_.*_exps=CPU" -lm none --moe-cache-mib 800 --moe-cache-cpu-share 0 -np 1 -t 8 \
  --jinja --reasoning-format deepseek --reasoning-budget 768 --host 127.0.0.1 --port 8080
```

#### C. `12–16 GB` GPU (`124K` 100% Full-GPU — `1,346 pp / 67.8 tg` @ `10.5 GiB`!)
```bash
llama-server -m SubMoE-Inkling-v1.gguf \
  -ngl 99 -fit off -fa on -ctk q4_0 -ctv q4_0 -c 126976 -b 2048 -ub 1024 \
  -np 1 --jinja --reasoning-format deepseek --host 127.0.0.1 --port 8080
```

### Option 3: the experimental memory file (2.17 GB of RAM)
Build `llama-server` with our 67-line patch (supports **both CUDA & Vulkan**, see [`llama_cpp_engram/README.md`](llama_cpp_engram/README.md)), then add `--engram-file`:
```bash
./bin_engram/llama-server \
  -m SubMoE-Inkling-v1.gguf \
  --engram-file SubMoE-Inkling-v1-memory.engram \
  -ngl 99 -fit off -fa on -ctk q4_0 -ctv q4_0 -c 16384 -b 2048 -ub 256 \
  -np 1 --jinja --reasoning-format deepseek --host 127.0.0.1 --port 8080
```
- **Full strength (default):** BFCL 89.67 (2 of 300 questions more than without it, a tie), Thai exam 92.0, mean of five 89.99.
- **Weaker, `--engram-layer-scales "*:0.7"`:** Thai exam 98.0, BFCL 88.00.

### Option 4: Ollama & LM Studio
- **Ollama:** Create a `Modelfile` containing `FROM ./SubMoE-Inkling-v1.gguf` + `PARAMETER num_ctx 16384`, then run `ollama create submoe-inkling -f Modelfile && ollama run submoe-inkling` (requires an Ollama release with `inkling2_loop` GGUF support).
- **LM Studio:** Import `SubMoE-Inkling-v1.gguf` directly, set **GPU Offload = Max**, enable **Flash Attention** + **Q4_0 KV Cache**, and select the **DeepSeek/Thinking** reasoning parser.

### Quick API Verification (`OpenAI Tools + Thinking`) & Community Speed Check
```bash
# Test OpenAI tool-calling against your running server:
curl -s http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "submoe-inkling-v1",
  "messages": [{"role": "user", "content": "What is the weather in Songkhla? Use the tool."}],
  "tools": [{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}],
  "temperature": 0.6, "max_tokens": 512
}'

# 1-line speed check on YOUR 8 GB GPU (open a PR/issue with your GPU + DDR speed!):
llama-bench -m SubMoE-Inkling-v1.gguf -ngl 99 -fa 1 -ctk q4_0 -ctv q4_0 -p 512,4096 -n 128
```

---

## Folder Structure (Part of the `KIM2548TH/submoe-splice` Monorepo)

- [`paper/submoe_loop_engram.pdf`](paper/submoe_loop_engram.pdf), [`paper/submoe_loop_engram.tex`](paper/submoe_loop_engram.tex), [`paper/ARXIV_SUBMISSION_METADATA.md`](paper/ARXIV_SUBMISSION_METADATA.md) & [`paper/technical_report.md`](paper/technical_report.md) — Compiled arXiv-ready PDF paper, LaTeX source & submission tarball, metadata, full Technical Report, and 5 publication figures
- [`llama_cpp_engram/`](llama_cpp_engram/) — Clean 67-line `llama.cpp` `b13385` patch (CUDA & Vulkan, with `LLM_ARCH_INKLING2_LOOP` draft-model guard) + `llama-engram.{h,cpp}`
- [`scripts/`](scripts/) — Zero-requantize `< 8 GB` `SubMoE-Loop` splicer, native-C LoRA-into-GGUF splicer, Engram sidecar exporter & gate patcher, `W_deq` CPU dequantizer verifier, On-Policy `Box B v3` pipeline, and Stages 1–4 H200 training scripts
- [`results/`](results/) — Complete audited JSON results (`grand_finale_1255_summary.json`, Stage 3 & Stage 4 `W_deq` modal + `1,255`-item McNemar summaries, `e2e_speed_64k_124k_8gb.json`, `ub_serve_{vk,cu}.json`, `usability_smoke_test.json`, `submoe_serve_vk_fixed.json`, `loop_on_card_cache_speed.json`)
- [`docs/HF_MODEL_CARD.md`](docs/HF_MODEL_CARD.md) — HuggingFace Model Card

---

## Related Models & Links
- **Monorepo Root & Qwen4 Series:** [`KIM2548TH/submoe-splice`](../../README.md) · [`models/qwen4-35b-a3b/`](../qwen4-35b-a3b/README.md) · [`kim2548TH/Qwen4-35B-A3B-SubMoE-T2-GGUF`](https://huggingface.co/kim2548TH/Qwen4-35B-A3B-SubMoE-T2-GGUF)
- **Interactive Explorer (EN/TH):** [`kim2548th.github.io/submoe-explorer/?f=ink`](https://kim2548th.github.io/submoe-explorer/?f=ink)
- **Base Model:** [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (Apache-2.0)

## License
Apache-2.0
