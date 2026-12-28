# SubMoE-Loop + Post-Quantization `W_deq` Native Engram (`Inkling-2-Mini`, `< 8 GB`)

> **A `7.98 GB` (`7.54 GiB` active VRAM) Looped-MoE Agent & Coding Model That Fits Inside `8 GB` GPUs (`90.0–90.6 tok/s` Measured on `RX 9070 XT` Vulkan; Est. `~45–55 tok/s` on `RTX 4060`) and Ties `2.62×` Larger `20.92 GB Qwen4 Q4_K_S` (`91.87%` on `1,255` Items, `#1` Micro `88.21% / 88.61%`) — Plus an Experimental `0 MiB` Table-VRAM `Stage 4 W_deq` RAM Engram Research Preview!**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![HF: Inkling <8GB](https://img.shields.io/badge/%F0%9F%A4%97%20HF-Inkling--2--Mini--SubMoE--Loop--GGUF-yellow.svg)](https://huggingface.co/kim2548TH/Inkling-2-Mini-SubMoE-Loop-GGUF)
[![Interactive Explorer](https://img.shields.io/badge/Explorer-Interactive%20Demo-teal.svg)](https://kim2548th.github.io/submoe-explorer/?f=ink)

---

## Highlights

- **True `8 GB` VRAM Footprint:** `Inkling-2-Mini-SubMoE-Loop-S2v3-final.gguf` is **`7.978 GB` (`7.430 GiB`)**, consuming **`7,724 MiB` (`7.543 GiB`)** active single-GPU VRAM (`-ngl 99 -fa on -ctk q4_0 -ctv q4_0 -c 4096`) — leaving **`468 MiB` free** under `8,192 MiB`. Steady decode measured **`90.0–90.6 tok/s` on `1× RX 9070 XT` (`640 GB/s`, Vulkan)** (bandwidth-scaled expectation: `~45–55 tok/s` on RTX 4060 `272 GB/s`, `~65–75 tok/s` on RTX 3070/5060 `384–448 GB/s`).
- **Ties `2.62×` Larger `20.92 GB` `Qwen4-35B-A3B Q4_K_S` Across `1,255` Items (with Honest Tradeoff):** Achieves **`91.87%` Official 5-Task Macro (`92.06%` unconstrained)** and **`#1` Pooled Micro (`88.21%` / `88.61%`, `1,107` / `1,112` of `1,255`)** — statistically indistinguishable from `Qwen4 Q4_K_S` on all 5 suites (exact McNemar `p ≥ 0.359`), while lifting `BFCL v3` by **`+7.33 pp`** over Base Inkling (`81.67% → 89.00%`, `p = 0.00068***`) and `HumanEval` by `+3.66 pp` (`92.68% → 96.34%`). **Honest Caveat:** Strict instruction following (`IFEval`) drops **`-3.70 pp` vs. Base Inkling** (`85.21% → 81.52%` at `@768`, exact McNemar **`p = 0.0225`**; `-3.33 pp` at `@unlim`, `85.77% → 82.44%`, `p = 0.0385`), though it remains `+1.66–2.03 pp` ahead of `20.92 GB Qwen4 Q4_K_S` (`79.48% / 80.78%`).
- **Works Out-of-the-Box Everywhere (Day-1 Flagship Default):** Standard single-file GGUF runs immediately on stock `llama.cpp`, Ollama, and LM Studio with **zero custom plugins required** — **Standalone `< 8 GB` (`91.87%`) is the recommended production default**!
- **Experimental Research Preview — Post-Quantization `W_deq` RAM Engram (`stage4_wdeq_l2l5.engram`, `2.174 GB` Host RAM, `+13 MiB` GPU VRAM):** Clean **67-line C++ patch** (`llama_cpp_engram/`) achieving FP32 machine-epsilon parity (`cos = 1.0000000`) and `88.1 tok/s` (RX 9070 XT). Calibrating only the `9.53 MB` `L2+L5` context gates directly on all `194/194` dequantized `7.98 GB` GGUF tensors (`Stage 4 W_deq QAT`, `\$3.10`, `tables_unchanged = True`) eliminates BF16 quantization-shift inversion (`+0.0005 → -0.0014` vs `W_deq_OFF`), natively peaks at `scale = 1.0`, cuts multilingual PPL (`th_16k -2.54%`, `val_th -2.16%`, `val_en -1.99%`), and reaches **`89.67%` `BFCL v3`** (`+8.00 pp` vs Base `p = 0.00012***`; `+0.67 pp` / `+2/300` items vs Standalone, statistical tie `p = 0.815`). **Honest Scope:** Because the frozen Stage 1 lookup table was trained on only `54.33M` tokens, overall 5-task macro currently trails Standalone (`89.99%` vs `91.87%`, Micro `86.77%` vs `88.21%`, `p = 0.120`); we release Stage 4 `W_deq` as a validated **`v1` conditional-memory architecture preview** ready to scale to `500M+` tokens in `v2` (pass `--engram-layer-scales "*:0.7"` on the same file for `98.00%` Thai Agent).
- **64K & 124K Context Verified under Strict `≤ 8 GB` VRAM Caps (`4.21×` vs Naive Offload):** Measured by VRAM-limiting to `≤ 8 GB` (`≤ 8,192 MiB` Linux / `≤ 7,950 MiB` WDDM) on `RX 9070 XT` (`16 GB`, Vulkan + DDR5) and `2018 RTX 2080 Ti` (`11 GB`, CUDA + Xeon DDR4) *(not yet measured on a native 8 GB card — community `RTX 4060 / 3070 / RX 7600` benches welcome!)*. Because `40/48` effective layers use `SWA-1024`, a full `124K` `Q4_0` KV cache takes just **`1.13 GiB`**. Loop-Aware Outer-Only offload (keeping `100%` of the `3×` Loop Core `L6–L17` on GPU) delivers **`84.2 tok/s` at `16K` (`7,857 MiB` WDDM, 0 offload)**, **`1,090 pp / 53.5 tg` at `64K` WDDM (`7,875 MiB`, `L0–L3 -ub 512`)**, and **`621 pp / 34.4 tg` at `124K` (`8,048 MiB` Linux; `405 pp / 34.1 tg` at `7,729 MiB` WDDM)** on `RX 9070 XT` Vulkan—**`4.21×` faster** than naive `-ngl 16` (`8.1 tok/s`)—and **`61.8 / 37.3 / 28.5 tok/s` (`16K / 64K / 124K`)** on `2018 RTX 2080 Ti` CUDA + Xeon DDR4!
- **1-Command Auto-Tuned Launcher (`submoe-serve`):** Auto-detects `Inkling-2-Mini` GGUF headers, pins the discrete GPU (`-dev Vulkan0` / `CUDA0`, preventing a `6.5×` multi-GPU/iGPU Vulkan split slowdown), picks optimal Loop-Aware `-ot` & `-ub`, and supports `--auto-tune` (`33 s` once, `0.25 s` cached), `--engram-file`, and `--help`.

---

## Official `1,255`-Item Benchmark Summary (`Exp 72`, `temp=0, seed=42`, `RX 9070 XT` Vulkan)

| Model / Mode | File Size | Active VRAM (`1 GPU`) | 8 GB Fit? | `1-GPU` Decode | `BFCL` (300) | `IFEval @768 / @unlim` (541) | `HumanEval / +` (164) | `GSM8K` (200) | `Thai` (50) | **Macro5 `@768 / @unlim`** | **Micro1255 `@768 / @unlim`** |
|---|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base `Inkling-2-Mini` (`UD-Q2_K_XL`) | `9.14 GB` | `8,832 MiB` | No | `87.0 t/s` | `81.67%` | `85.21 / 85.77%` | `92.68 / 88.41%` | `97.50%` | `98.00%` | `91.01 / 91.12%` | `87.81 / 88.05%` |
| `S2v3-final` (`9.14 GB`, OFF) | `9.14 GB` | `8,832 MiB` | No | `87.0 t/s` | `85.33%` | `82.81 / 83.36%` | `95.12 / 89.02%` | `95.50%` | `98.00%` | `91.35 / 91.46%` | `87.65 / 87.89%` |
| **🏆 `SubMoE-Loop < 8 GB` (Standalone Default)** | **`7.98 GB`** | **`7,724 MiB`** | **Yes ✅** | **`90.6 t/s`** | `89.00%` | **`81.52 / 82.44%`** | **`96.34` / `87.80%`** | **`96.50%`** | `96.00%` | **`91.87 / 92.06%`** | **`88.21 / 88.61%` (#1!)** |
| 🧪 `< 8 GB` + `Stage 4 W_deq` (`@1.0`, Research Preview) | `7.98+2.17G` | `7,737 MiB` | Yes ✅ | `88.1 t/s` | **`89.67%`** *(+0.67 pp vs OFF)* | `79.48 / 79.48%` | `93.29 / 87.20%` | `95.50%` | `92.00%` *(98% @0.7)* | `89.99 / 89.99%` | `86.77%` (#1 Engram @768) |
| `< 8 GB` + `Stage 3 BF16` (`@0.7`) | `7.98+2.17G` | `7,737 MiB` | Yes ✅ | `88.2 t/s` | `88.00%` | `78.74 / 80.59%` | `95.12 / 87.80%` | `96.00%` | `94.00%` | `90.37 / 90.74%` | `86.45 / 87.25%` |
| `< 8 GB` + `Stage 1 K2` (`@0.5`) | `7.98+2.17G` | `7,737 MiB` | Yes ✅ | `88.1 t/s` | `86.67%` | `79.30 / 80.41%` | `93.29` / **`89.02%`** | `94.00%` | **`98.00%`** | `90.25 / 90.47%` | `85.98 / 86.45%` |
| `Qwen4-35B-A3B T2-Fast-v2` (`1.92×`) | `15.28 GB` | `~15.8 GiB` | No | `~75 t/s` | `88.67%` | `80.41% / —` | `93.29 / 86.59%` | `97.00%` | `100.0%` | `91.87% / —` | `87.49% / —` |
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

> **What Speed Should You Expect on Your Own GPU?**
> - At **`4K–16K`** (100% GPU, `0` offload), speed scales with **GPU VRAM bandwidth**: RTX 4060 (`272 GB/s`) ≈ `45–55 tok/s`; RTX 3070 / 4060 Ti / 5060 (`384–448 GB/s`) ≈ `65–75 tok/s`; RTX 3070 Ti / 4070 Ti / 5070 / RX 9070 XT (`600+ GB/s`) ≈ `85–100+ tok/s`; RTX 4080/4090/5090 ≈ `115–160+ tok/s`.
> - At **`64K–124K` on `8 GB` cards**, outer layers stream from System RAM—so **modern DDR5 desktops (Ryzen 7000/9000, Intel 13th–15th Gen) + NVIDIA CUDA** will beat our 2018 `Xeon Silver 4210` DDR4 testbed (`28–37 tok/s`) significantly!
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
  --hf kim2548TH/Inkling-2-Mini-SubMoE-Loop-GGUF:Inkling-2-Mini-SubMoE-Loop-S2v3-final.gguf \
  --ctx 65536 --auto-tune

# Local GGUF + optional Stage 4 W_deq RAM Engram (#1 BFCL 89.67%, +13 MiB VRAM)
submoe-serve \
  -m Inkling-2-Mini-SubMoE-Loop-S2v3-final.gguf \
  --engram-file stage4_wdeq_l2l5.engram \
  --ctx 16384 --reasoning-budget 768
```
*(First `--auto-tune` takes ~33 s and caches the winning placement in `~/.cache/submoe/autotune.json`; subsequent launches start in `0.25 s`!)*

> **Testing on your own 8 GB card?** Keep `--auto-tune`: the default `16K` profile peaks at about `7,995 MiB` on Linux, so a browser or a second monitor on the same card can push it over. `--auto-tune` measures the free memory and moves outer layers to RAM until it fits. With `--hf`, the first start downloads 7.98 GB before tuning begins.

### Option 2: Direct Stock `llama.cpp` Commands (Zero Custom Plugins Needed!)

> **Two Important Tips for Raw `llama-server`:**
> 1. **Always pass `-fit off`** (and **`-dev Vulkan0`** on AMD/laptops with an integrated GPU) — without `-dev Vulkan0`, Vulkan `llama-server` can silently split across your dGPU + slow iGPU (`6.5×` slower!).
> 2. **Thinking Budget Tip:** Always pass `--jinja --reasoning-format deepseek`. On **Stock CUDA** with strict greedy `temp=0`, add `--reasoning-budget 768` (or use normal chat sampling `--temp 0.6 --top-p 0.95`) so Thai prompts never over-think.

#### A. Quick 1-Liner via HuggingFace (`8 GB` GPU, `16K` 100% GPU — `84 tok/s` VK / `62 tok/s` CUDA)
```bash
llama-server \
  -hf kim2548TH/Inkling-2-Mini-SubMoE-Loop-GGUF:Inkling-2-Mini-SubMoE-Loop-S2v3-final.gguf \
  -ngl 99 -fit off -fa on -ctk q4_0 -ctv q4_0 -c 16384 -b 2048 -ub 256 \
  -np 1 --jinja --reasoning-format deepseek --reasoning-budget 768 \
  --host 127.0.0.1 --port 8080
```
*(On Linux `8 GB`, raise `-ub 512` for `+22–24%` faster prefill at `7,989–8,040 MiB`!)*

#### B. `8 GB` GPU at **`64K` & `124K`** (Loop-Aware Outer-Only Offload — 100% Loop Core `L6–L17` on GPU!)
```bash
# NVIDIA 8 GB (CUDA) — 64K Context (L0–L2 offloaded; use -ub 512 on Linux / -ub 256 on Windows WDDM)
llama-server -m Inkling-2-Mini-SubMoE-Loop-S2v3-final.gguf \
  -ngl 99 -fit off -fa on -ctk q4_0 -ctv q4_0 -c 65536 -b 2048 -ub 256 \
  -ot "blk\.(0|1|2)\.ffn_.*_exps=CPU" -np 1 -t 8 \
  --jinja --reasoning-format deepseek --reasoning-budget 768 --host 127.0.0.1 --port 8080

# NVIDIA 8 GB (CUDA) — 124K Context (L0–L5 offloaded: 7,902 MiB WDDM w/ -ub 256, 8,132 MiB Linux w/ -ub 512)
llama-server -m Inkling-2-Mini-SubMoE-Loop-S2v3-final.gguf \
  -ngl 99 -fit off -fa on -ctk q4_0 -ctv q4_0 -c 126976 -b 2048 -ub 256 \
  -ot "blk\.(0|1|2|3|4|5)\.ffn_.*_exps=CPU" -np 1 -t 8 \
  --jinja --reasoning-format deepseek --reasoning-budget 768 --host 127.0.0.1 --port 8080

# AMD 8 GB (Vulkan) — 64K WDDM Sweet Spot (L0–L3 + -ub 512: 1,090 pp / 53.5 tg @ 7,875 MiB!)
llama-server -m Inkling-2-Mini-SubMoE-Loop-S2v3-final.gguf \
  -dev Vulkan0 -ngl 99 -fit off -fa on -ctk q4_0 -ctv q4_0 -c 65536 -b 2048 -ub 512 \
  -ot "blk\.(0|1|2|3)\.ffn_.*_exps=CPU" -np 1 -t 8 \
  --jinja --reasoning-format deepseek --reasoning-budget 768 --host 127.0.0.1 --port 8080

# AMD 8 GB (Vulkan) — 124K Context (outer 9 layers: -ub 512 Linux 8,048 MiB / -ub 256 WDDM 7,729 MiB)
llama-server -m Inkling-2-Mini-SubMoE-Loop-S2v3-final.gguf \
  -dev Vulkan0 -ngl 99 -fit off -fa on -ctk q4_0 -ctv q4_0 -c 126976 -b 2048 -ub 512 \
  -ot "blk\.(0|1|2|3|4|5|18|19|20)\.ffn_.*_exps=CPU" -np 1 -t 10 \
  --jinja --reasoning-format deepseek --reasoning-budget 768 --host 127.0.0.1 --port 8080
```

#### C. `12–16 GB` GPU (`124K` 100% Full-GPU — `1,346 pp / 67.8 tg` @ `10.5 GiB`!)
```bash
llama-server -m Inkling-2-Mini-SubMoE-Loop-S2v3-final.gguf \
  -ngl 99 -fit off -fa on -ctk q4_0 -ctv q4_0 -c 126976 -b 2048 -ub 1024 \
  -np 1 --jinja --reasoning-format deepseek --host 127.0.0.1 --port 8080
```

### Option 3: Optional `Stage 4 W_deq` RAM Engram (`#1` BFCL `89.67%`, `+13 MiB` VRAM, `2.17 GB` RAM)
Build `llama-server` with our 67-line patch (supports **both CUDA & Vulkan**, see [`llama_cpp_engram/README.md`](llama_cpp_engram/README.md)), then add `--engram-file`:
```bash
./bin_engram/llama-server \
  -m Inkling-2-Mini-SubMoE-Loop-S2v3-final.gguf \
  --engram-file stage4_wdeq_l2l5.engram \
  -ngl 99 -fit off -fa on -ctk q4_0 -ctv q4_0 -c 16384 -b 2048 -ub 256 \
  -np 1 --jinja --reasoning-format deepseek --host 127.0.0.1 --port 8080
```
- **Default (`scale = 1.0`, no extra flag):** All-time **`#1` BFCL `89.67%`**, `val_th -2.16%`, `val_en -1.99%`, `th_16k -2.54%`.
- **Thai Agent Preset (`98.0%`):** Add `--engram-layer-scales "*:0.7"` on the exact same `stage4_wdeq_l2l5.engram` file.

### Option 4: Ollama & LM Studio
- **Ollama:** Create a `Modelfile` containing `FROM ./Inkling-2-Mini-SubMoE-Loop-S2v3-final.gguf` + `PARAMETER num_ctx 16384`, then run `ollama create inkling-submoe -f Modelfile && ollama run inkling-submoe` (requires an Ollama release with `inkling2_loop` GGUF support).
- **LM Studio:** Import `Inkling-2-Mini-SubMoE-Loop-S2v3-final.gguf` directly, set **GPU Offload = Max**, enable **Flash Attention** + **Q4_0 KV Cache**, and select the **DeepSeek/Thinking** reasoning parser.

### Quick API Verification (`OpenAI Tools + Thinking`) & Community Speed Check
```bash
# Test OpenAI tool-calling against your running server:
curl -s http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "inkling-2-mini-submoe-loop",
  "messages": [{"role": "user", "content": "What is the weather in Songkhla? Use the tool."}],
  "tools": [{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}],
  "temperature": 0.6, "max_tokens": 512
}'

# 1-line speed check on YOUR 8 GB GPU (open a PR/issue with your GPU + DDR speed!):
llama-bench -m Inkling-2-Mini-SubMoE-Loop-S2v3-final.gguf -ngl 99 -fa 1 -ctk q4_0 -ctv q4_0 -p 512,4096 -n 128
```

---

## Folder Structure (Part of the `KIM2548TH/submoe-splice` Monorepo)

- [`paper/technical_report.md`](paper/technical_report.md) & [`paper/submoe_loop_engram.tex`](paper/submoe_loop_engram.tex) — Complete Technical Report & arXiv LaTeX paper + 5 publication figures
- [`llama_cpp_engram/`](llama_cpp_engram/) — Clean 67-line `llama.cpp` `b13385` patch (CUDA & Vulkan, with `LLM_ARCH_INKLING2_LOOP` draft-model guard) + `llama-engram.{h,cpp}`
- [`scripts/`](scripts/) — Zero-requantize `< 8 GB` `SubMoE-Loop` splicer, native-C LoRA-into-GGUF splicer, Engram sidecar exporter & gate patcher, `W_deq` CPU dequantizer verifier, On-Policy `Box B v3` pipeline, and Stages 1–4 H200 training scripts
- [`results/`](results/) — Complete audited JSON results (`grand_finale_1255_summary.json`, Stage 3 & Stage 4 `W_deq` modal + `1,255`-item McNemar summaries, `e2e_speed_64k_124k_8gb.json`, `ub_serve_{vk,cu}.json`, `usability_smoke_test.json`, `submoe_serve_vk_fixed.json`)
- [`docs/HF_MODEL_CARD.md`](docs/HF_MODEL_CARD.md) — HuggingFace Model Card

---

## Related Models & Links
- **Monorepo Root & Qwen4 Series:** [`KIM2548TH/submoe-splice`](../../README.md) · [`models/qwen4-35b-a3b/`](../qwen4-35b-a3b/README.md) · [`kim2548TH/Qwen4-35B-A3B-SubMoE-T2-GGUF`](https://huggingface.co/kim2548TH/Qwen4-35B-A3B-SubMoE-T2-GGUF)
- **Interactive Explorer (EN/TH):** [`kim2548th.github.io/submoe-explorer/?f=ink`](https://kim2548th.github.io/submoe-explorer/?f=ink)
- **Base Model:** [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (Apache-2.0)

## License
Apache-2.0
