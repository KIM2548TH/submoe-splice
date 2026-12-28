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

# Inkling-2-Mini-SubMoE-Loop (`< 8 GB`, 8 GB GPU Flagship + Experimental `W_deq` RAM Engram)

**SubMoE-Loop** brings frontier-class Looped-MoE (`thinkingmachines/Inkling-2-Mini`, 26.4B total / 3.4B active / 48 effective layers) tool-calling, coding, and Thai reasoning strictly below **8.00 GB (`7.978 GB` GGUF, `7.543 GiB` active VRAM)** — running at **`90.0–90.6 tok/s` measured on `1× RX 9070 XT` (`640 GB/s` Vulkan; est. `~45–55 tok/s` on RTX 4060 `272 GB/s`, `~65–75 tok/s` on RTX 3070/5060)** with **zero CPU offloading**, tying `2.62×` larger `20.92 GB Qwen4 Q4_K_S` (`91.87%` official 5-task macro / `92.06%` unconstrained) and ranking **`#1` in pooled micro accuracy (`88.21%` / `88.61%`)** across `1,255` deterministic items!

- **🏆 Recommended Default (`Standalone < 8 GB`):** `Inkling-2-Mini-SubMoE-Loop-S2v3-final.gguf` (`91.87%` Macro5 / `92.06%` unlim, `#1` Micro `88.21%`) — zero custom plugins, runs directly on stock `llama.cpp`, Ollama, and LM Studio.
- **Honest Tradeoff vs. Base `Inkling-2-Mini` (`9.14 GB`):** Compressing `-1.16 GB` and splicing our `S2v3` thinking-only LoRA lifts `BFCL v3` by **`+7.33 pp`** (`81.67% → 89.00%`, `p = 0.00068***`) and `HumanEval` by `+3.66 pp` (`92.68% → 96.34%`), **at the cost of `-3.70 pp` on `IFEval @768`** (`85.21% → 81.52%`, exact McNemar **`p = 0.0225`**; `-3.33 pp` at `@unlim`, `85.77% → 82.44%`, `p = 0.0385`), though it remains `+1.66–2.03 pp` ahead of `20.92 GB Qwen4 Q4_K_S` (`79.48% / 80.78%`).
- **🧪 Research Preview / Future Architecture (`stage4_wdeq_l2l5.engram`, `2.174 GB` Host RAM, `+13 MiB` GPU VRAM):** Optional post-quantization `W_deq`-calibrated RAM Engram sidecar demonstrating that calibrating a `9.53 MB` gate directly on dequantized `< 8 GB` weights eliminates BF16 quantization-shift inversion, cuts multilingual PPL (`th_16k -2.54%`, `val_th -2.16%`, `val_en -1.99%`), and reaches `89.67%` `BFCL v3` (`+0.67 pp` / `+2/300` items vs Standalone, statistical tie `p = 0.815`). Because the frozen Stage 1 table was trained on only `54.33M` tokens, overall 5-task macro currently trails Standalone (`89.99%` vs `91.87%`, `p = 0.120`); we ship it as a validated **`v1` conditional-memory preview** for future `500M+`-token scaling in `v2`!

## Why This Release?
1. **Zero-Requantize `SubMoE-Loop` (`downcore`, `7.978 GB`):** Protects the `3×`-executed Loop Core `ffn_down_exps` (`L9, L11, L17 → NVFP4`) and attention projections onto `UD-IQ1_S` without discarding Unsloth's dynamic `imatrix`.
2. **100%-Thinking Frontier LoRA (`Stage 2 v3`, Bit-Exact Splice):** Trained on strictly audited, zero-contamination `Box B v3` (`100.0%` `<|content_thinking|>`, `max_S = 4096`) and spliced natively into the 120 attention layers (`min_requant_cos = 0.9773`), lifting `BFCL v3` by **`+7.33 pp`** (`81.67% → 89.00%`, exact McNemar `p = 0.00068***`) and `HumanEval` by **`+3.66 pp`** (`92.68% → 96.34%`), with an explicit `-3.70 pp` (`p = 0.0225`) `IFEval` tradeoff vs. Base.
3. **Post-Quantization `W_deq` RAM Engram (`stage4_wdeq_l2l5.engram`, Research Preview):** Calibrating only the `9.53 MB` `L2+L5` context gates directly on all `194/194` dequantized `7.98 GB` GGUF tensors eliminates BF16 quantization-shift inversion (`+0.0005 → -0.0014` vs `W_deq_OFF`), natively peaks at `scale = 1.0` (`BFCL 89.67%`, `val_th -2.16%`, `val_en -1.99%`, `th_16k -2.54%`, `+13 MiB` GPU VRAM, `88.1 tok/s` on RX 9070 XT), and supports `--engram-layer-scales "*:0.7"` on the exact same file for `98.0%` Thai Agent.

## Files in This Repository

| File | Size | Active VRAM (`-c 4096 Q4_0`) | Use Case |
|---|---:|---:|---|
| **`Inkling-2-Mini-SubMoE-Loop-S2v3-final.gguf`** *(Recommended Default!)* | **`7.98 GB`** (`7.43 GiB`) | **`7,724 MiB` (`7.54 GiB`)** | **Fits 8 GB GPU 100%!** Plug-and-play in stock `llama.cpp`, Ollama, LM Studio (`90.6 tok/s`, **`91.87%` 5-task / `92.06%` unlim**, `#1` Micro `88.21%`) |
| **`stage4_wdeq_l2l5.engram`** *(Recommended Optional RAM Engram!)* | **`2.17 GB`** *(Host RAM)* | **`+13 MiB` GPU** | Post-Quantization `W_deq` calibrated pre-loop `L2+L5` Engram (`scale=1.0` default → **`#1 BFCL 89.67%`**, `th_16k -2.54%`, `val_th -2.16%`, `val_en -1.99%`; pass `*:0.7` for `98.0%` Thai Agent) |
| `stage1_clean_55m_final.engram` *(Optional Full 3-Site)* | `3.26 GB` *(Host RAM)* | **`+20 MiB` GPU** | Full 3-site (`L2, L5, L18`) maximum raw knowledge PPL (`th_16k -3.72%` on `<8GB` / `-4.56%` on `9.14 GB`) |
| `s2v3_final_lora.pt` *(Research Artifact)* | `67 MB` | — | Pure `r=32` attention-only thinking LoRA weights (`120` projections) for bit-exact splicing into any `Inkling-2-Mini` GGUF via `splice_lora_into_gguf.py` |

## Official `1,255`-Item Benchmarks (`Exp 72`, `temp=0, seed=42`, `RX 9070 XT` Vulkan)

| Model | Size | 8 GB GPU? | `1-GPU` Decode | `BFCL` (300) | `IFEval @768 / @unlim` (541) | `HumanEval / +` (164) | `GSM8K` (200) | `Thai` (50) | **Macro5 `@768 / @unlim`** | **Micro1255 `@768 / @unlim`** |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base `Inkling-2-Mini` (`UD-Q2_K_XL`) | `9.14 GB` | No | `87.0 t/s` | `81.67%` | `85.21 / 85.77%` | `92.68 / 88.41%` | `97.50%` | `98.00%` | `91.01 / 91.12%` | `87.81 / 88.05%` |
| **🏆 `SubMoE-Loop < 8 GB` (Standalone Default)** | **`7.98 GB`** | **Yes ✅** | **`90.6 t/s`** | `89.00%` | **`81.52 / 82.44%`** | **`96.34` / `87.80%`** | **`96.50%`** | `96.00%` | **`91.87 / 92.06%`** | **`88.21 / 88.61%` (#1!)** |
| 🧪 `< 8 GB` + `Stage 4 W_deq` (`@1.0`, Research Preview) | `7.98+2.17G` | Yes ✅ | `88.1 t/s` | **`89.67%`** *(+0.67 pp vs OFF)* | `79.48 / 79.48%` | `93.29 / 87.20%` | `95.50%` | `92.00%` *(98% @0.7)* | `89.99 / 89.99%` | `86.77%` (#1 Engram @768) |
| `< 8 GB` + `Stage 3 BF16` (`@0.7`) | `7.98+2.17G` | Yes ✅ | `88.2 t/s` | `88.00%` | `78.74 / 80.59%` | `95.12 / 87.80%` | `96.00%` | `94.00%` | `90.37 / 90.74%` | `86.45 / 87.25%` |
| `Qwen4-35B-A3B T2-Fast-v2` (`1.92×`) | `15.28 GB` | No | `~75 t/s` | `88.67%` | `80.41% / —` | `93.29 / 86.59%` | `97.00%` | `100.0%` | `91.87% / —` | `87.49% / —` |
| `Qwen4-35B-A3B Q4_K_S` (`2.62×`) | `20.92 GB` | No | `65.6 t/s` | `89.33%` | `79.48 / 80.78%` | `97.56 / 91.46%` | `97.00%` | `96.00%` | `91.87 / 92.13%` | `87.65 / 88.21%` |

## Filled-Context E2E Speed (`4K–124K`) & Exact Testbed Hardware

All speeds below are **real filled-context end-to-end runs** (`15K / 60K / 118.5K` actual prompt tokens, `Q4_0` KV cache, `256`-token generation + cached Turn-2 `TTFT`). **Hardware Transparency:** All `≤ 8 GB` rows below were **VRAM-limited to `≤ 8,192 MiB` (Linux) / `≤ 7,950 MiB` (WDDM) on larger 16 GB / 11 GB testbed GPUs** (not yet measured on a native 8 GB consumer GPU — community benches welcome!):
- **Testbed A:** `1× AMD RX 9070 XT` (`16 GB`, `640 GB/s`, Vulkan `b13385`) + `Ryzen 9 9950X` (`DDR5`)
- **Testbed B:** `1× NVIDIA RTX 2080 Ti` (`11 GB`, **2018 Turing**, `616 GB/s`, CUDA `b13385`) + `Xeon Silver 4210` (`DDR4`)

| Setup / VRAM Cap | Context (Real Prompt) | Offload (`L6–L17` = 100% GPU!) | `-ub` | Prefill (`pp`) | Decode (`tg`) | Peak VRAM | Fits `8 GB`? |
|---|---|---|---:|---:|---:|---:|:---:|
| **12–16 GB Full-GPU** (`RX 9070 XT` VK) | `64K` (`60K` tok) | `0` layers (`-ngl 99`) | `1024` | **`1,489 t/s`** | **`76.3 t/s`** | `9,133 MiB` | 12/16 GB |
| **12–16 GB Full-GPU** (`RX 9070 XT` VK) | `124K` (`118.5K` tok) | `0` layers (`-ngl 99`) | `1024` | **`1,346 t/s`** | **`67.8 t/s`** *(66.7 Eng.)* | `10,761 MiB` | 12/16 GB |
| **Strict `≤ 8 GB` Vulkan** (WDDM `≤ 7,950`) | `16K` (`15K` tok) | `0` layers (`-ngl 99`) | `256` | `1,168 t/s` | **`84.2 t/s`** | **`7,857 MiB`** | **WDDM ✅** |
| **Strict `≤ 8 GB` Vulkan** (WDDM Sweet Spot) | `64K` (`60K` tok) | `4` outer (`L0–L3`) | **`512`** | **`1,090 t/s`** (`+47%`!) | **`53.5 t/s`** *(48.5 Eng.)* | **`7,875 MiB`** | **WDDM ✅** |
| **Strict `≤ 8 GB` Vulkan** (Linux / WDDM) | `124K` (`118.5K` tok) | `9` outer (`L0–L5,18–20`, `-t 10`) | `512` / `256` | **`621`** / `405 t/s` | **`34.4`** / `34.1 t/s` | `8,048` / **`7,729 MiB`** | **8 GB ✅** |
| **Strict `≤ 8 GB` CUDA** (`2018 2080 Ti`) | `16K` (`15K` tok) | `0` layers (`-ngl 99`) | `512` / `256` | **`984`** / `804 t/s` | `61.1` / **`61.8 t/s`** | `8,040` / **`7,914 MiB`** | **8 GB ✅** |
| **Strict `≤ 8 GB` CUDA** (`2018 2080 Ti`) | `64K` (`60K` tok) | `3` outer (`L0–L2`) | `512` / `256` | **`577`** / `430 t/s` | **`37.3`** / `36.7 t/s` | `7,982` / **`7,836 MiB`** | **8 GB ✅** |
| **Strict `≤ 8 GB` CUDA** (`2018 2080 Ti`) | `124K` (`118.5K` tok) | `6` outer (`L0–L5`) | `512` / `256` | **`384`** / `292 t/s` | **`28.5`** / `27.6 t/s` | `8,132` / **`7,902 MiB`** | **8 GB ✅** |

*Loop-Aware Outer-Only offloading (`L6–L17` 100% on GPU) is **`4.21×` faster** than naive `-ngl 16` (`34.1` vs `8.1 tok/s`) and **`+84.3%` faster CUDA prefill** than equal-count loop offload!*
*Scaling note: at `4K–16K` (0 offload), decode scales with GPU VRAM bandwidth (`RTX 4060` ~`45–55 tok/s`, `RTX 3070/5060` ~`65–75 tok/s`, `RTX 4070 Ti/5070/RX 9070 XT` ~`85–100+ tok/s`); at `64K–124K` on `8 GB`, modern DDR5 + CUDA desktops outperform our 2018 Xeon DDR4 testbed (`28–37 tok/s`) substantially.*

## Usage & Setup Guide

### 1. Easiest: 1-Command Auto-Tuned Launcher (`submoe-serve`)
Auto-detects your GPU/VRAM, pins the discrete GPU (avoiding the `6.5×` multi-GPU/iGPU Vulkan slowdown), sets `-fit off` + Loop-Aware `-ot` + optimal `-ub`, and supports `--auto-tune`:
```bash
pip install git+https://github.com/KIM2548TH/submoe-splice
submoe-serve --help

# Auto-tune & serve directly from HuggingFace (33 s once, 0.25 s cached!)
submoe-serve \
  --hf kim2548TH/Inkling-2-Mini-SubMoE-Loop-GGUF:Inkling-2-Mini-SubMoE-Loop-S2v3-final.gguf \
  --ctx 65536 --auto-tune
```

### 2. Direct Stock `llama.cpp` (`-hf` 1-Liner — Zero Patch Needed!)
> **Important:** Always pass **`-fit off`** (and **`-dev Vulkan0`** on AMD/laptops with an integrated GPU). On **NVIDIA**, prefer a **CUDA** build (`+62 MiB` compute scratch at `124K` vs `+800 MiB` on Vulkan). If running greedy `temp=0` on Stock CUDA, pass `--reasoning-budget 768` (or use normal chat sampling `--temp 0.6 --top-p 0.95`).

```bash
# 8 GB GPU — 16K Context (100% Full GPU, WDDM safe; use -ub 512 on Linux)
llama-server \
  -hf kim2548TH/Inkling-2-Mini-SubMoE-Loop-GGUF:Inkling-2-Mini-SubMoE-Loop-S2v3-final.gguf \
  -ngl 99 -fit off -fa on -ctk q4_0 -ctv q4_0 -c 16384 -b 2048 -ub 256 \
  -np 1 --jinja --reasoning-format deepseek --reasoning-budget 768 --host 127.0.0.1 --port 8080

# NVIDIA 8 GB (CUDA) — 124K Context (L0–L5 offloaded: 7,902 MiB WDDM; use -ub 512 on Linux)
llama-server -m Inkling-2-Mini-SubMoE-Loop-S2v3-final.gguf \
  -ngl 99 -fit off -fa on -ctk q4_0 -ctv q4_0 -c 126976 -b 2048 -ub 256 \
  -ot "blk\.(0|1|2|3|4|5)\.ffn_.*_exps=CPU" -np 1 -t 8 \
  --jinja --reasoning-format deepseek --reasoning-budget 768 --host 127.0.0.1 --port 8080

# AMD 8 GB (Vulkan) — 64K WDDM Sweet Spot (L0–L3 + -ub 512: 1,090 pp / 53.5 tg @ 7,875 MiB!)
llama-server -m Inkling-2-Mini-SubMoE-Loop-S2v3-final.gguf \
  -dev Vulkan0 -ngl 99 -fit off -fa on -ctk q4_0 -ctv q4_0 -c 65536 -b 2048 -ub 512 \
  -ot "blk\.(0|1|2|3)\.ffn_.*_exps=CPU" -np 1 -t 8 \
  --jinja --reasoning-format deepseek --reasoning-budget 768 --host 127.0.0.1 --port 8080

# 12–16 GB GPU — 124K 100% Full GPU (-ub 1024 sweet spot: 1,346 pp / 67.8 tg @ 10.5 GiB!)
llama-server -m Inkling-2-Mini-SubMoE-Loop-S2v3-final.gguf \
  -ngl 99 -fit off -fa on -ctk q4_0 -ctv q4_0 -c 126976 -b 2048 -ub 1024 \
  -np 1 --jinja --reasoning-format deepseek --host 127.0.0.1 --port 8080
```

### 3. Optional `Stage 4 W_deq` RAM Engram (`+13 MiB` VRAM, `2.174 GB` RAM, `#1` BFCL `89.67%`)
Apply our 67-line patch (CUDA & Vulkan) from [`KIM2548TH/submoe-splice/models/inkling-2-mini/llama_cpp_engram/`](https://github.com/KIM2548TH/submoe-splice/tree/main/models/inkling-2-mini/llama_cpp_engram) and pass:
```bash
./bin_engram/llama-server \
  -m Inkling-2-Mini-SubMoE-Loop-S2v3-final.gguf \
  --engram-file stage4_wdeq_l2l5.engram \
  -ngl 99 -fit off -fa on -ctk q4_0 -ctv q4_0 -c 16384 -b 2048 -ub 256 \
  -np 1 --jinja --reasoning-format deepseek --host 127.0.0.1 --port 8080
```
*(Native optimum is `scale = 1.0`. Add `--engram-layer-scales "*:0.7"` on the exact same file for `98.0%` Thai Agent!)*

### 4. Benchmark on Your Own `8 GB` Card!
```bash
llama-bench -m Inkling-2-Mini-SubMoE-Loop-S2v3-final.gguf -ngl 99 -fa 1 -ctk q4_0 -ctv q4_0 -p 512,4096 -n 128
```

## Links & Attribution
- **Code, Technical Report, LaTeX Paper, 67-line `llama.cpp` Patch & Audited JSONs:** [`KIM2548TH/submoe-splice/models/inkling-2-mini`](https://github.com/KIM2548TH/submoe-splice/tree/main/models/inkling-2-mini)
- **Interactive Explorer (EN/TH):** [`kim2548th.github.io/submoe-explorer/?f=ink`](https://kim2548th.github.io/submoe-explorer/?f=ink)
- **Sister Release:** [`kim2548TH/Qwen4-35B-A3B-SubMoE-T2-GGUF`](https://huggingface.co/kim2548TH/Qwen4-35B-A3B-SubMoE-T2-GGUF)
- Licensed under **Apache-2.0** (matching base `thinkingmachines/Inkling-2-Mini`).
