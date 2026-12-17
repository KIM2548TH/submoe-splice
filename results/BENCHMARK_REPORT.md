# Qwen4-35B-A3B Full All-Methods Benchmark Report

**Date:** 2026-12-17  
**Hardware:** NVIDIA H200 (150.1 GB VRAM, Modal) — Runtime: `602.8s` | Cost: `\$0.93` (Modal credit remaining: `\$20.69 / \$30.00`)  
**Model:** `Qwen/Qwen4-35B-A3B` (Full BF16 ground truth, 40 layers × 256 experts, Top-8, `d_ff=512`, `d_model=2048`)  
**Raw Data:** `results_qwen4/qwen4_methods_benchmark.json` & `results_qwen4/qwen4_profile_results.json`

---

## Executive Summary (Key Discoveries)

1. **Ablation Proof (`M5` vs `M7` — Same Exact File Size `2.95 bpw` / `11.89 GB`):**
   - Applying **Zero-Loss Frequency-Sorted Permutation** before `31% Q4 + 69% Q2` slashes English Perplexity degradation by **44%** (`+17.76%` → `+9.95%`), **beats Uniform Q4 on Python Code** (`1.986` vs `2.000`), and **beats Uniform Q3 on Thai** (`16.832` vs `16.916`)!
2. **Winner vs `IQ2_XXS` (`M12` vs `M3`):**
   - **OURS COMBO (`M12`: Freq-Sorted `31% Q4 + 69% Q2` + Gate-Skip 40%)** reads **LESS effective bandwidth** (`2.14 eff bpw`, `269.5 MB/tok`) than Uniform Q2 (`2.25 bpw`, `283.1 MB/tok`), while **crushing Uniform Q2 across ALL 3 domains**:
     - WikiText-2 EN: **`10.015`** vs `10.771`
     - Python Code: **`2.002`** vs `2.123` *(matches Uniform Q4 `2.000`!)*
     - Thai: **`17.289`** vs `20.785` *(massive `-3.50` PPL improvement!)*
3. **Winner vs `Uniform Q3` (`M10` vs `M2`):**
   - `Uniform Q4 + Gate-Skip 40%` (`M10`, `3.30 eff bpw`) is both lighter and much more accurate than `Uniform Q3` (`M2`, `3.40 bpw`): EN PPL **`8.940 (+3.12%)`** vs `9.157 (+5.63%)`.
4. **Thai Rescue under Ultra-Low Bit (`M4` vs `M8`):**
   - `Uniform Q1.58 Ternary` collapses completely on Thai (`PPL 67.173`). Keeping just the top 31% Freq-Sorted Hot neurons in Q4 (`M8`, `2.56 bpw`) rescues Thai back to **`17.262`** (better than Uniform Q2!) and Code to **`1.973`**.
5. **Trace-Driven 4GB / 6GB / 8GB Offloading Discovery:**
   - **Whole-Expert LFRU + Co-Activation VRAM Cache** with `Freq-Mixed 2.95b + Gate-Skip 40%` **crushes** naive "Always-Stream-Cold" 2-tier splitting:
     - **4 GB GPU (`1.3 GB` MoE cache):** **`-64.5%` PCIe traffic vs Q4** (`219.4 → 78.0 MB/tok`), **`71.4%` VRAM Hit Rate** (`74.5%` on Thai), projected **`~46.0 tok/s`** (`1.81×` faster than Q4, nearly matching `IQ2_XXS`'s `48.3 tok/s` with far superior quality!).
     - **6 GB GPU (`3.3 GB` MoE cache):** **`-71.9%` PCIe vs Q4** (`112.6 → 31.7 MB/tok`, `88.4%` Hit Rate, `~68.3 tok/s`).
     - **8 GB GPU (`5.3 GB` MoE cache):** **`-80.3%` PCIe vs Q4** (`61.7 → 12.2 MB/tok`, `95.5%` Hit Rate, `~78.4 tok/s`).

---

## Table 1: All 16 Methods — Quality (EN / Code / Thai PPL) & Footprint

| ID | Method | Stored bpw | Eff Read bpw | MoE Size (GB) | Active MB/tok | Sparsity | EN PPL (Δ vs BF16) | Code PPL | Thai PPL |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **M0** | BF16 Full Precision (Ground Truth) | 16.00 | 16.00 | 64.42 | 2013.3 | 0.0% | `8.669` (`+0.00%`) | `1.959` | `15.745` |
| **M1** | Uniform Q4 (Baseline 4-bit) | 4.50 | 4.50 | 18.12 | 566.2 | 0.0% | `8.707` (`+0.43%`) | `2.000` | `16.649` |
| **M10** | **Uniform Q4 + Gate-Skip 40%** | 4.50 | **3.30** | 18.12 | **415.1** | 40.0% | **`8.940` (`+3.12%`)** | `2.014` | `17.461` |
| **M2** | Uniform Q3 (Baseline 3-bit) | 3.40 | 3.40 | 13.69 | 427.8 | 0.0% | `9.157` (`+5.63%`) | `2.009` | `16.916` |
| **M3** | Uniform Q2 (`IQ2_XXS`-tier Baseline) | 2.25 | 2.25 | 9.06 | 283.1 | 0.0% | `10.771` (`+24.24%`) | `2.123` | `20.785` |
| **M11** | Uniform Q2 + Gate-Skip 40% | 2.25 | 1.62 | 9.06 | 203.8 | 42.0% | `11.014` (`+27.05%`) | `2.110` | `21.144` |
| **M4** | Uniform Q1.58 Ternary (`IQ1_S`-tier) | 1.68 | 1.68 | 6.76 | 211.4 | 0.0% | `15.751` (`+81.69%`) | `2.554` | `67.173` |
| **M5** | *Ablation:* UNSORTED 31% Q4 + 69% Q2 | 2.95 | 2.95 | 11.89 | 371.6 | 0.0% | `10.209` (`+17.76%`) | `2.074` | `18.548` |
| **M6** | **OURS:** Freq-Sorted 50% Q4 + 50% Q2 | 3.38 | 3.38 | 13.59 | 424.7 | 0.0% | `9.427` (`+8.74%`) | **`1.990`** | **`16.714`** |
| **M7** | **OURS:** Freq-Sorted 31% Q4 + 69% Q2 | 2.95 | 2.95 | 11.89 | 371.6 | 0.0% | **`9.532` (`+9.95%`)** | **`1.986`** | **`16.832`** |
| **M12** | **🔥 OURS COMBO: Freq 31%Q4+69%Q2 + Gate-Skip 40%** | 2.95 | **2.14** | 11.89 | **269.5** | 41.2% | **`10.015` (`+15.52%`)** | **`2.002`** | **`17.289`** |
| **M14** | **OURS HOT-PROTECT: Freq 31%Q4+69%Q2 + Cold-Only Skip** | 2.95 | 2.46 | 11.89 | 309.5 | 32.9% | **`9.893` (`+14.12%`)** | **`1.984`** | `17.375` |
| **M8** | **OURS:** Freq-Sorted 31% Q4 + 69% Q1.58 | 2.56 | 2.56 | 10.31 | 322.3 | 0.0% | `11.227` (`+29.51%`) | **`1.973`** | **`17.262`** |
| **M13** | OURS COMBO: Freq 31%Q4+69%Q1.58 + Gate-Skip 40% | 2.56 | 1.82 | 10.31 | 229.1 | 43.4% | `11.450` (`+32.07%`) | `1.996` | `17.427` |
| **M15** | OURS HOT-PROTECT: Freq 31%Q4+69%Q1.58 + Cold-Only Skip | 2.56 | 2.17 | 10.31 | 272.7 | 35.2% | `11.403` (`+31.54%`) | `1.986` | `17.275` |
| **M9** | OURS Ultra-Small: Freq-Sorted 31% Q2 + 69% Q1.58 | 1.86 | 1.86 | 7.48 | 233.8 | 0.0% | `12.591` (`+45.23%`) | `2.120` | `19.867` |

---

## Table 2: Real Trace-Driven VRAM Offloading Simulator (WikiText-2 EN, 40 Layers)

### A. 4 GB GPU (RTX 3050 Ti — `~1.3 GB` MoE Cache, PCIe `8 GB/s`)
| Policy | Slots/Layer | VRAM Hit | PCIe MB/tok | vs Q4 PCIe | Est. Decode |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Q4_K_M (4.50b) + LRU` (Baseline) | 18 / 256 | 61.2% | `219.4 MB` | `0.0%` | `25.4 tok/s` |
| `IQ2_XXS (2.25b) + LRU` | 36 / 256 | 75.4% | `69.7 MB` | `-68.2%` | `48.3 tok/s` |
| `Freq-Mixed (2.95b) + LRU` (`M7`) | 27 / 256 | 69.8% | `112.3 MB` | `-48.8%` | `38.4 tok/s` |
| `Freq-Mixed (2.95b) + Gate-Skip 40% + LRU` (`M12`) | 27 / 256 | 69.8% | `82.4 MB` | `-62.5%` | `44.9 tok/s` |
| **`🔥 Freq-Mixed (2.95b) + Gate-Skip 40% + LFRU-CoAct`** | **27 / 256** | **71.4%** | **`78.0 MB`** | **`-64.5%`** | **`46.0 tok/s`** |
| `2-Tier: Hot 31% Q4 VRAM + Always-Stream Cold Q2` | 58 / 256 | 84.6% | `150.5 MB` | `-31.4%` | `32.4 tok/s` |

*(On Thai trace in 4 GB GPU: `LFRU-CoAct` reaches **`74.5%` Hit Rate**, **`69.4 MB/tok` (`-65.2%` vs Q4)**, **`~48.4 tok/s`**!)*

### B. 6 GB & 8 GB GPUs (`3.3 GB` @ 12 GB/s and `5.3 GB` @ 16 GB/s)
| GPU Tier | Method | Slots/Layer | VRAM Hit | PCIe MB/tok | vs Q4 PCIe | Est. Decode |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **6 GB GPU** | `Q4_K_M + LRU` | 46 / 256 | 80.1% | `112.6 MB` | `0.0%` | `46.8 tok/s` |
| **6 GB GPU** | **`Freq-Mixed (2.95b) + Gate-Skip 40% + LRU`** | **71 / 256** | **88.4%** | **`31.7 MB`** | **`-71.9%`** | **`68.3 tok/s`** |
| **8 GB GPU** | `Q4_K_M + LRU` | 74 / 256 | 89.1% | `61.7 MB` | `0.0%` | `63.1 tok/s` |
| **8 GB GPU** | **`Freq-Mixed (2.95b) + Gate-Skip 40% + LRU`** | **114 / 256** | **95.5%** | **`12.2 MB`** | **`-80.3%`** | **`78.4 tok/s`** |


---

## Table 3: 100% Fair Head-to-Head on REAL Official GGUF Files (Zero Fake Quantizers!)

**Source:** `results_qwen4/qwen4_real_gguf_head2head.json` | Native `libggml-base.so` C dequantizer | Runtime: `835.3s` | Cost: `\$2.04` (Modal credit remaining: `\$17.54 / \$30.00`)

| ID | Method (100% Real Official GGUF Bytes) | MoE Size | Stored bpw | Eff Read (`W_up` / `W_up+W_dn`) | Sparsity | EN PPL (Δ vs BF16) | Code PPL | Thai PPL |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **G0** | BF16 Ground Truth | 64.42 GB | 16.00 | 16.00 / 16.00 | 0.0% | `8.669` (`+0.00%`) | `1.870` | `16.586` |
| **G1** | OFFICIAL `Unsloth UD-Q4_K_M` | 20.15 GB | 5.00 | 5.00 / 5.00 | 0.0% | `8.733` (`+0.73%`) | `1.888` | `16.721` |
| **G1s** | OFFICIAL `UD-Q4_K_M` + Drop-in Gate-Skip 40% | 20.15 GB | 5.00 | 4.39 / **3.63** | 39.8% | `8.948` (`+3.21%`) | `1.901` | `17.390` |
| **G2** | OFFICIAL `Unsloth UD-IQ2_XXS` *(Local File)* | 9.31 GB | 2.31 | 2.31 / 2.31 | 0.0% | `10.131` (`+16.87%`) | `1.946` | `18.801` |
| **G9** | **OURS Drop-in:** `UD-IQ2_XXS` + Gate-Skip 40% | 9.31 GB | 2.31 | 2.02 / **1.69** | 39.7% | **`10.198` (`+17.64%`)** | **`1.934`** | `19.524` |
| **G3** | OFFICIAL `Unsloth UD-IQ2_S` *(Size-Matched)* | 11.46 GB | 2.85 | 2.85 / 2.85 | 0.0% | `9.598` (`+10.71%`) | `1.948` | `17.791` |
| **G4** | OFFICIAL `ISTA-DASLab GSQ-RCO-IQ2_S` *(SOTA)* | 10.08 GB | 2.50 | 2.50 / 2.50 | 0.0% | `9.475` (`+9.30%`) | `1.893` | `17.922` |
| **G5** | *Ablation:* UNSORTED Splice `31%Q4+69%IQ2_XXS` | 11.36 GB | 2.82 | 2.82 / 2.82 | 0.0% | `9.856` (`+13.69%`) | `1.931` | `18.047` |
| **G6** | **🏆 OURS Zero-Requant Splice (Unsloth `31%Q4+69%IQ2_XXS`)** | **11.36 GB** | **2.82** | 2.82 / 2.82 | 0.0% | **`9.564` (`+10.32%`)** | **`1.915`** | **`17.656`** |
| **G7** | OURS Unsloth Splice + Hot-Protected Cold-Only Skip | 11.36 GB | 2.82 | 2.59 / **2.33** | 31.4% | `9.907` (`+14.28%`) | **`1.898`** | `17.927` |
| **G8** | OURS Unsloth Splice + Full Gate-Skip 40% | 11.36 GB | 2.82 | 2.43 / **2.09** | 39.8% | `9.802` (`+13.06%`) | `1.940` | `18.530` |
| **G12** | OURS Compact Splice (Unsloth `20%Q4+80%IQ2_XXS`) | 10.62 GB | 2.64 | 2.64 / 2.64 | 0.0% | `9.803` (`+13.08%`) | `1.933` | `18.176` |
| **G10** | **🏆 OURS Zero-Requant Splice (`GSQ-RCO 31%Q4+69%IQ2_S`)** | 11.60 GB | 2.88 | 2.88 / 2.88 | 0.0% | **`9.133` (`+5.35%`)** | **`1.857`** | **`17.640`** |
| **G11** | **🔥 OURS `GSQ-RCO` Splice + Hot-Protected Cold-Only Skip** | 11.60 GB | 2.88 | 2.63 / **2.33** | 31.9% | **`9.332` (`+7.65%`)** | **`1.884`** | **`17.407`** |

### Key Verified Headlines (Zero Fake Quantizers!)
- **Beats Official `Unsloth UD-IQ2_S` at SMALLER Stored Size (`G6` vs `G3`):** `11.36 GB` vs `11.46 GB` — wins across **ALL 3 domains** (EN `9.564` vs `9.598`, Code `1.915` vs `1.948`, Thai `17.656` vs `17.791`) while keeping `W_down` 100% untouched `UD-IQ2_XXS`!
- **Upgrades World-Best `ISTA-DASLab GSQ-RCO` (`G11` vs `G4`):** Drops effective runtime read bandwidth **below `GSQ-RCO-IQ2_S`** (`2.33` vs `2.50 eff bpw`) while **beating `GSQ-RCO-IQ2_S` on ALL 3 domains** (EN `9.332` vs `9.475`, Code `1.884` vs `1.893` — beating `Unsloth UD-Q4_K_M`'s `1.888`!, Thai `17.407` vs `17.922`)!
- **Zero-Storage Drop-in on User's Existing `UD-IQ2_XXS` (`G9` vs `G2`):** Cuts effective reads **`-26.8%`** (`2.31 → 1.69 eff bpw`) with only `+0.067` EN PPL delta (`10.131 → 10.198`) and **better** Code PPL (`1.946 → 1.934`)!


---

## Table 4: 4 GB VRAM + 124K Context Benchmark (Ours vs llama.cpp vs vLLM vs Magnitude)

**Sources:** `results_qwen4/qwen4_4gb_124k_bench.json` (Modal L4 strictly capped to 4 GB VRAM @ `11.50 GB/s` real PCIe H2D) + real local measurement on `RTX 3050 Ti 4 GB / 14 GiB RAM / Ryzen 5 6600H`.

### 1-Launch Fused Triton Kernel (Qwen4 Exact Shape: 8 experts × `2048 → 512`, L4 GPU)
- **Dense FP16 cuBLAS:** `137.1 µs`
- **Dense INT4 1-Launch Fused Triton:** `66.0 µs` (`2.08×` vs FP16)
- **OURS 1-Launch Fused (50% Cold-Skip):** **`62.4 µs`** (**`2.20×` vs FP16, `1.06×` vs Dense INT4**)
- **OURS 1-Launch Fused (60% Cold-Skip):** **`60.1 µs`** (**`2.28×` vs FP16, `1.10×` vs Dense INT4**, `max_abs_err = 0.031`)

### End-to-End 4 GB VRAM @ 124K (`126,976`) Context (`Q4_0` KV = `732 MB` → `1.25 GB` MoE VRAM Cache)
| Engine / Method | Boots @ 4GB + 124K? | VRAM Hit | PCIe MB/tok | Speed (Measured) | Quality (EN / Thai PPL) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Plain `vLLM`** | ❌ OOM | — | — | Cannot load | — |
| **`Magnitude` (on 4GB VRAM + 14GB RAM)** | ❌ Rejected (`model_does_not_fit` even @ 8K) | — | — | Cannot load (needs 2.3 GB more RAM/VRAM) | — |
| **`llama.cpp` Vulkan `-cmoe` (`UD-IQ2_XXS`, real local 3050 Ti)** | ✅ Yes (`15.2s` load) | 0% (CPU MoE) | CPU RAM bound | **`12.62 tok/s`** *(prompt `9.91 tok/s`)* | `10.13` / `6.57` |
| **Q4_K_M + Sync LRU (Modal L4 4GB-cap)** | ✅ Yes | 59.9% | `252.1 MB` | `30.4 tok/s` *(3050Ti+32G RAM ≈ 20.6)* | `8.73` / `6.30` |
| **🏆 OURS `A3` (`GSQ-RCO Splice` + Fused Cold-Skip + LFRU Async)** | ✅ Yes | **71.8%** | **`82.7 MB` (`-67.2%` vs Q4)** | **`72.0 tok/s` (L4 4GB-cap)** *(3050Ti: ~25–35 @14G RAM, ~52 @32G RAM)* | **`9.18` / `6.25`** |
| **🔥 OURS `A4` (`Ultra-Light 9.04GB` + Fused Cold-Skip + LFRU Async)** | ✅ Yes | **74.5%** | **`58.1 MB` (`-77.0%` vs Q4)** | **`69.4 tok/s` (L4 4GB-cap)** | `11.31` / `6.59` |
