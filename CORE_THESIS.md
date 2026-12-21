# SubMoE-Splice — Core Research Thesis & Evolution Log (`v1.0` → `v2.6`)

> **Status (`v2.6`):** Sections 1–4 preserve our original `v1.0-core-milestone` archive (`A3` row-splicing + Triton proxy). **Section 5 below is our current, empirically updated `v2.6` headline verdict** after independent Colab A100 reproduction (`PR #1`) and true end-to-end `llama.cpp b13526` + zero-permutation `T_SKIP` validation (`Exp 15–16`): **`SubMoE-T2` (`~3-bit` / `15.12 GB` drop-in `.gguf`, `Q2_K_XL`–`Q3_K_XXS` size tier) + `SubMoE-T_SKIP` (`2.76 eff bpw` read) strictly dominates `A3` on Hessian-compensated `GSQ-RCO` checkpoints.**

---

## 1. Core Headline Claim (What We Highlight Above Everything Else)

**In ultra-fine-grained MoEs (`Qwen4-35B-A3B`: 40 layers × 256 experts, `d_ff = 512`), you do NOT need to train, distill, or run a custom quantizer to beat official SOTA 2-bit GGUFs or match 4-bit accuracy under 4 GB VRAM.**

By exploiting the empirical **static Hot-Cold power-law neuron hierarchy** inside each expert (top 30% neurons hold `64.8–81.6%` static energy) and GGUF's row-independent quantization axis (`ne[0] = d_model = 2048`), **`SubMoE-Splice A3`** achieves:

- **Official Industry Benchmark (`EleutherAI lm-evaluation-harness v0.4.13`, 6 models × 1,885 aligned questions = 11,310 evaluations + 10,000-resample Paired Bootstrap):** **`74.33%` Macro AVG / `72.57%` Micro** — **statistically indistinguishable from full `BF16` (`74.83%`, `Δ = -0.50 pp`, `95% CI [-1.99, +1.00]`, `p = 0.537`)** and **matches 4-bit `UD-Q4_K_M` (`73.74%`, `Δ = +0.60 pp`, `p = 0.442`) while saving `38.0%` VRAM (`13.93` vs `22.48 GB`)**, with a **`+1.51 pp` edge over size-matched `UD-IQ2_S` (`2.85 bpw`, `72.83%`, `p = 0.053`, `95% CI [-0.02, +3.12]`)**!
- **Large-Scale Real Held-Out Perplexity (`57,344` real tokens — EN WikiText-2 `24,576`, Real Python `16,384`, Real Thai Wikipedia `16,384`):** Outperforms size-matched `UD-IQ2_S` (`2.85 bpw`) across all 3 corpora (EN `8.872` vs `8.992`, Python `2.170` vs `2.205`, Thai Wiki `17.603` vs `18.180`) and improves Real Thai Wikipedia over `GSQ-RCO-IQ2_S` (`17.603` vs `18.103`).
- **Transparent Bandwidth & Proxy Accounting:** `OURS A3` stores `2.88 bpw` (`11.60 GB` MoE), achieves **`2.63 eff bpw`** actual runtime read bandwidth under our kept straight-line `W_down` kernel (`W_up`-skip only; `2.33 eff bpw` is the theoretical `W_up+W_down` lower bound), and preserves untouched `W_down` super-blocks (`blck_size=256` along `ne[0]=512`) via a 1 KB `z_unperm` scatter (`src/submoe/spliced_loader.py`). Triton L4 speeds (`72.0 / 89.2 tok/s`) use a uniform group-32 INT4/INT2 hardware proxy.
- **Perplexity (`libggml-base.so` bit-exact real bytes):** Beats `GSQ-RCO-IQ2_S` across **all 3 domains** (EN `9.332` vs `9.475`, Code `1.884` vs `1.893` — beating `UD-Q4_K_M`'s `1.888`, Thai `17.407` vs `17.922`).
- **4 GB VRAM @ 124K–128K Context:** Boots and runs where `vLLM` (OOM) and `Magnitude` (`model_does_not_fit`) fail — achieving **`72.0 tok/s`** (`2.37×` vs `Q4_K_M`, `-67.2%` PCIe traffic) on strict 4 GB VRAM L4, and **`23.61 tok/s` Code / `21.00 tok/s` Thai** on a real consumer **RTX 3050 Ti 4 GB Laptop @ 128K** with lossless MTP `n_max=1`.

---

## 2. The Three Unclaimed Core Pillars (Our Scientific Novelty)

1. **Zero-Requantize Intra-Expert GGUF Row-Splicing (`src/submoe/gguf_splicer.py`)**
   - Directly splices raw quantized bytes from two off-the-shelf SOTA GGUFs (`Hot 31.25%` from `Q4_K_S` + `Cold 68.75%` from `IQ2_S`) along the contiguous `ne[0] = 2048` axis of `ffn_gate_exps` and `ffn_up_exps`.
   - Leaves `ffn_down_exps` **100% untouched** → zero double-quantization error, zero calibration-induced drift on `W_down`, zero custom quantizer needed.
2. **Hot-Protected Cold-Only Dynamic Gate-Skip (`src/submoe/calibrator.py`)**
   - Unprotected Gate-Skip on 2-bit MoEs (`A6`) triggers **false safety refusals and Chinese token leakage in Thai output** despite minor PPL changes.
   - Locking the top `31.25%` Hot rows dense while dynamically skipping Cold rows (`|SiLU(gate)| < τ_l`, ~`31.9%` total sparsity) eliminates 100% of refusal/language failures while cutting implemented `W_up` read bandwidth from `2.88` → **`2.63 eff bpw`** (`2.33 eff bpw` theoretical `W_up+W_down` lower bound).
   - **Controlled Novelty Verification (`results/qwen4_exp13_novelty.json`):** At exact equal `2.88 bpw` (`0%` skip), whole-tensor GGUF splicing (`T1/T2`, `73.58%`, EN `8.667`) beats unskipped pure row-splicing (`R_ROW`, `72.72%`, EN `8.729`) on both accuracy and perplexity. Relative to `T1/T2`, `OURS A3` (`S_GATE`) reads **`-8.7%` less weight bandwidth** (`2.63` vs `2.88 eff bpw`) at the cost of `+0.15%` to `+2.37%` higher PPL across the 3 corpora while `lm-eval` accuracy (`74.33%` vs `73.58%`) remains within measurement noise (no paired test yet in Exp 13; bandwidth-matched `Tensor-Splice + Gate-Skip` control pending). At equal `2.63 eff bpw` (~32% sparsity), `Gate-Skip` does not underperform `SGA-Sparse` `Up-Skip` (ties EN `8.872`, virtually identical Python `2.170` vs `2.171`, lower Thai Wiki `17.603` vs `17.928`, `+1.23 pp` Macro within noise).
3. **1-Launch Fused Triton Kernel + LFRU-CoAct 4 GB / 128K Offload Engine (`src/submoe/triton_fused_kernel.py`, `src/submoe/offload_engine.py`)**
   - Eliminates the ~43 µs multi-launch tax of naive Hot/Cold splits via **one single persistent Triton kernel launch** (`2.28×` vs Dense FP16 cuBLAS, `1.10×` vs 1-Launch Dense INT4 Triton on NVIDIA L4).
   - Exploits `Qwen4-35B-A3B`'s hybrid 30 DeltaNet + 10 Full-Attention layout (`697.5 MiB` KV @ 124K `Q4_0`) to retain `1.25 GB` MoE VRAM cache (`71.8–74.5%` hit rate via LFRU + top-1 inter-expert co-activation prefetch).

---

## 3. Locked Baseline Numbers (`git tag v1.0-core-milestone`)

| Artifact / Result File | Verified Core Metric |
| :--- | :--- |
| `results/qwen4_real_gguf_head2head.json` | `G11/A3`: EN `9.332`, Code `1.884`, Thai `17.407` @ `2.33 eff bpw` |
| `results/qwen4_standard_benchmarks.json` | `B4/A3`: ARC-C `94.0%`, MMLU-STEM `63.5%`, GSM8K `95.8%`, **AVG `84.4%`** |
| `results/qwen4_4gb_124k_bench.json` | 1-Launch Triton `60.1–62.4 µs` (`2.28×` FP16); 4GB/124K `72.0 tok/s` (`-67.2%` PCIe) |
| `results/local_rtx3050ti_128k_mtp.json` | RTX 3050 Ti 4 GB @ 128K: `3,480 MiB` peak, **`23.61 tok/s` Code / `21.00 tok/s` Thai** |
| `results/REAL_TEXT_SAMPLES.md` | Full side-by-side generations proving Hot-Protection eliminates `A6` refusal/Chinese leakage |

---

## 4. Phase-2 Extensions (Built Strictly *On Top* of `v1.0` Core)

Any speedups added after `v1.0` are modular **Phase-2 System Extensions** (`v2.0`):
- **E1:** On-cache column-major `W_down` repacking inside the 1-launch fused kernel (unlocks full `W_up + W_down` skip in hardware).
- **E2:** Hybrid GPU-Hit + Parallel CPU-Miss execution + Cross-Layer Lookahead Prefetch (eliminates PCIe stall on the remaining `28.2%` cache misses).
- **E3:** Adaptive Top-k Expert-Skip (`router_prob / top1_prob < ρ`) stacked orthogonally on top of `OURS A3`.
- **E4:** Local RTX 3050 Ti hybrid `-ncmoe` VRAM fill tuning at 128K + MTP `n_max=1`.

---

## 5. `v2.5–v2.6` Empirical Verdict (`Exp 14 + PR #1 A100 + Exp 15 + Exp 16` — Brutally Honest Guidance)

1. **Independent Colab A100 Reproduction (`PR #1`, `results/independent_colab_a100/`):** Verified `submoe_gguf_cuda` (`cos = 0.99994–0.99996`), on-GGUF calibration (16–17s), and PPL reproducibility (`±0.04`), while providing the first like-for-like 512-token `Dense GSQ-RCO-Q4_K_S` baseline (`EN 8.538 / Py 2.157 / Thai 17.267`) showing that `A3` underperforms plain `IQ2_S` on EN/Py (`8.880 / 2.187` vs `8.793 / 2.167`) and trails `Q4_K_S` on 1.55 TB/s A100 HBM2e (`0.85–0.94×`), and flagging that Exp 14 Step 4 offload tok/s (`85–91 tok/s`) was an analytical upper-bound estimate.
2. **Decisive Bandwidth-Matched Pivot (`Exp 15 + Exp 16`, `results/qwen4_exp15_paired_and_sweeps.json`, `results/qwen4_exp16_e2e_t2_tskip.json`):** On Hessian-compensated `GSQ-RCO`, whole-tensor splicing (`SubMoE-T2`, `15.12 GB` drop-in `.gguf`) + zero-permutation uniform 22% gate-skip (`SubMoE-T_SKIP`, `tensor_splice_moe_forward`) strictly dominates `A3` on both quality and `B=1` speed:
   - **Single-Path Real-GGUF CUDA (L4):** `T_SKIP` runs **`2.193 ms/tok`** across 40L at `B=1` (**`1.19×` faster than `Q4_K_S` `2.614 ms`**, `1.05×` faster than `T2` `2.302 ms`, `-19%` faster than `A3` `2.705 ms`) while improving EN (`8.708 → 8.623`, **closing 67% of the `IQ2_S → Q4_K_S` gap**) and Thai (`17.567 → 17.520`, **closing 70% of the gap**), matching `A3`'s `74.31%` `lm-eval` accuracy.
   - **100% Real End-to-End Official Unmodified `llama.cpp b13526` (`SubMoE-T2.gguf` + `ngram-Q8_0.gguf`):**
     - **Tesla T4 16 GB:** `SubMoE-T2.gguf` fits 100% in VRAM (`13,504 / 15,360 MiB`, 0 CPU MoE) at **`53.18 tok/s` decode (`+29.7%`)** and **`904.04 tok/s` prefill (`2.31×`)**, while `Q4_K_S` OOMs (`18,510 MiB`) and falls to `41.00 / 390.82 tok/s` under `-ncmoe 14`.
     - **NVIDIA L4 24 GB:** `SubMoE-T2.gguf` runs **`71.52 tok/s` decode (`+18.6%` vs `Q4_K_S` `60.28`)**, `2,222.6 tok/s` prefill (`+13.0%` vs `IQ2_S`), and improves official `llama-perplexity` from `7.3904` (`IQ2_S`) → **`7.3203`** (`Q4_K_S = 7.0955`).
     - **Strict `<= 4 GB` VRAM @ 128K (`-ncmoe 40 -ctk q4_0 -ctv q4_0 -c 131072`):** `SubMoE-T2.gguf` uses **exactly `2,411 MiB` total CUDA0 VRAM** (`-641 MiB` vs `Q4_K_S` `3,053 MiB`), delivering **`315.84 tok/s` prefill (`+54.9%` vs `Q4_K_S`)** and `24.5–25.5 tok/s` end-to-end decode.
3. **Practical Recommendation:** Deploy **`SubMoE-T2.gguf`** (`submoe-splice-gguf --tensor-list configs/qwen4_t2_25tensors.json`) directly in stock `llama.cpp` / Ollama / LM Studio today; use **`SubMoE-T_SKIP`** (`submoe_gguf_cuda.tensor_splice_moe_forward`) for fused CUDA gate-skipping.
4. **Robustness Verified (`Exp 15` Part B & C):** Cross-domain calibration (`EN` vs `Python` vs `Thai`) shifts 57K PPL by `<0.6%`; `Energy` vs `Energy × ||W_down||₂` agrees at `0.9606` Jaccard with virtually identical PPL.

---

## 6. `v2.7–v3.0` Column-Major `W_down` Dual-Skip Gate & Real `NF3-ALS` Engine (`Exp 17–20`)

- **Ideal 2-bit Speed Ceiling (`Exp 17`, PASS):** Simultaneous `W_up + W_down` 2-bit Column-Major Dual-Skip reaches **`1.60×–1.92×` vs `Q4`** on L4 GPU CUDA (`B=4..32`, Active-Index Compaction, `cos = 1.0000000`).
- **2-bit Quality Gate (`Exp 18`, NO-GO):** Fast post-hoc 2-bit re-quantization of Column-Major `W_down` degrades Thai PPL from `17.520` (`v2.6 T_SKIP`) to `20.89–25.36` (proving 2-bit Column-Major requires gradient training).
- **3-bit `NF3-ALS` Quality Gate (`Exp 19`, 0-Training Conditional GO):** Stepping Column-Major `W_down` to 3-bit Group-32 Lloyd-Max `NF3-ALS` (`3.50 bpw`, 4.3s across all 40 layers, zero gradient training) eliminates Exp 18's Thai collapse and Vietnamese leakage completely:
  - **`V3-3B-IQ2` (`2.83` stored / `2.12 eff bpw` @ 35.4% Dual-Skip, `-15.2%` vs `IQ2_S`):** `EN 8.909 / Py 2.186 / Thai 18.713` (`0%→35.4%` Dual-Skip adds only `+0.032` Thai).
  - **`V3-3B-T2` (`3.31` stored / `2.52 eff bpw` @ 35.2% Dual-Skip):** `EN 8.773` (beats `IQ2_S` `8.793`) / `Py 2.193` / `Thai 18.262`.
  - **`V3-3B-Hot128` (`3.39` stored / `2.63 eff bpw` @ 34.2% Dual-Skip):** `Thai 17.915` (beats `IQ2_S` `18.108` with zero training!).
- **Real Bit-Packed 3-bit `NF3-ALS` Hardware Benchmarks (`Exp 20A CPU + Exp 20B GPU`):**
  - **NVIDIA L4 GPU CUDA (`__shfl_sync` warp-register LUT, `cos = 0.9999999`):** Beats `Dense Q4` by **`1.25×–1.92×` (35% skip) / `1.40×–2.20×` (45% skip)**, `Dense Q2` by **`1.19×–1.47×` / `1.37×–1.67×`**, and `v2.6 W_up-Only` by **`1.05×–1.24×`** across **`B = 4..32`** (trailing at `B=1`, `61–71` vs `41.6 µs`, due to `atomicAdd`/zero overhead).
  - **Ryzen 5 6600H DDR5-4800 CPU (`vpshufb` AVX2-only):** Cuts RAM traffic by **`-52.7%` vs `Q4_0`** (`268` vs `566 MB`) and **`-14.8%` vs `Q2_0`** (`315 MB`), but without AVX-512, 3-bit LUT unpack is ALU-bound at `~16.3 GB/s` (`16.0–16.4 ms`, tying `Q2_0` `15.98 ms` while vectorized `Q4_0` `vpmaddubsw` hits `38.9 GB/s` / `14.54 ms` and `v2.6 T_SKIP` hits `14.50 ms`). **Takeaway:** Use `v2.6 T_SKIP` for `B=1` single-stream latency; use `v3.0 NF3-ALS` Dual-Skip for training-free GPU batched (`B >= 4`) / MTP / low-bandwidth-bus (`<= 20 GB/s`) workloads.
- **TRUE Single-Path Real-GGUF End-to-End Verification (`Exp 21`, L4 24 GB, `results/qwen4_exp21_single_path_e2e_nf3_l4.json`):** Executed all 40 layers of real `Qwen4-35B-A3B` live through `submoe_gguf_cuda.dualskip_nf3_gguf_forward` (`10,460 MiB` MoE VRAM / `15,849 MiB` total incl. BF16 backbone; `cos = 0.999785` vs `libggml-base.so` + FP32). From the **exact same bit-packed weights**: `21.7%` Dual-Skip (`2.40 eff bpw`) **beats `IQ2_S` on EN PPL (`8.785` vs `8.793`, Thai `18.501`)**; `34.5%` Dual-Skip (`2.14 eff bpw`, EN `8.841` / Thai `18.563`) beats real `IQ2_S` by **`1.33×`** at `B = 8` and strictly beats real `Q4_K_S` (**`1.11×–1.12×`**), real `IQ2_S` (**`1.31×–1.50×`**), and real `W_up`-Only (**`1.17×–1.28×`**) at `B = 16–32`.
- **`v3.2` Zero-Memset Dynamic-SplitN `B = 1..32` Breakthrough + Single-Path `V3-3B-T2` (`Exp 25 + Exp 25b`, L4 24 GB, `results/qwen4_exp25_v32_b1_direct_nf3_e2e.json`, `results/qwen4_exp25b_v32_dynamic_splitn_l4.json`):**
  - **Single-Path `V3-3B-T2` (`SubMoE-T2` Gate/Up + 3-bit `NF3-ALS` Col-Major `W_down`, exact stored `3.155 bpw`, `12,116 MiB` MoE / `17,505 MiB` total live on L4, `cos = 0.999979`):** At `21.6%` Dual-Skip (`2.695 eff bpw`), **beats `IQ2_S` on BOTH English (`8.662` vs `8.793`) and Thai (`17.984` vs `18.108`)** through the single-path CUDA engine! At `34.5%` Dual-Skip (`2.421 eff bpw`, below `IQ2_S`'s `2.50 bpw`), still beats `IQ2_S` on EN (`8.751`) while tying Thai (`18.129` vs `18.108`) with fluent EN/Thai/Code generation.
  - **Eliminating `v3.1`'s `B = 1` Bottleneck (`v3.2` Zero-Memset Dynamic-SplitN, Fair Pre-Allocated `_ws` Workspaces for ALL Methods):** Fusing `out` zeroing into `quantize_q8_1_and_zero` (zero `cudaMemset`, 3 launches total) and dynamically scaling `split_n` (`8–16` at `B = 1`, `8` at `B = 4`, `2` at `B = 8..32`; auto-dispatching `B > 32 → Dense GEMM`) eliminates SM starvation (`64 → 512 blocks`) and cuts 40-layer Cold-L2 `B = 1` decode by **`1.86×`** (`3.866 → 2.075 ms` @ `split_n=16` / `2.101 ms` @ `split_n=8`), **beating `Dense Q4_K_S` (`2.612 ms`, `1.26×`), `Dense IQ2_S` (`2.126 ms`, `1.025×`), and `W_up`-Only (`2.198 ms`, `1.06×`) starting at `B = 1`!** Across `B = 4..32`, `V3-3B-T2` 35% beats `Dense Q4_K_S` by **`1.22×–1.63×`**, `Dense IQ2_S` by **`1.19×–1.40×`**, and `W_up`-Only by **`1.10×–1.34×`**, with `B = 1` Hot-L2 (`split_n=8`) reaching `30.78 µs` vs `32.32 µs` `Q4_K_S` / `39.44 µs` `IQ2_S`.

---

## 7. `v3.3` arXiv-Ready Completion (`Exp 23 + Exp 24/24b`: 124K Bilingual NIAH, All-Pairs Paired Bootstrap & Second MoE Generalization)

- **124K Bilingual EN+Thai NIAH & All-Pairs 10,000-Resample Paired Bootstrap (`Exp 23`, `results/qwen4_exp23_124k_niah_and_paired_lmeval.json`):**
  - **124K NIAH Collapse vs Rescue:** `IQ2_S` (`2.50b`) drops to `50.0%` overall (`16.7%` at 124K); `v2.6 T_SKIP` recovers to `77.8%` (`100%` at 32K/64K); **`v3.2 V3-3B-T2 NF3`** achieves **`94.4%`** at 22% skip (`100%` Thai, `100%` at 124K) and **`100.0%` (`18/18`)** at 35% skip (`2.42 eff bpw` — below `IQ2_S`!), matching/exceeding `Q4_K_S` (`88.9%`).
  - **Paired Bootstrap (`N = 1,885`, `log_samples=True`):** `IQ2_S` (`73.58%`, `p = 0.0266`) and `v2.6 T_SKIP` (`73.63%`, `p = 0.0232`) trail `Q4_K_S` (`75.28%`) significantly at `α = 0.05`, whereas **`v3.2 V3-3B-T2 NF3` is the ONLY sub-4-bit method statistically indistinguishable from `Q4_K_S`** (`74.19%`, `Δ = -1.08 pp`, `p = 0.1174` @ 22% skip; `73.88%`, `Δ = -1.40 pp`, `p = 0.0608` @ 35% skip).
- **Cross-Architecture Generalization on `Qwen/Qwen3-30B-A3B` (`Exp 24 + 24b`, 48L × 128E, pure full attention, `results/qwen3_30b_exp24_generalization.json`, `results/qwen3_30b_exp24b_rn_nf3_fix.json`):**
  - Static Hot-Cold Power Law holds (`Top 30% = 58.15%`, `L0 = 80.4%`, `Top 50% = 68.94%`).
  - **`v2.6 T_SKIP` (`3.03b`, 22.2% skip)** closes **`91.1%`** of the `UD-IQ2_XXS → Q4_K_S` EN PPL gap (`10.648` vs `10.571`, `UD-IQ2_XXS = 11.441`, `Q2_K = 11.446`), strictly beating `A3` (`11.048`).
  - **Outlier-Protected Hybrid `Col-Q4_0` + `RN-NF3-ALS` Rule:** Naive 3-bit `NF3` across all 48 layers collapses (`PPL 333.5`) due to `83×–126×` sparse `W_down` spikes in `L1–L3, L47` (the exact layers Unsloth Dynamic protects at `4.25b`). Automatically protecting just the top-8 (`16.7%`) spike layers with `Col-Q4_0` and keeping 40/48 layers in 3-bit `RN-NF3-ALS` (`3.12b` stored) rescues PPL to **`10.771 / 2.563 / 3.989`** at `22.1%` Dual-Skip (`2.65 eff bpw`, beating `Q2_K` & `UD-IQ2_XXS` across all 3 corpora) and **`10.823`** at `35.0%` Dual-Skip (`2.36 eff bpw`, `-8.6%` less RAM than `UD-IQ2_XXS`).
