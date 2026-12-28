# SubMoE-Loop & Post-Quantization W_deq Native Engram: Bringing Frontier Looped-MoE Agentic Intelligence to 8 GB Consumer GPUs

**Authors:** Peeranat (KIM2548TH) — Department of Computer Engineering, Prince of Songkla University  
**Date:** December 28, 2026  
**Code, Paper PDF & Patches:** [`KIM2548TH/submoe-splice/models/inkling-2-mini`](https://github.com/KIM2548TH/submoe-splice/tree/main/models/inkling-2-mini) (Apache-2.0)  
**Released Weights (Hugging Face):** [`kim2548TH/SubMoE-Inkling-GGUF`](https://huggingface.co/kim2548TH/SubMoE-Inkling-GGUF) (`SubMoE-Inkling-v1.gguf` — single all-in-one GGUF with S2v3 LoRA already merged inside; optional experimental `SubMoE-Inkling-v1-memory.engram`)  
**Target Base Model:** `thinkingmachines/Inkling-2-Mini` (26.4B total / 3.4B active / 5.4B effective Looped MoE, 24 physical → 48 effective layers)

---

## Abstract

Running frontier-class Mixture-of-Experts (MoE) agents locally on ubiquitous **8 GB consumer GPUs** remains severely constrained: 4-bit flagships such as `Qwen4-35B-A3B Q4_K_S` require **20.92 GB** (>24 GB VRAM), while aggressive uniform 1-bit quantization of smaller Looped MoEs (`Inkling-2-Mini`, 26.4B total) degrades tool calling and code synthesis. We present a unified, open-source five-part methodology—**SubMoE-Loop + Post-Hoc Native Engram + Thinking-Preserved Co-Adaptation + Zero-Requantize Bit-Exact GGUF Splicing + Post-Quantization `W_deq` Engram Gate Calibration**—released as **`SubMoE-Inkling v1`** (`SubMoE-Inkling-v1.gguf`, `7.978 GB` single file with the fine-tuned attention LoRA already merged inside). It occupies **`7,724 MiB` (`7.543 GiB`)** active VRAM (`468 MiB` free under `8,192 MiB`), runs at **`90.0–90.6 tok/s`** steady Vulkan decode on `1× RX 9070 XT` (est. `~45–55 tok/s` on `RTX 4060`; VRAM-limited `≤ 8 GB` benchmarks were measured on `16 GB RX 9070 XT` and `11 GB RTX 2080 Ti`, with native 8 GB GPU measurements left to community/future testing), and matches `2.62×` larger `20.92 GB` `Qwen4-35B-A3B Q4_K_S` across our full `1,255`-item deterministic agent/coding/math/Thai suite (`Exp 72`).

Our key empirical contributions are:
1. **3× Loop-Core `W_down` Protection (`SubMoE-Loop`):** Because `Inkling-2-Mini` executes its 12-layer recurrent core (`L6–L17`) three times per token, protecting high-sensitivity loop-core `ffn_down_exps` (`L9, L11, L17 → NVFP4`) and attention projections via zero-requantize byte splicing (`7.978 GB`) outperforms uniform `UD-IQ1_S` (`4.0068 → 3.9802` geo-mean PPL) and fits comfortably inside an **8 GB VRAM envelope (`468 MiB` headroom)**.
2. **Thinking-Preserved Frozen-Engram Co-Adaptation (`Box B v3`):** We diagnose and resolve a silent reasoning-collapse trap in LoRA fine-tuning: mixing non-thinking SFT datasets (`sc2`, `When2Call`, `tulu3`, `thai_qa`) collapses inference-time `<|content_thinking|>` activation on `HumanEval` from `100.0% → 1.8%` (`-10.97 pp`). Replacing all non-thinking subsets with strictly decontaminated (`0` exact / `0` 13-gram overlap vs all `1,255` evaluation items) **On-Policy Base-Model Self-Distillation** (`100.0%` `<|content_thinking|>` at `max_S = 4096`) restores `100.0%` reasoning across all `1,255/1,255` items. Spliced bit-exactly into our single-file **`7.978 GB` `SubMoE-Inkling-v1.gguf`** (no separate LoRA needed at runtime), it achieves **`91.87%` official 5-task macro (`92.06%` unconstrained)**—an **exact tie** with `2.62×` larger `20.92 GB Qwen4 Q4_K_S` (`91.87%` / `92.13%`, McNemar `p ≥ 0.359` on all 5 tasks) while ranking **#1 in pooled micro accuracy (`88.21%` / `88.61%`, `1,107` / `1,112` of `1,255`)** and lifting `BFCL v3` by **`+7.33 pp`** (`81.67% → 89.00%`, `p = 0.00068***`). **Honest Trade-Off:** strict instruction following (`IFEval`) drops **`-3.70 pp` vs. Base Inkling** (`85.21% → 81.52%`, exact McNemar `p = 0.0225`; `-3.33 pp` unconstrained, `p = 0.0385`), though it remains ahead of `Qwen4 Q4_K_S` (`79.48% / 80.78%`).
3. **Post-Hoc Native Conditional Memory (`--engram-file`) in `llama.cpp`:** We bolt a `54.33M`-token post-hoc native n-gram conditional memory table (`2.1M` prime hash buckets, `n={2,3,4,5}`) onto `Inkling-2-Mini` (`-6.10%` Thai Wiki, `-2.11%` EN Wiki, `-1.97%` real GitHub Python PPL, `0%` OOD regression) and implement it in `llama.cpp` (`b13385`) via a clean **67-line core patch** achieving **FP32 machine-epsilon unit parity (`cos = 1.0000000`, `max_err = 4.77e-7`)**, **`0 MiB` GPU table VRAM** (`+13–20 MiB` Q-gate), and only **`-2.1%` to `-3.8%`** single-GPU Vulkan decode overhead.
4. **Experimental Research Preview — Post-Quantization `W_deq` Engram Gate Calibration (Stage 3 vs. Stage 4 Smoking-Gun Proof):** We expose and eliminate the dominant failure mode of attaching BF16-trained conditional memory onto heavily quantized `< 8 GB` MoEs (`IQ1_S / T42 / NVFP4`): a BF16-aligned gate (`Stage 3`) improves `box_b_val` on BF16 (`0.3706 → 0.3691`) yet **flips sign to `+0.0005` worse than OFF** (`0.4033 → 0.4038`) on the actual dequantized `7.978 GB` GGUF (`W_deq`, `194/194` exact `libggml-base.so` tensors, `0.17%` `val_py` parity with `llama.cpp`). Training **only the `9.53 MB` (`2.50M`-param) `L2+L5` context gates** on `W_deq` (`Stage 4`, `120` steps, `\$3.10` Modal, `tables_unchanged = True` by SHA-256) monotonically reverses the inversion (`0.4038 → 0.4019`, `-0.0014` better than `W_deq_OFF`), restores native optimality at `scale = 1.0` (no post-hoc `0.7×` shrinkage needed), improves multilingual PPL (`th_16k -2.54%`, `val_th -2.16%`, `val_en -1.99%`) at `+13 MiB` VRAM (`7,737 MiB`, `88.1 tok/s` on RX 9070 XT), and reaches **`89.67%` `BFCL v3`** (`+8.00 pp` vs Base `p = 0.00012***`; `+0.67 pp` / `+2/300` items vs Standalone, statistical tie `p = 0.815`). Because the frozen Stage 1 lookup table covers only `54.33M` tokens, overall 5-task macro currently trails Standalone (`89.99%` vs `91.87%`, Micro `86.77%` vs `88.21%`, `p = 0.120`); we therefore ship **`SubMoE-Inkling-v1.gguf` (Standalone)** as the recommended default and release `SubMoE-Inkling-v1-memory.engram` as an **experimental `v1` conditional-memory research preview** ready for `500M+`-token scaling in `v2`.

---

## 1. Introduction

Consumer local LLM deployment faces an acute three-way trade-off between **VRAM capacity (`≤ 8 GB`)**, **agentic/coding rigor** (multi-tool calling, irrelevance abstention, strict instruction following), and **long-context throughput**. Sparse MoE architectures (`Qwen4-35B-A3B`) decouple compute from parameter count, achieving high decode speed (`~3B` active), yet their 4-bit static footprint (`20.92 GB`) excludes single 8 GB GPUs (RTX 4060 / 3070 / RX 7600).

**Looped MoE architectures**—exemplified by `thinkingmachines/Inkling-2-Mini` (`26.4B` total, `3.4B` active, `24` physical layers executing a 12-layer recurrent core `L6–L17` for `3` passes → `48` effective layers)—introduce *depth-by-looping* as a third scaling axis. However, out-of-the-box `Inkling-2-Mini` exhibits three practical barriers for 8 GB local deployment:
1. **Size/Quality Cliff:** `UD-Q2_K_XL` (`9.14 GB`, `8.63 GiB` active VRAM) overflows 8 GB GPUs, while uniform 1-bit `UD-IQ1_S` (`7.76 GB`) degrades precision on recurrent layers executed three times per token.
2. **Tool-Calling Deficit:** On our deterministic `1,255`-item `Exp 72` benchmark, Base `Inkling-2-Mini` (`9.14 GB`) beats `20.92 GB Qwen4 Q4_K_S` on `IFEval` (`85.21%` vs `79.48%`, `p = 0.0035**`), `GSM8K` (`97.50%` vs `97.00%`), and `Thai Agent` (`98.0%` vs `96.0%`), but trails significantly on **`BFCL v3` (`81.67%` vs `89.33%`, `-7.67 pp`, `p = 0.00019***`)** and **`HumanEval` (`92.68%` vs `97.56%`)**.
3. **Absent & Uncalibrated Conditional Memory:** Unlike `Qwen4-35B-A3B`, which ships with pre-trained native Engram tables in `llama.cpp`, `Inkling-2-Mini` lacks conditional memory for offloading static multilingual/code facts to System RAM—and naively attaching BF16-trained Engram gates onto heavily quantized `< 8 GB` MoEs incurs quantization-shift interference.

We resolve all three barriers simultaneously—at a total cloud compute cost of **`\$39.26`** (Modal `H200`, including Stage 3 BF16 and Stage 4 `W_deq QAT` gate calibration) plus free local university cluster (`RX 9070 XT` / `RTX 2080 Ti`) verification—without modifying a single MoE expert weight during fine-tuning.

---

## 2. Methodology

### 2.1 Stage 1: Post-Hoc Native Conditional Memory (`Engram`)
Following the conditional-memory sparsity axis of DeepSeek Engram, we attach three lightweight gated n-gram lookup modules at **pre-loop sites `L2, L5`** and **post-loop site `L18`** of the frozen `Inkling-2-Mini` BF16 backbone (`hidden_size = 2304`, `vocab = 201,024`). For token position $t$, local token n-grams of orders $n \in \{2, 3, 4, 5\}$ are hashed across $M = 2{,}097{,}143$ prime buckets (`4` heads × `32`-dim = `128`-dim retrieved vector $e_t$ per site), projected via a context-aware RMSNorm + query gate:
$$h'_t = h_t + \lambda_\ell \cdot \sigma\!\left(\frac{\langle q_\ell(\text{RMSNorm}(h_t)),\, k_\ell(e_t)\rangle}{\sqrt{d_q}}\right) W_{\text{out},\ell}\, e_t$$
where $\lambda_\ell \ge 0$ is an inference-time per-layer scale (`--engram-layer-scales` in `llama.cpp`).

- **Clean Audited Corpus (`Box A v2`, `68.73M` tokens):** `36.0%` Thai (`24M` Thai Wikipedia + `0.72M` Thai WikiSum + `7.7K` deduplicated clean QA), `37.8%` English (`14M` EN Wiki + `12M` FineWeb-Edu), `26.2%` Python (`10M` real GitHub Python `the-stack-smol-xl` + `8M` clean `sc2` with identical system prompts stripped). Strictly disjoint validation suites (`th=100`, `en=50`, `py=50` real GitHub, `th_qa=50`; `0` overlap).
- **Training (`H200`, `4,539 tok/s`):** Trained `54.33M` tokens (`1,658` steps, `B=64`, `seq_len=512`, `flex_attention` exact sink-LSE) with **100% frozen backbone**, reaching `96.40%` bucket occupancy and reducing validation PPL with **0% OOD regression**: `TH Wiki -6.10%` (`4.0216 → 3.7765`), `EN Wiki -2.11%` (`5.7754 → 5.6534`), `GitHub PY -1.97%` (`2.6438 → 2.5917`), `TH_QA -0.05%`.

### 2.2 Stage 2 v3: Frozen-Engram Thinking-Preserved LoRA (`Box B v3`)
We enforce strict sequential co-adaptation: **freeze Stage 1 Engram 100%** (verified via SHA-256 `fca5b0c001e21819` before and after training) and attach fresh **LoRA (`r=32, alpha=64, dropout=0.05`)** exclusively to the **`120` non-MoE attention projections** (`q_proj, k_proj, v_proj, o_proj, gate_proj` across 24 layers = `17,498,112` trainable parameters). Leaving all `128 × 24` MoE experts untouched guarantees **100% compatibility with zero-requantize GGUF splicing**.

#### Diagnostic Discovery: The No-Think Collapse Trap
In our initial Stage 2 run (`Stage 2 v1`, `r=16`, `max_S=2048`), mixing standard non-thinking SFT datasets (`sc2_python_instruct`, `When2Call`, `tulu3_ifeval`, `thai_qa`) alongside thinking agent traces caused two severe pathologies:
1. `5,243 / 15,065` long frontier agent/SWE trajectories were silently dropped (`skip_no_asst=5243`) at `max_S=2048`, allowing short non-thinking rows (`bucket 512`, `46–54%` assistant token density) to dominate gradients.
2. At test time, LoRA suppressed `<|content_thinking|>` activation on `HumanEval` from **`100.0% (164/164)` → `1.8% (3/164)`** (`mean_rlen 1764 → 35 chars`), crashing `HumanEval` (`92.68% → 81.71%`) and `BFCL irrelevance` (`76.67% → 66.67%`)—even while `BFCL multiple/parallel` jumped `+12.50 / +6.66 pp`.

#### Solution: `Box B v3` (`100.0%` `<|content_thinking|>` + On-Policy Self-Distillation)
We engineered **`Box B v3`** (`4,396` balanced rows, `max_S = 4096`) combining:
- **Frontier Thinking Agent & SWE Traces (`32.7%` Tool-Calling + SWE):** `DeepSeek-V4.1-Flash-Agentic-Reasoning-Traces` (`500`), `UltraData-Search-Agent` (`450`), `Nemotron-SFT-SWE-v3` (`280`)—all verified to contain native `<|content_thinking|>` inside `4096` tokens (`skip_no_asst == 0`).
- **On-Policy Base-Inkling Self-Distillation (`3,165` verified rows):** Generated from Base `Inkling-2-Mini` on public training splits (`When2Call train_sft`: `1,027`, `sc2_python`: `1,014` gated by `ast.parse()`, `tulu3_ifeval`: `563`, `thai_qa`: `561`) with **strict automated verification** and **zero contamination** (`0` exact hashes, `0` 13-grams against all `1,255` `Exp 72` items). Training on Base Inkling's own verified `<|content_thinking|>` traces preserves low KL divergence on Inkling's existing strengths (`IFEval`, `Thai`, `Python`) while upgrading `BFCL` and `SWE`.
- **Training (`H200`, `\$5.734`, `68.95 min`):** `1.45` epochs (`359` steps, `10.26M` real tokens, `4.37M` assistant tokens, `lr=2e-5` cosine, `peak VRAM 60.29 GiB`), reducing `SFT Val Loss` by **`-25.5%`** (`0.4972 → 0.3704`) while preserving `MMLU` (`78.5% → 80.0%`) and Stage 1 Engram (`sha256` bit-identical).

### 2.3 Zero-Requantize `SubMoE-Loop (< 8.00 GB)` & Bit-Exact LoRA Splicing
Standard GGUF requantization of merged BF16 checkpoints discards Unsloth's dynamic importance-matrix (`imatrix`) optimization across `3,072` MoE expert matrices. Instead, we perform **two strictly zero-requantize byte-level operations**:
1. **Loop-Core Protected `SubMoE-Loop` Splicing (`splice_submoe_loop_gguf.py`):** Starting from `Inkling-2-Mini-UD-IQ1_S.gguf` (`7.764 GB`), we splice raw quantized tensor payloads directly from `UD-Q2_K_XL.gguf` (`9.139 GB`) and `UD-IQ1_M.gguf` (`8.05 GB`) with 100% metadata preservation (including custom `T42 / NVFP4` types). We evaluate three `< 8.00 GB` architectural hypotheses:
   - **`downcore` (`7.978 GB` / `7.430 GiB`):** Protects `3×` Loop-Core exit/mid `ffn_down_exps` (`L11, L17` upgraded from `T42` → `NVFP4`, alongside `L9 NVFP4`), `L17 ffn_gate_up_exps → IQ2_XS`, and the 3 lowest-precision attention tensors (`L4 k`, `L20 v`, `L21 rel`).
   - **`coregu` (`7.928 GB` / `7.384 GiB`):** Protects `6` Loop-Core `ffn_gate_up_exps` (`L8–L11, L15, L17`) + `output.weight (Q4_K)` + 3 attention tensors.
   - **`hybrid` (`7.981 GB` / `7.433 GiB`):** Protects `L17` full (`down + gate_up`) + `L9, L11, L15 gate_up` + `output.weight (Q4_K)` + 3 attention tensors.
2. **Bit-Exact Native-C LoRA-into-GGUF Splice (`splice_lora_into_gguf.py`):** For each of the `120` attention tensors (stored at high precision `Q8_0:73, Q6_K:19, Q5_K:14, Q4_K:11, IQ3_XXS:3`), we merge $W' = W_{\text{BF16}} + \frac{\alpha}{r} B A$, re-quantize *only* that tensor via `libggml-base.so` native C quantizers (`min_requant_cos = 0.977335`), and overwrite its exact byte slot in-place (`92.9s` on CPU, bit-exact file size `7,977,625,024` bytes, **0% MoE expert degradation**).

### 2.4 Production `--engram-file` in `llama.cpp` (`b13385`)
We export the trained Engram to a memory-mapped binary sidecar (`S1ENGR01`: `3.261 GB` 3-site or `2.174 GB` lean 2-site `L2+L5`) and implement `--engram-file` + `--engram-layer-scales` in `llama.cpp` (`b13385`) via a **67-line core patch** (`engram_b13385.patch`) + `src/llama-engram.{h,cpp}`, fully ABI-compatible with both `libggml-vulkan.so` and CUDA (guarded by `arch == LLM_ARCH_INKLING2_LOOP` so speculative draft models never accidentally bind Engram sites). The large n-gram embedding tables remain strictly in **host System RAM (`0 MiB` GPU table VRAM)** while only the tiny Q-gate buffers (`+13–20 MiB`) reside on GPU.

### 2.5 Stage 3 & Stage 4: Post-Quantization `W_deq` Engram Gate Calibration
Unaligned Stage 1 Engram (`K2`: `L2+L5 @ 0.5`) incurred a `-1.62 pp` 5-task macro drop on `< 8 GB` (`90.25%` vs `91.87%`). To isolate and eliminate this gap without touching the `2.174 GB` n-gram tables (`tables_unchanged = True`, SHA-256 `f157f835e7219dde`) or the `7.978 GB` GGUF backbone, we run two controlled **Gate-Only Calibration** stages training exclusively the `2.50M` (`9.53 MB` FP32) dense gate/projection parameters (`q_proj`, `k_proj`, `out_proj`, norms, `short_conv`) at pre-loop sites `L2 + L5`:
- **Stage 3 (`BF16` Gate Alignment, `150` steps, `\$3.13` Modal):** Trains `L2+L5` gates on `70% Box B v3 + 30% Box A v2` over the frozen merged BF16 `S2v3` backbone. While BF16 `box_b_val` improves slightly (`0.3706 → 0.3689`), deploying this BF16-trained gate onto the `< 8 GB` quantized GGUF reveals a severe **quantization-shift mismatch**: on `< 8 GB`, it still requires post-hoc shrinkage to `scale = 0.7` (`Pooled 514`: `90.47% @ 1.0 → 90.86% @ 0.7`).
- **Stage 4 (`W_deq QAT` Gate Calibration, `120` steps, `\$3.10` Modal):** Because the backbone is frozen, we eliminate Straight-Through Estimator (STE) approximations completely: we dequantize all **`194/194` exact quantized tensors** of `Inkling-2-Mini-SubMoE-Loop-S2v3-final.gguf` (`IQ1_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `T42`, `NVFP4`, `Q4_K`, `Q6_K`, `Q8_0`) once via `libggml-base.so` into frozen `BF16` (`W_deq`, verified `val_py half2 = 2.1851` vs `llama.cpp 2.1813` = **`0.17%` parity**), warm-start from Stage 3, and train only the `9.53 MB` gates (`75% Box B v3 + 25% Box A v2`, `lr_gate = 3.5e-4`, `lr_out = 6.0e-5`, `anchor = 1e-3`). Thus `q_proj`, `k_proj`, and `out_proj` jointly optimize conditional memory retrieval *and* quantization-error compensation before the 3× Loop Core (`L6–L17`), patching directly into `stage4_wdeq_l2l5.engram` (`2,174,237,860 B`).

---

## 3. Experimental Results

All evaluations use deterministic greedy decoding (`temperature=0.0, top_p=1.0, seed=42`) on `llama-server` Vulkan `b13385` (`-ngl 99 -fa on -ctk q4_0 -ctv q4_0 --jinja --reasoning-format deepseek --reasoning-budget 768`) across `Exp 72` (**1,255 items/model**: `BFCL v3 300`, `Google IFEval 541`, `HumanEval/+ 164`, `GSM8K 200`, `Thai Agent 50`), supplemented by fair unconstrained (`--reasoning-budget -1, max_tokens=4096`) parity checks (`0` rerun errors across all models) in Section 3.6.

### 3.1 Zero-Requantize `< 8.00 GB` PPL Shootout (`RX 9070 XT` Vulkan)

| Candidate (`< 8.00 GB`) | Size (GB / GiB) | `val_th` PPL | `val_en` PPL | `val_py` PPL | **Geo-Mean PPL** |
|---|---:|---:|---:|---:|---:|
| Unsloth `UD-IQ1_S` (Baseline) | `7.764 / 7.231` | `4.1064` | `7.1630` | `2.1870` | `4.0068` |
| `SubMoE-Loop coregu` | `7.928 / 7.384` | `4.1162` | `7.1238` | **`2.1763`** | `3.9962` |
| `SubMoE-Loop hybrid` | `7.981 / 7.433` | `4.0683` | `7.1343` | `2.1778` | `3.9835` |
| **`SubMoE-Loop downcore` (Winner)** | **`7.978 / 7.430`** | **`4.0625`** | **`7.1004`** | `2.1860` | **`3.9802`** |

Protecting the 3×-executed Loop-Core `W_down` projections (`L9, L11, L17`) yields the lowest geometric-mean perplexity, confirming that down-projection quantization error compounds multiplicatively across recurrent passes.

### 3.2 Main Official `1,255`-Item Benchmark Leaderboard (`@budget=768` & `@unlimited`)

![Pareto Size vs 1,255-Item Official Macro](figures/fig1_pareto_size_vs_agent.png)

| Model / Configuration | GGUF Size | Active VRAM (`1 GPU`) | 8 GB Fit? | `1-GPU` Decode | `BFCL` (300) | `IFEval @768 / @unlim` (541) | `HumanEval / +` (164) | `GSM8K` (200) | `Thai Agent` (50) | **Macro5 `@768 / @unlim`** | **Micro1255 `@768 / @unlim`** |
|---|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Inkling Base (`UD-Q2_K_XL`) | `9.14 GB` | `8,832 MiB` | No | `87.0 t/s` | `81.67%` | `85.21 / 85.77%` | `92.68 / 88.41%` | `97.50%` | `98.00%` | `91.01 / 91.12%` | `87.81 / 88.05%` |
| S2 v3 `final` (OFF) | `9.14 GB` | `8,832 MiB` | No | `87.0 t/s` | `85.33%` | `82.81 / 83.36%` | `95.12 / 89.02%` | `95.50%` | `98.00%` | `91.35 / 91.46%` | `87.65 / 87.89%` |
| **🏆 Flagship: `< 8 GB SubMoE-Loop` (Standalone Default)** | **`7.98 GB`** | **`7,724 MiB`** | **Yes (`468M` free)** | **`90.6 t/s`** | `89.00%` | **`81.52 / 82.44%`** | **`96.34` / `87.80%`** | **`96.50%`** | `96.00%` | **`91.87 / 92.06%`** | **`88.21 / 88.61%` (#1!)** |
| 🧪 `< 8 GB` + `Stage 4 W_deq` (`L2+L5 @ 1.0`, Research Preview) | `7.98+2.17G` | `7,737 MiB` | Yes (`455M` free) | `88.1 t/s` | **`89.67%`** *(+0.67 pp vs OFF)* | `79.48 / 79.48%` | `93.29 / 87.20%` | `95.50%` | `92.00%` *(98% @0.7)* | `89.99 / 89.99%` | `86.77` (#1 Engram @768) / `86.77%` |
| `< 8 GB` + `Stage 3 BF16` (`L2+L5 @ 0.7`) | `7.98+2.17G` | `7,737 MiB` | Yes (`455M` free) | `88.2 t/s` | `88.00%` | `78.74 / 80.59%` | `95.12 / 87.80%` | `96.00%` | `94.00%` | `90.37 / 90.74%` | `86.45 / 87.25%` (#1 Engram @unlim) |
| `< 8 GB` + `Stage 1 K2` (`L2+L5 @ 0.5`) | `7.98+2.17G` | `7,737 MiB` | Yes (`455M` free) | `88.1 t/s` | `86.67%` | `79.30 / 80.41%` | `93.29` / **`89.02%`** | `94.00%` | **`98.00%`** | `90.25 / 90.47%` | `85.98 / 86.45%` |
| Qwen4-35B-A3B `IQ2_S` (`1.68×`) | `13.39 GB` | `~14.0 GiB` | No | `~75 t/s` | `89.00%` | `79.85% / —` | `95.73 / 90.24%` | `97.00%` | `96.00%` | `91.52% / —` | `87.49% / —` |
| Qwen4-35B-A3B `T2-Fast-v2` (`1.92×`) | `15.28 GB` | `~15.8 GiB` | No | `~75 t/s` | `88.67%` | `80.41% / —` | `93.29 / 86.59%` | `97.00%` | `100.0%` | `91.87% / —` | `87.49% / —` |
| Qwen4-35B-A3B `Q4_K_S` (`2.62×`) | `20.92 GB` | `>16 GiB` | No | `65.6 t/s` | `89.33%` | `79.48 / 80.78%` | `97.56 / 91.46%` | `97.00%` | `96.00%` | `91.87 / 92.13%` | `87.65 / 88.21%` |

#### Paired Item-Level McNemar Significance (`n = 1,255`)
- **Flagship `< 8 GB SubMoE-Loop` vs. `Inkling Base (9.14 GB)`:**
  - `BFCL v3`: **`+7.33 pp`** (`89.00%` vs `81.67%`, `31/9`, **`p = 0.00068***`**) — `Multiple +11.25 pp`, `Parallel +8.33 pp`, `Irrelevance +11.66 pp`.
  - `IFEval` *(Honest Tradeoff)*: **`-3.70 pp`** (`81.52%` vs `85.21%` at `@768`, `25/45`, **`p = 0.0225*`**; `-3.33 pp` at `@unlim`, `82.44%` vs `85.77%`, `25/43`, `p = 0.0385*`), while remaining `+1.66–2.03 pp` ahead of `20.92 GB Qwen4 Q4_K_S`.
  - `HumanEval`: `+3.66 pp` (`96.34%` vs `92.68%`, `8/2`, `p = 0.109 ns`). `Pooled 1,255`: `+0.40 pp` (`@768`, `p = 0.721 ns`) / `+0.56 pp` (`@unlim`, `p = 0.589 ns`).
- **Flagship `< 8 GB SubMoE-Loop` vs. `2.62×` Larger `Qwen4 Q4_K_S (20.92 GB)`:**
  - **Statistically indistinguishable on ALL 5 suites AND pooled `1,255` items** (`BFCL p=1.0`, `IFEval p=0.359/@unlim 0.463`, `HumanEval p=0.727`, `GSM8K p=1.0`, `Thai p=1.0`, `Pooled Micro p=0.639/@unlim 0.754`)—while ranking **#1 pooled micro** (`88.21%` / `88.61%`, `+7` / `+5` items ahead of `Qwen4 Q4_K_S`) inside an 8 GB VRAM footprint!
- **`< 8 GB` + `Stage 4 W_deq @ 1.0` (Research Preview) vs. All References:**
  - **`BFCL v3` (`89.67%`, `269/300`, `100.0%` clean think):** Beats `Inkling Base` by **`+8.00 pp` (`31/7`, `p = 0.000116***`)** and `Old K2` by `+3.00 pp` (`14/5`, `p = 0.0636`); statistically tied with `Standalone < 8 GB` (`+0.67 pp`, `10/8`, `p = 0.815`) and `20.92 GB Qwen4 Q4_K_S` (`+0.33 pp`, `15/14`, `p = 1.0`).
  - **Pooled `1,255` (`@768`):** Overall Macro5 (`89.99%` vs `91.87%`) and Micro (`86.77%` vs `88.21%`, `51/69`, `p = 0.120 ns`) trail `Standalone < 8 GB` because the frozen Stage 1 lookup table covers only `54.33M` tokens—positioning Stage 4 `W_deq` as our **#1 Engram research preview** (`Pooled 514 = 91.05%`, `Pooled 1,255 @768 = 86.77%`, `val_th -2.16%`, `val_en -1.99%`) rather than replacing Standalone as the general default.

### 3.3 Post-Quantization `W_deq` Calibration: Smoking-Gun Proof & Scale Optimality

![Smoking-Gun Proof of Stage 4 W_deq Calibration](figures/fig4_wdeq_qat_calibration.png)

Evaluating on the exact `194/194` dequantized `< 8 GB` GGUF tensors (`W_deq`) directly exposes the quantization-shift mechanism:
1. **Sign Inversion on Quantized Backbone:** The exact Stage 3 gate that *improved* `box_b_val` on BF16 (`0.3706 → 0.3691`, `-0.0015`) **flips sign to `+0.0005` worse than OFF** (`0.4033 → 0.4038`) when attached to `W_deq`.
2. **Monotonic Recovery with Win-Win Multilingual PPL:** Training only the `9.53 MB` gates (`Stage 4 W_deq QAT`, `\$3.10` total) drives `box_b_val` monotonically below `W_deq_OFF` at every 30-step checkpoint (`0.4038 → 0.4032 → 0.4024 → 0.4022 → 0.4019`, **`-0.0014` better than OFF** and `-0.0019` vs Stage 3) while *simultaneously* improving all 4 `W_deq` PPL domains (`th -4.10% → -4.25%`, `en -2.08% → -2.18%`, `py -1.27% → -1.30%`, `th_qa -1.33% → -1.59%`).
3. **Symmetric Scale-Optimality Proof on Real `< 8 GB` `llama.cpp`:**

| Engram Arm (`2.174 GB` `L2+L5`, `< 8 GB` GGUF) | `th_16k` PPL | `val_th` PPL | `val_en` PPL | `val_py` PPL | `BFCL` (300) | `HE` (164) | `Thai` (50) | **Pooled 514** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `OFF` (`Standalone < 8 GB`) | `3.7438` | `4.0744` | `7.3954` | `2.1813` | `89.00%` | **`96.34%`** | `96.00%` | **`92.02%`** |
| `Stage 1 K2 @ 0.5` *(unaligned)* | `-1.851%` | `-1.590%` | `-0.861%` | — | `86.67%` | `93.29%` | **`98.00%`** | `89.88%` |
| `Stage 3 BF16 @ 1.0` *(needs damping)* | `-2.385%` | `-1.897%` | `-1.816%` | `-0.124%` | `87.67%` | `93.90%` | `96.00%` | `90.47%` |
| `Stage 3 BF16 @ 0.7` *(damped opt.)* | **`-2.559%`** | `-1.897%` | `-1.491%` | **`-0.248%`** | `88.00%` | `95.12%` | `94.00%` | `90.86%` |
| **🧪 `Stage 4 W_deq @ 1.0` *(native opt.!)* ** | `-2.540%` | **`-2.160%` (#1)** | **`-1.993%` (#1)** | `-0.073%` | **`89.67%`** | `93.29%` | `92.00%` | **`91.05%` (#1 Eng.)** |
| `Stage 4 W_deq @ 0.7` *(same file, CLI flag)* | `-2.513%` | `-2.017%` | `-1.562%` | `-0.206%` | `88.00%` | `92.07%` | **`98.00%`** | `90.27%` |

Whereas BF16-trained Stage 3 required post-hoc shrinkage (`@0.7 > @1.0` on `Pooled 514`, `BFCL`, `HE`, and `th_16k`), `W_deq`-calibrated Stage 4 **natively peaks at `scale = 1.0`** (`@1.0 > @0.7` on `Pooled 514`, `BFCL`, `HE`, `th_16k`, `val_th`, and `val_en`)—while letting users switch to `--engram-layer-scales "*:0.7"` on the exact same `stage4_wdeq_l2l5.engram` file whenever maximum `Thai Agent` (`98.00%`, `49/50`) is prioritized.

### 3.4 `llama.cpp` Engram Parity & Layer-Placement Progression

![Engram Evolution on < 8 GB SubMoE-Loop](figures/fig2_engram_layer_ablation.png)

- **Exact Numerical Parity:** Unit math parity against PyTorch `FrozenEngramSite` passes to FP32 machine epsilon (`L2 cos = 1.0000001, max_err = 4.77e-7`; `L5 cos = 1.0000000, max_err = 9.54e-7`; `L18 cos = 1.0000004, max_err = 5.96e-7`). Vulkan vs. CPU E2E perplexity matches within `0.0018` (`3.8642` vs `3.8660`). Enabling full 3-site `--engram-file` (`3.261 GB`) drops `th_16k` PPL by **`-4.559%`** on `9.14 GB S2v3` (`3.6218 → 3.4567`) and **`-3.718%`** on `< 8 GB SubMoE-Loop` (`3.7438 → 3.6046`).
- **Pre-Loop (`L2+L5`) Lean Export:** Dropping post-loop `L18` reduces host RAM by 33% (`3.26 → 2.174 GB`) and eliminates post-loop encyclopedic formatting drift while preserving all 3× loop-core amplification of `L2` and `L5` injections.

### 3.5 Single-GPU 8 GB VRAM Footprint, Decode Throughput, `124K` Context & `dspark` Probe

![Single-GPU VRAM and Decode Speed](figures/fig3_vram_and_speed_8gb.png)

- **8 GB GPU Fit & Latency:** On a single `RX 9070 XT` (`Vulkan`, `-ngl 99 -fa on -ctk q4_0 -ctv q4_0 -np 1 -c 4096`), `< 8 GB SubMoE-Loop` consumes **`7,724–7,732 MiB` (`7.54–7.55 GiB`)** at **`90.0–90.6 tok/s`** steady decode. Enabling `Stage 4 W_deq` RAM-resident Engram (`2.174 GB` host RAM) adds only **`+13 MiB` GPU VRAM** (`7,737 MiB`, `7.556 GiB`) and **`-2.7%` decode latency** (`88.13 tok/s`).
- **`64K` & `124K` Context on 8 GB GPUs:** Because `40/48` effective layers of `Inkling-2-Mini` use `1024`-token Sliding Window Attention (`SWA`) and only `8` effective layers (`L5`, `L11×3`, `L17×3`, `L23`) maintain global attention, a full **`124K` (`126,976`-token) `Q4_0` KV cache requires only `1.13 GiB`** (`45 MB` SWA + `1,116 MB` global). Pairing `< 8 GB SubMoE-Loop` with loop-aware outer-expert CPU offload keeps 100% of the 3-pass Loop Core (`L6–L17`) and 100% of the `64K`/`124K` KV cache strictly inside an 8 GB VRAM cap (`≤ 8,192 MiB`). *(Full filled-context `64K`/`124K` E2E measurements are tabulated in Section 3.5.1 below.)*
- **Speculative Decoding (`dspark` / `DFlash` Probe, `1× RX 9070 XT`):** Testing `dspark-Inkling-2-Mini-Q8_0.gguf` (`386 MB`, `--spec-type draft-dspark` / `draft-dflash`) reveals three practical constraints for 8 GB deployment:
  1. **VRAM Overflow:** Active VRAM rises from `7,732 → 8,799 MiB` (`8.593 GiB`, `+1,067 MiB`), **exceeding 8 GB GPUs** (viable on `10–12 GB+` cards).
  2. **Language-Asymmetric Speedup:** Steady Python code generation speeds up by **`+13.0%`** (`90.57 → 102.31 tok/s`, `216/499 = 43.3%` acceptance), whereas Thai generation **slows down by `-5.3%`** (`90.47 → 85.65 tok/s`, `183/599 = 30.6%` acceptance) because the base drafter was not tuned on Thai or our `S2v3` adapter.
  3. **Patch Fix:** Combining `--engram-file` with `-md` draft models initially crashed in `llama-model.cpp` (`vector::_M_range_check` on the 3-layer draft model), resolved cleanly by a 1-line `arch == LLM_ARCH_INKLING2_LOOP` guard in `engram_b13385.patch`.

#### 3.5.1 End-to-End Filled-Context (`4K–124K`) Throughput, Strict `≤ 8 GB` Loop-Aware Offload & `-ub` Sweep

![End-to-End Filled 4K-124K Speed and Strict 8 GB Loop-Aware Offload](figures/fig5_e2e_64k_124k_8gb_speed.png)

To measure real-world serving speeds rather than empty-context microbenchmarks, we executed **47 end-to-end filled-context runs** (`e2e_speed_64k_124k_8gb.json`, `ub_serve_vk.json`, `ub_serve_cu.json`) feeding actual `14,960` (`16K`), `29,906` (`32K`), `60,054` (`64K`), and `118,509` (`124K`) prompt tokens followed by `256`-token generation and a KV-cached multi-turn follow-up (`TTFT_2`), sampling peak active VRAM continuously via `/sys/class/drm/card*/device/mem_info_vram_used` (AMD) and `nvidia-smi` (NVIDIA).

**Exact Benchmark Testbeds (Full Hardware Transparency):** All `≤ 8 GB` runs below were **VRAM-limited to `≤ 8,192 MiB` (Linux) / `≤ 7,950 MiB` (WDDM) on larger 16 GB / 11 GB testbed GPUs** (no native 8 GB consumer card has been benchmarked yet):
- **Testbed A (AMD Vulkan + DDR5):** `1× AMD Radeon RX 9070 XT` (`16 GB` GDDR6, `640 GB/s`, RADV Vulkan `b13385`) + `AMD Ryzen 9 9950X` (`DDR5`).
- **Testbed B (2018 NVIDIA CUDA + DDR4):** `1× NVIDIA GeForce RTX 2080 Ti` (`11 GB` GDDR6, 2018 Turing, `616 GB/s`, CUDA `b13385`) + `Intel Xeon Silver 4210 @ 2.20 GHz` (`DDR4`).

| Hardware & VRAM Budget | Context (Real Prompt) | Offload Placement (`Loop Core L6–L17` = 100% GPU!) | `-ub` | Prefill (`pp`) | Decode (`tg`) | Turn-2 `TTFT` | Peak VRAM | Fits `8 GB`? |
|---|---|---|---:|---:|---:|---:|---:|:---:|
| **12–16 GB Full-GPU** (`RX 9070 XT` VK) | `16K` (`15.0K` tok) | `0` layers (`-ngl 99`) | `1024` | **`1,608.5 t/s`** | `84.2 t/s` | `0.21 s` | `8,234 MiB` | 12/16 GB |
| **12–16 GB Full-GPU** (`RX 9070 XT` VK) | `64K` (`60.1K` tok) | `0` layers (`-ngl 99`) | `1024` | **`1,489.3 t/s`** | **`76.3 t/s`** | `0.29 s` | `9,133 MiB` | 12/16 GB |
| **12–16 GB Full-GPU** (`RX 9070 XT` VK) | `124K` (`118.5K` tok) | `0` layers (`-ngl 99`) | `1024` | **`1,345.5 t/s`** | **`67.8 t/s`** | `0.31 s` | `10,761 MiB` | 12/16 GB |
| **12–16 GB + S4 `W_deq` Engram** (VK) | `124K` (`118.5K` tok) | `0` layers (`-ngl 99`, `2.17 GB` RAM) | `512` | `1,110.6 t/s` | **`66.7 t/s`** (`-0.5%`!) | `0.34 s` | `10,085 MiB` | 12/16 GB |
| **Strict `≤ 8 GB` Vulkan** (WDDM `≤ 7,950`) | `16K` (`15.0K` tok) | `0` layers (`-ngl 99`) | `256` | `1,168.3 t/s` | **`84.2 t/s`** | `0.20 s` | **`7,857 MiB`** | **WDDM ✅** |
| **Strict `≤ 8 GB` Vulkan** (Linux `≤ 8,192`) | `16K` (`15.0K` tok) | `0` layers (`-ngl 99`) | `512` | **`1,444.7 t/s`** | `84.1 t/s` | `0.21 s` | **`7,989 MiB`** | **Linux ✅** |
| **Strict `≤ 8 GB` Vulkan** (Linux `≤ 8,192`) | `64K` (`60.1K` tok) | `3` outer (`L0–L2`) | `256` | `862.2 t/s` | **`62.5 t/s`** | `0.29 s` | **`7,969 MiB`** | **Linux ✅** |
| **Strict `≤ 8 GB` Vulkan** (**WDDM Sweet Spot!**) | `64K` (`60.1K` tok) | `4` outer (`L0–L3`) | **`512`** | **`1,089.8 t/s`** (`+47%`!) | **`53.5 t/s`** | `0.35 s` | **`7,875 MiB`** | **WDDM ✅** |
| **Strict `≤ 8 GB` Vulkan** (WDDM `≤ 7,950`) | `124K` (`118.5K` tok) | `9` outer (`L0–L5,18–20`, `-t 10`) | `256` | `405.1 t/s` | `34.1 t/s` *(33.2 Eng.)* | `0.48 s` | **`7,729 MiB`** | **WDDM ✅** |
| **Strict `≤ 8 GB` Vulkan** (Linux `≤ 8,192`) | `124K` (`118.5K` tok) | `9` outer (`L0–L5,18–20`, `-t 10`) | **`512`** | **`620.8 t/s`** (`+53%`!) | **`34.4 t/s`** | `0.48 s` | **`8,048 MiB`** | **Linux ✅** |
| **Strict `≤ 8 GB` CUDA** (`2018 2080 Ti` WDDM) | `16K` (`15.0K` tok) | `0` layers (`-ngl 99`) | `256` | `803.9 t/s` | **`61.8 t/s`** | `0.33 s` | **`7,914 MiB`** | **WDDM ✅** |
| **Strict `≤ 8 GB` CUDA** (`2018 2080 Ti` Linux) | `16K` (`15.0K` tok) | `0` layers (`-ngl 99`) | `512` | **`984.0 t/s`** | `61.1 t/s` | `0.33 s` | **`8,040 MiB`** | **Linux ✅** |
| **Strict `≤ 8 GB` CUDA** (`2018 2080 Ti` WDDM) | `64K` (`60.1K` tok) | `3` outer (`L0–L2`) | `256` | `430.3 t/s` | `36.7 t/s` | `0.73 s` | **`7,836 MiB`** | **WDDM ✅** |
| **Strict `≤ 8 GB` CUDA** (`2018 2080 Ti` Linux) | `64K` (`60.1K` tok) | `3` outer (`L0–L2`) | **`512`** | **`576.6 t/s`** (`+34%`!) | **`37.3 t/s`** | `0.72 s` | **`7,982 MiB`** | **Linux ✅** |
| **Strict `≤ 8 GB` CUDA** (`2018 2080 Ti` WDDM) | `124K` (`118.5K` tok) | `6` outer (`L0–L5`) | `256` | `291.5 t/s` | `27.6 t/s` *(27.0 Eng.)* | `1.06 s` | **`7,902 MiB`** | **WDDM ✅** |
| **Strict `≤ 8 GB` CUDA** (`2018 2080 Ti` Linux) | `124K` (`118.5K` tok) | `6` outer (`L0–L5`) | **`512`** | **`383.7 t/s`** (`+32%`!) | **`28.5 t/s`** | `1.04 s` | **`8,132 MiB`** | **Linux ✅** |

**Four Systems Insights from the `4K–124K` & `-ub` Sweep:**
1. **Loop-Aware Outer-Only Offload Crushes Naive Offloading at `124K`:** Keeping the `3×`-executed Loop Core (`L6–L17`) 100% resident on GPU while offloading only `1×`-executed outer experts (`L0–L5`, `L18–L20`, starting from lowest-bpw `L0+L1`) achieves **`4.21×` faster decode** (`34.1` vs `8.1 tok/s`) and **`2.46×` faster prefill** (`405` vs `165 tok/s`) than naive `-ngl 16` (`1,836` graph splits). At strictly equal layer count (`6` CPU layers) on CUDA, outer-only `blk.[0-5]` beats loop-core `blk.(6..11)` by **`+84.3%` prefill** (`291.5` vs `158.2 tok/s`) and **`+28.1%` decode** (`27.6` vs `21.5 tok/s`).
2. **CUDA vs. Vulkan Transient Compute Scratch:** At `124K -ub 256`, CUDA adds only **`+62 MiB`** transient compute scratch above load (`6` outer layers fit `7,902 MiB` WDDM-safe), whereas AMD RADV Vulkan allocates `+790–953 MiB` transient staging (requiring `9` outer layers for WDDM `7,729 MiB`). NVIDIA users should always prefer a **CUDA** build over Vulkan.
3. **Why `-ub 512` Wins on `8 GB` While `-ub 1024` Wins on `12–16 GB`:** Raising `-ub 256 → 512` halves CPU-RAM expert streaming passes during prefill, boosting `64K`/`124K` prefill by **`+32%` to `+53%`** (`405 → 621 tok/s` Vulkan `124K`; `740 → 1,090 tok/s` Vulkan `64K WDDM`; `430 → 577 tok/s` CUDA `64K`) with zero decode loss. Pushing further to `-ub 1024` adds `+273–387 MiB` compute VRAM—on `12–16 GB` GPUs where all 24 layers already sit on GPU, `-ub 1024` is a free `+11.3%` prefill sweet spot (`1,489 tok/s @ 64K`, `1,346 @ 124K`, `10.5 GiB`; `-ub 2048` adds only `+2.1%` for `+1.72 GiB` VRAM), whereas on `8 GB` GPUs paying `+387 MiB` requires spilling `+1–2` extra GPU layers (~`218 MiB`/layer), which cuts decode by `-15%` to `-25%`.
4. **End-to-End Usability & `submoe-serve` Live Verification (`usability_smoke_test.json`, `submoe_serve_vk_fixed.json`):**
   - **Stock Unpatched `llama.cpp` (`b13385`) & Patched Engram:** Verified Reasoning, Native OpenAI `tool_calls` JSON, and Thai QA across Vulkan Standalone, Vulkan/CUDA + `Stage 4 W_deq @ 1.0` & `@ 0.7`, and Stock Unpatched CUDA (`0` leaked `<think>` tags). *Practical UX tip:* on Stock CUDA under strict greedy `temp=0` with unlimited thinking, Thai prompts can over-think; passing `--reasoning-budget 768` (or standard chat sampling `temp=0.6, top_p=0.95`, or enabling Stage 4 Engram) resolves it cleanly.
   - **Multi-GPU / iGPU Vulkan Trap Caught Live:** Live E2E testing of `submoe-serve` on our dual-`RX 9070 XT` + `Ryzen 9950X iGPU` node caught a critical `llama.cpp` Vulkan trap: without `-dev Vulkan0`, `llama-server` silently splits the compute graph across dGPU + integrated GPU, bloating VRAM to `10,066 MiB` and slashing decode `6.5×` (`85+ → 13.0 tok/s`). Adding automatic discrete-GPU `-dev` pinning + `-fit off` + first-download wait + `--hf repo:file.gguf` mapping in `submoe-serve` restored **`85.6–87.0 tok/s`** at **`7,915 MiB` VRAM** with `Stage 4 W_deq` Engram live (`--auto-tune` completes in `33.2 s`, cached launch `0.25 s`, `82/82` unit tests passing).

### 3.6 Fair Unconstrained Thinking (`--reasoning-budget -1`) & Determinism Audit
To verify reproducibility against default runners with unlimited thinking budgets, we re-evaluated every `budget=768`-truncated `IFEval` item across all 7 full-1,255 models at `--reasoning-budget -1, max_tokens=4096` (`0` errors across all reruns):

| Model | Truncated (`@768`) | Clean Think Recovery | `IFEval @768 → @unlim` | **Macro5 `@768 → @unlim`** |
|---|---:|---:|---:|---:|
| `Qwen4 Q4_K_S (20.92 GB)` | `50` | `90.76% → 97.04%` | `79.48% → 80.78% (+1.30 pp)` | `91.87% → 92.13% (+0.26 pp)` |
| `Inkling Base (9.14 GB)` | `45` | `91.68% → 95.56%` | `85.21% → 85.77% (+0.56 pp)` | `91.01% → 91.12% (+0.11 pp)` |
| `S2v3-final (9.14 GB)` | `38` | `92.98% → 96.30%` | `82.81% → 83.36% (+0.55 pp)` | `91.35% → 91.46% (+0.11 pp)` |
| **`SubMoE-Loop < 8 GB` (Standalone)** | `61` | `88.72% → 93.16%` | `81.52% → 82.44% (+0.92 pp)` | **`91.87% → 92.06% (+0.19 pp)`** |
| **`< 8 GB` + `Stage 4 W_deq @ 1.0`** | `68` | `87.43% → 91.87%` | `79.48% → 79.48% (+0.00 pp)` | `89.99% → 89.99% (+0.00 pp)` |
| `< 8 GB` + `Stage 3 BF16 @ 0.7` | `76` | `85.95% → 92.79%` | `78.74% → 80.59% (+1.85 pp)` | `90.37% → 90.74% (+0.37 pp)` |
| `< 8 GB` + `Stage 1 K2 @ 0.5` | `63` | `88.35% → 93.16%` | `79.30% → 80.41% (+1.11 pp)` | `90.25% → 90.47% (+0.22 pp)` |

**Methodological Finding (5-Item Determinism Control):** Re-running 5 evenly-spaced `clean_think==True` items under `--reasoning-budget -1` achieved `grade_exact` of `5/5` (`Base`), `4/5` (`Q4_K_S`, `S3@0.7`, `S4@1.0`), `3/5` (`<8GB`, `K2`), and `1/5` (`S2v3`), exposing two important dynamics: (1) several `clean_think==True` items in the original run had actually closed thinking cleanly *because* `budget=768` intervened (`orig_ctok 776–1781`); removing the budget triggered `4096`-token over-thinking loops on hard formatting constraints, confirming that bounded reasoning budgets actively protect accuracy on constraint-heavy prompts; and (2) Vulkan `radv` concurrent batching exhibits minor FP16 reduction-order variance even at `temp=0`.

---

## 4. Mode Selection, Limitations & Future Work

1. **Clear Two-Mode Recommendation for 8 GB GPUs:**
   - **Default Flagship — Standalone `SubMoE-Inkling v1` (`SubMoE-Inkling-v1.gguf`, `7.978 GB`, `91.87% / 92.06%`, `#1` Micro `88.21% / 88.61%`, `90.6 tok/s` on RX 9070 XT):** Single self-contained file with the S2v3 LoRA already merged inside (`SubMoE-Inkling-v1-lora.pt` is NOT needed at runtime); zero-plugin stock `llama.cpp` / Ollama / LM Studio; highest all-around coding (`HumanEval 96.34%`), math (`GSM8K 96.50%`), and instruction following (`IFEval 82.44%`).
   - **Experimental Research Preview — `+ Stage 4 W_deq Engram` (`SubMoE-Inkling-v1-memory.engram`, `+2.174 GB` Host RAM, `+13 MiB` GPU VRAM, `88.1 tok/s` on RX 9070 XT):** Demonstrates post-quantization `W_deq` gate calibration eliminating BF16 quantization-shift inversion, improving multilingual PPL (`th_16k -2.54%`, `val_th -2.16%`, `val_en -1.99%`) at native `scale = 1.0`, and reaching `89.67%` `BFCL v3` (`+0.67 pp` / `+2/300` items vs Standalone, statistical tie `p = 0.815`), with optional `--engram-layer-scales "*:0.7"` for `98.0%` Thai Agent. Because overall Macro5 (`89.99%`) currently trails Standalone (`91.87%`, Micro `p = 0.120`), we keep it off by default as our validated `v1` research preview for `v2` scaling.
2. **Capacity Ceiling of `10 MB` Gate-Only Calibration:** Freezing the `2.174 GB` Stage 1 tables (trained on `54.33M` tokens) caps further gains once the `2.50M` gate weights converge (~120–150 steps). Jointly scaling Engram table training (`300M–500M` clean bilingual/code tokens) with `W_deq` QAT is a promising `v2` path for `-6%` to `-10%` Thai PPL alongside universal downstream gains.
3. **Bilingual Speculative Drafting (`< 200 MB`):** Training a compact `Q4_0` bilingual `MTP` or `DFlash` drafter matched to `S2v3` weights (`~180 MB` VRAM) can unlock `140–180+ tok/s` across *both* code and Thai while remaining strictly under `8,192 MiB`.

---

## 5. Reproducibility & Compute Ledger

| Stage | Hardware | Wall Time | Cloud Spend (USD) | Key Artifact |
|---|---|---:|---:|---|
| Stage 1 Post-Hoc Native Engram (`54.33M` tok) | Modal `1× H200` | `199.5 min` | `\$18.05` | `stage1_clean_55m_final.engram` |
| Stage 2 v3 Thinking-Only LoRA (`r=32, 4K`) | Modal `1× H200` | `68.95 min` | `\$5.73` | `final_lora.pt` (`67 MB`) |
| Stage 3 BF16 Gate-Only Alignment (`L2+L5`, `150` steps) | Modal `1× H200` | `37.59 min` | `\$3.13` | `stage3_aligned_l2l5.engram` |
| **Stage 4 `W_deq QAT` Gate Calibration (`194/194` `<8GB` tensors, `120` steps)** | **Modal `1× H200`** | **`33.71 min`** | **`\$3.10`** | **`stage4_wdeq_l2l5.engram`** |
| Data Audits, Pilots & Eval Staging | Modal CPU / H200 | — | `\$9.25` | `box_b_v3_thinking.jsonl` |
| Self-Distillation, Splicing, C++ Parity, All `1,255`-Item Evals & `64K/124K` E2E | Nillapat `RX 9070 XT` / `2080 Ti` | — | **`\$0.00`** | `Inkling-2-Mini-SubMoE-Loop-S2v3-final.gguf` |
| **Total Research Spend** | — | — | **`\$39.26`** | **100% Apache-2.0 Reproducible** |
