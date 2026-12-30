# SubMoE-Inkling Experiment & Audit Index (`v1` & `v2`)

Every headline number in [`../README.md`](../README.md), [`../docs/HF_MODEL_CARD.md`](../docs/HF_MODEL_CARD.md), and [`../paper/submoe_loop_engram.pdf`](../paper/submoe_loop_engram.pdf) traces directly to raw, reproducible JSON logs in this directory. Both positive breakthroughs and negative results are archived transparently.

---

## 1. Official Full `1,505`-Item Benchmarks (`Exp 72 = 1,255` + `SCB 10X ThaiExam = 250`)

All evaluations run deterministically (`temp=0, top_p=1, seed=42`, `llama-server b13385`, `RX 9070 XT` Vulkan) with exact paired McNemar significance tests against Standalone `SubMoE-Inkling-v1.gguf` (`7.98 GB`).

| Release / Exp | Model / Mode | Size | `th_16k` PPL | `Thai250` | `BFCL` (300) | `IFEval` (541) | `HE / +` (164) | `GSM8K` (200) | `ThAg` (50) | **Macro3** | **Macro5** | Raw Evidence |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Ref Teacher | `Qwen4-35B-A3B Q4_K_S` | `20.92 GB` | — | **`80.00%`** | `89.33%` | `79.48%` | **`97.56 / 91.46%`** | `97.00%` | `96.0%` | **`94.30%`** | **`91.87%`** | [`grand_finale_1255_summary.json`](grand_finale_1255_summary.json) |
| Ref Base | `Inkling-2-Mini UD-Q2_K_XL` | `9.14 GB` | — | — | `81.67%` | **`85.21%`** | `92.68 / 88.41%` | **`97.50%`** | **`98.0%`** | `90.78%` | `91.01%` | [`grand_finale_1255_summary.json`](grand_finale_1255_summary.json) |
| **v1 Default** | **`SubMoE-Inkling-v1.gguf` (OFF)** | **`7.98 GB`** | `3.744` | `73.20%` | `89.00%` | **`81.52%`** | **`96.34`** / `87.80%` | `96.50%` | `96.0%` | **`93.78%`** | **`91.87%`** | [`grand_finale_1255_summary.json`](grand_finale_1255_summary.json) |
| v1 Engram | `v1 + S4 Scratch Engram` | `7.98+2.17G` | `-2.54%` | `68.00%` | **`89.67%`** | `79.48%` | `93.29 / 87.20%` | `95.50%` | `92.0%` | `91.65%` | `89.99%` | [`stage4_wdeq_1255_summary.json`](stage4_wdeq_1255_summary.json) |
| v2 Pre-Thresh | `v2 Arm 3-KL` (`τ=0.00`) | `7.98+2.17G` | `-2.51%` | `72.80%` | `86.33%` | `74.68%` | `94.51 / 87.80%` | `94.50%` | `92.0%` | `90.95%` | `88.40%` | [`v2/arm3_kl_sparse/`](v2/arm3_kl_sparse/) |
| **v2 Engram 🏆** | **`v1 + v2-memory.engram (τ*=0.25)`** | **`7.98+2.17G`** | `-2.33%` | **`74.00%`** | **`89.00%`** *(p=1.0)* | `74.12%` *(p=0.0003)* | `92.07` / **`88.41%`** | `96.00%` *(p=1.0)* | **`98.0%`** | **`93.02%`** | `89.84%` | [`v2/phase4_flagship_tau025/`](v2/phase4_flagship_tau025/) |
| **v2 Lite 🏆** | **`SubMoE-Inkling-v2-Lite-K104` (OFF, RKD)** | **`7.65 GB`** | **`3.708` (`-0.96%`)** | `70.40%` *(p=1.0)* | `85.00%` *(+3.3 vs Base)* | **`80.59%`** *(p=0.665 tie OFF!)* | `90.85` / **`87.80%`** | **`97.00%`** *(p=1.0 tie Qwen4!)* | `94.0%` *(p=1.0)* | `89.95%` | **`89.49%`** *(Micro tie Qwen4 p=0.171)* | [`v2/phase5b_lite_k104_off/`](v2/phase5b_lite_k104_off/) |
| **v2 Pruned** | **`SubMoE-Inkling-v2-K108` (`τ*=0.25`)** | **`7.90+2.17G`** | **`3.573` (`-4.56%`)** | `73.60%` | `85.67%` *(p=0.099)* | `73.75%` | `92.07 / 87.20%` | **`97.50%`** 🏆 | `92.0%` | `89.91%` | `88.20%` | [`v2/phase4_pruned_champion/`](v2/phase4_pruned_champion/) |

---

## 2. Stratified Quick-220 Shootouts: `ECRP` + `Looped Sigmoid-Router KD` (`OFF` vs `ON`)

| Model | Mode | Size | VRAM | `th_16k` | `ThEx48` | `BFCL40` | `HE32` | `GSM32` | `ThAg20` | `IFEval48` | **Macro5** | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `SubMoE-Inkling-v1.gguf` | `OFF` | `7.98 GB` | `7,721 MiB` | `3.744` | `77.08%` | `87.50%` | **`93.75%`** | `100%` | `100%` | `75.00%` | `91.25%` | Standalone reference |
| `v1 + v2-memory.engram` | `ON τ*=0.25` | `7.98+2.17G` | `7,734 MiB` | `3.657` | **`83.33%`** | **`90.00%`** | `90.62%` | `96.88%` | `100%` | `81.25%` | `91.75%` | `v2` Flagship Engram |
| `SubMoE-Inkling-v2-K108` | `OFF` *(No RKD)* | `7.90 GB` | `7,649 MiB` | **`3.672`** | `79.17%` | `80.00%` | `84.38%` | `100%` | `100%` | `72.92%` | `87.46%` | Pre-Router-KD baseline |
| `SubMoE-Inkling-v2-K108` | `ON τ*=0.25` | `7.90+2.17G` | `7,662 MiB` | **`3.573`** | `72.92%` | `82.50%` | `90.62%` | `100%` | `100%` | `77.08%` | `90.04%` | Passed `>=90%` gate |
| **`SubMoE-Inkling-v2-Lite-K104`** 🏆 | **`OFF` (Router KD)** | **`7.65 GB`** | **`7,413 MiB`** | `3.708` | `77.08%` | **`87.50%`** | `90.62%` | **`100%`** | **`100%`** | `81.25%` | **`91.87%`** | **`+4.41 pp` via Router KD! Full 1,505 queued** |
| `SubMoE-Inkling-v2-Lite-K104` | `ON τ*=0.25` | `7.65+2.17G` | `7,426 MiB` | `3.609` | `81.25%` | `80.00%` | `90.62%` | `100%` | `95.0%` | `81.25%` | `89.37%` | `+4.17 pp` Thai48 boost |
| **`SubMoE-Inkling-v2-UltraLite-K96`** | **`OFF` (Router KD)** | **`7.16 GB`** | **`6,941 MiB`** | `3.772` | `66.67%` | `80.00%` | `84.38%` | `96.88%` | **`100%`** | **`89.58%`** | **`90.17%`** | **`-25%` experts, `6.94 GiB` VRAM!** |
| `SubMoE-Inkling-v2-UltraLite-K96` | `ON τ*=0.25` | `7.16+2.17G` | `6,954 MiB` | `3.669` | `72.92%` | `82.50%` | `84.38%` | `100%` | `95.0%` | `75.00%` | `87.38%` | `+6.25 pp` Thai48 boost |

---

## 3. Consumer Hardware Speed & Multilingual Verification

| Measurement | Hardware | Key Verified Numbers | Raw File |
|---|---|---|---|
| **Real 4 GB Laptop v2 Engram** | `RTX 3050 Ti Laptop 4 GB`, `Ryzen 5 6600H`, CUDA P0 (`~59.3W`) | `16K`: `31.41 → 30.52 t/s` (`-2.8%`, `+10 MiB`: `3,666 → 3,676 MiB`); `64K`: `28.76 → 27.87 t/s` (`-3.1%`, `+10 MiB`: `3,834 → 3,844 MiB`) | [`v2/laptop_rtx3050ti_v2_speed.json`](v2/laptop_rtx3050ti_v2_speed.json) |
| **Strict `≤ 8 GB` `32K/64K/124K` Speedup** | `RX 9070 XT` Vulkan (`54` runs, `-ub 256`) | `v2-Lite-K104`: fits `32K` 100% on 8 GB (`7,776 MiB`, `1,180 pp / 79.4 t/s`) & **`+35.3%` faster `64K`** (`65.4` vs `48.4 t/s`); `v2-UltraLite-K96`: fits **`64K` 100% on 8 GB** (`7,934 MiB`, **`+54.2%` faster decode `74.6 t/s`, `+77.0%` faster prefill `1,138 t/s`**) & **`+35.9%` faster `124K`** (`44.8 t/s`)! | [`v2/phase5a_speed_matrix.json`](v2/phase5a_speed_matrix.json) |
| **Multilingual Leakage (`ZH/JA/EU`)** | `RX 9070 XT` Vulkan `b13385` | `V2-Flagship (τ*=0.25)`: `+0.08% / -0.07% / -0.15%`; `K108`: `+0.13% / +0.07% / +0.30%`; `v2-Lite-K104 OFF`: `+0.40% / +1.12% / +0.17%` | [`v2/multilingual_leakage_ppl.json`](v2/multilingual_leakage_ppl.json) |
| **Filled 4K–124K Loop-Cache Speed** | `RX 9070 XT` VK, `RTX 2080 Ti` CU, `RTX 3050 Ti` 4 GB | `≤8 GB`: up to `84.2 / 62.4 / 46.7 t/s` (VK) & `61.8 / 42.4 / 32.3 t/s` (CU); `4 GB`: `30 / 22 / 16 t/s` | [`loop_on_card_cache_speed.json`](loop_on_card_cache_speed.json) |
| **Cryptographic Prior-Art Proof** | RFC 3161 FreeTSA (`0x0B3EDE03`, Dec 30 02:38 UTC 2026) | Verified `openssl ts -verify` over SHA-256 manifest of commit `378991e8` (`78` files) | [`v2/prior_art_timestamp/`](v2/prior_art_timestamp/) |

---

## 4. Published Negative Results (What Did *Not* Work)

| Exp | Hypothesis Tested | Empirical Verdict & Root Cause | Raw Artifact |
|---|---|---|---|
| **V2-02** | Round 1 Q-Gate training (`Box B v4`, `981` rows, missing tool pillar) | **NO-GO:** `BFCL irrelevance` dropped `-15 pp`; aborted early to save compute and locked 5-pillar `Box B v4.5`. | [`v2/EXPERIMENT_LOG_V2.md`](v2/EXPERIMENT_LOG_V2.md) |
| **V2-03/04** | Pure CE Q-Gate (`Arm 3-Pro` zero-LoRA vs `Arm 4-Pro` LoRA) | **GATE SATURATION:** Both arms hit `0.89–0.97` gates and dropped `IFEval` identically (`72.3% / 73.0%`), proving gate saturation—not LoRA—caused drift. | [`v2/arm3_pro/`](v2/arm3_pro/) · [`v2/arm4_pro/`](v2/arm4_pro/) |
| **V2-06** | Uniform Intra-Expert Sub-Neuron Pruning | **NO-GO:** `3×` worse PPL than Whole-Expert at `-20%` (`4.441` vs `4.244`) and incompatible with zero-requant GGUF slicing. | [`v2/ecrp_probe_summary.json`](v2/ecrp_probe_summary.json) |
| **V2-07** | Heuristic `0.5 * cos_eng` subtraction in pruning score | **NO-GO:** Over-discounted Tool experts sharing lexical tokens with Engram (worse Tool PPL vs blind pruning); removed cleanly in V2-08. | [`v2/eg_reap_audit_summary.json`](v2/eg_reap_audit_summary.json) |
| **V2-12** | 5-Pillar Math-Blind `ECRP` Pruning (`K108 / K104`) | **ARITHMETIC CLIQUE COLLAPSE:** Deleting `26` Top-5 / `49` Top-10 math experts (`45–50%` single-layer math routing mass) crashed `GSM32` to `37.5–50.0%` and pure FP16 PyTorch arithmetic to `0/8`; cured completely via 6-pillar calibration. | [`v2/phase3_v2_shootout_5pillar_nomath_ablation/`](v2/phase3_v2_shootout_5pillar_nomath_ablation/) |
| **V2-13a** | 4-Step Iterative Progressive Pruning on 50–60 chunks | **MASK OVERFIT:** Lower held-out val PPL (`4.904`) yet `-2.58 pp` worse real E2E (`87.46%` vs `One-Shot 90.04%`). | [`v2/phase3_itermora_shootout/`](v2/phase3_itermora_shootout/) |
| **V2-13b** | Bias-Only `MoRA` (`exp_probs_b.bias`) on DeepSeek-V3 sigmoid routing | **MATHEMATICALLY INERT:** Bias enters only discrete `TopK(σ(r)+b)` and not continuous weights $w_e=\sigma(r_e)$ ($\partial y/\partial b=0$ a.e., `-0.01%` MSE); replaced by FP32 `Router KD`. | [`v2/phase2_iter_mora/`](v2/phase2_iter_mora/) |
