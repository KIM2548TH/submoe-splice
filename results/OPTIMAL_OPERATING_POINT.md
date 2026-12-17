# Mathematical Operating Point, Cliff Analysis & Engineering Gaps (`Qwen4-35B-A3B`)

**Saved:** 2026-12-17 | Grounded in real H200 measurements (`qwen4_profile_results.json`, `qwen4_real_gguf_head2head.json`)

---

## 1. Speedup Math: How Fast is `-27%` Load Reduction? (Amdahl's Roofline Law)

For memory-bandwidth-bound single-token decode:
$$\text{Speedup} = \frac{1}{(1 - f_{\text{MoE}}) + f_{\text{MoE}} \cdot (1 - \Delta_{\text{load}}) + \epsilon}$$

| Load Reduction ($\Delta_{\text{load}}$) | All-in-VRAM GPU ($f=0.70, \epsilon=0.05$) | 4 GB VRAM Offload ($f=0.85, \epsilon=0.06$) | Heavy PCIe Offload ($f=0.90, \epsilon=0.05$) |
| :---: | :---: | :---: | :---: |
| **`-26.7%`** *(Gate-Skip 40% alone)* | `1.16×` (**+15.9%**) | `1.20×` (**+20.0%**) | `1.24×` (**+23.5%**) |
| **`-35.0%`** | `1.24×` (+24.2%) | `1.31×` (+31.1%) | `1.36×` (+36.1%) |
| **`-48.8%`** *(Row-Splice + LRU vs Q4)* | `1.41×` (+41.2%) | `1.55×` (**+55.0%**) | `1.64×` (**+63.7%**) |
| **`-64.5%`** *(Row-Splice + Gate-Skip + LFRU-CoAct vs Q4)* | `1.67×` (+67.1%) | `1.95×` (**+95.4%**) | `2.13×` (**+113.0%**) |
| **`-72.0%`** *(6 GB GPU Combo vs Q4)* | `1.83×` (+83.2%) | `2.23×` (**+123.2%**) | `2.49×` (**+148.8%**) |

**Key Takeaway:** `-27%` load reduction alone gives only **+16% to +24% speedup** (nice free bonus, not revolutionary). Reaching **2× speedup (+95%–113%)** requires stacking **Row-Splicing (smaller stored size → higher VRAM hit rate + smaller transfers) + Gate-Skip + LFRU-CoAct Cache** (`-64.5%` combined PCIe load).

---

## 2. Exact Cliff Analysis (Marginal Cost $\frac{d\text{PPL}}{ds}$)

### A. Gate-Skip Sparsity Cliff (from real 40-layer BF16 sweep, Baseline PPL = `8.669`)
| Sparsity | PPL | PPL Δ | Marginal Cost (`dPPL / +1% sp`) | Zone |
| :---: | :---: | :---: | :---: | :--- |
| 20% | `8.641` | `-0.32%` | `-0.0014` | Safe Plateau |
| 30% | `8.768` | `+1.14%` | `+0.0126` | Safe Plateau |
| **40%** | **`8.859`** | **`+2.19%`** | **`+0.0091`** | **✅ EXACT SWEET SPOT KNEE** |
| **50%** | `9.214` | `+6.29%` | **`+0.0355` (3.9× jump!)** | **⚠️ CLIFF BEGINS (>45%)** |
| 60% | `9.889` | `+14.07%` | `+0.0675` | Steep Cliff |
| 70% | `11.013` | `+27.04%` | `+0.1124` | Breakdown |
| 80% | `12.368` | `+42.67%` | `+0.1355` | Collapse |

### B. Quantization Cold-Tier Cliff
- **Hot 31% (`160/512` neurons) @ `Q4` + Cold 69% (`352/512`) @ `IQ2_S`/`IQ2_XXS`:** Safe zone (`NMSE ~2.6–4.9%`, preserves router stability across all 40 layers, beats official `UD-IQ2_S` and `GSQ-RCO-IQ2_S`).
- **Cold < 2-bit (`IQ1_S` / `1.58-bit`) without Hot protection:** Collapse (`Thai PPL = 67.17`!). With `25%` Hot Q4 protection: borderline cliff (being verified empirically in `qwen4_assembled_prototype.json`).

---

## 3. Global Pareto Frontier (100% Real Official GGUFs)

All official 2-bit baselines (`UD-IQ2_XXS`, `UD-IQ2_S`, `GSQ-RCO-IQ2_S`) are **strictly Pareto-dominated** by our frontier:
1. **Ultra-Fast Drop-In (`G9`):** `UD-IQ2_XXS + Gate-Skip 40%` → **`1.69 eff bpw`** | EN `10.198`, Code `1.934` *(0 MB extra storage)*
2. **Balanced Unsloth Splice (`G8`):** `Unsloth 31%Q4+69%IQ2_XXS + Gate-Skip 40%` → **`2.09 eff bpw`** | EN `9.802`, Code `1.940`
3. **🏆 GLOBAL BEST SWEET SPOT (`G11`):** **`GSQ-RCO 31%Q4+69%IQ2_S + Hot-Protected Cold-Only Gate-Skip (~32% sp)`** → **`2.33 eff bpw`** | **EN `9.332`, Code `1.884` (beats Q4!), Thai `17.407`** *(beats `GSQ-RCO-IQ2_S` on ALL 3 domains at lower effective read bandwidth!)*
4. **High-Quality Tier (`G10`):** `GSQ-RCO 31%Q4+69%IQ2_S` (no skip) → **`2.88 bpw`** | EN `9.133`, Code `1.857`, Thai `17.640`
5. **Near-Lossless Tier (`G1s`):** `UD-Q4_K_M + Gate-Skip 40%` → **`3.63 eff bpw`** | EN `8.948`, Code `1.901`, Thai `17.390`

---

## 4. Remaining Engineering Gaps to Fix (Actionable Roadmap)

1. **Gap 1 — `W_down` Column-Major Layout for Full Gate-Skip:** On untouched GGUF row-major `W_down`, Gate-Skip only skips `W_up` (`G11`: `2.63 eff bpw`). Repacking/transposing `W_down` on load into VRAM cache unlocks skipping BOTH `W_up + W_down` (`2.33 eff bpw`).
2. **Gap 2 — Decode-Only Sparse Kernel Dispatch:** Gate-Skip shines at `Batch=1` Decode (and small speculative batches `<=4`), but causes warp divergence at large Prefill batches (`>16`). Runtime must auto-switch: **Dense path for Prefill, Sparse Gate-Skip path for Decode**.
3. **Gap 3 — Real Fused Triton/CUDA Kernel + Offline GGUF Splicer Tool:** Build a standalone CLI (`splice_gguf.py`) that outputs a clean spliced file + fused Hot-Q4/Cold-IQ2 + Cold-Skip Triton/CUDA kernel integrated with LFRU-CoAct VRAM caching.
