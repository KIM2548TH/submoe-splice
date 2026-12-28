# Exp 71 Verdict — `Qwen4-35B-A3B` SubMoE `v3` (Bit-Exact `ISTA GSQ` Slice + Zero-SGD Cholesky `W_down`)

**Verdict: HARD NO-GO at Gate V3-0** (2026-12-27)
Stopped immediately after Gate V3-0 (SLURM job `5484` on `amd-9070xt`, RX 9070 XT Vulkan + Ryzen 9 9950X). Full 40L build, 57K PPL, and `subeval_lm` were **not** launched.

---

## 1. Executive Summary

| Criterion (Gate V3-0) | Required | Observed (`L20`, EN+Py+Th) | Status |
|---|---|---|---|
| `down_bf16` vs unpruned `Q3_K` `W_down` orientation | `cos > 0.90` | **`cos = 0.9859`** | PASS |
| Cholesky MSE reduction vs naive slice (`K=384`) | **`≥ 40–60%`** | **`-11.2%`** (`a=1e-1`, orig sweep) / **`+3.8%` peak** (`a=3.0`, all) / **`+4.1%`** (`cnt ≥ 5k`) | **FAIL** |
| Cholesky MSE reduction vs naive slice (`K=320`) | **`≥ 40–60%`** | **`-8.8%`** (`a=1e-1`, orig sweep) / **`+4.1%` peak** (`a=3.0`, all) / **`+4.5%`** (`cnt ≥ 5k`, `a=1.0`) | **FAIL** |
| Stock `llama.cpp` loads `K=384` / `K=320` GGUF | No crash, finite logits | `K=384` (`12.09 GB`, `66.79 t/s`), `K=320` (`10.43 GB`, `106.34 t/s`), `nan=0 inf=0` | **PASS** |

**Bottom line:** Zero-SGD Ridge Cholesky on `W_down` does **not** recover neuron pruning error on `Qwen4-35B-A3B`'s fine-grained `256 × 512` SwiGLU experts. The `+47.5%–50.2%` training-set MSE reduction collapses to **`~4%` out-of-sample** even on the highest-traffic experts (`cnt ≥ 5,000`), leaving `6.1×–9.9×` higher layer-output MSE than unpruned `Q3_K` `W_down`.

---

## 2. Head-to-Head Comparison vs Reference Models

| Model | `n_ff` (`K`) | Shard-1 Size | Total Params | `L20` Rel MSE (Val, EN+Py+Th) | `en.bin` Chunk-0 PPL (`nan=0`) | RX 9070 XT `pp128 / tg32` |
|---|---:|---:|---:|---:|---:|---:|
| **`T2-Fast-v2`** (active release) | `512` | `15.28 GB` | — | — | — | — |
| Unpruned `Q3_K` `W_down` (ref) | `512` | — | — | **`0.0238`** (`Q3_K` down) | **`4.2151`** | — |
| Unpruned `IQ4_NL` (ref, `imat`) | `512` | — | — | **`0.0058`** | — | — |
| **`v3-smoke-384`** (L2-norm slice 39L + Chol L20) | `384` | **`12.09 GB`** | `48.12 B` | `0.1449` FP32 (`0.1724` IQ4_NL@`a=1e-1`) | **`6.6029`** (`+56.6%`) | `1211.72 / 66.79 t/s` |
| **`v3-smoke-320`** (L2-norm slice 39L + Chol L20) | `320` | **`10.43 GB`** | `44.00 B` | `0.2347` FP32 (`0.2708` IQ4_NL@`a=1e-1`) | **`9.6217`** (`+128.3%`) | `1465.43 / 106.34 t/s` |

*Note: `v3-smoke-*` used uncalibrated L2-norm slicing on 39/40 layers and `blk.40` (MTP) purely to validate stock `llama.cpp` format/loading/speed; `L20` Rel MSE uses real quantized `W_gate/W_up` activations on held-out EN+Py+Th chunks.*

---

## 3. Gate V3-0 Quantitative Evidence (`L20`, `43,008` Train / `14,336` Val Tokens)

- **Calibration split:** `e2e/tok/{en,py,th}.bin` — strict 75% train / 25% held-out val per language (train: 36 EN + 24 Py + 24 Th chunks; val: 12 EN + 8 Py + 8 Th chunks).
- **Expert call counts (`L20`):**
  - Train: `min=4, p10=93.5, median=787.0, max=7999, sum=344064`.
  - Val: EN `min=0, median=18.5, max=2793, sum=49152`; Py `min=0, median=31.0, max=2308, sum=32768`; Th `min=0, median=25.0, max=1741, sum=32768`.
- **Unpruned baselines (`L20` vs `down_bf16/20.bf16`):**
  - Unpruned `Q3_K` `W_down`: EN `0.02444`, Py `0.02340`, Th `0.02344`, Combined **`0.02381`**
  - `IQ4_NL` (no imat): Combined `0.00612`; (`imat`): Combined **`0.00575`**

### 3.1 Original Gate V3-0 Sweep (`gate_v3_0_metrics.json`, `a ∈ {1e-4, 1e-3, 1e-2, 1e-1}`)

| `K` | Method (`imp=l2`) | Naive BF16 (EN / Py / Th / Comb) | Best FP32 Chol (`a=1e-1`, `delta_ridge`) | Red. vs Naive BF16 | `IQ4_NL` (`imat`) | Ratio vs Unpruned `Q3_K` |
|---:|---|---:|---:|---:|---:|---:|
| **`384`** | `l2` (`l1` worse: `0.1591`) | `0.1709 / 0.1188 / 0.1623 /` **`0.1506`** | `0.1675` (`fb=3`) | **`-11.2%`** | `0.1724` | `7.24×` |
| **`320`** | `l2` (`l1` worse: `0.2539`) | `0.2758 / 0.1986 / 0.2598 /` **`0.2449`** | `0.2664` (`fb=3`) | **`-8.8%`** | `0.2708` | `11.37×` |

### 3.2 Extended Diagnostic (`task-82`): Train vs Val, High-Count Experts & Extended `α`

| `K` | `alpha` | `TR_red` (all) | `VA_red` (all) | `VA_red` (`≥1k`) | `VA_red` (`≥2.5k`) | `VA_red` (`≥5k`, n=13) | `va_rel` (FP32) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `384` | `1e-4` | **`+50.2%`** | `-69.8%` | `-19.2%` | `-12.3%` | `-6.8%` | `0.2556` |
| `384` | `0.1` | `+48.1%` | `-11.2%` | `-7.0%` | `-4.8%` | `-1.4%` | `0.1675` |
| `384` | `1.0` | `+36.3%` | `+2.5%` | `+3.3%` | `+3.1%` | `+4.1%` | `0.1468` |
| `384` | **`3.0`** | `+26.9%` | **`+3.8%`** | **`+4.0%`** | `+3.6%` | **`+4.1%`** | **`0.1449`** |
| `384` | `10.0` | `+16.8%` | `+3.1%` | `+3.2%` | `+2.8%` | `+3.0%` | `0.1459` |
| `320` | `1e-4` | **`+47.5%`** | `-46.0%` | `-14.4%` | `-8.8%` | `-4.1%` | `0.3576` |
| `320` | `0.1` | `+45.7%` | `-8.8%` | `-4.8%` | `-2.8%` | `+0.2%` | `0.2664` |
| `320` | `1.0` | `+34.8%` | `+3.2%` | `+3.9%` | `+3.7%` | **`+4.5%`** | `0.2370` |
| `320` | **`3.0`** | `+25.9%` | **`+4.1%`** | **`+4.4%`** | **`+4.0%`** | `+4.3%` | **`0.2347`** |
| `320` | `10.0` | `+16.2%` | `+3.3%` | `+3.4%` | `+3.0%` | `+3.1%` | `0.2367` |

*Bucket baselines (naive BF16):*
- `K=384`: `all` `tr=0.0929 / va=0.1506`; `≥5k` `tr=0.0910 / va=0.1387` (distribution shift across ordered document chunks).
- `K=320`: `all` `tr=0.1567 / va=0.2449`; `≥5k` `tr=0.1521 / va=0.2260`.

### 3.3 Eigenvalue Spectrum of `silu(g) * u` (`L20`)

- Largest expert (`e=119`, `cnt=7,999`): `r50 = 32`, **`r90 = 288`**, **`r99 = 477`** / `512` (`top1/top384 = 181.3`)
- Median expert (`e=94`, `cnt=793`): `r50 = 24`, **`r90 = 187`**, **`r99 = 389`** / `512` (`top1/top384 = 700.0`)

---

## 4. Root-Cause Diagnosis & Reusable Findings

1. **Why Zero-SGD Cholesky fails here:** `Qwen4-35B-A3B`'s experts are already compact (`n_ff = 512`, `256` experts). Activations are near-full-rank (`r99 = 477/512`), so pruned neurons are largely orthogonal to kept neurons. Solving `W_down` in isolation cannot linearly synthesize missing nonlinear SwiGLU features — low `α` simply overfits training-chunk co-occurrences (`+50.2%` train → `-69.8%` val), while optimal `α = 3.0` barely moves the needle (`+3.8%` to `+4.5%` val).
2. **Even without overfitting, error floor is too high:** Unpruned `Q3_K` `W_down` sits at `rel_mse = 0.0238`, whereas `K=384` sits at `0.1449` (`6.1×` worse) and `K=320` at `0.2347` (`9.9×` worse) — before factoring in `IQ4_NL` quantization noise.
3. **Positive engineering finding (reusable):** Stock `llama.cpp` (`qwen4exp`) **natively supports** patched `qwen4exp.expert_feed_forward_length = 384` / `320` (leaving `expert_shared_feed_forward_length = 512` untouched) with Bit-Exact `memcpy` row-slicing on `W_gate/W_up` and `IQ4_NL` (32-block) `W_down` (including `blk.40` MTP). Crossing from `12.09 GB` (`K=384`) to `10.43 GB` (`K=320`) jumped Vulkan decode speed on RX 9070 XT from **`66.79` → `106.34 t/s` (`+59%`)**.

## 5. Recommendation

- **Do NOT ship or invest more compute in Zero-SGD Cholesky `v3-384` / `v3-320`.**
- Keep **`T2-Fast-v2` (`15.28 GB`)** as the active `Qwen4-35B-A3B` release.
- If a `10.4–12.1 GB` `qwen4exp` model (`n_ff = 320` / `384`) is revisited later, use **whole-block post-pruning recovery (LoRA/SGD + KL-distillation)** against the full model rather than Zero-SGD `W_down` Cholesky — the GGUF patcher (`build_v3_gguf.py`) and `llama.cpp` loader proof are ready to reuse.
