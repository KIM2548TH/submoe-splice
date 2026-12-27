# Exp 72 — Qwen4-35B-A3B Agent, Tool-Calling, Instruction-Following & Coding Evaluation

**Question:** Does zero-requantize whole-tensor splicing (`SubMoE-T2-Fast-v2`, `15.28 GB`) preserve real generative **tool calling, instruction following, Python coding, math, and Thai agent** ability compared with the full `GSQ-RCO-Q4_K_S` (`20.92 GB`) ceiling and the smaller `GSQ-RCO-IQ2_S` (`13.39 GB`) donor?

**Short answer:** On **1,255 deterministic questions** across 5 suites (3,765 total generations), **`T2-Fast-v2` ties `Q4_K_S` on Macro average (`91.87%` vs `91.87%`) and Pooled Micro accuracy (`87.49%` vs `87.65%`, paired exact McNemar `p = 0.9227`)**, while fitting on a single 16 GB GPU (`284.5` vs `170.6` aggregate tok/s across 12–16 slots) and scoring `100%` (50/50) on the Thai Agent suite. `T2-Fast-v2` and `IQ2_S` also tie on Pooled Micro (`87.49%` vs `87.49%`, `p = 1.000`). **Honest caveat:** on Python coding (`HumanEval` / `HumanEval+`), `Q4_K_S` still leads by 7 base / 8 plus problems (`97.56% / 91.46%` vs `93.29% / 86.59%`, `p = 0.092` ns on base) and `IQ2_S` leads by 4 base / 6 plus problems (`95.73% / 90.24%`, `p = 0.388` ns).

---

## Setup & Reproducibility

- **Hardware:** `2× AMD Radeon RX 9070 XT` (16 GB VRAM each, `Ryzen 9 9950X`, 60 GB RAM)
- **Runtime:** Stock `llama-server` Vulkan `b13385`
  - `T2-Fast-v2` (`15.28 GB`) and `GSQ-RCO-IQ2_S` (`13.39 GB`): **1× RX 9070 XT** (`-ngl 99 -fa on -ctk q4_0 -ctv q4_0 -np 12 --kv-unified-per-slot 3072 --jinja --reasoning-format deepseek --reasoning-budget 768`)
  - `GSQ-RCO-Q4_K_S` (`20.92 GB`): does not fit on 1× 16 GB GPU → **2× RX 9070 XT** (`-sm layer -np 16`, identical KV/thinking flags)
- **Shard-2:** All three models use the exact same `ngram-Q8_0` (`21.76 GB`) shard-2.
- **Decoding:** Deterministic (`temperature=0.0`, `top_p=1.0`, `seed=42`).
- **Benchmarks (1,255 items/model):**
  1. **BFCL v3** (`300`): 100 simple, 80 multiple, 60 parallel, 60 irrelevance — native tool-call parsing + AST exact match
  2. **Google IFEval** (`541`): prompt-level strict, instruction-level strict, and prompt-level loose
  3. **HumanEval / HumanEval+** (`164`): real sandboxed Python execution (`pass@1`)
  4. **GSM8K test** (`200`): first 200 test items, exact numeric match
  5. **Thai Agent & Reasoning** (`50`): 15 math, 15 native tool-calling, 10 instruction-following, 10 logic
- **Raw JSON summaries:** [`Q4_K_S.summary.json`](Q4_K_S.summary.json), [`T2-Fast-v2.summary.json`](T2-Fast-v2.summary.json), [`IQ2_S.summary.json`](IQ2_S.summary.json)

---

## 1. Main Leaderboard (`Qwen4-35B-A3B`)

| Model | Shard-1 | GPUs | BFCL Schema % | BFCL AST % (300) | IFEval Strict % (541) | HumanEval pass@1 % (164) | HumanEval+ pass@1 % (164) | GSM8K % (200) | Thai Agent % (50) | **Macro Avg %** | **Pooled Micro % (1,255)** | Clean `</think>` % | Agg tok/s |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`SubMoE-T2-Fast-v2`** | **15.28 GB** | **1× 16 GB** | 99.33 | 88.67 | **80.41** | 93.29 | 86.59 | **97.00** | **100.00** | **91.87** | 87.49 (1,098) | **97.05** | **284.5** |
| `GSQ-RCO-IQ2_S` | 13.39 GB | 1× 16 GB | **100.00** | 89.00 | 79.85 | 95.73 | 90.24 | **97.00** | 96.00 | 91.52 | 87.49 (1,098) | 96.89 | 275.3 |
| `GSQ-RCO-Q4_K_S` | 20.92 GB | 2× 16 GB | **100.00** | **89.33** | 79.48 | **97.56** | **91.46** | **97.00** | 96.00 | **91.87** | **87.65** (1,100) | 95.94 | 170.6 |

*Macro Avg is the unweighted mean of the five primary task metrics (`BFCL AST`, `IFEval Prompt Strict`, `HumanEval pass@1`, `GSM8K`, `Thai Agent`). Pooled Micro weights every question equally across all 1,255 items.*

---

## 2. Detailed Breakdown

### 2.1 BFCL v3 Per-Category AST Exact Match % & Native Tool-Call Parsing

| Model | Simple (100) | Multiple (80) | Parallel (60) | Irrelevance (60) | Callable Schema % | Native Calls | Fallback Calls |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`SubMoE-T2-Fast-v2`** | **93.00** | **91.25** | 81.67 | 85.00 | 99.17 | 247 | 0 |
| `GSQ-RCO-IQ2_S` | 92.00 | 86.25 | **88.33** | **88.33** | **100.00** | 247 | 0 |
| `GSQ-RCO-Q4_K_S` | **93.00** | 87.50 | 86.67 | **88.33** | **100.00** | 247 | 0 |

### 2.2 IFEval Extra Metrics, Thai Agent Subtypes & HumanEval Errors

| Model | IFEval Inst Strict % | IFEval Prompt Loose % | Thai Math (15) | Thai Tool (15) | Thai Inst (10) | Thai Logic (10) | HumanEval Errs (syntax / assert / runtime / timeout) |
|---|---:|---:|---:|---:|---:|---:|---|
| **`SubMoE-T2-Fast-v2`** | **86.21** | **84.47** | **100.0** | **100.0** | **100.0** | **100.0** | 3 / 6 / 2 / 0 |
| `GSQ-RCO-IQ2_S` | 86.09 | 84.29 | **100.0** | **100.0** | 90.0 | 90.0 | 0 / 7 / 0 / 0 |
| `GSQ-RCO-Q4_K_S` | **86.21** | 83.55 | **100.0** | **100.0** | 90.0 | 90.0 | 0 / 4 / 0 / 0 |

### 2.3 Clean `</think>` Termination % & Mean Output Tokens

| Model | BFCL (clean / tok) | IFEval (clean / tok) | HumanEval (clean / tok) | GSM8K (clean / tok) | Thai Agent (clean / tok) | Total Wall Time |
|---|---:|---:|---:|---:|---:|---:|
| **`SubMoE-T2-Fast-v2`** | 100.0% / 142 | 93.2% / 948 | 100.0% / 386 | 100.0% / 225 | 100.0% / 267 | **39.7 min** |
| `GSQ-RCO-IQ2_S` | 100.0% / 160 | 92.8% / 969 | 100.0% / 407 | 100.0% / 206 | 100.0% / 256 | 42.0 min |
| `GSQ-RCO-Q4_K_S` | 100.0% / 154 | 90.8% / 1035 | 100.0% / 404 | 100.0% / 225 | 98.0% / 283 | 71.5 min |

---

## 3. Paired Exact McNemar Significance Tests

Every pair is evaluated on the exact same aligned items (`exact two-sided binomial McNemar test`).

### 3.1 `SubMoE-T2-Fast-v2` vs `GSQ-RCO-Q4_K_S` (`20.92 GB`)

| Suite | N | `T2-Fast-v2` % | `Q4_K_S` % | Δ (pp) | Wins / Losses (b/c) | Exact p | Sig |
|---|---:|---:|---:|---:|---:|---:|---|
| BFCL AST | 300 | 88.67 | 89.33 | -0.67 | 3 / 5 | 0.7266 | ns |
| IFEval Prompt Strict | 541 | 80.41 | 79.48 | +0.92 | 42 / 37 | 0.6530 | ns |
| HumanEval pass@1 | 164 | 93.29 | 97.56 | -4.27 | 3 / 10 | 0.0923 | ns |
| GSM8K | 200 | 97.00 | 97.00 | +0.00 | 2 / 2 | 1.0000 | ns |
| Thai Agent | 50 | 100.00 | 96.00 | +4.00 | 2 / 0 | 0.5000 | ns |
| **Pooled Micro** | **1,255** | **87.49** | **87.65** | **-0.16** | **52 / 54** | **0.9227** | **ns** |

### 3.2 `SubMoE-T2-Fast-v2` vs `GSQ-RCO-IQ2_S` (`13.39 GB`)

| Suite | N | `T2-Fast-v2` % | `IQ2_S` % | Δ (pp) | Wins / Losses (b/c) | Exact p | Sig |
|---|---:|---:|---:|---:|---:|---:|---|
| BFCL AST | 300 | 88.67 | 89.00 | -0.33 | 5 / 6 | 1.0000 | ns |
| IFEval Prompt Strict | 541 | 80.41 | 79.85 | +0.55 | 38 / 35 | 0.8151 | ns |
| HumanEval pass@1 | 164 | 93.29 | 95.73 | -2.44 | 4 / 8 | 0.3877 | ns |
| GSM8K | 200 | 97.00 | 97.00 | +0.00 | 2 / 2 | 1.0000 | ns |
| Thai Agent | 50 | 100.00 | 96.00 | +4.00 | 2 / 0 | 0.5000 | ns |
| **Pooled Micro** | **1,255** | **87.49** | **87.49** | **+0.00** | **51 / 51** | **1.0000** | **ns** |

### 3.3 `GSQ-RCO-IQ2_S` vs `GSQ-RCO-Q4_K_S` (Reference)

| Suite | N | `IQ2_S` % | `Q4_K_S` % | Δ (pp) | Wins / Losses (b/c) | Exact p | Sig |
|---|---:|---:|---:|---:|---:|---:|---|
| **Pooled Micro** | **1,255** | **87.49** | **87.65** | **-0.16** | **50 / 52** | **0.9212** | **ns** |

---

## 4. Scope & Honest Takeaways

1. **No agent/tool-calling collapse at 15.28 GB:** `T2-Fast-v2` keeps `99.33%` valid BFCL tool-call schema (`0` fallback parses), `88.67%` AST exact match, `80.41%` IFEval strict, `97.00%` GSM8K, and `100.00%` Thai Agent — statistically indistinguishable from `Q4_K_S` on Pooled Micro (`p = 0.9227`).
2. **`Q4_K_S` still has the edge on strict Python coding:** `Q4_K_S` solves 7 more HumanEval base problems (`97.56%` vs `93.29%`, `p = 0.092`) and 8 more HumanEval+ problems (`91.46%` vs `86.59%`), with `0` syntax errors vs `3` for `T2-Fast-v2`. If you have 24 GB+ VRAM and do heavy coding, `Q4_K_S` remains the safer choice.
3. **`IQ2_S` vs `T2-Fast-v2`:** On these 1,255 single-turn tasks, `IQ2_S` and `T2-Fast-v2` tie exactly on Pooled Micro (`1,098 / 1,255`, `p = 1.000`). `T2-Fast-v2` trades 1.89 GB for lower perplexity (especially Thai), faster single-GPU / CPU-offloaded Zero-LUT decoding, and `100%` Thai Agent, whereas `IQ2_S` is smaller (`13.39 GB`) and scores slightly higher on HumanEval+ (`90.24%` vs `86.59%`, `p = 0.388` ns).
4. **What this benchmark does *not* cover:** Multi-turn repository-level agentic engineering (e.g., SWE-bench Verified / Terminal-Bench) and `GSQ-RCO-IQ3_XXS`.
