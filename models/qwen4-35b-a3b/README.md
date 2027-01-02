# SubMoE-Qwen4 (`Auto-MLF` Engram-Conditioned Pruning & `SubMoE-Splice`) and SubMoE-Qwen3

> **Our Original Breakthrough Built on `SubMoE-Splice`: Engram-Conditioned MoE Pruning (`Auto-MLF` + `0.8s` Closed-Form `HARC`) — zero retraining, zero re-quantization, 100% stock `llama.cpp`.**  
> **Flagship 12 GB Release:** **`SubMoE-Qwen4-MLF-v2.1-12GB`** (**`11.71 GB`** active Shard-1) — exploits Qwen4's native `21.76 GB` PLE Engram (`0 MiB` GPU VRAM) as the 257th protected memory atom inside a `257 × 257` Schur-Complement OMP pruner (`256 → 216` experts) + `0.8s` closed-form `HARC025` router calibration. Fits **`4K–128K` full-GPU under `12.0 GiB` (`10.54–11.87 GiB`, `113–127 tok/s` pure non-MTP, `30/30 = 100%` Bilingual NIAH up to `128K` @ `11.73 GiB`)** while achieving **statistical parity with `1.78×` larger `20.92 GB Q4_K_S` across all `1,505` shared items** (`Pooled 1,255`: `87.09%` @768 `p = 0.579`, `86.93%` @unlim `p = 0.195`; `IFEval 541`: `80.41%` beating `Q4_K_S`; unseen `MATH-500`: `79.0%` beating `15.28 GB` Base!).

*(For a looped-MoE model that fits an 8 GB card, see [SubMoE-Inkling](../inkling-2-mini/README.md).)*

---

## How `Auto-MLF` Evolves `SubMoE-Splice`

1. **Stage 1 — `SubMoE-Splice` Foundation (Zero-Requantize GGUF Splicing):** Combines whole quantized tensors from official `GSQ-RCO` donors (`Q4_K_S` + `IQ2_S`) without retraining or re-quantizing, moving from `15.28 GB` (`T2-Fast-v2`) to our finer multi-bit knapsack base **`B13.5` (`13.50 GB`, `-5.98%` lower 6-domain PPL)**.
2. **Stage 2 — `Auto-MLF` (Engram-Conditioned Memory–Logic Factorization):**
   - `Qwen4-35B-A3B` injects a `21.76 GB` native **Per-Layer-Embedding (PLE) Engram** table (`blk.1.ple_*`, streamed lazily at `0 MiB` GPU VRAM via `-lzm auto -lm none`) that already absorbs static lexical/encyclopedic memory.
   - Using three unlabeled forward passes (`Full PLE-ON`, `Local-16` Context Sensitivity, and **Causal `PLE-OFF`** zeroing — empirically measuring `58.6%` global causal Engram substitution), `Auto-MLF` places the PLE Engram residual as the **257th protected atom** inside a **`257 × 257` Gram matrix** and applies exact Rank-1 **Schur-Complement OMP** (`e_orth = 1 / P_ii`) to physically slice away only *memory-redundant* experts (`256 → 216`, **`0.742%` mean orth. error** across all 40 layers) while protecting *compositional logic* experts.
3. **Stage 3 — `0.8s` Closed-Form `HARC` Router Calibration (`0` Extra Bytes):** Non-negative ridge projection of pruned experts onto surviving neighbors patches `ffn_gate_inp.weight` in-place in `0.8` seconds (`$0` SGD), rescuing **`+2.96 pp` on `IFEval 541`** (`77.45% → 80.41%`) with zero memory overhead.

---

## Released Models (HuggingFace)

| Model | File Size | Technique | Target Hardware | Key Verified Result | Download |
|---|---:|---|---|---|---|
| **`SubMoE-Qwen4-MLF-v2.1-12GB`** *(flagship)* | **`11.71 GB`** (+lazy PLE Shard-2) | `SubMoE-Splice` (`B13.5`) + `Auto-MLF` (`K=216`) + `HARC025` | **12 GB full-GPU up to 128K** (`10.54–11.87 GiB`) | **Parity vs `20.92 GB Q4_K_S`** (`1,505` items, `p = 0.579/0.195`), **`IFEval 80.41%`**, **`MATH-500 79.0%`**, **`30/30 = 100%` Bilingual NIAH (`32K–128K`)**, `113–127 tok/s` (No MTP) | [HuggingFace](https://huggingface.co/kim2548TH/Qwen4-35B-A3B-SubMoE-T2-GGUF) |
| `SubMoE-Qwen4-MLF-v2-12GB` | `11.71 GB` (+lazy PLE Shard-2) | `SubMoE-Splice` (`B13.5`) + `Auto-MLF` (`K=216`) | 12 GB full-GPU up to 128K | `BFCL 89.0%`, `HumanEval 94.51%`, `GSM8K 97.0%`, `Unseen 300 79.33%` (`IFEval 77.45%`) | [HuggingFace](https://huggingface.co/kim2548TH/Qwen4-35B-A3B-SubMoE-T2-GGUF) |
| `SubMoE-Qwen4-MLF-v1-12GB` | `11.76 GB` (+lazy PLE Shard-2) | `SubMoE-Splice` (`T2-Fast-v2`) + `Auto-MLF` (`K=184`) | 12 GB full-GPU (`9.96–11.14 GiB`) | First Engram-conditioned 12 GB build (`GSM8K 97.5%`, `Pooled 1,255 86.45%`) | [HuggingFace](https://huggingface.co/kim2548TH/Qwen4-35B-A3B-SubMoE-T2-GGUF) |
| **SubMoE-Qwen4 v2** *(16 GB / 4–8 GB offload)*<br>`SubMoE-Qwen4-v2` / `T2-Fast-v2` | `15.28 GB` (+11.52–21.76 GB n-gram) | `SubMoE-Splice` (unpruned `K=256`, MTP active) | 16 GB full-GPU / 4–8 GB laptop offload | **91.87% Macro** (ties `20.92 GB Q4_K_S` on 1,255 items; `100%` Thai Agent), `47 tok/s` on 4 GB laptop, `142–194 tok/s` on 16 GB | [HuggingFace](https://huggingface.co/kim2548TH/Qwen4-35B-A3B-SubMoE-T2-GGUF) |
| SubMoE-Qwen4 v1 (`SubMoE-T2`) | `15.12 GB` (+11.52–21.76 GB n-gram) | `SubMoE-Splice` (original 25-block splice) | 4–16 GB GPUs | `76.63%` 29,793Q 5-task mean | [HuggingFace](https://huggingface.co/kim2548TH/Qwen4-35B-A3B-SubMoE-T2-GGUF) |
| SubMoE-Qwen3 v1 (`SubMoE-T2`) | `12.11 GB` (single file) | `SubMoE-Splice` (30-block 4-bit splice) | 4–16 GB GPUs | Closes `91.1%` EN PPL gap on `Qwen3-30B-A3B` | [HuggingFace](https://huggingface.co/kim2548TH/Qwen3-30B-A3B-SubMoE-T2-GGUF) |

---

## Quickstart

### 12 GB Full-GPU Flagship (`SubMoE-Qwen4-MLF-v2.1-12GB`, stock `llama.cpp b13385+`)
Download `SubMoE-Qwen4-MLF-v2.1-12GB-00001-of-00002.gguf` (`11.71 GB`) and `SubMoE-Qwen4-MLF-v2.1-12GB-00002-of-00002.gguf` (`21.76 GB` lazy PLE Shard-2 — or symlink an existing v2/MLF Shard-2):

```bash
llama-server \
  -m SubMoE-Qwen4-MLF-v2.1-12GB-00001-of-00002.gguf \
  -ngl 99 -fit off -lzm auto -lm none \
  -fa on -ctk q4_0 -ctv q4_0 \
  -c 131072 -b 2048 -ub 512 \
  --jinja --reasoning-format deepseek \
  --host 127.0.0.1 --port 8080
```
*(Use `-c 65536` on desktop display 12 GB GPUs for `11.18 GiB` peak VRAM / `+839 MiB` headroom. Works on `16 GB` RAM + NVMe SSD; `MTP blk.40` is inactive in pruned builds.)*

### 4–16 GB Auto-Tuned Offload (`SubMoE-Qwen4 v2`, `submoe-serve`)
```bash
pip install git+https://github.com/KIM2548TH/submoe-splice
submoe-serve --hf kim2548TH/Qwen4-35B-A3B-SubMoE-T2-GGUF:v2 --ctx 65536 --auto-tune
```

Full card-by-card copyable `llama-server` commands are also in the interactive [SubMoE Explorer](https://kim2548th.github.io/submoe-explorer/?f=qwen#settings).

---

## Key Documentation & Paper

- **Technical Paper (PDF, v3.5 — includes full Section 5.13 `Auto-MLF` + `HARC`):** [`paper/submoe_splice.pdf`](../../paper/submoe_splice.pdf)
- **Core Thesis:** [`CORE_THESIS.md`](../../CORE_THESIS.md)
- **Model Cards:** [`docs/HF_MODEL_CARD_QWEN4_T2.md`](../../docs/HF_MODEL_CARD_QWEN4_T2.md) · [`docs/HF_MODEL_CARD_QWEN3_T2.md`](../../docs/HF_MODEL_CARD_QWEN3_T2.md)
- **`llama.cpp` Gate-Skip Patch & Integration:** [`docs/LLAMA_CPP_INTEGRATION.md`](../../docs/LLAMA_CPP_INTEGRATION.md) · [`patches/`](../../patches/)
- **Full Categorized Experiment Index (`Exp 01 – Exp 72`):** [`results/README.md`](../../results/README.md)

---

## Highlight Experiments

| Experiment | Summary | Link |
|---|---|---|
| **Paper §5.13 (`Auto-MLF` + `HARC`)** | Engram-conditioned `257×257` Schur-OMP pruning (`B13.5 → 11.71 GB`) + `0.8s HARC025`: `1,805`-item parity (`p=0.579/0.195` vs `20.92 GB Q4_K_S`, `p=0.0306*` vs `MLF-v1`), `30/30 = 100%` Bilingual NIAH up to `128K` (`11.73 GiB` on 1 GPU) | [`paper/submoe_splice.pdf`](../../paper/submoe_splice.pdf) |
| **Exp 72** | `1,255`-item deterministic Agent/Tool/IFEval/HumanEval+/GSM8K/Thai leaderboard (`T2-Fast-v2 91.87%` ties `Q4_K_S 91.87%`, McNemar `p = 0.923`) | [`results/exp72_agent_eval/`](../../results/exp72_agent_eval/README.md) |
| **Exp 71** *(Negative)* | Zero-SGD Cholesky `W_down` pruning (`n_ff = 384/320`) fails Gate V3-0 (`+4%` out-of-sample MSE vs `+40%` required); proves stock `llama.cpp` loads `n_ff=320` at `+59%` speed | [`results/exp71_qwen4_v3_cholesky/`](../../results/exp71_qwen4_v3_cholesky/README.md) |
| **Exp 59** | `124K` follow-up latency on a 4 GB RTX 3050 Ti laptop: `1.30 s` / `0.61 s` to first word after `118K` doc read | [`results/exp59_follow_up/`](../../results/exp59_follow_up/README.md) |
| **Exp 58** | `submoe-serve` writes `2.1×` faster than `llama.cpp` defaults (`47.2` vs `22.3 tok/s`) on 4 GB laptop; 22% CPU gate-skip adds `~0%` for single user | [`results/exp58_skip_v2_laptop/`](../../results/exp58_skip_v2_laptop/README.md) |
| **Exp 56 & 57** | Real `64K` & `124K` filled-context runs on 4 GB laptop (`RTX 3050 Ti`) and 6 GB desktop (`GTX 1660 SUPER`) | [`results/exp56_laptop_v2/`](../../results/exp56_laptop_v2/README.md) · [`results/exp57_gtx1660s_124k/`](../../results/exp57_gtx1660s_124k/README.md) |
| **Exp 54 & 52** | End-to-end step timing breakdown (`CPU wait`, `command submit`, `CPU experts`, `copies`, `n-gram 0.1%`) | [`results/exp54_wait_profile/`](../../results/exp54_wait_profile/README.md) · [`results/exp52_step_profile/`](../../results/exp52_step_profile/README.md) |
| **Exp 46 & 44** | Full `29,793`-question 5-task evaluation + `T2-Fast-v2` recipe & `RX 9070 XT` speed sweep | [`results/exp46_speed/`](../../results/exp46_speed/README.md) · [`results/exp44_t2_fast/`](../../results/exp44_t2_fast/) |
