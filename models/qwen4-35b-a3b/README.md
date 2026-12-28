# Qwen4-35B-A3B & Qwen3-30B-A3B (`SubMoE-Splice`)

> **Training-free, zero-requantize GGUF whole-tensor splicing for 4 GB–16 GB consumer GPUs.**  
> **Flagship:** `Qwen4-35B-A3B-SubMoE-T2-Fast-v2` (`15.28 GB`) — ties `20.92 GB Q4_K_S` at **`91.87%`** on `1,255` deterministic agent/coding/math/Thai items, runs on a **4 GB laptop at `47 tok/s` (`64K`)** and **`35–38 tok/s` (`124K`, `1.3 s` follow-up)**, and hits **`142 tok/s` (`128K`)** on a single `16 GB RX 9070 XT`.

*(Looking for our `< 8 GB` Looped-MoE + Post-Hoc Native RAM Engram flagship? See [`models/inkling-2-mini/`](../inkling-2-mini/README.md)!)*

---

## Released Models (HuggingFace)

| Model | File Size | Target Hardware | Key Result | Download |
|---|---:|---|---|---|
| **`Qwen4-35B-A3B-SubMoE-T2-Fast-v2`** *(Recommended)* | `15.28 GB` (+11.52 GB n-gram) | 4–16 GB GPUs | **91.87% Macro** (ties `20.92 GB Q4_K_S` on 1,255 items; `100%` Thai Agent), `47 tok/s` on 4 GB laptop | [HuggingFace](https://huggingface.co/kim2548TH/Qwen4-35B-A3B-SubMoE-T2-GGUF) |
| `Qwen4-35B-A3B-SubMoE-T2` | `15.12 GB` (+11.52 GB n-gram) | 4–16 GB GPUs | Original 25-block splice, `76.63%` 29,793Q 5-task mean | [HuggingFace](https://huggingface.co/kim2548TH/Qwen4-35B-A3B-SubMoE-T2-GGUF) |
| `Qwen3-30B-A3B-SubMoE-T2` | `12.11 GB` (single file) | 4–16 GB GPUs | 30-block 4-bit splice on Unsloth donors | [HuggingFace](https://huggingface.co/kim2548TH/Qwen3-30B-A3B-SubMoE-T2-GGUF) |

---

## Quickstart (`submoe-serve`)

```bash
pip install git+https://github.com/KIM2548TH/submoe-splice
submoe-serve --model Qwen4-35B-A3B-SubMoE-T2-Fast-v2-00001-of-00002.gguf --ctx 65536 --auto-tune
```

Full card-by-card copyable `llama-server` commands (4 GB, 6 GB, 16 GB) are also in the interactive [SubMoE Explorer](https://kim2548th.github.io/submoe-explorer/?f=qwen#settings).

---

## Key Documentation & Paper

- **Technical Paper (PDF):** [`paper/submoe_splice.pdf`](../../paper/submoe_splice.pdf)
- **Core Thesis:** [`CORE_THESIS.md`](../../CORE_THESIS.md)
- **Model Cards:** [`docs/HF_MODEL_CARD_QWEN4_T2.md`](../../docs/HF_MODEL_CARD_QWEN4_T2.md) · [`docs/HF_MODEL_CARD_QWEN3_T2.md`](../../docs/HF_MODEL_CARD_QWEN3_T2.md)
- **`llama.cpp` Gate-Skip Patch & Integration:** [`docs/LLAMA_CPP_INTEGRATION.md`](../../docs/LLAMA_CPP_INTEGRATION.md) · [`patches/`](../../patches/)
- **Full Categorized Experiment Index (`Exp 01 – Exp 72`):** [`results/README.md`](../../results/README.md)

---

## Highlight Experiments

| Experiment | Summary | Link |
|---|---|---|
| **Exp 72** | `1,255`-item deterministic Agent/Tool/IFEval/HumanEval+/GSM8K/Thai leaderboard (`T2-Fast-v2 91.87%` ties `Q4_K_S 91.87%`, McNemar `p = 0.923`) | [`results/exp72_agent_eval/`](../../results/exp72_agent_eval/README.md) |
| **Exp 71** *(Negative)* | Zero-SGD Cholesky `W_down` pruning (`n_ff = 384/320`) fails Gate V3-0 (`+4%` out-of-sample MSE vs `+40%` required); proves stock `llama.cpp` loads `n_ff=320` at `+59%` speed | [`results/exp71_qwen4_v3_cholesky/`](../../results/exp71_qwen4_v3_cholesky/README.md) |
| **Exp 59** | `124K` follow-up latency on a 4 GB RTX 3050 Ti laptop: `1.30 s` / `0.61 s` to first word after `118K` doc read | [`results/exp59_follow_up/`](../../results/exp59_follow_up/README.md) |
| **Exp 58** | `submoe-serve` writes `2.1×` faster than `llama.cpp` defaults (`47.2` vs `22.3 tok/s`) on 4 GB laptop; 22% CPU gate-skip adds `~0%` for single user | [`results/exp58_skip_v2_laptop/`](../../results/exp58_skip_v2_laptop/README.md) |
| **Exp 56 & 57** | Real `64K` & `124K` filled-context runs on 4 GB laptop (`RTX 3050 Ti`) and 6 GB desktop (`GTX 1660 SUPER`) | [`results/exp56_laptop_v2/`](../../results/exp56_laptop_v2/README.md) · [`results/exp57_gtx1660s_124k/`](../../results/exp57_gtx1660s_124k/README.md) |
| **Exp 54 & 52** | End-to-end step timing breakdown (`CPU wait`, `command submit`, `CPU experts`, `copies`, `n-gram 0.1%`) | [`results/exp54_wait_profile/`](../../results/exp54_wait_profile/README.md) · [`results/exp52_step_profile/`](../../results/exp52_step_profile/README.md) |
| **Exp 46 & 44** | Full `29,793`-question 5-task evaluation + `T2-Fast-v2` recipe & `RX 9070 XT` speed sweep | [`results/exp46_speed/`](../../results/exp46_speed/README.md) · [`results/exp44_t2_fast/`](../../results/exp44_t2_fast/) |
