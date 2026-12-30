# SubMoE Experiment Index

Experiments are separated cleanly by model family:
- **Qwen4-35B-A3B & Qwen3-30B (`SubMoE-Splice`):** listed below (`results/` — kept in-place to preserve all published HuggingFace, Reddit, and Explorer links).
- **SubMoE-Inkling (from Inkling-2-Mini):** see [`models/inkling-2-mini/results/`](../models/inkling-2-mini/results/) and [`models/inkling-2-mini/paper/technical_report.md`](../models/inkling-2-mini/paper/technical_report.md).

---

## 1. Flagship Benchmarks & Splicing Quality (`Qwen4` / `Qwen3`)

| Exp | Topic | Key Outcome | Path |
|---|---|---|---|
| **Exp 72** | `1,255`-item Agent, Tool-Calling, IFEval, HumanEval+, GSM8K & Thai Eval | **`T2-Fast-v2 (15.28 GB)` ties `Q4_K_S (20.92 GB)` at `91.87%` Macro** (`p = 0.9227`, `100%` Thai Agent) | [`exp72_agent_eval/`](exp72_agent_eval/README.md) |
| **Exp 46** | Full `29,793`-question 5-task evaluation + `RX 9070 XT` speed sweep | `T2-Fast-v2` `76.62%` vs `Q4_K_S` `76.52%` task mean (`-0.79 pp` micro); `142 tok/s` at `128K` | [`exp46_speed/`](exp46_speed/README.md) |
| **Exp 44** | `SubMoE-T2-Fast-v2` whole-tensor splice recipe (`15.28 GB`) | Replaces `IQ2/IQ1` blocks with faster `Q2_0/Q2_K` blocks without quality regression | [`exp44_t2_fast/`](exp44_t2_fast/) |
| **Exp 36–38** | Unsloth & `IQ4_NL` / Qwen3-30B splicing comparisons | Donor & format ablation across `Qwen4` and `Qwen3-30B` | [`qwen4_exp36_unsloth_t2/`](qwen4_exp36_unsloth_t2/) · [`qwen4_exp38_t2_iq4nl/`](qwen4_exp38_t2_iq4nl/) |
| **Exp 23** | `124K` Needle-in-a-Haystack & paired `lm-eval` verification | Verified long-context recall & paired accuracy | [`qwen4_exp23_124k_niah_and_paired_lmeval.json`](qwen4_exp23_124k_niah_and_paired_lmeval.json) |

## 2. Consumer Hardware Speed, Long-Context & Profiling (`4 / 6 / 8 / 16 GB`)

| Exp | Hardware | Key Outcome | Path |
|---|---|---|---|
| **Exp 59** | `RTX 3050 Ti` Laptop `4 GB`, `16 GB` RAM | `124K` follow-up after `118K` doc read: **`0.61–1.30 s` to first word**, `34.6–35.4 tok/s` | [`exp59_follow_up/`](exp59_follow_up/README.md) |
| **Exp 58** | `RTX 3050 Ti` Laptop `4 GB`, `16 GB` RAM | `submoe-serve` writes **`2.1×` faster** than `llama.cpp` defaults (`47.2` vs `22.3 tok/s`) | [`exp58_skip_v2_laptop/`](exp58_skip_v2_laptop/README.md) |
| **Exp 57** | `GTX 1660 SUPER` `6 GB`, `32 GB` RAM | Real `120K` filled context (`124K` window): `155 tok/s` read, `33–38 tok/s` write | [`exp57_gtx1660s_124k/`](exp57_gtx1660s_124k/README.md) |
| **Exp 56** | `RTX 3050 Ti` Laptop `4 GB`, `16 GB` RAM | Real `64K` & `124K` filled prompts (`480 tok/s` read, `37–45 tok/s` write); fixes `-ub 1024` | [`exp56_laptop_v2/`](exp56_laptop_v2/README.md) |
| **Exp 55** | Auto-tuner (`submoe-serve --auto-tune`) | Automated hardware probing and flag search (`2 min` on `RTX 2080 Ti`) | [`exp55_auto_tuner/`](exp55_auto_tuner/README.md) |
| **Exp 54 & 52** | `GTX 1080 Ti` (6 GB cap) + `i9-7980XE` | Full step-time breakdown (`GPU wait 37%`, `submit 22%`, `CPU experts 17–20%`, `n-gram 0.1%`) | [`exp54_wait_profile/`](exp54_wait_profile/README.md) · [`exp52_step_profile/`](exp52_step_profile/README.md) |
| **Exp 48 & 50** | `GTX 1660 SUPER` `6 GB` | `v2` vs `T2` batch & in-graph cache tuning (`48.7 / 41.5 tok/s`) | [`exp48_gtx1660s_batch/`](exp48_gtx1660s_batch/README.md) · [`exp50_gtx1660s_in_graph/`](exp50_gtx1660s_in_graph/README.md) |
| **Exp 30–33, 47** | `4 / 6 / 8 GB` tiers & prefill tuning | Multi-tier E2E speed sweeps, MTP tuning, small-GPU prefill | [`exp33_e2e_4_6_8gb/`](exp33_e2e_4_6_8gb/README.md) · [`exp47_prefill_small_gpu/`](exp47_prefill_small_gpu/README.md) |
| **Independent** | Community `RTX 5060 Laptop` & `Colab A100` | Third-party verification runs | [`independent_rtx5060_inkling/`](independent_rtx5060_inkling/README.md) · [`independent_rtx5060_t2/`](independent_rtx5060_t2/README.md) · [`independent_colab_a100/`](independent_colab_a100/README.md) |

## 3. Published Negative Results (What Did *Not* Work)

| Exp | Idea Tested | Verdict | Path |
|---|---|---|---|
| **Exp 71** | Zero-SGD Ridge Cholesky `W_down` recovery for a neuron-pruned `Qwen4` (`n_ff = 384/320`) | **NO-GO:** `+47–50%` train MSE collapses to `+3.8–4.5%` val (`6–10×` worse than unpruned `Q3_K` `W_down`); stock `llama.cpp` loading of `n_ff=320` proved `+59%` speed | [`exp71_qwen4_v3_cholesky/`](exp71_qwen4_v3_cholesky/README.md) |
| **Exp 58** | `22%` CPU gate-up neuron skip on 4 GB laptop (`T2-Fast-v2`) | **No measurable single-user gain** (may still help batched `L4` serving at `B=8..32`) | [`exp58_skip_v2_laptop/`](exp58_skip_v2_laptop/README.md) |
| **Exp 51** | Dynamic MTP draft-length controller | No net gain over fixed `--spec-draft-n-max` | [`exp51_dynamic_mtp/`](exp51_dynamic_mtp/README.md) |
| **Exp 49** | Expert grouping for next-expert prediction | Did not improve prediction accuracy | [`exp49_expert_prediction/`](exp49_expert_prediction/README.md) |
| **Exp 45** | Triple-Skip CPU kernel | Slower in all 24 CPU timings | [`exp45_tripleskip/`](exp45_tripleskip/) |
| **Exp 27–29, 36–37** | CPU integer AXPY & neuron-level skip ceiling | Bottleneck characterization on CPU & GPU | [`exp29_cpu_integer_axpy/`](exp29_cpu_integer_axpy/) · [`exp37_neurons_per_expert/`](exp37_neurons_per_expert/README.md) |
