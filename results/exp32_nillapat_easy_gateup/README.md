# Exp 32: easy-to-decode gate/up, and Q4/Q2/T2/Q3_K_XXS baselines in one harness (nillapat, 2x RX 9070 XT, patched llama.cpp b13385)
Same 57,344-token PPL suite as Exp 26b and same 1,885 questions as Exp 23/28 (ARC and HellaSwag graded with acc_norm). Skip rule: |SiLU(gate)| < per-layer quantile.
Read cost = expert bits read per weight. "column down" lets skipped neurons save W_down reads too; stock GGUF W_down is row-major, so only `up` is saved there.

| model | skip | read bpw | EN | PY | Thai | lm-eval macro |
|---|---|---|---|---|---|---|
| Q4_K_S | 0 | 4.21 | 8.421 | 2.159 | 17.427 | 75.09 |
| T2 | 0 | 2.93 | 8.596 | 2.166 | 17.716 | 74.28 |
| IQ2_S | 0 | 2.50 | 8.704 | 2.172 | 18.269 | 74.13 |
| Q3_K_XXS | 0 | 2.62 | 8.691 | 2.165 | 18.452 | 74.73 |
| Q3_K_XXS | 22% | 2.43 (2.23 if W_down were column-major) | 8.646 | 2.164 | 18.402 | 75.46 |
| T2 gate/up + v4.0 W_down | 22% | 2.56 | 8.884 | 2.176 | 17.797 | 73.96 |
| Q3_K_XXS gate/up + T2 W_down | 22% | 2.45 (2.25) | 8.709 | 2.170 | 18.293 | - |
| Q3_K_XXS gate/up + v4.0 W_down | 22% | 2.29 | 8.927 | 2.178 | 18.474 | 74.30 |
| Q3_K_XXS gate/up + v4.0 W_down | 35% | 2.05 | 9.045 | 2.197 | 18.543 | 73.40 |
| Q3_K_XXS gate/up + v3.2 W_down | 22% | 2.42 | 8.787 | 2.176 | 18.810 | - |

The `eff` column in out/ppl_vs_*.txt assumes column-major W_down for every model. Paired intervals: out/ppl_vs_*.txt, out/lm_paired.txt. No speed was measured here.
W_down variants were carried as Q8_0 (adds 2-3e-5 relative squared error against 0.03-0.10 from the quantization itself).
