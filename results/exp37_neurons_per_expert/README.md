# Exp 37: how many of an expert's 512 neurons work per token (2026-12-24)
Real Qwen4-35B-A3B Q4_K_S, 57,344 tokens, 18.3 M expert calls, 40 layers (`actstat.cpp`). Contribution of neuron j = |silu(gate_j) * up_j| * ||W_down column j||, shares are of its square. The keep runs zero the other neurons for real, choosing with full knowledge (an upper bound for any predictor).

Mean neurons per call: gate > 0: 140; 90 / 95 / 99 % of the contribution: 127 / 180 / 287. English, Python and Thai agree within 4. Single calls at 99 %: 5th to 95th percentile about 222 to 340.

PPL change against no skipping, 95 % bootstrap interval over chunks:

| kept | skipped | EN | PY | Thai |
|---|---|---|---|---|
| 287 (99 %) | 44 % | +0.9 (0.4..1.4) | +0.3 (-0.1..0.7) | +0.2 (-0.5..0.9) |
| 180 (95 %) | 65 % | +4.7 (3.9..5.6) | +1.7 (1.1..2.4) | +3.3 (2.4..4.2) |
| 127 (90 %) | 75 % | +11.4 | +4.4 | +7.8 |
| gate > 0 only | 73 % | +84 | +41 | +83 |

PPL only: no generation or multiple-choice test was run.

## Selecting neurons by `up` (FloE, arXiv 2505.05950) or by `gate` (our rule)
Same number of neurons kept in every call, both rules read one matrix in full (`floe.jsonl`). Fixed top K instead of FloE's per-expert threshold, and its INT2 `up` and look-ahead predictor were not reproduced. PPL change against no skipping, %:

| kept | rule | EN | PY | Thai |
|---|---|---|---|---|
| 287 | gate | +3.8 | +1.7 | +0.2 |
| 287 | up | +3.2 | +0.9 | +3.9 |
| 180 | gate | +18.6 | +7.5 | +10.6 |
| 180 | up | +12.4 | +4.1 | +14.3 |

`up` against `gate`, 95 % interval: at 287, EN -1.7..0.7, PY -1.6..0.0, Thai +2.4..+5.0; at 180, EN -6.8..-3.5, PY -4.2..-2.0, Thai +1.5..+5.1. `up` is better on English and code when skipping a lot, and worse on Thai at both levels.
