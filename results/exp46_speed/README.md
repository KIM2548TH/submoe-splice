# Exp 46 (speed part): does skipping get faster at large batch, and is a trained selector worth it? (2026-12-25)
Nillapat, SubMoE-T2-Fast-v2 tensors unless noted.

## Expert kernel on CPU, measured (`skip_time.cpp`, `skip_batch.cpp`, `sel_batch.cpp`)
llama.cpp `vec_dot` on the real tensors, 8 threads, 3 timed runs, speedup against dense. `down` is charged at exactly (1 - skip), which today's row-major GGUF cannot do, so every skip row is optimistic.

| tokens per expert | 9950X dual35 | 9950X triple35 | i9-7980XE dual35 | i9-7980XE triple35 | i9 trained selector 44 % | same, selection free |
|---|---|---|---|---|---|---|
| 1 | 1.10 | 0.91 | 1.11 | 0.83 | 1.22 | 1.32 |
| 4 | 1.07 | 0.89 | 1.15 | 0.82 | 1.35 | 1.51 |
| 16 | 1.07 | 0.86 | 1.17 | 0.82 | 1.44 | 1.64 |

- Triple as designed (2-bit plane + exact gate of the kept rows) is slower than no skipping in all 24 cases (0.75 to 0.92), at 22 % and 35 %.
- `up`-only skip at 22 %, the only kind that works on today's files, is also slower (0.94 to 0.97).
- Trained selector: rank-64 int8 predictor with random numbers. Timing only; nobody has trained one, so its quality is unknown.

## Ceiling end to end: T2 against a file with half the neurons removed (llama-server, RX 9070 XT)
| | full | half | ratio |
|---|---|---|---|
| all on GPU, 1 request (2nd run) | 132 | 137 | 1.04 |
| all on GPU, 16 requests, total | 344 | 391 | 1.14 |
| all on GPU, prefill (2nd run) | 3,720 | 4,504 | 1.21 |
| experts on 9950X, 1 request | 44.9 | 54.7 | 1.22 |
| experts on 9950X, 8 requests, total | 106.9 | 149.6 | 1.40 |

4 requests on GPU was too noisy to use (253 to 327 for the same file). 32 requests with experts on CPU: the half file hung, no result.
In `slurm_46f_4964.log` ignore the `"experts": "gpu"` lines: the full file spilled out of VRAM. `slurm_46f2_4968.log` is the valid rerun.

## Whole-model decode estimate, experts on CPU (`to_e2e.py`: kernel speedup x expert share 0.36 / 0.57; not measured)
| | 1 request | 8 requests |
|---|---|---|
| triple35 as designed | -3 to -7 % | -5 to -11 % |
| dual35 | +3 to +4 % | +6 % |
| trained selector 44 % | +7 % (selection free: +10 %) | +11 % (+16 %) |

The selector kernel was timed on the i9 and the expert share on the 9950X. No skip kernel was timed on a GPU here.
MTP and ubatch: `mtp16.jsonl`.

## Quality of the skip modes on 57K tokens (`quality/`, job 4969)
Perplexity change against the same model without skipping, with 95 % ranges from a paired bootstrap over 48 / 32 / 32 text chunks. The exam part of the job is below.

| model | mode | English | Python | Thai |
|---|---|---|---|---|
| T2-Fast-v2 | dual 22 % | +0.2 [-0.2, +0.6] | +0.1 [-0.2, +0.4] | -0.1 [-0.6, +0.5] |
| T2-Fast-v2 | triple 22 % | +1.1 [+0.4, +1.7] | +0.3 [0.0, +0.7] | +2.3 [+1.6, +3.0] |
| T2-Fast-v2 | dual 35 % | +1.0 [+0.5, +1.6] | +1.0 [+0.6, +1.3] | +0.5 [-0.3, +1.3] |
| T2-Fast-v2 | triple 35 % | +2.1 [+1.2, +2.9] | +1.2 [+0.6, +1.8] | +5.3 [+4.2, +6.5] |
| T2-Fast-v2 | triple 35 %, corrected (`t2b_bp_mf`) | +2.2 [+1.0, +3.3] | +1.3 [+0.6, +2.0] | +1.9 [+0.5, +3.3] |
| T2 | dual 22 % | -0.1 [-0.6, +0.4] | +0.2 [-0.1, +0.5] | -0.3 [-0.8, +0.2] |
| T2 | triple 22 % | +0.5 [-0.2, +1.2] | +0.5 [0.0, +0.9] | +1.6 [+0.9, +2.4] |
| T2 | triple 22 %, corrected | +0.7 [-0.2, +1.5] | +0.5 [+0.1, +0.9] | -0.7 [-1.8, +0.4] |

At the same skip rate the 2-bit triple loses more than dual in most columns, and it is also slower than not skipping (timings above).

## Quality of the skip modes on 1,885 questions (`quality/lm_*.scores.json`, job 4969)
Average over the five tasks. "Change" is against the same model without skipping in the same job, with a 95 % range from a paired bootstrap (`tools/pairfull.py`).

| model | mode | score | change | p |
|---|---|---|---|---|
| T2-Fast-v2 | no skip | 75.99 | | |
| T2-Fast-v2 | dual 22 % | 75.55 | -0.45 [-1.44,+0.52] | 0.370 |
| T2-Fast-v2 | dual 35 % | 73.96 | -2.04 [-3.33,-0.82] | 0.002 |
| T2-Fast-v2 | triple 22 % | 74.82 | -1.17 [-2.42,-0.00] | 0.050 |
| T2-Fast-v2 | triple 35 % | 74.40 | -1.59 [-2.94,-0.30] | 0.017 |
| T2-Fast-v2 | triple 35 %, corrected | 74.05 | -1.95 [-3.52,-0.46] | 0.012 |
| T2 | no skip | 74.41 | | |
| T2 | dual 22 % | 74.55 | +0.14 [-0.98,+1.24] | 0.801 |
| T2 | triple 22 % | 73.74 | -0.68 [-1.83,+0.45] | 0.234 |
| T2 | triple 22 %, corrected | 74.09 | -0.33 [-1.66,+0.94] | 0.630 |

T2-Fast-v2 against T2, both without skipping: +1.58 [+0.11,+3.01] p=0.035.

## Full exam, 29,793 questions (`full_exam/`, job 4970)

| model | mode | average of five tasks | all questions |
|---|---|---|---|
| T2-Fast-v2 | no skip | 76.62 | 80.58 |
| T2-Fast-v2 | dual 22 % | 76.37 | 80.59 |
| T2 (15.12 GB) | no skip | 76.63 | 80.77 |
| Q4_K_S (20.92 GB) | no skip | 76.52 | 81.37 |
| Q3_K_XXS (14.46 GB) | no skip | 75.91 | 80.32 |

Skipping 22 % changes the average by -0.25 [-0.71,+0.20] p=0.266.

Against Q3_K_XXS (last two numbers: questions only one of the two gets right, sign test):

| model | average of five tasks | all questions |
|---|---|---|
| T2-Fast-v2 | +0.70 [+0.22,+1.20] p=0.005 | +0.27 (696 against 617, p=0.029) |
| T2 | +0.72 [+0.07,+1.37] p=0.032 | +0.45 (1,292 against 1,157, p=0.006) |
| Q4_K_S | +0.61 [-0.05,+1.24] p=0.076 | +1.05 (1,337 against 1,023, p<0.0001) |

**T2-Fast-v2 is not better than T2 on the full exam.** The average differs by -0.01 [-0.65,+0.59] p=0.981, and v2 gets 0.19 points fewer questions right (1,177 against 1,233 questions that only one of them answers, p=0.25).
The lead on the 1,885-question subset (+2.08 in Exp 44, +1.58 in job 4969) does not hold up.
Q4_K_S against T2: average -0.11 [-0.78,+0.51] p=0.746, all questions +0.61 (1,239 against 1,060, p=0.0002).

Q4_K_S minus T2-Fast-v2 (no skip), same questions (`tools/pairfull.py`; the last column is a sign test on the questions where only one model is right, normal approximation):

| task | questions | difference | only Q4_K_S right | only v2 right | p |
|---|---|---|---|---|---|
| ARC-Challenge | 1,172 | -0.60 | 55 | 62 | 0.52 |
| BoolQ | 3,270 | -0.83 | 118 | 145 | 0.096 |
| HellaSwag | 10,042 | +1.58 | 302 | 143 | <0.0001 |
| MMLU | 14,042 | +0.93 | 677 | 547 | 0.0002 |
| WinoGrande | 1,267 | -1.58 | 98 | 118 | 0.17 |
| average of five tasks | | -0.10 [-0.73,+0.51] | | | 0.738 |
| all questions | 29,793 | +0.79 | 1,250 | 1,015 | <0.0001 |

The average of the five tasks is a tie. Counted per question, Q4_K_S is better, and its lead comes from HellaSwag and MMLU.
The 1,885-question subset showed v2 ahead by 1.27 (p=0.077); the full exam does not confirm that lead.
