# Exp 36: speed ceiling of a perfect, free neuron predictor (2026-12-24)
`half.py` keeps 256 of 512 neurons in every expert (gate/up rows, down columns) without requantizing. Text is nonsense; only speed counts. Stock llama.cpp b13385, same expert placement for the full and half files, order full/half/half/full.

Decode tok/s, RX 9070 XT + Ryzen 9950X (`ceiling.jsonl`):

| placement | model | full | half | ratio |
|---|---|---|---|---|
| 4 GB | T2 | 46.9 | 55.7 | 1.19 |
| 4 GB | Q3_K_XXS | 45.8 | 53.5 | 1.17 |
| 4 GB | Q4_K_S | 39.3 | 48.4 | 1.23 |
| 4 GB, 122,880-token context (1 run each) | T2 | 42.1 | 50.3 | 1.19 |
| 8 GB | T2 | 55.8 | 65.5 | 1.17 |
| 16 GB | T2 / Q3_K_XXS / Q4_K_S | 141.8 / 126.6 / 66.5 | 148.3 / 133.3 / 75.0 | 1.05 / 1.05 / 1.13 |

Laptop RTX 3050 Ti 4 GB, IQ2_XXS, CUDA (`laptop_k.jsonl`): no disk space for a half file, so 4 of 8 experts were used instead: about 31.4 -> 42.4 (1.35x). The cross-check (`out_cross.log`) shows that shortcut overstates the gain (1.26 vs 1.20 for the half file), so the laptop ceiling is estimated at about 1.27x, not measured.
CPU only: `laptop_cpu.txt`, `out_cpu.log`.
