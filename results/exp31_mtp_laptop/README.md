# Exp 31: MTP on the laptop (RTX 3050 Ti 4 GB, Ryzen 5 6600H, llama.cpp b13385 Vulkan, UD-IQ2_XXS, experts on CPU, 128K context allocated)
128 greedy tokens per run after a discarded warm-up; 4 runs per cell, passes in opposite order. Median tok/s:

| draft n_max | code | Thai | ms per step | accepted/drafted code | Thai |
|---|---|---|---|---|---|
| 0 | 21.36 | 21.41 | 46 | - | - |
| 1 | 23.80 | 21.43 | 76 | 58/69 | 50/76 |
| 2 | 22.45 | 19.59 | 102 | 73/106 | 64/123 |
| 3 | 21.96 | 16.73 | 126 | 82/134 | 68/171 |

One prompt per language. Expert time per step, from the single earlier run with the timer: ~18-19 ms without MTP, ~35 ms at 1, ~66-70 ms at 3, i.e. it grows with the number of verified tokens.
