# Exp 48: batch size on a real 6 GB home PC (2026-12-25)
GTX 1660 SUPER 6 GB (PCIe 3 x16), i7-11700, 32 GB RAM, Windows, llama.cpp b13683 CUDA, SubMoE-T2 with the IQ4_NL shard 2, `-cmoe`, q4_0 KV, MTP `n_max=1`, cache share 0.90, 8 threads. Script: `ub1660.py`.

Prefill: two different 8,192-token pieces of the Exp 42b text, one request each. Decode: second of two identical 200-token requests after a warm-up. One server start per row, so differences of a few percent mean nothing. VRAM is what the server added at the end of the row.

| context | `-ub` | expert cache MiB | `-lm` | prefill tok/s (2 texts) | decode tok/s code / Thai | VRAM MiB |
|---|---|---|---|---|---|---|
| 64K | 1024 | 2100 | auto | 178 / 175 | 46.2 / 41.7 | 5,123 |
| 64K | 1024 | 2100 | none | 177 / 176 | 36.6 / 33.9 | 5,117 |
| 64K | 2048 | 1700 | auto | 174 / 173 | 44.7 / 38.5 | 5,388 |
| 64K | 2048 | 1700 | none | 144 / 144 | 20.5 / 33.2 | 5,720 |
| 124K | 256 | 1800 | auto | 120 / 116 | 41.7 / 38.9 | 5,241 |
| 124K | 1024 | 1600 | auto | 176 / 174 | 43.2 / 39.0 | 5,725 |
| 124K | 1024 | 1400 | auto | 176 / 174 | 44.6 / 38.0 | 5,583 |
| 124K | 2048 | 1400 | none | 130 / 139 | 35.3 / 17.4 | 5,731 |
| 124K | 256 | off | auto | 101 / 100 | 24.2 / 21.1 | 3,377 |
| 124K | 1024 | off | auto | 158 / 162 | 24.3 / 21.2 | 3,683 |
| 124K | 2048 | off | auto | 182 / 187 | 24.2 / 21.3 | 4,217 |

- 6 GB: `-ub 1024` is the best setting that keeps the cache. At 124K, 256 with a 1,800 MiB cache reads 118 tok/s, 1024 with 1,400 MiB reads 175.
- `-ub 2048` is only faster with the cache off, which halves decode. With a cache the card is nearly full (5.9 of 6 GB) and prefill does not improve.
- `-lm none` (experts in plain RAM) made decode about 20 % slower here at `-ub 1024`, the opposite of Exp 47 on Linux. **Corrected by [Exp 50](../exp50_gtx1660s_in_graph/README.md):** the CPU share of 0.90 was the wrong setting for this mode. With a share of 0 and a 2,500 MiB cache it is 10 % faster than the default loading.
- 4 GB: `-ub 1024` needs 306 MiB more than 256, as much as the whole cache in the 4 GB recipe. Not changed.
- Answers: with the same cache, `-ub 256` and `2048` gave identical text for both prompts. Different cache sizes give different wording, because other experts run on the CPU.

## T2-Fast-v2 against T2 on the same PC
64K, `-ub 1024`, 2100 MiB cache, `-lm auto`, same prompts, one server start per row, order T2, v2, v2, T2. Raw data: `exp48_v2_vs_t2.jsonl`. Both values of each pair are shown (decode after the same warm-up).

| run | prefill tok/s | decode code | decode Thai | VRAM MiB |
|---|---|---|---|---|
| T2, first | 178.3 / 175.8 | 41.3 / 45.4 | 38.0 / 40.3 | 5,310 |
| v2, first | 130.9 / 187.5 | 47.2 / 49.3 | 40.8 / 41.5 | 5,302 |
| v2, second | 188.2 / 186.5 | 48.2 / 49.4 | 41.4 / 42.1 | 5,312 |
| T2, second | 173.5 / 171.9 | 42.6 / 45.7 | 36.9 / 39.3 | 5,310 |
| **median T2 -> v2** | 174.7 -> 187.0 (+7 %) | 44.0 -> 48.7 (+11 %) | 38.6 -> 41.5 (+7 %) | same |

- The 130.9 is the very first request after v2 had been copied to the disk; it did not come back. With it, the mean prefill is a tie (174.9 and 173.3).
- One code prompt and one Thai prompt only, and the two models write different text, which changes how often MTP guesses right. Read it as "v2 is not slower, probably a little faster".

**Real 120K prompt, v2, new recipe** (124K context, `-ub 1024`, 1400 MiB cache; the text of Exp 42b, 120,003 tokens): prefill **165.2 tok/s (12.1 min)**, needle found, next answer on the filled context 35.4 tok/s, 5,686 MiB added on top of 187 MiB idle. Exp 42b with T2 and the old recipe (`-ub 256`, 1800 MiB): 101.8 tok/s (19.6 min) and 34.6 tok/s. Model and recipe both changed between the two; one run each.

Not tested: 8 GB cards, and 32K context at `-ub 1024`.

`laptop_4gb.jsonl` (RTX 3050 Ti) is not valid: a video render was using the same GPU, and three of the four settings failed for lack of VRAM.
