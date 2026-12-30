# Independent test of `SubMoE-T2.gguf` on an 8 GB laptop GPU (stock llama.cpp)

Hardware: RTX 5060 Laptop GPU (8 GB), Ryzen 7 8745HX, 32 GB RAM, Windows 11.
Software: llama.cpp b13435 (CUDA 13.5 prebuilt), repo v2.7 (`b1cea9a`).

T2 was built with the repo's own command and tensor list:
`submoe-splice-gguf --hot-gguf GSQ-RCO-Q4_K_S --cold-gguf GSQ-RCO-IQ2_S --tensor-list configs/qwen4_t2_25tensors.json`
-> 15.123 GB shard 1 in 39 s (`t2_build.log`), matching the README. All three GSQ models use
`ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` as shard 2. It loaded in stock llama.cpp with no changes.

For reference I also tested Unsloth `UD-IQ2_XXS`, the 2-bit GGUF this machine already uses.
It has the same tokenizer (`gpt2`/`qwen4`, 248,320 tokens, no BOS) and the same 912 tensors,
so perplexities are comparable token for token.

## Quality: `llama-perplexity`, `-c 512 -fa on`, same texts as Exp 16

EN = WikiText-2 test (lines > 30 chars, 48 chunks = 24,576 tokens), Python = `python_code_instructions_18k_alpaca`
(32 chunks), Thai = Thai Wikipedia 20231101 (32 chunks). Logs in `ppl/`, script `t2_ppl.sh`.

| Model | Shard 1 + shard 2 | EN | Python | Thai |
|---|---|---|---|---|
| GSQ-RCO IQ2_S | 13.39 + 21.76 GB | 7.388 ± 0.181 | 1.842 ± 0.032 | 15.147 ± 0.537 |
| **SubMoE-T2** | 15.12 + 21.76 GB | **7.278** ± 0.178 | **1.830** ± 0.031 | **14.709** ± 0.517 |
| GSQ-RCO Q4_K_S | 20.92 + 21.76 GB | 7.082 ± 0.172 | 1.828 ± 0.031 | 14.269 ± 0.506 |
| Unsloth UD-IQ2_XXS | 11.88 + 11.52 GB | **6.592** ± 0.148 | **1.804** ± 0.029 | **13.806** ± 0.464 |

- The repo's Exp 16 L4 numbers reproduce: IQ2_S 7.388 (repo 7.390), Q4_K_S 7.082 (repo 7.096). T2 came out at 7.278 (repo 7.320).
- T2 closes **36% (EN) / 89% (Python) / 50% (Thai)** of the IQ2_S -> Q4_K_S gap, for +1.73 GB. All three move the same way, but the EN gap (0.11) is smaller than one standard error (~0.18).
- **Unsloth UD-IQ2_XXS beats every GSQ-RCO build here, including Q4_K_S, at 23.4 GB total vs 36.9 GB for T2.** Perplexity alone does not prove it is closer to BF16 (Unsloth's calibration data may favour Wikipedia-like text), but it also wins on Python and Thai. KL divergence against BF16 would settle it.

## Speed: `llama-bench -fitt 768 -fa 1 -ctk q4_0 -ctv q4_0 -p 512 -n 128 -r 5`

`-fitt 768` lets llama.cpp place as many layers as fit in the 8 GB GPU. Medians of 5 runs, 30 s cool-down
between models, GPU 48-53 °C. Raw JSON in `speed/`.

| Model | pp512 (tok/s) | tg128 (tok/s) | tg128 runs |
|---|---|---|---|
| GSQ-RCO IQ2_S | 569 | 28.4 | 24.7, 27.1, 28.4, 28.6, 28.8 |
| **SubMoE-T2** | 492 | **30.2** | 27.7, 29.7, 30.4, 30.8, 30.2 |
| GSQ-RCO Q4_K_S | 357 | 24.4 | 15.5, 20.3, 24.4, 24.9, 24.8 |
| Unsloth UD-IQ2_XXS | **719** | 27.7 | 25.8, 27.7, 28.2, 24.9, 27.9 |

- On an 8 GB GPU, T2 generates as fast as the 2-bit models (27.7-30.2 tok/s, within run-to-run noise) and ~24% faster than Q4_K_S. Prefill is 31% slower than UD-IQ2_XXS.
- A first pass with `-ncmoe 40` (all experts in RAM) gave unstable numbers that fell run after run (T2 tg 19.4 -> 9.7 -> 5.4 tok/s), so those numbers are not in the table.
- **Correction, 30 December 2026:** this page used to blame that slowdown on paging, because the GSQ models total 35-43 GB with the Q8_0 n-gram table and this machine has 32 GB RAM. The raw data does not support that. UD-IQ2_XXS, 23.4 GB in total, slowed down in the same way in the same pass (tg 19.3 -> 12.6 -> 9.7 tok/s). The cause is not known, and this test does not show that a smaller n-gram shard is faster on a 32 GB machine.

## Takeaways
1. T2 does what the v2.6 README says within the GSQ-RCO family: a drop-in GGUF between IQ2_S and Q4_K_S in size and quality, with 2-bit-class generation speed on an 8 GB GPU.
2. The base checkpoint matters more than the splice here. Unsloth's smaller UD-IQ2_XXS is better than all GSQ builds on these texts. Worth testing next: a T2 spliced from **UD-Q4_K_M + UD-IQ2_XXS** (the splicer accepts any pair), and comparisons against other ~15 GB builds (GSQ `Q2_K_XL` / `IQ3_XXS`, Unsloth `UD-IQ3_XXS`).
