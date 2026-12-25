# Exp 57: T2-Fast-v2 at 124K and with real long prompts on a GTX 1660 SUPER

25 December 2026. GTX 1660 SUPER 6 GB (2019, no tensor cores, PCIe 3 x16), i7-11700, 32 GB RAM, Windows, llama.cpp b13683 CUDA.
Model: T2-Fast-v2 shard 1 (15.28 GB) with Unsloth's 11.52 GB n-gram table. `-cmoe`, q4_0 KV, MTP guessing one word, one user.

**Question.** What does v2 do on this card at 124K, does the faster mode of [Exp 50](../exp50_gtx1660s_in_graph/README.md) also help there, and how long does a real long prompt take?

**Answer.** It reads at about 155 tok/s, so a real 120,000-token prompt takes 13 minutes, and then writes 33 to 38 tok/s. At 124K the two cache modes are equally good; the mode of Exp 50 is no longer clearly better.

## Long prompts (`filled.jsonl`)

Same text as in [Exp 56](../exp56_laptop_v2/README.md), with a door code hidden in the middle. The model found it in all three runs. One run each, then 256 tokens of Python and of Thai.

| Context, prompt | Setting | Reading | Time to read | Writing, code / Thai | VRAM in use |
|---|---|---|---|---|---|
| 124K, 120,040 tokens | cache 1400, share 0.90 | 155 tok/s | 12 min 54 s | 37.7 / 33.3 tok/s | 5,853 MiB |
| 124K, 120,040 tokens | cache 1300, share 0, `-lm none` | 153 tok/s | 13 min 6 s | 36.4 / 35.5 tok/s | 5,759 MiB |
| 64K, 60,049 tokens | cache 2500, share 0, `-lm none` | 154 tok/s | 6 min 31 s | 43.9 / 41.1 tok/s | 5,799 MiB |

Exp 48 read another 120,003-token text at 165 tok/s (12 min 6 s), also one run.

## Short prompts at 124K (`short.jsonl`)

Reading: two different texts of 8,192 tokens. Writing: two answers each. The context is almost empty while writing.

| Setting | `-ub` | Reading, tok/s | Writing code | Writing Thai | VRAM in use |
|---|---|---|---|---|---|
| no cache | 1024 | 163 / 169 | 33.4 / 33.2 | 29.2 / 29.3 | 4,098 MiB |
| no cache | 2048 | 186 / 194 | 33.2 / 31.6 | 28.4 / 28.7 | 4,304 MiB |
| no cache, `-lm none` | 2048 | 199 / 203 | 32.5 / 31.6 | 27.5 / 27.9 | 4,193 MiB |
| **cache 1400, share 0.90** | 1024 | 183 / 183 | 43.8 / 46.3 | 39.4 / 43.4 | 5,908 MiB |
| **cache 1300, share 0, `-lm none`** | 1024 | 178 / 176 | 43.6 / 44.4 | 44.7 / 46.4 | 5,799 MiB |

At 64K without a cache (`plain64.jsonl`): reading 166 / 171, code 33.1 / 32.7, Thai 28.1 / 28.9 tok/s, 3,297 MiB.

## Why is reading slow here?

The 4 GB RTX 3050 Ti laptop of Exp 56 reads the same text three times as fast (483 tok/s). While reading, this card is 90 to 98 % busy but draws only 64 to 65 W of its 125 W. So the card itself is the limit, not the CPU or the PCIe slot.
The card has no tensor cores and the laptop card does. We did not test whether that is the reason.

## Limits

- One PC. The long prompts are one run each.
- "VRAM in use" includes 318 to 432 MiB that Windows and other programs already used.

Tool: `tools/g1660.py` (needs `BENCH_DIR_WIN` and `BENCH_DIR_WSL`). The long text is `text.json`, made from this repo at revision `0aa6033`.
