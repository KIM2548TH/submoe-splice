# Exp 58: what the script gives on a 4 GB laptop, and whether the skip patch adds anything

25 December 2026. RTX 3050 Ti Laptop 4 GB, Ryzen 5 6600H, 16 GB RAM, Linux, llama.cpp b13385 CUDA with our skip patch in the CPU library.
Model: T2-Fast-v2 shard 1 (15.28 GB) with Unsloth's 11.52 GB n-gram table as shard 2.

**Question.** How much faster is `submoe-serve` than llama.cpp with its own defaults? And does skipping 22 % of the gate-up rows (`SUBMOE_SKIP_TAU=0.10`) make v2 faster on top of that?

**Answer.** The script's settings write **2.1 times as fast** (22.3 to 47.2 tok/s) and read at about the same speed. The skip patch adds **nothing we can measure**.

![Writing and reading speed with defaults, with the script, and with the script plus skip](../../assets/laptop_script_skip_speed.png)

## 64K context (`steps.jsonl`)

Four prompts (code, SQL, Thai, English), 160 tokens each, twice per start. Two starts per row, in mirrored order. Reading is the second of two different 4,096-token texts.

| Setting | Writing, tok/s | Time per step | Reading, tok/s | VRAM |
|---|---|---|---|---|
| llama.cpp defaults, only `-c 65536` | 22.5 / 22.1 | 44.9 ms | 344 / 336 | 2,813 MiB |
| **`submoe-serve`** | **48.0 / 46.5** | 38.1 ms | 350 / 349 | 3,605 MiB |
| `submoe-serve` + skip 22 % | 46.9 / 44.2 | 38.8 ms | 358 / 370 | 3,605 MiB |

Most of the gain comes from guessing one word ahead (MTP): each step gives 1.80 words instead of 1. The step itself is 15 % shorter.

## 124K context, no cache, `-ub 1024` (`ab.jsonl`)

Here all experts run on the CPU, which is the best case for the skip.

| Skip | Time per step, each start | Read from the SSD while writing |
|---|---|---|
| off | 47.1, 42.8, 40.6 ms | 4.6, 2.4, 1.0 GB |
| 22 % | 41.3, 46.3, 42.2, 41.5 ms | 1.5, 3.8, 1.3, 1.3 GB |

- The time follows how much was read from the SSD, not the skip. The three skip starts that read 1.3 to 1.5 GB took 41.3 to 42.2 ms; the start without skip that read 1.0 GB took 40.6 ms.
- The skip changes the text a little, so MTP guesses a different number of words right (1.83 against 1.77 per step). Tokens per second would therefore flatter it. Time per step is the fair number.
- One more start without skip was stopped before it was ready, because the laptop was running out of memory. It is in the file.

## Why so little

- The patch can only skip the gate-up half of the work. The down matrix is stored by row in today's files, so its part cannot be skipped.
- In the kernel test of [Exp 46](../exp46_speed/README.md) this kind of skip was 3 to 6 % slower than no skip.
- Experts are only part of a step. Even a perfect 22 % skip of all expert work was estimated at about +3 % on a 6 GB card ([Exp 52](../exp52_step_profile/README.md)).

## Limits

- One laptop, short context while writing, two starts per row at 64K. Differences below about 5 % are within the spread between starts.
- "Defaults" means llama.cpp chooses the split between card and RAM and does not use MTP.

Tools: `tools/steps.py`, `tools/skip_ab.py`, `tools/figure.py`.
