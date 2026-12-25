# Exp 56: SubMoE-T2-Fast-v2 on a real 4 GB laptop

25 December 2026. RTX 3050 Ti Laptop 4 GB (60 W), Ryzen 5 6600H, 16 GB RAM, Linux, llama.cpp b13385 CUDA.
Model: T2-Fast-v2 shard 1 (15.28 GB) with Unsloth's 11.52 GB n-gram table as shard 2. Experts in RAM (`-cmoe`), q4_0 KV, MTP guessing one word, 6 threads, one user (`-np 1`). The long prompts also used `-cram 0`, which keeps no old chats in RAM.
The laptop had just been restarted. The screen runs on the AMD graphics, so all 4 GB were free.

**Question.** How fast is v2 at 64K and 124K context on a 4 GB card, and does the old 4 GB recipe still hold?

**Answer.** It reads a real 120,000-token prompt in about 4 minutes and then writes 37 to 38 tok/s. The old recipe does **not** hold: its 300 MiB expert cache runs out of VRAM at 124K with v2.
A bigger batch is a better use of the free VRAM than a cache there: `-ub 1024` reads about twice as fast as `-ub 256`.

![Reading speed by batch size at 124K, and the long-prompt result](../../assets/laptop_4gb_124k.png)

## Long prompts (`filled.jsonl`)

This repo's own documents and code, with a door code hidden in the middle. The model had to find the code, then wrote 256 tokens of Python and of Thai on top of the filled context. It found the code in all five runs.

| Context, prompt | Setting | Reading | Time to read | Writing, code / Thai | VRAM |
|---|---|---|---|---|---|
| 64K, 60,049 tokens | cache 700, share 0.90, `-ub 512` | 340 / 341 tok/s | 177 / 176 s | **44.5 / 40.1**, again 45.1 / 40.2 tok/s | 3,527 MiB |
| 64K, 60,049 tokens | no cache, `-ub 1024` | **480 tok/s** | **125 s** | 42.8 / 33.7 tok/s (one run) | 3,029 MiB |
| 124K, 120,040 tokens | no cache, `-ub 1024` | **483 / 477 tok/s** | **248 / 252 s** | **37.2 / 38.5**, again 36.8 / 37.7 tok/s | 3,635 MiB |

## Short prompts (`short.jsonl`)

Reading: two different texts of 4,096 tokens. The first one is slower because parts of the model still come from the SSD. Writing: 192 tokens of code and of Thai. One run each unless noted.

| Context | Cache MiB, share | `-ub` | Reading, tok/s | Writing, code / Thai | VRAM MiB |
|---|---|---|---|---|---|
| 64K | none | 256 | 176 / 233 | 45.7 / 40.2 | 2,835 |
| 64K | 600, 0.80 | 256 | 201 / 232 | 47.2 / 44.2 | 3,427 |
| 64K | 900, 0.80 | 256 | 204 / 237 | 48.6 / 47.3 | 3,823 |
| 64K | 900, 0.90 | 256 | 209 / 237 | 52.5 / 46.0 | 3,823 |
| 64K | 900, 0.80, MTP 2 words | 256 | 195 / 237 | 51.9 / 44.7 | 3,813 |
| 64K | 600, 0.80 | 512 | 277 / 351 | 45.8 / 48.7 | 3,489 |
| 64K | 850, 0.90 | 512 | 286 / 362 | 50.7 / 48.0 | 3,793 |
| 64K | 600, 0.90 | 1024 | 327 / 489 | stopped, out of VRAM | |
| 124K | none | 256 | 177 / 230 | 44.1 / 40.8 | 3,423 |
| 124K | none | 512 | 280 / 338 | 44.5 / 40.4 | 3,487 |
| 124K | **none** | **1024** | **310 / 491** | 43.5 / 40.4 | 3,621 |
| 124K | 450, 0.80 (two runs) | 256 | 187 / 235, 195 / 241 | 46.1 / 42.9, 45.6 / 42.5 | 3,853 |
| 124K | 300, 0.80 (three runs) | 256 | stopped every time, out of VRAM | | up to 3,893 |
| 124K | 350, 0.90 | 256 | stopped, out of VRAM | | |
| 124K | 300, 0.90 | 512 | did not start, out of VRAM | | |

Why 450 MiB runs and 300 MiB does not was not found. Both leave almost nothing free, so neither is recommended. At 124K the cache adds only about 4 % to writing.

## What changed because of this

- **4 GB recipe:** 124K now uses no cache and `-ub 1024`. 64K uses a 700 MiB cache and `-ub 512`.
- **`submoe-serve`:** its 4 GB values are the ones above. It also starts the server for one user now, as its tuning runs always did. Without that, llama-server reserved about 220 MiB more at 64K and did not start at 124K. Use `--parallel N` for more users.
- Checked by really starting it on this laptop with an 11,096-token prompt: 124K reads 439 and writes 41.0 tok/s, 64K reads 306 and writes 41.5.

## Limits

- One laptop. If your screen is connected to the 4 GB card, less VRAM is free. Try `-ub 512` first if the server stops.
- The experts (12.4 GB) do not fit into the free RAM of a 16 GB laptop next to other programs. Reading a long prompt took 8 to 15 GB from the SSD, and 2.2 to 2.4 GB of swap were in use. A slow disk will be slower.
- No other model was run here today, so this says nothing about v2 against other files on a 4 GB card. Earlier laptop numbers (Exp 33, 39, 40) used Unsloth's `UD-IQ2_XXS`, a smaller file, and other texts.

Tools: `tools/fill.py` (long prompts), `tools/sweep.sh` with [`lap_speed.py`](../exp55_auto_tuner/tools/lap_speed.py) (short prompts), `tools/repeat.sh` (logs the card's memory, `logs/vram_171227.csv`).
