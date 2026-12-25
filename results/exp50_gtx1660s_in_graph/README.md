# Exp 50: fewer stops between the CPU and a 6 GB card

25 December 2026. GTX 1660 SUPER 6 GB, i7-11700, 32 GB RAM, Windows, llama.cpp b13683 CUDA.
Model: SubMoE-T2-Fast-v2, 64K context, `-ub 1024`, MTP guessing one word.

**Question.** With an expert cache, the card stops in every layer to ask the CPU which experts it holds.
llama.cpp has a mode where the card checks this itself: load the experts with `-lm none`. Exp 48 found this mode about 20 % slower. Was that a bad setting?

**Answer.** Yes. In that mode the CPU should not compute experts at all. With `--moe-cache-cpu-share 0` and a 2,500 MiB cache, writing is **10 % faster** over eight prompts, and reading speed is the same within 3 %.

| Setting | Eight prompts | Time per step | Reading, tok/s | VRAM in use |
|---|---|---|---|---|
| Before: default load, CPU share 0.90, cache 2100 | 42.1 tok/s | 40.0 ms | 185 / 184 | 5,306 MiB |
| **New: `-lm none`, CPU share 0, cache 2500** | **46.3 tok/s** | **36.0 ms** | 185 / 179 | 5,722 MiB |

All eight prompts were faster, by 6 to 17 %. The two settings do not write exactly the same text, so time per step is the fairer number.

## What makes the difference

Two prompts, two answers each (three runs for the new and the old setting, one or two for the others):

| Load | CPU share | Cache | Code, tok/s | Thai, tok/s |
|---|---|---|---|---|
| default | 0.90 | 2100 | 46.5-49.7 | 40.3-46.9 |
| default | 0.90 | 2500 | 47.3-49.6 | 43.2-45.4 |
| default | 0.50 | 2100 | 40.7-42.3 | 39.5-41.6 |
| default | 0 | 2100 | 39.1-40.6 | 39.3-41.3 |
| default | 0 | 2500 | 41.0-43.0 | 41.3-44.0 |
| `none` | 0.90 (6 threads) | 2100 | 40.8-41.0 | 34.6-38.0 |
| `none` | 0.50 | 2100 | 42.3-42.5 | 38.0-40.5 |
| `none` | 0.50 (6 threads) | 2100 | 40.2-41.3 | 37.1-39.8 |
| `none` | 0 | 2100 | 47.4-49.2 | 45.3-47.2 |
| **`none`** | **0** | **2500** | **50.4-52.6** | **47.1-49.8** |

- A bigger cache alone does little for the old setting. The new mode and the bigger cache work together.
- The log confirms that the card looked up its own cache ("look up and fill the cache within the graph").

## Limits

- One PC, one model, 64K context, almost empty context while writing. 124K and a filled context were not tested.
- Needs CUDA. The experts are loaded into RAM instead of being read from the file, so a 16 GB PC may not have enough. Not tested there.
- The model takes about 20 seconds to load instead of 5 to 11.
- 420 MiB of VRAM is left. Other programs that use the card may slow it down.

Tool: `../exp48_gtx1660s_batch/ub1660.py`. Raw data: `exp50.jsonl`.
