# Exp 55: does `submoe-serve --auto-tune` find a good setting by itself?

2026-12-25. `--auto-tune` starts the server once per setting and keeps the fastest. The new version also tries the load mode of [Exp 50](../exp50_gtx1660s_in_graph/README.md) (`-lm none`, CPU share 0) on CUDA, reads the card through `llama-server --list-devices` when there is no `nvidia-smi`, and stops as soon as the winner is clear.

## RTX 2080 Ti treated as a 6 GB card (`--vram-gb 6`), T2-Fast-v2, 64K context

Each number is one short run, writing speed in tok/s (code / prose).

| Setting | CUDA, first version | CUDA, short version |
|---|---|---|
| no cache (`-cmoe`) | 31.9 / 31.6 | 30.7 / 30.4 |
| static split (`-ncmoe 34`) | 37.5 / 35.2 | not tried |
| cache 2550, CPU share 0.80 | 46.8 / 45.9 | not tried |
| cache 2550, CPU share 0.90 | 40.4 / 38.1 | 39.4 / 38.1 |
| cache 2550, CPU share 0.95 | 43.2 / 41.1 | not tried |
| **cache 2550, share 0, `-lm none`** | **58.7 / 59.2** | **56.3 / 57.4** |
| same, MTP 2 words | 56.4 / 56.5 | 55.6 / 56.5 |
| same, MTP 3 words | 50.7 / 53.4 | not tried |
| Server starts, time | 8, 3 min 39 s | 4, 1 min 56 s |

Both versions pick the same setting.

Vulkan without `nvidia-smi` (the way an AMD card is seen, but still this NVIDIA card): the card is found and gets a 2750 MiB cache. The first version took 7 min 9 s and picked CPU share 0.95 with 1 word (score 27.1); the short one took 4 min 15 s and picked 0.80 with 2 words (score 27.1). The settings are within run-to-run noise of each other. **No real AMD card has been tuned yet.**

## RTX 3050 Ti laptop (4 GB, 15.2 GB RAM), `UD-IQ2_XXS`, 124K context

This is **not** T2-Fast-v2: the file is not on the laptop. CUDA did not start (`cuInit` returned 999; the laptop had slept once since boot), so this is Vulkan with `-cmoe` and MTP 1 word (`laptop_vulkan.jsonl`, one run).

| | tok/s | Read from the SSD meanwhile |
|---|---|---|
| Prefill, 4,096 tokens, first text | 103.9 | 8.3 GB |
| Prefill, 4,096 tokens, second text | 161.1 | 2.0 GB |
| Writing, code | 21.2 | 0.5 GB |
| Writing, Thai | 20.0 | 0.3 GB |

RAM is the limit here. The experts of `UD-IQ2_XXS` are 9.76 GB, about 7 GB of RAM was free before the start, and the 8 GB swap filled up during the run, so the second setting (cache 350 MiB) was stopped. T2-Fast-v2 has 12.42 GB of experts and needs more.

## Files

`tools/tune.sh` (cluster job), `tools/lap_speed.py` (laptop), `logs/`, `laptop_vulkan.jsonl`.
