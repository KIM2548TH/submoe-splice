# SubMoE-Inkling v1 on a real 8 GB card (RTX 5060 Laptop, Windows)

30 December 2026. RTX 5060 Laptop GPU (8 GB, 8,151 MiB), Ryzen 7 8745HX, 32 GB RAM, Windows 11, driver 616.56, stock llama.cpp b13435 CUDA.
Before each start 7,441 to 7,654 MiB of the card were free. The SHA-256 of the GGUF matches the published one.

**In short**

- The 29 December settings (looped layers on the card, cache for the outer 12) are the fastest at every context size here. With a full context they write 6 % faster than the best old split at 16K, 17 % at 64K and 19 % at 124K.
- At 16K the default for 8 GB cards (0 layers in RAM) does not fit on this Windows laptop and writes 8 tok/s. The cache settings write 62 to 63.
- `--auto-tune` does not catch this at 16K: it saved a placement that writes 8.4 tok/s.

One run per row, so differences of a few percent mean little.

## Speed

"Outer 12 + cache" is `-ot blk\.(0|1|2|3|4|5|18|19|20|21|22|23)\.ffn_.*_exps=CPU -lm none --moe-cache-cpu-share 0 --moe-cache-mib N`.
"N layers" puts the first N layers of the launcher's offload order in RAM, with `-lm none`.
Short prompts: six prompts (code, Thai, English), 160 tokens each. Full context: one long prompt read once, then six questions about it, 160 tokens each, as in `loop_on_card_cache_speed.json`.

| Context | Setting | Short prompts, write tok/s | Full context: read / write tok/s | Prompt tokens |
|---|---|---:|---:|---:|
| 16K | 0 layers, `-ub 256` (launcher default) | 8.3, does not fit | | |
| 16K | 1 layer, `-ub 256` | 33.9, does not fit | | |
| 16K | 2 layers, `-ub 256` | 56.5 | 647 / 50.2 | 14,924 |
| 16K | 3 layers, `-ub 256` | 50.9 | 621 / 47.0 | 14,924 |
| 16K | outer 12 + 2000 MiB cache, `-ub 512` | 61.8 | **695 / 53.2** | 14,924 |
| 16K | outer 12 + 2300 MiB cache, `-ub 512` | **63.1** | | |
| 64K | 5 layers, `-ub 256` | 45.0 | 455 / 35.3 | 59,665 |
| 64K | outer 12 + 1500 MiB cache, `-ub 1024` (launcher default) | 59.1 | **569** / 40.7 | 59,665 |
| 64K | outer 12 + 1500 MiB cache, `-ub 512` | **60.2** | 509 / **41.2** | 59,665 |
| 124K | 8 layers, `-ub 256` | 35.1 | 332 / 26.1 | 117,835 |
| 124K | outer 12 + 800 MiB cache, `-ub 1024` (launcher default) | 51.0 | **406** / 29.4 | 117,835 |
| 124K | outer 12 + 700 MiB cache, `-ub 512` | **51.2** | 371 / **31.0** | 117,835 |

- With the same flags the RTX 2080 Ti held under 8 GB got 601 / 42.4 at 64K and 447 / 32.3 at 124K, so this laptop is 4 to 9 % behind it.
- At 64K and 124K, the `-ub 512` rows leave 270 to 350 MiB of the card free and the `-ub 1024` rows only 80 to 130. Writing speed is about the same, reading is 9 to 11 % slower with a full context.
- Old split at 64K: the launcher used 3 layers, which does not fit here (8.2 tok/s in the tuner's probe). 5 fits, 4 was not tried.
- Old split at 124K: the launcher used 6 layers. In the tuner's short probes that wrote 38.5 / 41.4 tok/s with 85 MiB free, a little faster than 8 layers (37.2 / 38.0). I only ran 8 with a full context, so the 19 % may be a little high.

For comparison, SubMoE-Qwen4 v2 (with Unsloth's IQ4_NL n-gram shard, MTP on) wrote 51 to 61 tok/s on the same six prompts at 64K the same day. The lowest free RAM was 6.8 to 6.9 GB with Qwen4 v2 and 15.8 to 16.1 GB with Inkling's cache settings, from about 21 GB free before the start.

## `--auto-tune` on this machine

Commit `e9a8ef3`, `--auto-tune --retune --dry-run`. Speeds are the tuner's own code / prose probes.

| Context | Tried, in order | Free VRAM (MiB) | Code / prose tok/s | Tuner's decision |
|---|---|---:|---:|---|
| 16K | 0 layers | 68 | 7.8 / 8.1 | rejected |
| 16K | 1 layer | 142 | 8.4 / 8.4 | **chosen** |
| 64K | 3 layers | 138 | 8.2 / 8.2 | accepted as the start |
| 64K | outer 12 + 1500 cache, `-lm none` | 102 | 60.1 / 57.4 | **chosen** |
| 124K | outer 12 + 800 cache, `-lm none` | 91 | 55.5 / 51.1 | rejected, under the 100 MiB floor |
| 124K | outer 12 + 400 cache, `-lm` default | 297 | 45.7 / 44.2 | **chosen** |

The rows that decided the result are shown. All probes are in `autotune.json`.

When a model does not fit, Windows moves part of it to shared GPU memory and reports no error. Free VRAM then still looks fine: 142 MiB for the 8.4 tok/s placement, against 90 MiB for 2 layers in RAM, which writes 56.5. So the 100 MiB floor lets a slow placement through and stops a fast one.
At 16K the tuner takes the first placement above the floor. It never tries 2 layers, or the cache, which it only tries at 64K and 124K.

Two changes that should help (not tested):

1. On Windows, keep adding a layer while the next placement is faster, instead of stopping at the first one above the floor.
2. Try the cache at 16K too. It was the fastest setting here.

## Not tested

Answer quality, Vulkan, Linux, and Qwen4 v2 with a full context.

## Files

- `speed.json`: every run with its flags, speed per prompt, free VRAM, lowest free RAM, and the prompts
- `autotune.json`: every probe of the three `--auto-tune` runs
