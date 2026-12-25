# Exp 52: what one writing step is spent on, with cache and MTP on

25 December 2026. SubMoE-T2-Fast-v2, llama.cpp b13385 Vulkan, one GTX 1080 Ti + i9-7980XE set up like a 6 GB card
(experts in RAM, `-lm none`, 2,100 MiB expert cache, CPU share 0.90, 64K context, MTP guessing one word). One code and one Thai prompt, 192 words each.
Exp 47 measured the same thing without cache and MTP.

**Answer.** The card computes for less than half of the step. The largest part is waiting, copying and other CPU overhead, spread over 84 hand-overs per step.

| Part of a 63.6 ms step | Time | Share | Speedup if halved | Speedup if it cost nothing |
|---|---|---|---|---|
| **Waiting, copying, CPU overhead** (estimate) | 29.9 ms | **47 %** | +31 % | +89 % |
| Plain multiplies on the card (projections, output head, shared expert, router) | 14.1 ms | 22 % | +12 % | +28 % |
| Small operations on the card (add, scale, norm, copy) | 9.1 ms | 14 % | +8 % | +17 % |
| Experts computed on the card | 4.8 ms | 8 % | +4 % | +8 % |
| Experts computed on the CPU (estimate) | 3.7 ms | 6 % | +3 % | +6 % |
| DeltaNet, attention and hyper-connection cores | 2.0 ms | 3 % | +2 % | +3 % |

- The two multiplies of the output head (one for the model, one for MTP) take 2.9 ms, 5 % of the step.
- All expert work together is about 13 % of the step, so skipping 22 % of it without any overhead would give about +3 %.
- MTP makes a step longer (45.0 to 63.6 ms) but each step writes 1.88 (code) or 1.66 (Thai) words.

## How the numbers were made

- Step time comes from runs without the logger (two starts, 62.7 to 64.2 ms). Card time comes from a run with `GGML_VK_PERF_LOGGER`, which slows the step to about 98 ms, so only its card time is used (30.0 ms).
- The split between CPU experts and waiting is **calculated, not measured**: from the runs without MTP, with the cache (45.0 ms, 22.6 on the card) and without it (49.2 ms), assuming the same waiting in both and 80 % of the experts found in the cache (Exp 49). It gives 9.3 ms of CPU expert work per word without a cache.

## Limits

- One old card with Vulkan and a workstation CPU. The GTX 1660 SUPER uses CUDA, and its in-graph mode (Exp 50) already removes part of the waiting: 40.0 to 36.0 ms per step. Its own split was not measured.
- Almost empty context. At 124K the attention part is larger.

Tools: `tools/prof.py`, `tools/prof.sh`, `tools/split.py`. Raw data: `prof.jsonl`, `split.txt`.
