# Exp 47: where the time goes when the experts sit in RAM (2026-12-25)
GTX 1080 Ti (PCIe 3 x16) + i9-7980XE, SubMoE-T2-Fast-v2, stock llama.cpp b13385 Vulkan, `-ncmoe 40`, 128K q4_0 KV, no MTP, no expert cache, 8,192 tokens of real text (4,096 at ubatch 256). Second of two identical requests, one run each. The card has 11 GB, but peak use is listed so it can be matched to smaller cards.

| `-ub` | prefill tok/s | decode tok/s | peak VRAM MiB | s per ubatch |
|---|---|---|---|---|
| 256 (our 4 GB recipe) | 71.5 | 13.3 | 3,044 | 3.58 |
| 512 (our 6 GB+ launcher default) | 113.2 | 16.5 | 3,085 | 4.52 |
| 1024 | 175.1 | 16.3 | 3,164 | 5.85 |
| 2048 | 251.7 | 16.8 | 3,467 | 8.14 |
| 4096 | 326.5 | 17.6 | 4,270 | 12.55 |

Not new: larger `-ub` for offloaded MoE is known (janhq/jan#9762; an 8 GB laptop write-up at imadsaddik.com). What is ours is the finding that our own recipes and launcher used the slow setting. Not tested here: 4 or 6 GB cards, CUDA, MTP or `--moe-cache-mib` together with a large `-ub`.

## GPU time per part (`GGML_VK_PERF_LOGGER`, `split_ub*.txt`; the logger itself slows the run by about 10 %, decode by 30 %)
| prefill, ms of GPU time per ubatch | ub 512 | ub 2048 |
|---|---|---|
| experts | 2,108 | 3,458 |
| projections, router, shared expert, hyper-connection matmuls | 457 | 1,424 |
| attention core, 10 layers | 189 | 745 |
| DeltaNet core, 30 layers | 51 | 217 |
| everything else | 69 | 275 |
| total | 2,874 | 6,120 |
| wall time without logger | 4,520 | 8,140 |
The rest of the wall time, about 1.7 to 2.0 s per ubatch, is not GPU compute (expert copies and waiting).

Decode, 23 ms of GPU time per token out of about 60 ms wall: plain matmuls 12.2, small ops 8.1, DeltaNet core 1.1, attention core 0.7, hyper-connection ops 0.6, indexer 0.5. Hyper-connections in total (their two matmuls, norm and ops) are about 4.6 ms, the largest non-expert part.

## Hand-off cost, lower bound from Exp 46 (RX 9070 XT + 9950X, T2, decode)
22.3 ms/token with experts on the CPU = 8.0 experts + at most 7.6 GPU work (that is the whole model on the GPU) + at least 6.7 ms (30 %) moving data and waiting.

## Loading the experts into plain RAM instead of mmap (`-lm none`, one run each)
| `-ub` | prefill mmap -> none | decode mmap -> none |
|---|---|---|
| 4096 | 326.5 -> 360.9 (+11 %) | 17.55 -> 18.85 (+7 %) |
| 2048 | 251.7 -> 296.3 (+18 %) | 16.82 -> 18.95 (+13 %) |
| 512 | 113.2 -> 145.9 (+29 %) | 16.51 -> 18.98 (+15 %) |
Needs free RAM for all experts (about 12 GB); on a 16 GB laptop that may not fit. Why it is faster was not checked.
