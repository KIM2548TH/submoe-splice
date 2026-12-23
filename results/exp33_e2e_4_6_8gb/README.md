# Exp 33: end-to-end speed at 4/6/8 GB of VRAM, Q4_K_S vs Q3_K_XXS (stock llama.cpp b13385 Vulkan, no skip, no MTP)
nillapat amd-9070xt: one RX 9070 XT limited by how much is placed on it, Ryzen 9 9950X (16 threads), 60 GB RAM. 128K context, q4_0 KV, flash attention, `-ngl 99 -ncmoe N`, n-gram Q8_0 table on NVMe.
Median of 3 x 256 greedy tokens per language after a warm-up; long prompt = 122,880 real tokens, one run, 128 tokens generated.

| VRAM | model | expert layers on GPU | peak VRAM MiB | code tok/s | Thai tok/s | decode after 123K | prefill tok/s (time) |
|---|---|---|---|---|---|---|---|
| 4 GB | Q4_K_S | 0 | 3942 | 38.64 | 38.74 | 35.38 | 406.6 (302 s) |
| 4 GB | Q3_K_XXS | 0 | 3852 | 45.63 | 46.01 | 41.05 | 495.1 (248 s) |
| 6 GB | Q4_K_S | 5 | 6014 | 41.85 | 41.89 | 38.30 | 446.2 (275 s) |
| 6 GB | Q3_K_XXS | 8 | 5959 | 50.95 | 51.19 | 45.50 | 569.2 (216 s) |
| 8 GB | Q4_K_S | 10 | 8071 | 44.34 | 44.52 | 40.17 | 496.6 (247 s) |
| 8 GB | Q3_K_XXS | 16 | 7965 | 54.83 | 54.46 | 48.26 | 678.3 (181 s) |

The first 8 GB run of Q3_K_XXS (17 layers, in e2e.jsonl) peaked at 8219 MiB, over the limit; the table uses the 16-layer rerun (e2e_8gb_redo.jsonl).
This is not a real small card: the GPU chip and CPU are much faster than a 4 GB laptop's. IQ2_S and T2 were not run.
