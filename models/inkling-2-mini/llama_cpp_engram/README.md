# `--engram-file` Patch for `llama.cpp` (`b13385`, Vulkan & CUDA)

This directory contains our clean, minimal **67-line core patch** adding RAM-resident Post-Hoc Native Conditional Memory (`--engram-file` and `--engram-layer-scales`) to `llama.cpp` (`b13385`, base commit `451ada150871b11dc8efd4c0111421797f6323ea`) for `Inkling-2-Mini`.

## Files
- `engram_b13385.patch` — 67-line core patch (`llama-model`, `llama-context`, `llama-graph`, `inkling2-loop.cpp`, `common/arg.cpp`)
- `llama-engram.h` / `llama-engram.cpp` — Self-contained `S1ENGR01` memory-mapped loader, deterministic multi-order n-gram hashing (`n={2,3,4,5}`, `M=2,097,143` prime buckets), and context-aware RMSNorm query gate.

## Hardware & Parity Verification
- **Unit Math Parity vs. PyTorch:** `L2 cos(delta) = 1.0000001 (max_err 4.77e-7)`, `L5 cos = 1.0000000 (9.54e-7)`, `L18 cos = 1.0000004 (5.96e-7)`
- **Vulkan vs. CPU E2E PPL:** `3.8642` vs `3.8660` (`0.0018` PPL difference)
- **GPU VRAM Cost:** `0 MiB` for the static n-gram tables (memory-mapped in host System RAM), **`+13 MiB`** (`L2+L5`) to **`+20 MiB`** (`L2+L5+L18`) for Q-gate buffers!
- **Single-GPU Vulkan Decode Overhead:** Only **`-2.1%`** (`L2+L5`) to **`-3.8%`** (`L2+L5+L18`) on RX 9070 XT.

## Build Instructions

```bash
git clone https://github.com/ggml-org/llama.cpp llama-engram
cd llama-engram
git checkout 451ada150871b11dc8efd4c0111421797f6323ea

cp ../llama_cpp_engram/llama-engram.{h,cpp} src/
git apply ../llama_cpp_engram/engram_b13385.patch

# Vulkan build (AMD / Intel / NVIDIA)
cmake -B build -DGGML_VULKAN=ON -DGGML_BACKEND_DL=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-server llama-perplexity llama-bench -j$(nproc)

# Or CUDA build (NVIDIA)
cmake -B build-cuda -DGGML_CUDA=ON -DGGML_BACKEND_DL=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-cuda --target llama-server llama-perplexity llama-bench -j$(nproc)
```

## Runtime Flags
- `--engram-file <path.engram>`: Path to `S1ENGR01` binary sidecar (**recommended:** `SubMoE-Inkling-v1-memory.engram` `2.174 GB`, calibrated directly on the `< 8 GB` `W_deq` weights; or full 3-site `SubMoE-Inkling-v1-memory-full.engram` `3.261 GB`).
- `--engram-layer-scales <spec>`: Optional per-layer injection scale.
  - For **`SubMoE-Inkling-v1-memory.engram`**: **omit this flag** for the native `1.0` optimum (`BFCL 89.67%` [+0.67 pp / +2 of 300 vs Standalone, tie `p = 0.815`], `val_th -2.16%`, `val_en -1.99%`; note Macro5 is `89.99%` vs `91.87%` Standalone), or pass `*:0.7` for `98.0%` Thai Agent.
  - For raw Stage 1 `SubMoE-Inkling-v1-memory-full.engram`: use `2:0.5,5:0.5,18:0.0` (pre-loop knowledge-only).
- **Recommended Serving Flags:** Always pass `-fit off` (and `-dev Vulkan0` on AMD/laptops with an integrated GPU so `llama-server` does not split across dGPU + iGPU). On NVIDIA GPUs, prefer the **CUDA** build (`+62 MiB` compute buffer at `124K` vs `+790–953 MiB` on Vulkan).
