# `--engram-file` & `--engram-gate-threshold` Patch for `llama.cpp` (`b13385`, Vulkan & CUDA)

This directory contains our clean, minimal `llama.cpp` `b13385` patch (base commit `451ada150871b11dc8efd4c0111421797f6323ea`) adding RAM-resident Post-Hoc Native Conditional Memory (`--engram-file`, `--engram-layer-scales`) and **v2 Inference-Time Donoho Soft-Thresholded Sparse Engram Gating** (`--engram-gate-threshold`) for `Inkling-2-Mini`.

## Files
- `engram_b13385.patch` — Minimal core patch (`llama-model`, `llama-context`, `llama-graph`, `inkling2-loop.cpp`, `common/arg.cpp`)
- `llama-engram.h` / `llama-engram.cpp` — Self-contained `S1ENGR01` memory-mapped loader, deterministic multi-order n-gram hashing (`n={2,3,4,5}`, `M=2,097,143` prime buckets), context-aware RMSNorm query gate, and 2-op GGML inference-time soft-thresholding (`ggml_scale_bias` + `ggml_relu`, zero custom shaders, works natively on Vulkan/CUDA/Metal/CPU):
  $$\tilde{\alpha}_t = \operatorname{ReLU}\!\left(\frac{\alpha_t - \tau}{1 - \tau}\right), \quad \tau \in [0, 1)$$

## Hardware & Parity Verification
- **Unit Math Parity vs. PyTorch:** `L2 cos(delta) = 1.0000001 (max_err 4.77e-7)`, `L5 cos = 1.0000000 (9.54e-7)`, `L18 cos = 1.0000004 (5.96e-7)`
- **Vulkan vs. CPU E2E PPL:** `3.8642` vs `3.8660` (`0.0018` PPL difference)
- **GPU VRAM Cost:** `0 MiB` for the static n-gram tables (memory-mapped in host System RAM), **`+13 MiB`** (`L2+L5`) to **`+20 MiB`** (`L2+L5+L18`) for Q-gate buffers, and **`+0.00 MiB`** for `--engram-gate-threshold`!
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
- `--engram-file <path.engram>`: Path to `S1ENGR01` binary sidecar (**v2 recommended:** `SubMoE-Inkling-v2-memory.engram` `2.174 GB`, cross-tokenizer grafted from `Qwen4-35B-A3B-FP8` with KL-anchored target-budget sparsity; or legacy v1 `SubMoE-Inkling-v1-memory.engram` `2.174 GB`).
- `--engram-gate-threshold <tau>`: Inference-time Donoho soft-thresholding floor $\tau \in [0, 1)$ (default `0.0`, **recommended `0.25` for `SubMoE-Inkling-v2-memory.engram`**, automatically applied by `submoe-serve`). On `1,505` deterministic items, `tau=0.25` lifts `v2` Engram `+1.44 pp` Macro5 (`88.40% -> 89.84%`), restores `BFCL 300` to exact Standalone parity (`89.00%`, `p=1.0`), reaches `98.0%` `Thai Agent` & `74.0%` `Thai Exam 250` (`+6.0 pp` over v1), and preserves non-Thai languages (`ZH/JA/EU` within `±0.15%` PPL).
- `--engram-layer-scales <spec>`: Optional per-layer injection scale (for v2, leave at default `1.0` and prefer `--engram-gate-threshold 0.25`; for legacy v1 Stage 1 `3.26 GB`, use `2:0.5,5:0.5,18:0.0`).
- **Recommended Serving Flags:** Always pass `-fit off` (and `-dev Vulkan0` / discrete device ID on laptops with an integrated GPU so `llama-server` does not split across dGPU + iGPU). On NVIDIA GPUs, prefer the **CUDA** build (`+62 MiB` compute buffer at `124K` vs `+790–953 MiB` on Vulkan).
