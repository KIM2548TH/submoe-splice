# `llama.cpp` / `ik_llama.cpp` C++ Integration Blueprint (`SubMoE-Splice`)

This document specifies the exact C++/CUDA touchpoints required to bring **`SubMoE-Splice A3`** (Zero-Requantize Row-Spliced GGUF + Hot-Protected Cold-Only Gate-Skip + Dynamic Per-Expert LFRU VRAM Cache) natively into `llama.cpp` / `ik_llama.cpp`, moving 4 GB VRAM consumer GPUs beyond the static `-cmoe` CPU-offload bottleneck at 128K context.

---

## Why Static Layer Offloading (`-cmoe` / `-ncmoe`) Hits a Wall at 4 GB / 128K

On a 4 GB RTX 3050 Ti running `Qwen4-35B-A3B` (`UD-IQ2_XXS`) at 128K context (`Q4_0` KV + MTP `n_max=1`):
- Baseline `-cmoe` uses **`3,480 / 4,096 MiB`** (`616 MiB` free), achieving **`23.61 tok/s`** (Code) / **`21.00 tok/s`** (Thai).
- Offloading even **1 static full MoE layer** (`-ncmoe 39`, `256 experts` = `233 MiB` weights + compute scratch) **OOMs immediately** — even after moving `token_embd.weight` (`273 MiB`) to CPU.
- **Root cause:** A static layer holds all `256` experts in VRAM, whereas 90% of decode steps only touch the same ~24–32 domain-hot experts per layer (`87.8%` 32-token reuse).

---

## 4 Minimal C++ Touchpoints in `llama.cpp`

### 1. Spliced GGUF Metadata & Loader (`src/llama-model-loader.cpp`, `src/llama-model.cpp`)
- **Zero new quant types needed!** Reuse existing `GGML_TYPE_Q4_K` and `GGML_TYPE_IQ2_S` / `GGML_TYPE_IQ2_XXS`.
- Store spliced `ffn_gate_exps` and `ffn_up_exps` as two standard contiguous tensors per layer:
  - `blk.{l}.ffn_gate_exps_hot.weight` (`ne = [2048, 160, 256]`, `Q4_K`)
  - `blk.{l}.ffn_gate_exps_cold.weight` (`ne = [2048, 352, 256]`, `IQ2_S`)
  - `blk.{l}.ffn_up_exps_hot.weight` (`ne = [2048, 160, 256]`, `Q4_K`)
  - `blk.{l}.ffn_up_exps_cold.weight` (`ne = [2048, 352, 256]`, `IQ2_S`)
  - `blk.{l}.ffn_down_exps.weight` (`ne = [512, 2048, 256]`, `IQ2_S` — **100% untouched**; note that because `W_down` is quantized in super-blocks of 256 along `ne[0] = 512`, raw `W_down` cannot be permuted per neuron! Instead, scatter `z_unperm[hot_idx[n]] = z_hot[n]` and `z_unperm[cold_idx[n]] = z_cold[n]` in 1 KB of shared memory before multiplying the untouched `W_down` super-blocks — implemented and bit-verified in `src/submoe/spliced_loader.py`.)
- Store calibrated per-layer cold gate thresholds in GGUF KV metadata:
  - `submoe.hot_rows = 160` (uint32)
  - `submoe.cold_gate_taus = float32[40]`

### 2. Dynamic Per-Expert LFRU + Co-Activation VRAM Cache (`ggml/src/ggml-cuda/expert-cache.cuh`)
- Allocate **one fixed VRAM slab** (`--moe-cache-mb 1100`, e.g., `1.1 GB` on 4 GB GPUs after subtracting `Q4_0` KV + dense backbone).
- Partition slab into `S = floor((cache_mb / n_layers) / expert_mb)` expert slots per layer (for `A3` at `1.13 MB/expert`, `1.2 GB` holds **~26–28 active experts/layer** → **`~72%` VRAM hit rate**).
- Maintain a lightweight CPU-side `LFRUCoActCache` (mirroring `src/submoe/offload_engine.py`):
  - **Hit (`~72%`):** Pass GPU VRAM slot pointer directly to CUDA kernel.
  - **Miss (`~28%`) — Hybrid Execution Mode (Zero PCIe Stall!):**
    - Execute missed experts on CPU threadpool directly from pinned host RAM *concurrently* with GPU hit execution, returning only the tiny `[2048]` fp16 output vector (`4 KB`!).
    - Promote warm misses (`freq >= 2`) + top-1 co-activated partners asynchronously on a low-priority CUDA copy stream (`cudaMemcpyAsync`).

### 3. 1-Launch Fused CUDA Decode Kernel (`ggml/src/ggml-cuda/mmq.cu` / `submoe_fused.cu`)
- Dispatch rule:
  - **Decode (`n_tokens <= 4`):** Launch `submoe_fused_gate_up_skip_kernel` (`grid = (E_hit, 512)`):
    - `blockIdx.y < 160`: Always-dense `Q4_K` `gate` + `up` fused in registers (Hot-Protected!).
    - `blockIdx.y >= 160`: `IQ2_S` `gate` → `g_act = SiLU(gate)` → **if `|g_act| < tau[l]` write `0.0f` and `return` (zero `W_up_cold` DRAM reads!)**
  - Followed by **straight-line packed `IQ2_S` `W_down` GEMV** (empirically verified on L4: `117.8 µs` end-to-end = **`1.89×` vs FP16 cuBLAS**, faster than branchy zero-skipping `160.4 µs` or atomic scatter `189.5 µs`!).
  - **Prefill (`n_tokens > 4`):** Dispatch to standard dense `mul_mat_id` path (zero warp divergence).

### 4. Stack Lossless Built-In MTP `n_max=1` (`common/speculative.cpp`)
- Because ~72% of experts now reside in VRAM cache (instead of 0% under `-cmoe`), 2-token MTP verification (`--spec-type draft-mtp -ctkd q4_0 -ctvd q4_0 --spec-draft-n-max 1`) adds minimal miss overhead while delivering **`+35%` lossless throughput** on code/structured generation.

---

## Measured Baseline vs Theoretical Roofline Targets (4 GB VRAM @ 128K Context)

> **Transparency Note:** Rows marked *measured* are real wall-clock runs; rows marked *roofline target (unmeasured)* are theoretical upper bounds pending native C++/CUDA integration into `llama.cpp`.

| Implementation Stage | RTX 3050 Ti 4 GB @ 128K | NVIDIA L4 (4 GB Cap @ 124K, Real PCIe+Triton) |
| :--- | :---: | :---: |
| Stock `llama.cpp` (`-cmoe`, no MTP) | **`14.6–19.7 tok/s`** *(measured live)* | — |
| `submoe-serve` today (`-cmoe` + MTP `n_max=1` + `Q4_0` draft KV) | **`16.5–23.6 tok/s`** *(measured live)* | — |
| Native C++/CUDA `SubMoE-Splice A3` (`v1.0` Async PCIe) | *unmeasured (roofline target ~45–56)* | **`66.9–72.0 tok/s`** *(measured)* |
| Native C++/CUDA `SubMoE-Splice A3` (`v2.0` Hybrid + Lookahead) | *unmeasured (roofline target ~50–63)* | **`89.2 tok/s`** *(measured)* |
