---
base_model: Qwen/Qwen3-30B-A3B
base_model_relation: quantized
license: apache-2.0
tags:
  - gguf
  - moe
  - llama-cpp
  - submoe-splice
  - qwen3
  - 4gb-vram
  - 16gb-vram
language:
  - en
  - th
  - multilingual
pipeline_tag: text-generation
---

# Qwen3-30B-A3B-SubMoE-T2 (GGUF — Single-File ~3-bit Drop-In Splice)

> **⚡ Two Ways to Run SubMoE-Splice (Important!):**
> | Mode | Where to Get It | Key Highlights |
> | :--- | :--- | :--- |
> | **Option 1 — Drop-In Today (`SubMoE-T2.gguf`)** | **This Hugging Face repo** *(zero custom code, stock `llama.cpp` / Ollama / LM Studio)* | `12.1 GB` single file (`3.03 bpw` MoE) · Fits **100% on 16 GB GPU** · Beats both `Q2_K` & `UD-IQ2_XXS` across EN / Python / Thai |
> | **Option 2 — Full Dynamic Gate-Skip & `v3.2` / `v4.0` Dual-Skip Engine** | **[GitHub: `KIM2548TH/submoe-splice`](https://github.com/KIM2548TH/submoe-splice)** *(60-line `llama.cpp` patch + `v3.2`/`v4.0` CUDA/Hybrid `Col-Q4_0`)* | `SubMoE-T_SKIP` (`SUBMOE_SKIP_TAU=0.10`, 22% skip) closes **91.1%** of the `UD-IQ2_XXS → Q4_K_S` EN PPL gap (`10.648` vs `10.571`) · `v4.0` (`Exp 28b`) avoids outlier collapse even unprotected (`EN 11.63`), hitting **`10.999 / 2.593 / 4.063` at `2.54 eff bpw`** with Top-8 `Col-Q4_0` outlier guard |

**Zero-training, zero-requantize bit-exact GGUF whole-tensor splice** built with [**SubMoE-Splice**](https://github.com/KIM2548TH/submoe-splice) ([Paper PDF](https://github.com/KIM2548TH/submoe-splice/releases/tag/v3.3-arxiv-ready)) from two official [Unsloth Qwen3-30B-A3B GGUFs](https://huggingface.co/unsloth/Qwen3-30B-A3B-GGUF):
- **Base:** `Qwen3-30B-A3B-UD-IQ2_XXS.gguf` (`2.58 bpw` MoE)
- **Upgraded (30/96 boundary/sensitive MoE Gate/Up tensors):** `Qwen3-30B-A3B-Q4_K_S.gguf` (`4.54 bpw` MoE)
- **Resulting Single-File Size:** **`~11.8 GB`** (`3.03 bpw` MoE — fits **100% inside 16 GB GPUs** with room for long KV cache, and runs effortlessly on **4 GB laptops** via `-cmoe`!)
- **100% Standard GGUF v3:** Drop-in compatible with stock `llama.cpp`, Ollama, and LM Studio!

---

## Verified 57,344-Token Held-Out Benchmarks (`Exp 24` on NVIDIA H200)

| Model (`Qwen/Qwen3-30B-A3B`, 48L × 128E) | MoE Stored (`Eff`) bpw | EN 24K PPL ↓ | Python 16K PPL ↓ | Thai Wiki 16K PPL ↓ | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `BF16` Ground Truth | `16.00` | `10.396` | `2.498` | `3.791` | Full precision |
| `Official Unsloth Q4_K_S` | `4.54` | `10.571` | `2.509` | `3.787` | 4-bit reference |
| `Official Unsloth Q2_K` *(Size-Matched)* | `2.90` | `11.446` | `2.655` | `4.055` | Standard 2-bit |
| `Official Unsloth UD-IQ2_XXS` | `2.58` | `11.441` | `2.646` | `4.035` | Dynamic 2-bit |
| **`SubMoE-T2.gguf` (0% skip, THIS REPO)** | **`3.03`** | **`10.986`** | **`2.571`** | **`3.952`** | Beats both `Q2_K` & `UD-IQ2_XXS` across all 3 corpora! |
| **★ `SubMoE-T_SKIP` (22.2% uniform gate-skip)** | **`3.03 (2.82)`** | **`10.648`** | **`2.549`** | **`3.943`** | **Closes `91.1%` of the `UD-IQ2_XXS → Q4_K_S` EN gap!** |

---

## Quickstart Commands (`llama.cpp`)

> **Recommended Runtime Settings:**
> - **NVIDIA GPUs — Use CUDA, NOT Vulkan!** On NVIDIA GPUs, switching from Vulkan to an official `llama.cpp` CUDA build cuts non-MoE step overhead nearly in half (`+42%–51%` faster decode in our 4 GB laptop tests).
> - **MTP Speculative Decoding:** `Qwen3-30B-A3B` does **not** include a built-in MTP draft head (unlike `Qwen4-35B-A3B`), so no `--spec-draft-n-max` flag is needed.
> - **Optional Live 22% SwiGLU Gate-Skip (`SUBMOE_SKIP_TAU=0.10`):** Applying our 60-line `libggml-cpu.so` patch ([`llama_cpp_b13385_submoe_skip.patch`](https://github.com/KIM2548TH/submoe-splice/blob/main/patches/llama_cpp_b13385_submoe_skip.patch)) with `SUBMOE_SKIP_TAU=0.10` activates ~22% uniform gate-skip (matching our `SubMoE-T_SKIP` operating point that closes **91.1%** of the `UD-IQ2_XXS -> Q4_K_S` EN PPL gap!).

```bash
# 16 GB GPU (100% VRAM resident, 12.1 GB file):
llama-server -hf kim2548TH/Qwen3-30B-A3B-SubMoE-T2-GGUF -ngl 99 -fa on -ctk q4_0 -ctv q4_0 -c 32768 --port 8080

# 4 GB VRAM Laptop (CPU MoE offload; optionally prefix with SUBMOE_SKIP_TAU=0.10 using our patched libggml-cpu.so):
llama-server -hf kim2548TH/Qwen3-30B-A3B-SubMoE-T2-GGUF -ngl 99 -cmoe -fa on -ctk q4_0 -ctv q4_0 -c 32768 --port 8080
```

---

## Credits & License
- **Base Model:** [`Qwen/Qwen3-30B-A3B`](https://huggingface.co/Qwen/Qwen3-30B-A3B) (Apache-2.0)
- **Donor Quantized GGUFs:** [`unsloth/Qwen3-30B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen3-30B-A3B-GGUF)
- **Splicing Tool & Paper:** [`KIM2548TH/submoe-splice`](https://github.com/KIM2548TH/submoe-splice)
