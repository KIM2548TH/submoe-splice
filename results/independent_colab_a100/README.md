# Independent re-run of Experiment 14 (real GGUF-byte CUDA engine) on Colab A100

Hardware: Google Colab, NVIDIA A100-SXM4-80GB, 167 GB RAM, torch 2.14.1+cu130, transformers 5.27.1.
Code: v2.5 (`ce71d23`) experiment 14, run unchanged through `colab/run_exp14.py` (stubs `modal`), with two
in-memory patches that only apply on >40 GB GPUs: `embed_tokens` stays on the GPU in step 2C (the L4
workaround crashes `generate()` on transformers 5.27), and Q4_K_S perplexity uses 512-token chunks like
every other model instead of 256. Raw output: `qwen4_exp14_colab_NVIDIA_A100-SXM4-80GB.json`.
Run twice; all perplexities were identical between runs.

## Quality (perplexity, 512-token chunks, lower is better)

| Model | MoE size | bpw | EN 24K | Python 16K | Thai 16K | Author's L4 run (EN / Py / Thai) |
|---|---|---|---|---|---|---|
| Dense GSQ-RCO-IQ2_S | 10.08 GB | 2.50 | 8.793 | 2.167 | 18.108 | 8.793 / 2.168 / 18.069 |
| Row-splice, 0% skip | 11.60 GB | 2.88 | 8.742 | 2.168 | 17.614 | 8.738 / 2.161 / 17.614 |
| **A3** (splice + gate-skip) | 11.60 GB | 2.88 (2.63 eff) | 8.880 | 2.187 | 17.725 | 8.879 / 2.180 / 17.700 |
| Dense GSQ-RCO-Q4_K_S | 17.45 GB | 4.33 | **8.538** | **2.157** | **17.267** | not comparable (chunk 256) |

- The author's numbers reproduce to within ±0.04.
- First like-for-like Q4_K_S comparison: Q4_K_S is better than A3 on all three sets.
- Share of the IQ2_S -> Q4_K_S gap closed:

| | EN | Python | Thai |
|---|---|---|---|
| Row-splice, 0% skip | 20% | -10% | 59% |
| A3 | -34% (worse than IQ2_S) | -200% (worse than IQ2_S) | 46% |

(The Python gap between IQ2_S and Q4_K_S is only 0.010, so its percentages are noisy.)

- A3 is worse than plain IQ2_S on English and Python, even though IQ2_S is 1.5 GB smaller. The gate-skip costs more quality than the Q4 hot rows add back, except on Thai.
- Generated text samples (EN + TH) from all four models are fluent; no Chinese-token leakage seen in these short samples.

## Speed (A100, same kernel for all models)

| Model | 40-layer MoE, B=1 (ms/tok) | Full-model decode (tok/s, EN) |
|---|---|---|
| IQ2_S | 4.218 | 6.01 |
| Row-splice 0% skip | 4.289 | 5.97 |
| A3 | 4.381 (slowest) | 6.06 |
| Q4_K_S | 4.144 (fastest) | 5.93 |

Batch sweep (layer 10): A3 is 0.85-0.94x the speed of Q4_K_S at every batch size from 1 to 32. On the author's L4, A3 beat Q4_K_S at B=16/32 (1.11x / 1.24x); that does not hold on A100. A3 vs 0%-skip: 0.99-1.06x.

## The "4 GB offload" numbers are computed, not measured

Step 4 reports A3 85.06 vs Q4_K_S 49.92 tok/s (author's L4: 91.59 vs 51.98). These come from a formula
(`experiments/14_real_gguf_single_path_l4.py`, step 4), not from running the model with a 4 GB cache:

- Cache hit rates are hard-coded from the Exp 05 simulation: A3 71.8%, Q4_K_S 62.5%.
- The non-MoE part of a token is hard-coded as 2.6 ms; the actual full-model decode measured in the same run is ~6 tok/s (~165 ms/token).
- Only the PCIe bandwidth (12.18 GB/s) and the MoE kernel time are measured.

The ~47-50% PCIe-traffic reduction follows from smaller experts (1.24 vs 1.77 MB) plus the assumed higher hit rate. The tok/s figures are an upper-bound estimate, not end-to-end speed.

## What this confirms
- The CUDA kernel reads real GGUF bytes correctly (cosine 0.99994-0.99996 vs libggml on 5 layers).
- On-GGUF calibration works without the BF16 model (16-17 s).
- Row-splicing gives a model between IQ2_S and Q4_K_S in size and (for EN/Thai) quality.

## What it does not support
- A3 being the best operating point: in this experiment the gate-skip makes quality worse than unspliced IQ2_S on EN/Python, and makes the kernel slower, not faster, at B=1.
- "Matches Q4" quality: Q4_K_S is clearly better on all three sets when measured the same way.
- 4 GB tok/s claims as measured speed.
