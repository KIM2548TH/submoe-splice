# arXiv & Hugging Face Papers Submission Package (`SubMoE-Inkling v2`)

## Verified LaTeX Source Archive
- **Upload file:** `models/inkling-2-mini/paper/submoe_loop_engram_arxiv.tar.gz` (contains `submoe_loop_engram.tex` + `figures/fig6`–`fig7` PNGs — compile-verified standalone via Tectonic!)
- **Compiled PDF preview:** `models/inkling-2-mini/paper/submoe_loop_engram.pdf`

---

## Copy-Paste arXiv Metadata

- **Title:**
  `SubMoE-Inkling v2: Cross-Tokenizer Sparse-Gated Engram, Pass-Aware ECRP, and Looped Sigmoid-Router Knowledge Distillation for <8 GB GPUs`
- **Primary Category:** `cs.LG` (Machine Learning)
- **Cross-List Categories:** `cs.CL` (Computation and Language), `cs.DC` (Distributed, Parallel, and Cluster Computing)
- **Comments:**
  `7 pages, 2 wide multi-panel figures, 5 tables. Code, llama.cpp b13385 Engram + Soft-Threshold patch, submoe-serve CLI, audited 1,505-item JSON results, published negative results, and Apache-2.0 weights (SubMoE-Inkling v2) available at https://github.com/KIM2548TH/submoe-splice and https://huggingface.co/kim2548TH/SubMoE-Inkling-GGUF`
- **License:** CC BY 4.0 (or arXiv.org perpetual non-exclusive license)

### Plain-Text Abstract (Ready to Paste on arXiv.org)
```text
Deploying frontier Mixture-of-Experts (MoE) coding, reasoning, and multilingual agents on ubiquitous 4-8 GB consumer GPUs remains constrained by a 2.6x memory gap: 4-bit references such as Qwen4-35B-A3B Q4_K_S require 20.92 GB, while aggressive uniform quantization or naive expert pruning breaks recurrent-depth reasoning. Building on our SubMoE-Loop zero-requantize foundation (SubMoE-Inkling-v1.gguf, 7.978 GB, tying 20.92 GB Qwen4 Q4_K_S at 91.87% across 1,255 deterministic items, exact McNemar p >= 0.359), we present SubMoE-Inkling v2 -- an Apache-2.0 open-source framework uniting four empirical advances tested across 1,505 official items (Exp 72 1,255 + SCB 10X ThaiExam 250) and real 4 GB/16 GB consumer GPUs for $30.36 incremental cloud compute ($69.62 cumulative): (1) Cross-Tokenizer Qwen4-35B-A3B-FP8 Engram Grafting, KL-Budget Sparsity & 2-Op GGML Donoho Soft-Thresholding (tau*=0.25): via a controlled 2x2 ablation we prove post-hoc Engram agentic regression stems from Q-gate saturation rather than attention LoRA; applying 36 steps of Forward-KL + target-budget sparsity followed by a 2-op GGML inference-time soft threshold ReLU((g - tau)/(1 - tau)) (0.00 MiB extra VRAM) lifts SubMoE-Inkling-v2-memory.engram (2.174 GB RAM) over v1 scratch Engram by +6.00 pp on ThaiExam 250 (68.0% -> 74.0%, surpassing Standalone 73.2%) and +6.00 pp on Thai Agent 50 (98.0%, beating 20.92 GB Qwen4), restoring exact BFCL v3 (89.00%, p=1.0) and GSM8K (96.00%, p=1.0) parity with zero non-Thai leakage (ZH/JA/EU within +/-0.15%) and adding only +10 MiB VRAM and -2.8% to -3.1% latency on a real 4 GB RTX 3050 Ti laptop (30.52 tok/s at 16K, 27.87 tok/s at 64K), while transparently disclosing a -7.39 pp IFEval gap; (2) Pass-Aware 6-Pillar ECRP & Discovery of Arithmetic Clique Collapse: uncovering Loop Pass-Specialists (L16/L17) and proving math-blind calibration deletes 45-50% of single-layer math routing mass (GSM32 100% -> 37.5%, pure PyTorch 8/8 -> 0/8), cured by 6-pillar calibration to achieve 97.50% GSM8K 200 and 3.573 th_16k PPL on full 1,505-item v2-K108 (7.90 GB); and (3) Looped Sigmoid-Router Knowledge Distillation (Router KD): proving bias-only MoRA is inert under DeepSeek-V3 sigmoid routing (-0.01% MSE), whereas 16-step Forward-KL distillation on raw FP32 ffn_gate_inp.weight (0.02% params, zero-requant bit-exact GGUF overwrite) lifts standalone v2-Lite-K104 (7.65 GB, -18.75% experts, 7,413 MiB VRAM, stock llama.cpp) to 89.49% Full 1,255-item Macro5 (IFEval 80.59% [p=0.665 tie vs. Standalone, +1.11 pp ahead of Qwen4], GSM8K 97.00% [p=1.0], pooled 1,255 micro 86.14% statistically tied with both 20.92 GB Qwen4 p=0.171 and 9.14 GB Base p=0.092), fits 32K 100% on 8 GB VRAM (7,776 MiB), and runs +35.3% faster at 64K (65.4 vs. 48.4 tok/s), while UltraLite-K96 (7.16 GB, -25% experts) fits 64K 100% on 8 GB VRAM (7,934 MiB) for +54.2% faster decode (74.6 tok/s) and +77.0% faster prefill (1,138 tok/s).
```
