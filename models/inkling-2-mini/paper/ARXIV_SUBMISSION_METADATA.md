# arXiv & Hugging Face Papers Submission Package (`SubMoE-Inkling v1`)

## Verified LaTeX Source Archive
- **Upload file:** `models/inkling-2-mini/paper/submoe_loop_engram_arxiv.tar.gz` (contains `submoe_loop_engram.tex` + `figures/fig1`–`fig5` PNGs — compile-verified standalone via Tectonic!)
- **Compiled PDF preview:** `models/inkling-2-mini/paper/submoe_loop_engram.pdf` (8 pages, 5 figures, 6 tables, 0 errors, 0 Overfull hbox warnings)

---

## Copy-Paste arXiv Metadata

- **Title:**
  `SubMoE-Loop & Post-Quantization W_deq Native Engram: Bringing Frontier Looped-MoE Agentic Intelligence to 8 GB Consumer GPUs`
- **Primary Category:** `cs.LG` (Machine Learning)
- **Cross-List Categories:** `cs.CL` (Computation and Language), `cs.DC` (Distributed, Parallel, and Cluster Computing)
- **Comments:**
  `8 pages, 5 figures, 6 tables. Code, 67-line llama.cpp Engram patch, submoe-serve CLI, audited JSON results, and Apache-2.0 weights (SubMoE-Inkling v1) available at https://github.com/KIM2548TH/submoe-splice and https://huggingface.co/kim2548TH/SubMoE-Inkling-GGUF`
- **License:** CC BY 4.0 (or arXiv.org perpetual non-exclusive license)

### Plain-Text Abstract (Ready to Paste on arXiv.org)
```text
Deploying frontier Mixture-of-Experts (MoE) coding and tool-calling agents on ubiquitous 8 GB consumer GPUs remains blocked by a 2.6x memory gap: 4-bit references such as Qwen4-35B-A3B Q4_K_S require 20.92 GB, while uniform 1-bit quantization of smaller Looped MoEs degrades multi-pass reasoning. We present an Apache-2.0 open-source pipeline -- SubMoE-Loop zero-requantize compression, Thinking-Preserved LoRA Co-Adaptation merged bit-exactly into a single self-contained GGUF, Post-Hoc Native Engram conditional memory in llama.cpp, and Post-Quantization W_deq Gate Calibration -- applied to Inkling-2-Mini (26.4B total, 3.4B active, 24 physical -> 48 effective layers via a 3-pass recurrent core) and released as SubMoE-Inkling v1 (SubMoE-Inkling-v1.gguf). Our standalone 7.978 GB single-file GGUF (with fine-tuned attention LoRA already merged inside; no separate adapter required) occupies 7,724 MiB (7.543 GiB) active VRAM at 4K context (468 MiB free under 8 GB), runs at 90.0-90.6 tok/s steady Vulkan decode on an RX 9070 XT (bandwidth-scaled expectation ~45-55 tok/s on an RTX 4060), and achieves 91.87% official 5-task macro across 1,255 deterministic items (92.06% unconstrained) -- statistically indistinguishable from 2.62x larger 20.92 GB Qwen4 Q4_K_S (91.87% / 92.13%, exact McNemar p >= 0.359 on all five suites) while ranking #1 in pooled micro accuracy (88.21% / 88.61%) and lifting BFCL v3 by +7.33 pp over Base Inkling (p = 0.00068). Transparently, this comes with a -3.70 pp trade-off on IFEval vs. Base Inkling (85.21% -> 81.52%, p = 0.0225), though still ahead of Qwen4 Q4_K_S (79.48%). Under strict <= 8 GB VRAM caps enforced on 16 GB RX 9070 XT and 11 GB RTX 2080 Ti testbeds (native 8 GB hardware not yet measured), loop-aware outer-only offloading delivers up to 84.2 / 53.5 / 34.4 tok/s (Vulkan) and 61.8 / 37.3 / 28.5 tok/s (CUDA) across real filled 16K-124K contexts (4.21x faster than naive -ngl 16). Finally, we implement RAM-resident --engram-file in llama.cpp via a 67-line core patch (cos = 1.0000000, 0 MiB GPU table VRAM, +13 MiB gate) and expose a quantization-shift sign inversion when BF16-trained Engram gates are attached to quantized <8 GB weights (+0.0005 worse than OFF). Calibrating only the 9.53 MB L2+L5 gates on all 194/194 dequantized <8 GB GGUF tensors (W_deq, $3.10) reverses the inversion (-0.0014 better than OFF), restores native 1.0x scale optimality, cuts multilingual PPL (th_16k -2.54%, val_th -2.16%, val_en -1.99%), and reaches 89.67% BFCL v3 (+0.67 pp / +2 of 300 items vs. Standalone, tie p = 0.815). Because the frozen Stage 1 table spans only 54.33M tokens, overall 5-task macro currently trails Standalone (89.99% vs. 91.87%, p = 0.120); we therefore ship Standalone as our default production flagship and release SubMoE-Inkling-v1-memory.engram as an experimental v1 conditional-memory preview ready for 500M+-token v2 scaling. Total cloud training spend is $39.26.
```

---

## Step-by-Step Upload
1. Go to https://arxiv.org/submit → Start New Submission → upload `models/inkling-2-mini/paper/submoe_loop_engram_arxiv.tar.gz`.
2. Verify AutoTeX PDF preview matches `models/inkling-2-mini/paper/submoe_loop_engram.pdf` (8 pages), paste metadata above, and submit.
3. Once your arXiv ID is live, submit it at https://huggingface.co/papers and link both `KIM2548TH/submoe-splice` and `kim2548TH/SubMoE-Inkling-GGUF`.
