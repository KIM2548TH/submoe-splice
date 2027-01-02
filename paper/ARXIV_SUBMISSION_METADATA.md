# arXiv & Hugging Face Papers Submission Package (`v3.5` — with `Auto-MLF` + `HARC025` 12 GB)

## Verified LaTeX Source Archive
- **Upload file:** `paper/submoe_splice_arxiv.tar.gz` (contains `submoe_splice.tex`, `fig_dualskip_nf3.pdf`, `fig_gen_niah.pdf` — compile-verified standalone via Tectonic!)
- **Compiled PDF preview:** `paper/submoe_splice.pdf` (16 pages, 2 vector figures, 13 tables, 0 errors, 0 overfull hboxes, 0 missing refs/cites)

---

## Copy-Paste arXiv Metadata

- **Title:**
  `SubMoE-Splice: Training-Free GGUF Splicing, Live llama.cpp Gate-Skip, and 3-bit NF3-ALS Column-Major Dual-Skip for 4GB-24GB MoE Inference`
- **Primary Category:** `cs.LG` (Machine Learning)
- **Cross-List Categories:** `cs.DC` (Distributed, Parallel, and Cluster Computing), `cs.CL` (Computation and Language)
- **Comments:**
  `16 pages, 2 figures, 13 tables. Includes Engram-Conditioned Auto-MLF (12 GB full-GPU up to 128K). Code, GGUF splicer CLI, single-path CUDA kernels, and llama.cpp plugin available at https://github.com/KIM2548TH/submoe-splice`
- **License:** CC BY 4.0 (or arXiv.org perpetual non-exclusive license)

### Plain-Text Abstract (Ready to Paste on arXiv.org)
```text
Deploying fine-grained Mixture-of-Experts (MoE) LLMs -- Qwen4-35B-A3B (40L x 256E, d_ff=512) and Qwen3-30B-A3B (48L x 128E, d_ff=768) -- on consumer and mid-tier 4GB-24GB GPUs faces a steep memory-quality cliff: 4-bit checkpoints (Q4_K_S, 20.92 GB) overflow 16GB GPUs, whereas 2-bit checkpoints (IQ2_S, 13.39 GB) degrade non-English perplexity and collapse on 124K bilingual Needle-in-a-Haystack (NIAH) retrieval (50.0% overall, 16.7% at 124K; p=0.027 below Q4_K_S on 1,885Q lm-eval). We present SubMoE-Splice, a strictly training-free systems framework offering two complementary deployment paths validated end-to-end across five real hardware tiers (4GB RTX 3050 Ti, 16GB T4, 24GB L4, 80GB A100, and 141GB H200): (1) Drop-In Today (v2.6 SubMoE-T2 + Live llama.cpp Plugin): zero-requantize whole-tensor GGUF splicing produces a 100% standard 15.12 GB .gguf that fits 100% inside a 16GB Tesla T4 in unmodified llama.cpp (53.18 tok/s decode, +29.7% vs. spilled Q4_K_S; 904 tok/s prefill, 2.31x), runs 71.52 tok/s (+18.6%) on L4, and boots at 128K context in 2,411 MiB VRAM (-641 MiB vs. Q4_K_S), while a 60-line drop-in libggml-cpu.so mul_mat_id plugin skips 21.8% of real MoE rows on a 4GB RTX 3050 Ti with lossless llama-perplexity (7.0322 vs. 7.0444) and +10-21% prefill speedup; and (2) Next-Gen Single-Path Dual-Skip Engine (v3.2 NF3-ALS): replacing row-major 2-bit W_down with training-free 3-bit Group-32 Lloyd-Max NF3-ALS Column-Major W_down (40s, zero gradient training) unlocks simultaneous W_up+W_down skipping down to 2.14-2.42 eff bpw (below IQ2_S's 2.50 bpw). Using a fused Zero-Memset Dynamic-SplitN CUDA kernel with fair pre-allocated workspaces, v3.2 beats real Q4_K_S, IQ2_S, and W_up-Only from B=1 (40L Cold-L2: 2.075 ms, 1.26x vs. Q4_K_S, 1.025x vs. IQ2_S) through B=32 (1.22-1.63x vs. Q4_K_S, 1.19-1.40x vs. IQ2_S), beats IQ2_S on both EN (8.662) and Thai (17.984) PPL, rescues 124K bilingual NIAH to 94.4%-100.0% (100% at 124K), and is the only sub-4-bit method statistically indistinguishable from Q4_K_S on 1,885Q Paired Bootstrap lm-eval (74.19% vs. 75.28%, p=0.117); and (3) 12 GB Full-GPU Auto-MLF + HARC (SubMoE-Qwen4-MLF-v2.1-12GB): treating Qwen4's 20.5B Per-Layer-Embedding (PLE) n-gram table as the 257th protected memory atom inside an exact 257x257 rank-1 Schur-complement OMP physically slices raw quantized GGUF experts verbatim (zero retraining, stock llama.cpp). Pairing our multi-bit knapsack base B13_5 (13.50 GB) with Pure L2 Schur Auto-MLF (256 -> 216 experts) plus a 0.8s closed-form HARC router calibration patch (0 extra bytes) yields MLF-v2.1-12GB (11.71 GB), fitting 4K-128K full-GPU under 12.0 GiB measured DRM VRAM (10.54-11.87 GiB, 126.9 tok/s short, 113.6 tok/s at 117K) while achieving statistical parity with 1.78x larger 20.92 GB Q4_K_S across all 1,505 shared items (Pooled 1,255: 87.09% @768 p=0.579 ns, 86.93% @unlim p=0.195 ns; IFEval 80.41% beating Q4_K_S; ThaiAgent 98.0%; ThaiExam 250 78.80% p=0.701 ns), beating unpruned 15.28 GB Base on strictly unseen MATH-500 (79.0% vs. 78.0%; Unseen 300 79.33%, p=1.000), and winning statistically over MLF-v1 on all 1,805 items (84.65% vs. 82.94%, +31 items, p=0.0306*). Finally, cross-architecture validation on Qwen3-30B-A3B confirms both v2.6 T_SKIP (closing 91.1% of the UD-IQ2_XXS -> Q4_K_S EN PPL gap) and an automatic Outlier-Protected Hybrid Col-Q4_0/NF3-ALS rule (protecting just 8/48 spike layers rescues naive NF3 from PPL 333.5 to 10.771, beating Q2_K and UD-IQ2_XXS across all three corpora).
```

---

## Step-by-Step Upload
1. Go to https://arxiv.org/submit → Start New Submission → upload `paper/submoe_splice_arxiv.tar.gz`.
2. Verify AutoTeX PDF preview matches `paper/submoe_splice.pdf` (16 pages), paste metadata above, and submit.
3. Once your arXiv ID (`2612.XXXXX`) is live, submit it at https://huggingface.co/papers (click **Submit paper** and link both the GitHub repo and the `SubMoE-T2-GGUF` Hugging Face model repos!).
