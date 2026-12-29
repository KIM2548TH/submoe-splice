---
license: apache-2.0
base_model: thinkingmachines/Inkling-2-Mini
tags:
  - gguf
  - moe
  - looped-transformer
  - submoe
  - engram
  - conditional-memory
  - agent
  - tool-calling
  - coding
  - thai
  - llama.cpp
language:
  - en
  - th
  - multilingual
pipeline_tag: text-generation
---

# SubMoE-Inkling v1 — 26.4B Looped-Transformer MoE in 7.98 GB (Up to 124K on 8 GB VRAM)

**Small (7.98 GB — 2.62× smaller than 20.92 GB Qwen4-35B-A3B Q4_K_S) · Smart (ties Q4_K_S at 91.87% across 1,255 tool-calling, coding, math & Thai exams; #1 Micro 88.21%) · Long Context (4K–124K under an 8 GB VRAM cap).**

Runs Thinking Machines Lab's 26.4B Looped-MoE (`Inkling-2-Mini`: 24 physical layers looped 3× into 48 effective layers) as **one single self-contained GGUF** (fine-tuned attention weights already merged inside) on stock `llama.cpp`, Ollama, and LM Studio — no plugin needed. Measured under ≤8 GB VRAM limits on 16/11 GB cards: **90 tok/s at 4K**, **84 tok/s at 16K**, **53 tok/s at 64K**, and **34 tok/s at 124K** on RX 9070 XT (est. **45–55 tok/s** on RTX 4060 at short context; native 8 GB card not yet measured).

[![Interactive explorer: see what is inside the model and what runs on your card](https://raw.githubusercontent.com/KIM2548TH/submoe-explorer/main/assets/preview.webp)](https://kim2548th.github.io/submoe-explorer/?f=ink)

**[Open the interactive explorer](https://kim2548th.github.io/submoe-explorer/?f=ink)** to see what is inside the model, what fits on your PC, and measured speeds. English and Thai.

## Run it

```bash
pip install git+https://github.com/KIM2548TH/submoe-splice

submoe-serve --hf kim2548TH/SubMoE-Inkling-GGUF --ctx 16384 --auto-tune
```

You need [llama.cpp](https://github.com/ggml-org/llama.cpp/releases) b13385 or newer; on NVIDIA take the CUDA build. The first start downloads 7.98 GB, then `--auto-tune` tests a few settings on your card and remembers the best one. After that, open http://127.0.0.1:8080.

<details><summary>Without the script</summary>

```bash
# 8 GB card, 16K context, everything on the card (on Linux with nothing else open, -ub 512 reads faster)
llama-server -hf kim2548TH/SubMoE-Inkling-GGUF \
  -ngl 99 -fit off -fa on -ctk q4_0 -ctv q4_0 -c 16384 -b 2048 -ub 256 -np 1 \
  --jinja --reasoning-format deepseek --reasoning-budget 768

# NVIDIA 8 GB, 64K: the looped layers stay on the card, the 12 others go to RAM with a cache for their busy experts.
# For 124K use -c 126976 and --moe-cache-mib 800
llama-server -m SubMoE-Inkling-v1.gguf \
  -ngl 99 -fit off -fa on -ctk q4_0 -ctv q4_0 -c 65536 -b 2048 -ub 1024 -np 1 -t 8 \
  -ot "blk\.(0|1|2|3|4|5|18|19|20|21|22|23)\.ffn_.*_exps=CPU" -lm none --moe-cache-mib 1500 --moe-cache-cpu-share 0 \
  --jinja --reasoning-format deepseek --reasoning-budget 768

# AMD 8 GB, 64K: the same idea. For 124K use -c 126976 and --moe-cache-mib 800
llama-server -m SubMoE-Inkling-v1.gguf \
  -dev Vulkan0 -ngl 99 -fit off -fa on -ctk q4_0 -ctv q4_0 -c 65536 -b 2048 -ub 512 -np 1 -t 8 \
  -ot "blk\.(0|1|2|3|4|5|18|19|20|21|22|23)\.ffn_.*_exps=CPU" -lm none --moe-cache-mib 1900 --moe-cache-cpu-share 0 \
  --jinja --reasoning-format deepseek --reasoning-budget 768

# NVIDIA 4 GB, 16K. For 64K use -c 65536 and --moe-cache-mib 1100.
# For 124K use -c 126976, --moe-cache-mib 800 and -ub 512
llama-server -m SubMoE-Inkling-v1.gguf \
  -ngl 99 -fit off -fa on -ctk q4_0 -ctv q4_0 -c 16384 -b 1024 -ub 1024 -np 1 -t 6 \
  -cmoe --moe-cache-mib 1750 --moe-cache-cpu-share 0.9 \
  --jinja --reasoning-format deepseek --reasoning-budget 768

# 12 to 16 GB card, 124K, everything on the card
llama-server -m SubMoE-Inkling-v1.gguf \
  -ngl 99 -fit off -fa on -ctk q4_0 -ctv q4_0 -c 126976 -b 2048 -ub 1024 -np 1 \
  --jinja --reasoning-format deepseek
```

On a PC with an AMD or Intel processor that has its own graphics, always add `-dev Vulkan0` to a Vulkan build. Without it the work can be split onto the slow built-in graphics, which was 6.5 times slower in our test.
</details>

## Scores

1,255 questions, temperature 0, thinking limited to 768 tokens.

| Model | Size | Tools (BFCL, 300) | Instructions (IFEval, 541) | Code (HumanEval / +, 164) | Math (GSM8K, 200) | Thai (50) | Mean of 5 | All 1,255 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **SubMoE-Inkling v1** | **7.98 GB** | 89.00 | 81.52 | 96.34 / 87.80 | 96.50 | 96.00 | **91.87** | **88.21** |
| v1 + memory file (experimental) | 7.98 GB + 2.17 GB RAM | 89.67 | 79.48 | 93.29 / 87.20 | 95.50 | 92.00 | 89.99 | 86.77 |
| Inkling-2-Mini, UD-Q2_K_XL | 9.14 GB | 81.67 | 85.21 | 92.68 / 88.41 | 97.50 | 98.00 | 91.01 | 87.81 |
| [SubMoE-Qwen4 v2](https://huggingface.co/kim2548TH/Qwen4-35B-A3B-SubMoE-T2-GGUF) | 15.28 GB | 88.67 | 80.41 | 93.29 / 86.59 | 97.00 | 100.0 | 91.87 | 87.49 |
| Qwen4-35B-A3B Q4_K_S | 20.92 GB | 89.33 | 79.48 | 97.56 / 91.46 | 97.00 | 96.00 | 91.87 | 87.65 |

- Against its base, v1 is **better at tools** (+7.33 points, p = 0.0007) and **worse at following strict instructions** (-3.70 points, p = 0.022).
- Against the 20.92 GB Qwen4 Q4_K_S there is no clear difference on any of the five exams (p ≥ 0.359).

## Speed

Real prompts that fill the context, with memory use held under 8 GB. **Both test cards are bigger than 8 GB; we have not measured a real 8 GB card yet.** If you have one, please post your numbers in the Community tab.

| Context | RX 9070 XT, Vulkan: read / write | RTX 2080 Ti, CUDA: read / write | Where the layers are |
|---|---:|---:|---|
| 16K | 1,168 / 84 tok/s | 804 / 62 tok/s | all on the card |
| 64K | 1,133 / 62 tok/s | 601 / 42 tok/s | 12 layers in RAM, expert cache on the card |
| 124K | 1,008 / 47 tok/s | 447 / 32 tok/s | 12 layers in RAM, smaller cache |

**Faster settings since 29 December 2026.** At 64K and 124K the model now writes 14 to 39 % faster and reads 3 to 63 % faster than with our first settings, on the same file and the same cards. `submoe-serve` uses them by itself; update it with `pip install -U git+https://github.com/KIM2548TH/submoe-splice`. They need about 7.5 GB of free RAM. With less, the script keeps the old split. [All runs](https://github.com/KIM2548TH/submoe-splice/blob/main/models/inkling-2-mini/results/loop_on_card_cache_speed.json)

**A real 4 GB laptop** (RTX 3050 Ti, 16 GB of RAM) reads 349 and writes 30 tok/s at 16K after an 8,000-token prompt, 258 / 22 at 64K after a 60,000-token prompt, and 163 / 16 at 124K after a 120,000-token prompt. Reading that last prompt takes about 12 minutes the first time.

**Editing code?** Add `--ngram` to `submoe-serve` (or `--spec-type ngram-mod` to `llama-server`). The model then guesses ahead from text already in the chat. Copying a Python file with small changes went from 63 to 160 tok/s on the RTX 2080 Ti at 16K. New text gets no faster, and short Thai or edit answers were up to 30 % slower on small cards, so it is off by default.

By memory speed we expect about 45 to 55 tok/s on an RTX 4060 and 65 to 75 on an RTX 3070 or 5060 at short context. At 64K and above, RAM speed matters too.

## Files

| File | Size | What it is |
|---|---:|---|
| **`SubMoE-Inkling-v1.gguf`** | 7.98 GB | The complete model (**fine-tuned attention LoRA is already merged inside**). This single file is all you need. |
| `SubMoE-Inkling-v1-memory.engram` | 2.17 GB, in RAM | Experimental memory table. Text prediction gets 2.0 to 2.5 % better in Thai and English, but the exam mean is lower, so it is off by default. |
| `SubMoE-Inkling-v1-memory-full.engram` | 3.26 GB, in RAM | An earlier, larger table, kept for research. |

The memory files need a [67-line llama.cpp patch](https://github.com/KIM2548TH/submoe-splice/tree/main/models/inkling-2-mini/llama_cpp_engram); then add `--engram-file SubMoE-Inkling-v1-memory.engram`.

## How it was made

Tensors from three Unsloth quantizations of Inkling-2-Mini are combined without quantizing the experts again: the layers that run three times per word get better precision, the rest stay small. The attention layers were fine-tuned on examples that keep the model's thinking, then merged directly into `SubMoE-Inkling-v1.gguf`. [Paper PDF](https://github.com/KIM2548TH/submoe-splice/blob/main/models/inkling-2-mini/paper/submoe_loop_engram.pdf) · [Full report, scripts and raw results](https://github.com/KIM2548TH/submoe-splice/tree/main/models/inkling-2-mini).

License: Apache-2.0, the same as the base model [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini).
