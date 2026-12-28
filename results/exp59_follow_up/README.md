# Exp 59: 124K Follow-Up Question & Multi-Document Cache Latency on a 4 GB Laptop

25 December 2026. RTX 3050 Ti Laptop (4 GB VRAM), Ryzen 5 6600H, 16 GB RAM, Linux, `llama.cpp b13385` CUDA (`SubMoE-T2-Fast-v2`, `-c 126976 -b 1024 -ub 1024 -cram 0 --spec-type draft-mtp -ctkd q4_0 -ctvd q4_0 --spec-draft-n-max 1 --spec-draft-p-min 0.0`).

**Question.** After paying the initial ~4-minute prefill cost to read a `118,020`-token document at `124K` context on a 4 GB laptop, how fast are follow-up questions on the same document—and what happens when switching documents or editing the middle of a prompt?

## Measured Results (`turns.jsonl`)

Peak VRAM: **`3,633 MiB`** / `4,096 MiB` (`12,155 MiB` RAM available, `3,985 MiB` swap used, total wall `464 s`).

| Turn | Cached tokens | New prompt tokens | Prompt time | Time to first word | Decode speed |
|---|---:|---:|---:|---:|---:|
| Doc A — 1st question (`CORE_THESIS.md` + context) | `0` | `118,020` | `255.41 s` | `255.47 s` | `34.6 tok/s` |
| **Doc A — 2nd question (follow-up)** | **`118,067`** | `24` | **`0.49 s`** | **`1.30 s`** | **`35.4 tok/s`** |
| **Doc A — 3rd question (follow-up)** | **`118,095`** | `24` | **`0.54 s`** | **`0.61 s`** | **`34.6 tok/s`** |
| Doc B — 1st question (`README`) | `13` | `30,025` | `60.01 s` | `60.05 s` | `34.3 tok/s` |
| **Doc B — 2nd question (follow-up)** | **`30,085`** | `20` | **`0.52 s`** | **`1.01 s`** | `31.3 tok/s` |
| Doc B — line inserted in the middle (cache invalidated) | `13` | `30,035` | `58.22 s` | `58.25 s` | `36.6 tok/s` |
| Doc C — 1st question (Python code) | `13` | `4,024` | `8.07 s` | `8.14 s` | `37.1 tok/s` |
| Doc B again after Doc C (single-slot eviction) | `13` | `30,035` | `56.73 s` | `57.01 s` | `38.9 tok/s` |

## Takeaway
- **Same-document follow-ups at `118K` are instant:** `0.61–1.30 s` to first word (`> 99.9%` prefix cache hit) and `34.6–35.4 tok/s` write speed on a 4 GB laptop.
- **Prefix invalidation or switching documents** re-prefills from the point of divergence (`~500 tok/s`, ~`60 s` per `30K` tokens).

Raw data: [`turns.jsonl`](turns.jsonl).
