# Exp 54: what is inside "waiting, copying, CPU overhead"

25 December 2026. Same setup as Exp 52: SubMoE-T2-Fast-v2, llama.cpp b13385 Vulkan, one GTX 1080 Ti + i9-7980XE like a 6 GB card, 2,100 MiB expert cache, MTP guessing one word, 64K context, 192 words per prompt.
Exp 52 got its 47 % by subtraction. Here timers sit at every point where the CPU and the card hand work over, so all parts add up to the step.

| Part of a step (second start) | Code, 60.9 ms | Thai, 58.6 ms | Times per step |
|---|---|---|---|
| CPU waits for the card (mostly the card computing) | 22.3 ms, 37 % | 22.5 ms, 38 % | about 370 |
| Writing and sending commands to the card | 13.5 ms, 22 % | 13.7 ms, 23 % | 84 |
| Experts on the CPU | 12.0 ms, 20 % | 9.9 ms, 17 % | 42 |
| Small copies between RAM and card, 11 MiB | 8.8 ms, 14 % | 8.5 ms, 15 % | 352 |
| Outside the model run (choosing words, server) | 2.2 ms, 4 % | 1.9 ms, 3 % | |
| Preparing the graph | 1.4 ms, 2 % | 1.2 ms, 2 % | 4 |
| Everything else (cache bookkeeping, scheduler, upload calls, n-gram lookup) | 0.8 ms, 1 % | 0.9 ms, 1 % | |

- **Exp 52 was wrong about the CPU experts**: it estimated 3.7 ms, measured 10 to 12 ms.
- **n-gram lookup**, the only other work on the CPU: 0.04 to 0.06 ms per step (0.1 %) when its rows are in RAM. On the first start 3.2 ms (code, 5 %) and 7.5 ms (Thai, 11 %). The table lay on a network drive. That this label is the n-gram lookup is read from the code, not timed on its own; Exp 53 tests it directly.

## Limits
- The timers follow the CPU. The card also works while the CPU writes commands, so the wait is not the same as the card's own 30 ms, and halving a part may gain less than the arithmetic says.
- "Upload" times only the call. The transfer itself (13 to 19 MiB per step) is inside the wait. The wait for the router's choice is also inside it.
- Two prompts, one old card with Vulkan. CUDA on the GTX 1660 SUPER may split differently.
- Timers add little: 63.0 / 59.7 ms without, 60.9 to 65.4 with. The spread between starts is as large.

Tools: `tools/patch.py` (timers for `ggml-backend.cpp`), `tools/wait.py`, `tools/wait.sh`. Raw data: `wait.jsonl`.
