# Exp 51: should MTP stop guessing when it is unsure?

25 December 2026. SubMoE-T2-Fast-v2, llama.cpp b13385 Vulkan, one GTX 1080 Ti set up like a 6 GB card
(experts in RAM, 2,100 MiB expert cache, CPU share 0.90, 64K context). Eight prompts of 256 words: three code, two English, three Thai.

**Question.** MTP guesses the next words and the model checks them. Wrong guesses waste time.
Does it help to stop when MTP is less sure than a limit (`--spec-draft-p-min`)?

**Answer.** Not today. Stopping early throws out many wrong guesses, but the best dynamic setting is no faster than always guessing one word.
A bigger gain is available without new code: **three words for code, one word for Thai**.

## Speed (`pmin2.jsonl`, two runs each, second run in reverse order)

| Most words | Stop below | All, tok/s | Code | English | Thai | Two runs differ by |
|---|---|---|---|---|---|---|
| 1 | never | **25.2** | 27.4 | 25.5 | **23.3** | 9 % |
| 1 | 50 % | 23.5 | 27.7 | 23.3 | 20.6 | 6 % |
| 2 | never | 24.8 | 33.3 | **26.0** | 19.3 | 3 % |
| 2 | 50 % | 23.7 | 30.8 | 24.0 | 19.1 | 12 % |
| 3 | never | 23.4 | **34.8** | 23.3 | 17.6 | 2 % |
| 3 | 70 % | 25.0 | 34.2 | 23.7 | 20.2 | 1 % |
| 4 | 70 % | 23.4 | 31.6 | 21.1 | 19.8 | 3 % |

Differences below about 10 % are within the noise. Clear results: guessing three words is 27 % faster than one for code and 24 % slower for Thai.
Picking the length by the kind of text (3 for code, 2 for English, 1 for Thai) would give about 27.4 tok/s, 9 % more than always one word. This is calculated from the table, not run.

## Why stopping early does not pay off

| Setting | Guessed words per step | Time per step |
|---|---|---|
| 1, never stop | 0.99 | 66.3 ms |
| 2, never stop | 1.98 | 81.8 ms |
| 3, never stop | 2.95 | 95.4 ms |
| 1, stop below 50 % | 0.82 | 69.9 ms |
| 3, stop below 70 % | 1.36 | 80.5 ms |

With a fixed length a step costs about 52 ms plus 15 ms per guessed word. By that rule "3, stop below 70 %" should take 72 ms, but it takes 80.5 ms.
The likely cause is known in llama.cpp: when the number of guessed words changes from step to step, the compute graph is built again.
Pull request 31156 (open) keeps several graphs and names `--spec-draft-p-min` as a case it fixes. We have not tested it.
Without that extra time the setting would reach about 28 tok/s, 11 % more than one word. **This is an estimate**, and probably a little high, because the last rejected guess also costs time.

## First run (`pmin.jsonl`)

The same setting measured 20.9 tok/s at the start and 25.3 at the end, so its speeds must not be compared. The cause was not found.
The number of accepted words does not depend on speed and matches the second run.

## Limits

- One old card with Vulkan. The GTX 1660 SUPER uses CUDA and may behave differently.
- Eight prompts. The answers are not identical between settings.

Tools: `tools/pmin.py`, `tools/pmin.sh`, `tools/pmin2.sh`.
