# Exp 49: can we guess the next experts, and does grouping experts help?

25 December 2026. Model: SubMoE-T2-Fast-v2 (40 layers, 256 experts per layer, 8 used per layer and word).

**Question.** On a 4-6 GB card most experts sit in RAM. If we guess the next experts early, they can be copied to the card before they are needed.
Does it help to sort the experts into groups or branches first, without any training?

**Answer.** Grouping does not help. Simple counting beats it, and adding branches to the best guess changes almost nothing or makes it worse (-5 to +0.5 points).
The best guess without training is the next layer's own router, applied one layer early, plus counting.

This experiment only counts. **No speed was measured**, and nothing here is built into llama.cpp.

## How it was done

- `exdump.cpp` ran the model over 512-word pieces of English (48), Python (32) and Thai (32) text and saved the 8 experts used in every layer.
  It also saved what the router of layer l+k would pick from the input of layer l. Self check at k=0: 100.0 %.
- 16,384 words per language were used. The first 40 % were counted, the next 10 % chose the settings, the last 50 % gave the results below.
- `expred.py` tested the guesses. `expred2.py` gave grouping its fairest chance: groups and branches were added to the best simple guess, and the weight could be 0.
- `sim.cpp` replayed an expert cache of three sizes with uploads that start early.

## Guess 16 of 256 experts: how many of the 8 used ones are covered?

| Guess | English | Python | Thai |
|---|---|---|---|
| Groups of 8, whole groups | 26.7 % | 39.6 % | 46.6 % |
| Co-activation table, one layer ahead | 33.8 % | 49.9 % | 53.4 % |
| 128 branches (k-means of whole 40-layer routes) | 42.3 % | 55.1 % | 60.9 % |
| Used in the last words | 60.9 % | 58.8 % | 69.6 % |
| **A** = last words + same word seen before | 67.0 % | 66.5 % | 71.6 % |
| A + branches | 61.7 % | 67.0 % | 70.1 % |
| A, but fetching whole groups of 2 | 58.7 % | 59.9 % | 65.9 % |
| A, but fetching whole groups of 8 | 39.2 % | 45.5 % | 52.3 % |
| **Next router one layer early + A** | 83.0 % | 81.2 % | 85.5 % |
| Next router one layer early + A + branches | 77.9 % | 81.4 % | 85.1 % |
| Next router four layers early + A | 76.6 % | 73.4 % | 78.8 % |

When a group of 8 is fetched, only 1.45 (English) to 1.78 (Thai) of its experts are used in that layer.

## Replay: share of experts already on the card

Up to 4 uploads per layer. "No guess" uploads an expert only after it was missed.

| Cache | Language | No guess | A | A + branches | Next router + A | Perfect guess |
|---|---|---|---|---|---|---|
| 600 MiB (4 GB card) | English | 54.3 % | 64.6 % | 62.6 % | 75.2 % | 92.1 % |
| | Python | 51.9 % | 63.3 % | 64.4 % | 72.4 % | 90.7 % |
| | Thai | 62.0 % | 70.4 % | 70.2 % | 79.7 % | 96.1 % |
| 2,100 MiB (6 GB card) | English | 80.2 % | 84.3 % | 84.4 % | 90.6 % | 99.3 % |
| | Python | 80.6 % | 83.6 % | 85.0 % | 90.1 % | 99.5 % |
| | Thai | 86.5 % | 87.5 % | 89.0 % | 93.7 % | 99.8 % |

"A" starts a whole word early; the other guesses start one layer early.
With only 1 upload per layer the gain is small: on 2,100 MiB, English goes from 79.3 % to 82.8 %.
About half of the uploaded experts are thrown out unused at 4 uploads per layer.

## Limits

- One model, three texts, and a replay with a fixed number of uploads per layer instead of a real PCIe link.
- Computing the next router early costs some time on the card. That cost is not counted.
- llama.cpp pull request 32066 (open) already uploads the next layer's experts early, but only for reading prompts.
- Similar work exists: ST-MoE (arXiv 2606.15453) uses a co-activation table without training, and "Speculating Experts" (arXiv 2603.19289) uses the next router and reports 5-14 % less time per word.
  We did not find anyone who groups whole expert routes into branches, but we only searched a few times.
