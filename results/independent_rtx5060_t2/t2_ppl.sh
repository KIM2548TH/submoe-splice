#!/bin/bash
# llama-perplexity for 4 models x 3 texts, same settings as the repo's Exp 16 (-c 512, -fa 1).
# GPU offload: let llama.cpp fit layers to the 8 GB GPU automatically (no -ngl/-ncmoe).
cd /e/submoe-splice/bench
L=/e/submoe-splice/llama
G=/e/submoe-splice/models/gsq
declare -A M=(
  [gsq_iq2_s]=$G/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf
  [t2]=$G/Qwen4-35B-A3B-SubMoE-T2-00001-of-00002.gguf
  [gsq_q4_k_s]=$G/Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf
  [ud_iq2_xxs]=/e/submoe-splice/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
)
mkdir -p t2ppl
for m in gsq_iq2_s t2 gsq_q4_k_s ud_iq2_xxs; do
  for t in en:48 py:32 th:32; do
    n=${t%%:*}; c=${t##*:}
    $L/llama-perplexity.exe -m "${M[$m]}" -f $n.txt -c 512 -b 512 --chunks $c -fa on -t 8 > t2ppl/${m}_$n.log 2>&1
    echo "$m $n $(grep -o 'Final estimate: PPL = [0-9.]* +/- [0-9.]*' t2ppl/${m}_$n.log || echo FAILED)"
  done
done
echo PPL_DONE
