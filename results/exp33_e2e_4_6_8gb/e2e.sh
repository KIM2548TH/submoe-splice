#!/bin/bash
#SBATCH -p amd-9070xt --gres=gpu:2 -c 32 --mem=50G -t 01:30:00
L=/var/tmp/submoe_$USER; H=~/submoe_models; P=Qwen4-35B-A3B; cd ~/submoe_bench/e2e; date
q=$P-GSQ-RCO-Q4_K_S-00001-of-00002.gguf; [ -f $L/$q ] || { ../run/pcp $H/$q $L/$q.p && mv $L/$q.p $L/$q; }
for m in GSQ-RCO-Q4_K_S GSQ-RCO-Q3_K_XXS; do ln -sf $P-ngram-Q8_0.gguf $L/$P-$m-00002-of-00002.gguf; done; date
python3 e2e.py $L e2e.jsonl ${TIERS:-4096,6144,8192} ${LONG:-1} Q4_K_S=$q Q3_K_XXS=$P-GSQ-RCO-Q3_K_XXS-00001-of-00002.gguf; date
