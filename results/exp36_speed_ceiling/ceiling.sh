#!/bin/bash
#SBATCH -p amd-9070xt --gres=gpu:2 -c 32 --mem=50G -t 01:00:00
#SBATCH -o /home/%u/submoe_bench/ceiling/out.log
L=/var/tmp/submoe_$USER; H=~/submoe_models; P=Qwen4-35B-A3B; D=~/submoe_bench/ceiling; cd $D; date; df -h /var/tmp; ls -la $L; nproc
export LD_LIBRARY_PATH=$D:$HOME/submoe_bench/e2e GGML_VK_VISIBLE_DEVICES=0
N=$P-ngram-Q8_0.gguf; [ -f $L/$N ] || { ../run/pcp $H/$N $L/$N.p && mv $L/$N.p $L/$N; }
for m in SubMoE-T2 GSQ-RCO-Q3_K_XXS GSQ-RCO-Q4_K_S; do q=$P-$m-00001-of-00002.gguf; [ -f $L/$q ] || { ../run/pcp $H/$q $L/$q.p && mv $L/$q.p $L/$q; }; done
for m in SubMoE-T2 GSQ-RCO-Q3_K_XXS GSQ-RCO-Q4_K_S; do
  [ -f $L/HALF-$m-00001-of-00002.gguf ] || python3 half.py $L/$P-$m-00001-of-00002.gguf $L/HALF-$m-00001-of-00002.gguf &
done; wait
for m in SubMoE-T2 GSQ-RCO-Q3_K_XXS GSQ-RCO-Q4_K_S; do ln -sf $N $L/$P-$m-00002-of-00002.gguf; ln -sf $N $L/HALF-$m-00002-of-00002.gguf; done; date
run(){ # tag prefix model ncmoe extra...
  local tag=$1 pre=$2 m=$3 nc=$4; shift 4
  ./llama-bench -m $L/$pre-$m-00001-of-00002.gguf -dev Vulkan0 -ngl 99 -ncmoe $nc -fa 1 -ctk q4_0 -ctv q4_0 -t 16 -o jsonl "$@" 2>>err.log | python3 -c "
import sys,json
for l in sys.stdin:
    d=json.loads(l); print(json.dumps(dict(tag='$tag',model='$m',size='$pre',ncmoe=$nc,p=d['n_prompt'],n=d['n_gen'],depth=d.get('n_depth',0),ts=round(d['avg_ts'],2),samples=[round(x,2) for x in d['samples_ts']])),flush=True)" | tee -a ceiling.jsonl; }
# same expert-layer placement for full and half, taken from the earlier 4/8/16 GB runs; order full,half,half,full so warm-up cannot favour one side
run warmup $P SubMoE-T2 38 -p 0 -n 128 -r 1
for c in "4GB SubMoE-T2 38" "4GB GSQ-RCO-Q3_K_XXS 40" "4GB GSQ-RCO-Q4_K_S 40" "8GB SubMoE-T2 25" "16GB SubMoE-T2 0" "16GB GSQ-RCO-Q3_K_XXS 0" "16GB GSQ-RCO-Q4_K_S 10"; do set -- $c
  run $1 $P $2 $3 -p 0 -n 32 -r 1 >/dev/null
  for pre in $P HALF HALF $P; do run $1 $pre $2 $3 -p 2048 -n 256 -r 3; done; done
echo SHORTDONE; date
for pre in $P HALF; do run 4GB_long $pre SubMoE-T2 38 -p 0 -n 128 -d 122880 -r 1; done
echo ALLDONE; date
