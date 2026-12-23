#!/bin/bash
#SBATCH -p amd-9070xt --gres=gpu:2 -c 32 --mem=50G -t 01:00:00
# easy-to-decode gate/up (Q3_K_XXS) on the T2 backbone, with the original, v4.0 and v3.2 W_down
L=/var/tmp/submoe_$USER; H=~/submoe_models; P=Qwen4-35B-A3B; cd ~/submoe_bench/run; export LD_LIBRARY_PATH=$PWD
T=$P-SubMoE-T2-00001-of-00002.gguf; K=$P-GSQ-RCO-Q3_K_XXS-00001-of-00002.gguf; date
for f in $T $K; do [ -f $L/$f ] || { ./pcp $H/$f $L/$f.p && mv $L/$f.p $L/$f; }; done
mkdir -p $L/v40 $L/v32
for v in v40 v32; do [ $(ls $L/$v | wc -l) = 40 ] || ./mkdown $H/down_bf16 imat.f32 $L/$v $v > ../out/mkdown_$v.log || exit 1; [ $(ls $L/$v | wc -l) = 40 ] || { echo "W_down $v incomplete"; exit 1; }; tail -1 ../out/mkdown_$v.log; done; date
S="base:0:- skip22:0.22:- skip35:0.35:-"
run() { ln -sf $P-ngram-Q8_0.gguf $L/$1-00002-of-00002.gguf; n=$1; shift; ./subeval $L/$n-00001-of-00002.gguf ../out/$n.jsonl tok 0 "$@" 2> ../out/$n.err; echo exit $?; date; rm -f $L/$n-0000*; }
python3 ../splice.py $L/KXXS_T2down-00001-of-00002.gguf $L/$T $L/$K - && run KXXS_T2down $S
python3 ../splice.py $L/T2gu_v40-00001-of-00002.gguf $L/$T - $L/v40 && run T2gu_v40 $S
python3 ../splice.py $L/KXXS_v40-00001-of-00002.gguf $L/$T $L/$K $L/v40 && run KXXS_v40 $S
python3 ../splice.py $L/KXXS_v32-00001-of-00002.gguf $L/$T $L/$K $L/v32 && run KXXS_v32 $S
rm -rf $L; echo ALLDONE
