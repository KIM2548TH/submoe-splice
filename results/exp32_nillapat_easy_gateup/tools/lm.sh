#!/bin/bash
#SBATCH -p amd-9070xt --gres=gpu:2 -c 32 --mem=50G -t 02:00:00
# 1,885-question lm-eval suite, one request at a time. lm.sh NAME:SHARD1_BASENAME:RUN[,RUN...] ...   (KXXS_v40 / T2gu_v40 / KXXS_v32 are spliced here)
L=/var/tmp/submoe_$USER; KP=/var/tmp/submoe_keep_$USER; H=~/submoe_models; P=Qwen4-35B-A3B; NG=$P-ngram-Q8_0.gguf; [ -d $KP ] && { mkdir -p -m 700 $L; cp -aln $KP/. $L/; rm -rf $KP; }
mkdir -p -m 700 $L ~/submoe_bench/out; cd ~/submoe_bench/run; export LD_LIBRARY_PATH=$PWD LM=$PWD/lm.bin NSEQ=1
T=$L/$P-SubMoE-T2-00001-of-00002.gguf; K=$L/$P-GSQ-RCO-Q3_K_XXS-00001-of-00002.gguf; [ -f $L/$NG ] || { ./pcp $H/$NG $L/$NG.p && mv $L/$NG.p $L/$NG; }
for a in "$@"; do IFS=: read n f r <<< "$a"; s=$L/$f-00001-of-00002.gguf; own=
  case $f in KXXS_v40) python3 ../splice.py $s $T $K $L/v40; own=1;; T2gu_v40) python3 ../splice.py $s $T - $L/v40; own=1;; KXXS_v32) python3 ../splice.py $s $T $K $L/v32; own=1;; *) [ -f $s ] || { ./pcp $H/$(basename $s) $s.p && mv $s.p $s; };; esac
  ln -sf $NG $L/$f-00002-of-00002.gguf; R=; for x in ${r//,/ }; do R="$R skip$x:0.$x:-"; done; date
  ./subeval_lm $s ../out/lm_$n tok 0 ${R//skip00:0.00/base:0} 2> ../out/lm_$n.err; echo exit $?; case $s in $T|$K) ;; *) rm -f $s;; esac
done; echo ALLDONE; date
