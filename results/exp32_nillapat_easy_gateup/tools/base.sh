#!/bin/bash
#SBATCH -p amd-9070xt --gres=gpu:2 -c 32 --mem=50G -t 00:40:00
# base.sh MODEL_SHARD1 NAME RUN... ; the n-gram table is read at random, so it must sit on the node's NVMe
L=/var/tmp/submoe_$USER; mkdir -p -m 700 $L; H=~/submoe_models; NG=Qwen4-35B-A3B-ngram-Q8_0.gguf; date
[ -f $L/$NG ] || { ~/submoe_bench/run/pcp $H/$NG $L/$NG.p && mv $L/$NG.p $L/$NG; }
m=$1; n=$2; shift 2; b=$(basename $m); [ -f $L/$b ] || { ~/submoe_bench/run/pcp $m $L/$b.p && mv $L/$b.p $L/$b; }
ln -sf $NG $L/${b/00001-of/00002-of}; date
cd ~/submoe_bench/run; mkdir -p ../out; export LD_LIBRARY_PATH=$PWD; ./subeval $L/$b ../out/$n.jsonl tok 0 "$@" 2> ../out/$n.err; echo exit $?; date
case $n in T2|Q3_K_XXS) ;; *) rm -f $L/$b $L/${b/00001-of/00002-of};; esac
