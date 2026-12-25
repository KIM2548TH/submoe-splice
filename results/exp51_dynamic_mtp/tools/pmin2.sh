#!/bin/bash
#SBATCH -p nvidia-gtx1080 --gres=gpu:2 -c 36 --mem=28G -t 00:50:00
#SBATCH -J exp51-pmin2
#SBATCH -o /home/%u/submoe_bench/exp51/out/pmin2_%j.log
cd ~/submoe_bench/exp51; F=/var/tmp/submoe_$USER/Qwen4-35B-A3B-SubMoE-T2-Fast-v2-00001-of-00002.gguf; ls -lL $F | cut -c1-60; date
export LM=none; A="1:0 1:0.5 2:0 2:0.5 3:0 3:0.7 4:0.7"; B=$(echo $A | tr ' ' '\n' | tac | tr '\n' ' ')
python3 pmin.py $F out/pmin_warm.jsonl 1:0; python3 pmin.py $F out/pmin2.jsonl $A $B
date; echo JOBDONE
