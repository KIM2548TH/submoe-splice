#!/bin/bash
#SBATCH -p amd-9070xt --gres=gpu:2 -c 32 --mem=50G -t 00:40:00
#SBATCH -o /home/%u/submoe_bench/act/out.log
L=/var/tmp/submoe_$USER; cd ~/submoe_bench/act; export LD_LIBRARY_PATH=$HOME/submoe_bench/run; ln -sf ../run/lib* .; date
M=$L/Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf; T=../run/tok
LIMIT=1 ./actstat $M smoke.jsonl $T stats keep:1.0 2>smoke.err; echo smoke exit $?; date
./actstat $M act.jsonl $T stats pos keep:0.99 keep:0.95 keep:0.90 2>act.err; echo exit $?; date; echo ALLDONE
