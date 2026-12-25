#!/bin/bash
#SBATCH -p amd-9070xt --gres=gpu:2 -c 32 --mem=50G -t 00:20:00
#SBATCH -o /home/%u/submoe_bench/act/out_floe.log
L=/var/tmp/submoe_$USER; cd ~/submoe_bench/act; export LD_LIBRARY_PATH=$HOME/submoe_bench/run; date
./actstat2 $L/Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf floe.jsonl ../run/tok gate:287 up:287 gate:180 up:180 2>floe.err; echo exit $?; date; echo ALLDONE
