#!/bin/bash
#SBATCH -p nvidia-gtx1080 --gres=gpu:2 -c 36 --mem=28G -t 00:20:00
#SBATCH -J exp52-prof
#SBATCH -o /home/%u/submoe_bench/exp52/out/prof_%j.log
cd ~/submoe_bench/exp52; date
python3 prof.py /var/tmp/submoe_$USER/Qwen4-35B-A3B-SubMoE-T2-Fast-v2-00001-of-00002.gguf out/prof.jsonl 1:2100:0.90:0 1:2100:0.90:1 0:2100:0.90:0 0:2100:0.90:1 0:0:0:0 1:2100:0.90:0
date; echo JOBDONE
