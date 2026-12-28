#!/bin/bash
#SBATCH -p nvidia-gtx1080 --gres=gpu:1 -c 36 --mem=28G -t 00:15:00
#SBATCH -J exp54-wait
#SBATCH -o /home/%u/submoe_bench/exp54/out/wait_%j.log
cd ~/submoe_bench/exp54; date
python3 wait.py /var/tmp/submoe_$USER/Qwen4-35B-A3B-SubMoE-T2-Fast-v2-00001-of-00002.gguf out/wait.jsonl 1:2100:0.90:1 1:2100:0.90:0 0:2100:0.90:1 0:0:0:1 1:2100:0.90:1
date; echo JOBDONE
