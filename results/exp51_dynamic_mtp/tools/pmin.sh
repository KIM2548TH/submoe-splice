#!/bin/bash
#SBATCH -p nvidia-gtx1080 --gres=gpu:2 -c 36 --mem=28G -t 00:50:00
#SBATCH -J exp51-pmin
#SBATCH -o /home/%u/submoe_bench/exp51/out/pmin_%j.log
cd ~/submoe_bench/exp51; F=/var/tmp/submoe_$USER/Qwen4-35B-A3B-SubMoE-T2-Fast-v2-00001-of-00002.gguf; ls -lL $F | cut -c1-60; date
python3 pmin.py $F out/pmin.jsonl 1:0 0:0 1:0.5 1:0.7 2:0 2:0.5 2:0.7 3:0 3:0.5 3:0.7 3:0.9 4:0.7 1:0
date
