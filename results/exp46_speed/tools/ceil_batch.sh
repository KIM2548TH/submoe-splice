#!/bin/bash
#SBATCH -p amd-9070xt --gres=gpu:2 -c 32 --mem=50G -t 00:15:00
#SBATCH -J exp46f-ceil
#SBATCH -o /home/user/submoe_bench/exp46/out/slurm_46f_%j.log
cd ~/submoe_bench/exp46; python3 ceil_batch.py /var/tmp/submoe_$USER out/ceil_batch.jsonl
