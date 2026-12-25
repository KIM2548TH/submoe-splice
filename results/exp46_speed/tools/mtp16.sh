#!/bin/bash
#SBATCH -p amd-9070xt --gres=gpu:2 -c 32 --mem=50G -t 01:00:00
#SBATCH -J exp46a-mtp
#SBATCH -o /home/user/submoe_bench/exp46/out/slurm_46a_%j.log
set -euo pipefail
cd ~/submoe_bench/exp46; python3 mtp16.py /var/tmp/submoe_$USER out/mtp16.jsonl
